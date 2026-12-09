"""Loopback browser bridge for the native MRT3 PCM stream."""

import asyncio
from contextlib import suppress
import logging
import os
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory

from aiohttp import WSMsgType, web


STATIC = Path(__file__).resolve().with_name("static")
ENGINE = os.environ.get("MRT_ENGINE", "/opt/mrt/mrt-generate")
MODEL = os.environ.get("MRT_MODEL", "/models/magenta-realtime-3-base-Q8_0.gguf")
CODEC = os.environ.get("MRT_CODEC", "/models/spectrostream-mrt3-F32.gguf")
MUSICCOCA = os.environ.get("MRT_MUSICCOCA", "/musiccoca")
ROLES = ("bass", "drums", "other", "bass+drums", "bass+other", "drums+other", "bass+drums+other")
FRAME_BYTES = 1920 * 2 * 2
SEQUENCE = struct.Struct("<I")
ACTIVE = web.AppKey("active", set)
LOG = logging.getLogger("mrt-live")


@web.middleware
async def loopback(request, handler):
    if not re.fullmatch(r"(localhost|127\.0\.0\.1)(:\d{1,5})?", request.host):
        raise web.HTTPForbidden(text="Open the UI through localhost.")
    return await handler(request)


async def headers(request, response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Permissions-Policy"] = "microphone=(self), camera=(), speaker-selection=(self)"
    response.headers["Content-Security-Policy"] = (
        f"default-src 'self'; connect-src 'self' ws://{request.host}; frame-ancestors 'none'"
    )


def blend(value):
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("The blend must be between zero and one.")
    return value


def write_weights(path, mix):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(f"{1 - mix:.6f} {mix:.6f}\n", encoding="ascii")
    temporary.replace(path)


def engine_args(config, weights):
    if not isinstance(config, dict) or config.get("type") != "start":
        raise ValueError("Start the session before sending audio.")
    role = config.get("role")
    if role not in ROLES:
        raise ValueError("Choose an accompaniment role.")
    prompts = config.get("prompts")
    if (not isinstance(prompts, list) or len(prompts) not in (1, 2)
            or any(not isinstance(text, str) or not text.strip() or len(text) > 280 or "\0" in text
                   for text in prompts)):
        raise ValueError("Enter one or two prompts of up to 280 characters.")
    args = [ENGINE, "--stream", MODEL, CODEC, "-", "-", "--backend", "cuda",
            "--role", role, "--musiccoca", MUSICCOCA]
    for prompt in prompts:
        args.extend(("--prompt", prompt.strip()))
    if len(prompts) == 2:
        write_weights(weights, blend(config.get("mix", 0)))
        args.extend(("--style-weights", str(weights)))
    return args, len(prompts) == 2


async def exchange(process, pcm):
    process.stdin.write(pcm)
    await process.stdin.drain()
    return await process.stdout.readexactly(FRAME_BYTES)


async def stop_engine(process):
    process.stdin.close()
    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.terminate()
    try:
        await asyncio.wait_for(process.wait(), 3)
    except TimeoutError:
        with suppress(ProcessLookupError):
            process.kill()
        await process.wait()


async def stream(request):
    if request.headers.get("Origin") != f"http://{request.host}":
        raise web.HTTPForbidden(text="Open the UI through localhost.")
    active = request.app[ACTIVE]
    if active:
        raise web.HTTPServiceUnavailable(text="A Spark session is already running.")
    ws = web.WebSocketResponse(max_msg_size=16384, compress=False, heartbeat=15)
    active.add(ws)
    try:
        await ws.prepare(request)
        with TemporaryDirectory(prefix="mrt-live-") as scratch:
            try:
                async with asyncio.timeout(12):
                    config = await ws.receive_json()
                weights = Path(scratch) / "weights.txt"
                args, has_blend = engine_args(config, weights)
                await ws.send_json({"type": "loading"})
                process = await asyncio.create_subprocess_exec(
                    *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
                )
                try:
                    async with asyncio.timeout(45):
                        for _ in range(16):
                            await exchange(process, bytes(FRAME_BYTES))
                    await ws.send_json({"type": "ready"})
                    expected = 0
                    async for message in ws:
                        if message.type == WSMsgType.TEXT:
                            control = message.json()
                            if not has_blend or not isinstance(control, dict) or control.get("type") != "mix":
                                raise ValueError("Unexpected style control.")
                            write_weights(weights, blend(control.get("value")))
                        elif message.type == WSMsgType.BINARY:
                            packet = message.data
                            header = SEQUENCE.pack(expected)
                            if len(packet) != FRAME_BYTES + SEQUENCE.size or not packet.startswith(header):
                                raise ValueError("Expected an ordered 40 ms stereo PCM packet.")
                            async with asyncio.timeout(2):
                                pcm = await exchange(process, packet[SEQUENCE.size:])
                            await ws.send_bytes(header + pcm)
                            expected = (expected + 1) % (1 << 32)
                finally:
                    await stop_engine(process)
            except (ValueError, TypeError) as error:
                with suppress(ConnectionError):
                    await ws.send_json({"type": "error", "message": str(error)})
            except (OSError, TimeoutError, asyncio.IncompleteReadError):
                LOG.exception("Spark engine session ended")
                with suppress(ConnectionError):
                    await ws.send_json({"type": "error", "message": "MRT3 stopped. Check the container log."})
    finally:
        try:
            await ws.close()
        finally:
            active.discard(ws)
    return ws


async def home(_request):
    return web.FileResponse(STATIC / "index.html")


async def health(request):
    return web.json_response({"service": "mrt-live", "busy": bool(request.app[ACTIVE])})


async def shutdown(app):
    for session in list(app[ACTIVE]):
        await session.close(code=1001, message=b"Server stopping")


def make_app():
    app = web.Application(middlewares=[loopback])
    app[ACTIVE] = set()
    app.on_response_prepare.append(headers)
    app.on_shutdown.append(shutdown)
    app.router.add_get("/", home)
    app.router.add_get("/health", health)
    app.router.add_get("/stream", stream)
    app.router.add_static("/static", STATIC)
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    web.run_app(make_app(), host="0.0.0.0", port=8765, handler_cancellation=True)
