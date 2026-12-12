"""Loopback browser bridge for native MRT3 rendering and streaming."""

import asyncio
from contextlib import asynccontextmanager, suppress
import json
import logging
import math
import os
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from urllib.parse import unquote
import wave

from aiohttp import WSMsgType, web


STATIC = Path(__file__).resolve().with_name("static")
ENGINE = os.environ.get("MRT_ENGINE", "/opt/mrt/mrt-generate")
MODEL = os.environ.get("MRT_MODEL", "/models/magenta-realtime-3-base-Q8_0.gguf")
CODEC = os.environ.get("MRT_CODEC", "/models/spectrostream-mrt3-F32.gguf")
MUSICCOCA = os.environ.get("MRT_MUSICCOCA", "/musiccoca")
ROLES = ("bass", "drums", "other", "bass+drums", "bass+other", "drums+other", "bass+drums+other")
FRAME_BYTES = 1920 * 2 * 2
STREAM_LEAD = 5
SEQUENCE = struct.Struct("<I")
SERVER_TIMING = struct.Struct("<II")
ENGINE_TIMING_BYTES = 12
MAX_FRAMES = 48000 * 60 * 10
MAX_WAV_BYTES = 44 + MAX_FRAMES * 4
ACTIVE = web.AppKey("active", set)
GPU = web.AppKey("gpu", asyncio.Lock)
LOG = logging.getLogger("mrt-live")
MODELS = {"base": ("MRT3 base", MODEL)}
for model_id, label, variable in (
    ("dnb-lora-10", "DnB LoRA · 10%", "MRT_DNB_LORA_10"),
    ("dnb-lora-full", "DnB LoRA · Full", "MRT_DNB_LORA_FULL"),
):
    path = os.environ.get(variable)
    if path and Path(path).is_file():
        MODELS[model_id] = (label, path)
    elif path:
        LOG.warning("Checkpoint configured by %s is missing", variable)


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
        f"default-src 'self'; connect-src 'self' ws://{request.host}; media-src 'self' blob:; frame-ancestors 'none'"
    )


def blend(value):
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("The blend must be between zero and one.")
    return value


def write_weights(path, mix):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(f"{1 - mix:.6f} {mix:.6f}\n", encoding="ascii")
    temporary.replace(path)


def write_live_style(path, revision, styles):
    if not isinstance(styles, list) or len(styles) > 4:
        raise ValueError("Use up to four live style prompts.")
    rows = []
    for entry in styles:
        if not isinstance(entry, dict):
            raise ValueError("Each live style needs text and a weight.")
        text = entry.get("text")
        if not isinstance(text, str) or len(text) > 280 or "\0" in text:
            raise ValueError("Use style text of up to 280 characters.")
        weight = blend(entry.get("weight"))
        text = " ".join(text.split())
        if text and weight:
            rows.append(f"{weight:.6f}\t{text}\n")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(f"{revision}\n" + "".join(rows), encoding="utf-8")
    temporary.replace(path)


def engine_args(config, weights, mode="--stream", source="-", output="-"):
    if not isinstance(config, dict) or config.get("type") != "start":
        raise ValueError("Start the session before sending audio.")
    role = config.get("role")
    if role not in ROLES:
        raise ValueError("Choose an accompaniment role.")
    model_id = config.get("model", "base")
    if not isinstance(model_id, str) or model_id not in MODELS:
        raise ValueError("Choose an available model.")
    prompts = config.get("prompts")
    if (not isinstance(prompts, list) or len(prompts) > 2
            or any(not isinstance(text, str) or not text.strip() or len(text) > 280 or "\0" in text
                   for text in prompts)):
        raise ValueError("Use up to two prompts of up to 280 characters each.")
    args = [ENGINE, mode, MODELS[model_id][1], CODEC, str(source), str(output),
            "--backend", "cuda", "--role", role]
    if "priming" in config:
        prime = config["priming"]
        if mode != "--wav" or not isinstance(prime, dict):
            raise ValueError("Priming is available for offline renders.")
        bars, bpm, beats = prime.get("bars"), prime.get("bpm", 0), prime.get("beatsPerBar", 4)
        if (type(bars) is not int or not 0 <= bars <= 32 or type(beats) is not int or not 1 <= beats <= 32
                or type(bpm) not in (float, int) or not 0 <= bpm <= 10000 or not math.isfinite(bpm)
                or (bars and bpm <= 0)):
            raise ValueError("Priming needs a positive BPM, up to 32 bars and 1 to 32 beats per bar.")
        args.extend(("--prime-bars", str(bars), "--prime-bpm", str(bpm), "--beats-per-bar", str(beats)))
    if prompts:
        args.extend(("--musiccoca", MUSICCOCA))
    for prompt in prompts:
        args.extend(("--prompt", prompt.strip()))
    if len(prompts) == 2:
        write_weights(weights, blend(config.get("mix", 0)))
        args.extend(("--style-weights", str(weights)))
    return args, len(prompts) == 2


async def exchange(process, pcm, timing=False):
    process.stdin.write(pcm)
    await process.stdin.drain()
    return await process.stdout.readexactly(FRAME_BYTES + (ENGINE_TIMING_BYTES if timing else 0))


@asynccontextmanager
async def stream_messages(ws, timing):
    if not timing:
        yield ((message, 0) async for message in ws)
        return

    # Read independently so time waiting for the previous inference is attributed to the server queue.
    queue = asyncio.Queue(maxsize=16)

    async def receive():
        try:
            async for message in ws:
                await queue.put((message, perf_counter_ns()))
        except Exception as error:
            await queue.put((error, 0))
        else:
            await queue.put((None, 0))

    async def messages():
        while True:
            message, stamp = await queue.get()
            if message is None:
                return
            if isinstance(message, Exception):
                raise message
            yield message, stamp

    reader = asyncio.create_task(receive())
    try:
        yield messages()
    finally:
        reader.cancel()
        with suppress(asyncio.CancelledError):
            await reader


async def stop_engine(process):
    if process.stdin:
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


def available_gpu(request):
    if request.headers.get("Origin") != f"http://{request.host}":
        raise web.HTTPForbidden(text="Open the UI through localhost.")
    gpu = request.app[GPU]
    if gpu.locked():
        raise web.HTTPServiceUnavailable(text="The Spark is busy. Stop the active session or wait for the render.")
    return gpu


async def stream(request):
    async with available_gpu(request):
        return await stream_session(request)


async def stream_session(request):
    active = request.app[ACTIVE]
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
                live_style = Path(scratch) / "style.txt" if "styles" in config else None
                revision = 1
                if live_style:
                    if config["prompts"]:
                        raise ValueError("Choose either live style lanes or legacy prompts.")
                    write_live_style(live_style, revision, config["styles"])
                    args.extend(("--musiccoca", MUSICCOCA, "--live-style", str(live_style)))
                lead = STREAM_LEAD if config.get("earlyOutput") is True else 0
                timing = config.get("timing") is True
                if lead:
                    args.extend(("--stream-lead", str(lead)))
                if timing:
                    args.append("--stream-timing")
                await ws.send_json({"type": "loading"})
                process = await asyncio.create_subprocess_exec(
                    *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
                )
                try:
                    async with asyncio.timeout(45):
                        for _ in range(16):
                            await exchange(process, bytes(FRAME_BYTES), timing)
                    await ws.send_json({"type": "ready", "outputLead": lead, "liveStyles": live_style is not None,
                                        "timing": timing})
                    expected = 0
                    async with stream_messages(ws, timing) as messages:
                        async for message, arrived in messages:
                            if message.type == WSMsgType.TEXT:
                                control = message.json()
                                if not isinstance(control, dict):
                                    raise ValueError("Unexpected style control.")
                                if live_style and control.get("type") == "style":
                                    revision += 1
                                    write_live_style(live_style, revision, control.get("styles"))
                                elif has_blend and control.get("type") == "mix":
                                    write_weights(weights, blend(control.get("value")))
                                else:
                                    raise ValueError("Unexpected style control.")
                            elif message.type == WSMsgType.BINARY:
                                packet = message.data
                                header = SEQUENCE.pack(expected)
                                if len(packet) != FRAME_BYTES + SEQUENCE.size or not packet.startswith(header):
                                    raise ValueError("Expected an ordered 40 ms stereo PCM packet.")
                                started = perf_counter_ns() if timing else 0
                                async with asyncio.timeout(2):
                                    pcm = await exchange(process, packet[SEQUENCE.size:], timing)
                                if timing:
                                    elapsed = (perf_counter_ns() - started) // 1000
                                    pcm += SERVER_TIMING.pack((started - arrived) // 1000, elapsed)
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


async def save_audio(request, path):
    if request.content_type != "audio/wav":
        raise web.HTTPUnsupportedMediaType(text="Upload 48 kHz stereo PCM16 WAV audio.")
    if request.content_length and request.content_length > MAX_WAV_BYTES:
        raise web.HTTPRequestEntityTooLarge(max_size=MAX_WAV_BYTES, actual_size=request.content_length)
    uploaded = 0
    with path.open("wb") as target:
        async for chunk in request.content.iter_chunked(256 * 1024):
            uploaded += len(chunk)
            if uploaded > MAX_WAV_BYTES:
                raise web.HTTPRequestEntityTooLarge(max_size=MAX_WAV_BYTES, actual_size=uploaded)
            target.write(chunk)
    with wave.open(str(path), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (48000, 2, 2):
            raise ValueError("Use 48 kHz stereo PCM16 audio.")
        frames = audio.getnframes()
        if not 0 < frames <= MAX_FRAMES:
            raise ValueError("Choose a track between zero and ten minutes long.")
        audio.setpos(frames - 1)
        if len(audio.readframes(1)) != 4:
            raise ValueError("The WAV upload is incomplete.")


async def render(request):
    gpu = available_gpu(request)
    with TemporaryDirectory(prefix="mrt-offline-") as scratch:
        source = Path(scratch) / "input.wav"
        output = Path(scratch) / "accompaniment.wav"
        async with gpu:
            try:
                config = json.loads(unquote(request.headers.get("X-MRT-Settings", "")))
                args, _ = engine_args(config, Path(scratch) / "weights.txt", "--wav", source, output)
                await save_audio(request, source)
            except (ValueError, wave.Error, EOFError) as error:
                raise web.HTTPBadRequest(text=str(error) or "Invalid WAV audio.") from error
            try:
                process = await asyncio.create_subprocess_exec(
                    *args, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL
                )
                try:
                    async with asyncio.timeout(900):
                        if await process.wait() != 0:
                            raise OSError("MRT3 render failed.")
                finally:
                    await stop_engine(process)
            except TimeoutError as error:
                raise web.HTTPGatewayTimeout(text="The Spark render timed out.") from error
            except OSError as error:
                LOG.exception("Spark render failed")
                raise web.HTTPInternalServerError(text="MRT3 could not render this track. Check the container log.") from error

        response = web.StreamResponse(headers={
            "Content-Type": "audio/wav",
            "Content-Length": str(output.stat().st_size),
        })
        await response.prepare(request)
        with output.open("rb") as rendered:
            while chunk := rendered.read(256 * 1024):
                await response.write(chunk)
        await response.write_eof()
        return response


async def home(_request):
    return web.FileResponse(STATIC / "index.html")


async def health(request):
    models = [{"id": model_id, "label": label} for model_id, (label, _) in MODELS.items()]
    return web.json_response({"service": "mrt-live", "busy": request.app[GPU].locked(), "models": models})


async def shutdown(app):
    for session in list(app[ACTIVE]):
        await session.close(code=1001, message=b"Server stopping")


def make_app():
    app = web.Application(middlewares=[loopback])
    app[ACTIVE] = set()
    app[GPU] = asyncio.Lock()
    app.on_response_prepare.append(headers)
    app.on_shutdown.append(shutdown)
    app.router.add_get("/", home)
    app.router.add_get("/health", health)
    app.router.add_get("/stream", stream)
    app.router.add_post("/render", render)
    app.router.add_static("/static", STATIC)
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    web.run_app(make_app(), host="0.0.0.0", port=8765, handler_cancellation=True)
