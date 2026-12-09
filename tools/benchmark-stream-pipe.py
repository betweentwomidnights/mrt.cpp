#!/usr/bin/env python3
"""Exercise the streaming CLI with separate PCM capture and playback clocks."""

import argparse
import random
import subprocess
import sys
import threading
import time
import wave


SAMPLE_RATE = 48000
FRAME_SAMPLES = 1920
FRAME_BYTES = FRAME_SAMPLES * 4
PERIOD = 0.04


def read_block(pipe):
    block = pipe.read(FRAME_BYTES)
    if len(block) != FRAME_BYTES:
        raise RuntimeError(f'expected {FRAME_BYTES} output bytes, received {len(block)}')
    return block


def run(args, command):
    with wave.open(args.input, 'rb') as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (2, 2, SAMPLE_RATE):
            raise ValueError('expected 48 kHz stereo PCM16 WAV')
        frames = source.getnframes() // FRAME_SAMPLES
        if frames == 0:
            raise ValueError('expected at least one 40 ms input block')
        pcm = source.readframes(frames * FRAME_SAMPLES)

    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as engine:
        for frame in range(min(frames, args.warmup_frames)):
            engine.stdin.write(pcm[frame * FRAME_BYTES:(frame + 1) * FRAME_BYTES])
            engine.stdin.flush()
            read_block(engine.stdout)

        nominal = time.monotonic() + 0.05
        capture = []
        output = []
        capture_error = []
        rng = random.Random(42)
        delay = args.jitter_ms / 1000
        capture_targets = [nominal + (i + 1) * PERIOD + rng.uniform(0, delay) for i in range(frames)]

        def produce():
            try:
                with engine.stdin as sink:
                    for i, target in enumerate(capture_targets):
                        time.sleep(max(0, target - time.monotonic()))
                        capture.append(time.monotonic())
                        sink.write(pcm[i * FRAME_BYTES:(i + 1) * FRAME_BYTES])
                        sink.flush()
            except OSError as error:
                capture_error.append(error)

        writer = threading.Thread(target=produce)
        writer.start()
        non_silent = 0
        try:
            for _ in range(frames):
                block = read_block(engine.stdout)
                output.append(time.monotonic())
                non_silent += bool(block.strip(b'\0'))
        except BaseException:
            engine.kill()
            raise
        finally:
            writer.join()

        if capture_error or engine.wait() != 0:
            raise RuntimeError(f'PCM process failed: {capture_error}')
        if non_silent == 0:
            raise RuntimeError('engine returned only silence')

    budget = args.playback_buffer_ms / 1000
    deadlines = [nominal + (i + 1) * PERIOD + budget for i in range(frames)]
    lateness = [1000 * (ready - deadline) for ready, deadline in zip(output, deadlines)]
    service = sorted(1000 * (ready - sent) for ready, sent in zip(output, capture))
    capture_slip = max(1000 * (sent - target) for sent, target in zip(capture, capture_targets))
    missed = sum(x > 0 for x in lateness)
    print(f'{frames} input and output blocks in {frames * PERIOD:.2f} seconds of audio ({non_silent} non-silent)')
    print(f'{missed}/{frames} playback deadlines missed, {max(lateness):.3f} ms worst deadline delta')
    print(f'Capture-ready to PCM output p95 {service[(frames - 1) * 95 // 100]:.3f} ms, max {service[-1]:.3f} ms')
    print(f'{args.playback_buffer_ms:g} ms playback buffer, up to {args.jitter_ms:g} ms input jitter, '
          f'{capture_slip:.3f} ms maximum capture scheduling slip')
    return int(missed > 0)


def main():
    parser = argparse.ArgumentParser(usage='%(prog)s INPUT.wav [options] -- mrt-generate --stream MODEL CODEC - - [options]')
    parser.add_argument('input')
    parser.add_argument('--jitter-ms', type=float, default=0)
    parser.add_argument('--playback-buffer-ms', type=float, default=40)
    parser.add_argument('--warmup-frames', type=int, default=50)
    raw_args = sys.argv[1:]
    separator = raw_args.index('--') if '--' in raw_args else len(raw_args)
    args = parser.parse_args(raw_args[:separator])
    command = raw_args[separator + 1:]
    if not command:
        parser.error('pass the streaming PCM command after --')
    if not (0 <= args.jitter_ms < PERIOD * 1000 and 0 < args.playback_buffer_ms < float('inf')
            and args.warmup_frames >= 1):
        parser.error('expected 0 <= jitter < 40 ms, a positive finite buffer, and positive warmup frames')
    return run(args, command)


if __name__ == '__main__':
    sys.exit(main())
