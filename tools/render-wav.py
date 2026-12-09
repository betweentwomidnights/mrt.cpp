#!/usr/bin/env python3
"""Render MRT3 accompaniment with optional MusicCoCa text prompting."""

import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from magenta_rt.config import ROLE_NAMES


RATE = 48000
FRAME = 1920
ANTICIPATION_FRAMES = 8


def load_audio(path: Path):
    import math

    from scipy.signal import resample_poly
    import soundfile as sf

    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    if audio.shape[1] != 2 or len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError("expected nonempty mono or stereo audio with finite samples")
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        audio = resample_poly(audio, RATE // divisor, rate // divisor, axis=0)
    return np.clip(audio, -1.0, 1.0)


def get_style(prompt, resources, seed):
    if prompt is None:
        return np.full(12, -1, dtype=np.int32)
    from magenta_rt.musiccoca import MusicCoCa

    style = MusicCoCa(resource_dir=resources)
    return np.asarray(style.tokenize(style.embed(prompt, use_mapper=True, seed=seed)))


def render_native(args):
    command = [
        str(args.bin.resolve()), "--wav", str(args.gguf), str(args.codec),
        str(args.input), str(args.output), "--backend", args.backend, "--seed", str(args.seed),
    ]
    if args.role is not None:
        command.extend(("--role", args.role))
    if args.raw_timing:
        command.append("--raw-timing")
    with tempfile.TemporaryDirectory(prefix="mrt-style-") as scratch:
        if args.prompt is not None:
            style = get_style(args.prompt, args.musiccoca, args.seed)
            style_path = Path(scratch) / "style.txt"
            np.savetxt(style_path, style.reshape(1, 12), fmt="%d")
            command.extend(("--style-tokens", str(style_path)))
        subprocess.run(command, check=True)


def render_reference(args):
    import soundfile as sf

    from reference_spectrostream import codec_functions

    audio = load_audio(args.input)
    sample_count = len(audio)
    audio = np.pad(audio, ((0, -sample_count % FRAME), (0, 0)))
    encode, decode = codec_functions(args.checkpoint)
    codes = encode(audio)
    if codes.shape != (len(audio) // FRAME, 8):
        raise ValueError(f"unexpected SpectroStream input shape: {codes.shape}")
    style = get_style(args.prompt, args.musiccoca, args.seed)
    role = -1 if args.role is None else ROLE_NAMES.index(args.role)

    conditions = np.empty((len(codes), 24), dtype=np.int32)
    conditions[:, :12] = style
    conditions[:, 12:20] = codes
    conditions[:, 20:] = (role, 12, 6, 23)  # Guidance bins for 1.4, 0.6, 3.6.

    with tempfile.TemporaryDirectory(prefix="mrt-wav-") as scratch:
        conditioning = Path(scratch) / "input.txt"
        output_tokens = Path(scratch) / "tokens.txt"
        np.savetxt(conditioning, conditions, fmt="%d")
        with output_tokens.open("w") as output:
            subprocess.run(
                [str(args.bin.resolve()), str(args.gguf), str(conditioning),
                 "--backend", args.backend, "--seed", str(args.seed)],
                check=True, stdout=output,
            )
        tokens = np.loadtxt(output_tokens, dtype=np.int32, ndmin=2)

    if tokens.shape != (len(codes), 12):
        raise ValueError(f"unexpected generated token shape: {tokens.shape}")
    samples = decode(tokens)
    if samples.shape != audio.shape or not np.isfinite(samples).all():
        raise ValueError(f"unexpected SpectroStream output: {samples.shape}")
    if not args.raw_timing:
        # Token frame i predicts accompaniment at input time i + 8.
        samples = np.pad(samples, ((ANTICIPATION_FRAMES * FRAME, 0), (0, 0)))
    with args.output.open("xb") as output:
        sf.write(output, np.clip(0.5 * samples[:sample_count], -1.0, 1.0),
                 RATE, format="WAV", subtype="PCM_16")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bin", type=Path, required=True)
    codec = parser.add_mutually_exclusive_group(required=True)
    codec.add_argument("--codec", type=Path, help="Native SpectroStream GGUF")
    codec.add_argument("--checkpoint", type=Path, help="Use the upstream JAX codec for comparison")
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--role", choices=ROLE_NAMES)
    parser.add_argument("--prompt")
    parser.add_argument("--musiccoca", type=Path, help="MusicCoCa TFLite resource directory")
    parser.add_argument("--raw-timing", action="store_true", help="retain the model's 320 ms advance")
    args = parser.parse_args()
    if args.prompt is not None and args.musiccoca is None:
        parser.error("--prompt requires --musiccoca")
    if args.output.exists():
        parser.error("output already exists")
    if args.codec is not None:
        render_native(args)
    else:
        render_reference(args)
