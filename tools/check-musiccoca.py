#!/usr/bin/env python3
"""Compare the native MusicCoCa CLI with the upstream Python implementation."""

import argparse
from pathlib import Path
import subprocess

import soundfile as sf

from magenta_rt import audio
from magenta_rt.musiccoca import MusicCoCa


TEXT_CASES = (
    ("drums", "acoustic drum kit, tight dry funk groove", 42, True),
    ("unicode", "ÉTÉ, VIOLÓN, ΣΥΝΘΕΣΗ — piano", 3, True),
    ("unmapped", "Double bass led Jazz", 0, False),
    ("empty", "", 0, True),
    ("truncated", "Guitar, percussion and flamenco. " * 50, 10, True),
)


def compare(binary, resources, name, flags, expected):
    result = subprocess.run(
        [str(binary.resolve()), str(resources), *flags], check=True,
        stdout=subprocess.PIPE, text=True,
    )
    actual = [int(code) for code in result.stdout.split()]
    if actual != expected.tolist():
        raise ValueError(f"{name}: expected {expected.tolist()}, got {actual}")
    print(f"{name}: {len(actual)} codes matched")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("resources", type=Path)
    parser.add_argument("--audio", type=Path, action="append", default=[],
                        help="16 kHz mono or stereo WAV for an audio prompt comparison")
    args = parser.parse_args()

    reference = MusicCoCa(args.resources)
    for name, text, seed, mapper in TEXT_CASES:
        flags = ["--text", text, "--seed", str(seed)]
        if not mapper:
            flags.append("--no-mapper")
        embedding = reference.embed(text, use_mapper=mapper, seed=seed)
        compare(args.binary, args.resources, name, flags, reference.tokenize(embedding))

    for wave in args.audio:
        samples, rate = sf.read(wave, dtype="float32", always_2d=True)
        if rate != 16000 or samples.shape[1] not in (1, 2) or len(samples) == 0:
            parser.error(f"expected nonempty 16 kHz mono or stereo WAV: {wave}")
        embedding = reference.embed(audio.Waveform(samples, rate))
        compare(args.binary, args.resources, wave.name, ["--audio", str(wave)],
                reference.tokenize(embedding))


if __name__ == "__main__":
    main()
