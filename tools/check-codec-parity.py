#!/usr/bin/env python3
"""Compare native SpectroStream codes and float WAV against the upstream reference."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def pcm(path):
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if sample_rate != 48000 or audio.shape[1] != 2 or not np.isfinite(audio).all():
        raise ValueError(f"expected finite 48 kHz stereo: {path}")
    return audio


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_directory", type=Path)
    parser.add_argument("encoded", type=Path)
    parser.add_argument("decoded", type=Path)
    args = parser.parse_args()
    expected = np.loadtxt(args.reference_directory / "encoded.txt", dtype=np.int32, ndmin=2)
    encoded = np.loadtxt(args.encoded, dtype=np.int32, ndmin=2)
    if expected.shape != encoded.shape:
        parser.error(f"expected codes with shape {expected.shape}, got {encoded.shape}")

    a, b = pcm(args.reference_directory / "decoded.wav"), pcm(args.decoded)
    if a.shape != b.shape:
        parser.error(f"expected PCM with shape {a.shape}, got {b.shape}")
    error = a - b
    matching = np.count_nonzero(expected == encoded)
    maximum = np.max(np.abs(error))
    rms = np.sqrt(np.mean(error**2))
    print(f"{matching}/{expected.size} codes matched, PCM max error {maximum:.6g}, RMS {rms:.6g}")
    if matching != expected.size or maximum > 2e-4 or rms > 1e-5:
        raise SystemExit(1)
