#!/usr/bin/env python3
"""Encode aligned MRT3 input/target WAV stems from a JSONL manifest."""

import argparse
from io import StringIO
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf

ROLES = ("bass", "drums", "other", "bass+drums", "bass+other", "drums+other", "bass+drums+other")
ANTICIPATION = 8


def codes(command, levels):
    text = subprocess.check_output(command, text=True)
    result = np.loadtxt(StringIO(text), dtype=np.int32, ndmin=2)
    if result.shape[1] != levels or not result.size or ((result < 0) | (result > 1023)).any():
        raise ValueError(f"expected {levels} codec tokens per frame from {command[0]}")
    return result


def prepare(args):
    sequences = {}
    directory = args.manifest.resolve().parent
    encode = [str(args.codec_bin.resolve()), "encode", str(args.codec)]
    for line_number, line in enumerate(args.manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        pair = json.loads(line)
        source, target = (directory / pair[name] for name in ("input", "target"))
        if source.samefile(target):
            raise ValueError(f"line {line_number}: provide separate input and target stems")
        source_info, target_info = sf.info(source), sf.info(target)
        if abs(source_info.duration - target_info.duration) > 1 / 48000:
            raise ValueError(f"line {line_number}: align stems and export them at the same duration")
        role = ROLES.index(pair["role"]) if pair["role"] is not None else -1
        style = np.full((1, 12), -1, dtype=np.int32)
        if "prompt" in pair:
            if not args.musiccoca or not args.musiccoca_bin:
                raise ValueError("prompt entries require --musiccoca and --musiccoca-bin")
            style = codes([str(args.musiccoca_bin.resolve()), str(args.musiccoca), "--text", pair["prompt"]], 12)
            if style.shape != (1, 12):
                raise ValueError("expected exactly one style row")
        input_tokens = codes([*encode, str(source), "--backend", args.backend, "--levels", "8"], 8)
        target_tokens = codes([*encode, str(target), "--backend", args.backend, "--levels", "12"], 12)
        if len(input_tokens) != len(target_tokens) or len(input_tokens) <= ANTICIPATION:
            raise ValueError(f"line {line_number}: stem frame counts must match and exceed eight frames")
        frames = len(input_tokens) - ANTICIPATION
        conditioning = np.column_stack((
            np.broadcast_to(style, (frames, 12)), input_tokens[:frames],
            np.tile((role, 12, 6, 23), (frames, 1)),
        ))
        sequences[f"{line_number}.conditioning"] = conditioning.astype(np.int16)
        sequences[f"{line_number}.targets"] = target_tokens[ANTICIPATION:].astype(np.int16)
        print(f"line {line_number}: {frames} aligned training frames", flush=True)
    if not sequences:
        raise ValueError("manifest needs at least one stem pair")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        path = Path(temporary) / args.output.name
        with path.open("wb") as output:
            np.savez_compressed(output, **sequences)
        args.output.hardlink_to(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--codec-bin", type=Path, required=True)
    parser.add_argument("--codec", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda", "vulkan"), default="cuda")
    parser.add_argument("--musiccoca-bin", type=Path)
    parser.add_argument("--musiccoca", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    prepare(args)
