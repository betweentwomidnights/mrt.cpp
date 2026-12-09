#!/usr/bin/env python3
"""Summarize MRT benchmark CSV files after dropping the warm-up frames."""

import argparse
import csv
from pathlib import Path
from statistics import mean, median


def summarize(path, warmup):
    with path.open(newline="") as source:
        frames = list(csv.DictReader(source))[warmup:]
    if not frames:
        raise ValueError(f"{path}: no frames after warm-up")

    times = sorted(float(row["frame_ms"]) for row in frames)
    at_95 = (len(times) - 1) * 95 // 100
    data = {
        "frames": len(times),
        "mean_ms": mean(times),
        "p50_ms": median(times),
        "p95_ms": times[at_95],
        "max_ms": times[-1],
        "over_40ms": sum(time > 40 for time in times),
    }
    for key in frames[0]:
        if key not in ("frame", "frame_ms"):
            data[key] = mean(float(row[key]) for row in frames)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--warmup", type=int, default=60)
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    for path in args.files:
        stats = summarize(path, args.warmup)
        fields = [f"{key}={value:.3f}" if isinstance(value, float) else f"{key}={value}"
                  for key, value in stats.items()]
        print(path.stem, *fields)
