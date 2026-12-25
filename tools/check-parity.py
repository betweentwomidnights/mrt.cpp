#!/usr/bin/env python3
"""Check an MRT2 or MRT3 forced-token parity fixture against the FP32 JAX reference."""

import argparse
from pathlib import Path

import numpy as np


def read_logits(path):
    values = np.fromfile(path, dtype="<f4")
    if values.size == 0 or values.size % (12 * 1024) or not np.isfinite(values).all():
        raise ValueError(f"invalid [frames, 12, 1024] logits file: {path}")
    return values.reshape(-1, 12, 1024)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("actual", type=Path)
    args = parser.parse_args()
    reference = read_logits(args.reference)
    actual = read_logits(args.actual)
    if actual.shape != reference.shape:
        parser.error(f"expected {reference.shape}, got {actual.shape}")
    error = np.abs(actual - reference)
    top1 = np.count_nonzero(actual.argmax(axis=-1) == reference.argmax(axis=-1))
    rows = reference.shape[0] * 12
    print(f"{rows} depth steps, max error {error.max():.6g}, "
          f"mean error {error.mean():.6g}, greedy agreement {top1}/{rows}")
    if error.max() > 1e-3 or top1 != rows:
        raise SystemExit(1)
