#!/usr/bin/env python3
"""Convert the MRT3 base JAX checkpoint's transformer weights to GGUF."""

import argparse
from pathlib import Path

import numpy as np
from safetensors import safe_open

from mrt3_lora import PREFIX, checkpoint_digest, load_adapter
from mrt_gguf import OUTPUT_TYPES, write_transformer

CHECKPOINT_REVISION = "d432ee581d834114ee99e1b11cca1b1d91f5b61b"


def export(source: Path, output: Path, output_type: str = "f32", lora: Path | None = None,
           ggml_base: Path | None = None):
    with safe_open(source, framework="numpy") as weights:
        names = [key for key in weights.keys() if key.startswith(PREFIX)]
        if len(names) != 413:
            raise ValueError("expected all 413 MRT3 base transformer tensors")
        factors = load_adapter(lora, source, weights) if lora else {}

        def add_metadata(writer):
            writer.add_name("Magenta RealTime 3 Base")
            writer.add_string("mrt3.checkpoint.revision", CHECKPOINT_REVISION)
            writer.add_uint32("mrt3.layout_version", 1)
            writer.add_string("mrt3.projection_encoding", output_type)
            if lora:
                writer.add_string("mrt3.lora.sha256", checkpoint_digest(lora))

        def load(key):
            tensor = weights.get_tensor(key)
            if key in factors:
                a, b, scale = factors[key]
                tensor = tensor + (scale * (a @ b)).reshape(tensor.shape)
                if not np.isfinite(tensor).all():
                    raise ValueError(f"non-finite merged kernel: {key}")
            return tensor

        write_transformer(weights, names, output, "mrt3", output_type, add_metadata, load, ggml_base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--outtype", choices=OUTPUT_TYPES, default="f32",
                        help="storage type for transformer projections")
    parser.add_argument("--ggml-base", type=Path, help="path to the pinned GGML base library for K-quants")
    parser.add_argument("--lora", type=Path, help="merge an MRT3 LoRA before projection quantization")
    args = parser.parse_args()
    export(args.checkpoint, args.gguf, args.outtype, args.lora, args.ggml_base)
