#!/usr/bin/env python3
"""Convert an MRT2 base or small JAX checkpoint's transformer weights to GGUF."""

import argparse
from pathlib import Path

import numpy as np
from safetensors import safe_open

from mrt_gguf import OUTPUT_TYPES, write_transformer

PREFIX = "params/depthformer/"
CHECKPOINT_REVISION = "010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc"
SIZES = {569: "base", 325: "small"}  # By transformer tensor count.
SCALE = "/attention/per_dim_scale"


def query_scale(raw):
    # 1.442695041 is 1 / softplus(0), as sequence_layers hard-codes it.
    return 1.442695041 * np.logaddexp(0, raw.astype(np.float64))


def export(source: Path, output: Path, output_type: str = "f32", ggml_base: Path | None = None):
    with safe_open(source, framework="numpy") as weights:
        names = [key for key in weights.keys() if key.startswith(PREFIX)]
        size = SIZES.get(len(names))
        if size is None:
            raise ValueError("expected the 569 MRT2 base or 325 MRT2 small transformer tensors")
        scales = {key.removesuffix(SCALE): query_scale(weights.get_tensor(key))
                  for key in names if key.endswith(SCALE)}
        names = [key for key in names if not key.endswith(SCALE)]

        def add_metadata(writer):
            writer.add_name(f"Magenta RealTime 2 {size.capitalize()}")
            writer.add_string("mrt2.checkpoint.revision", CHECKPOINT_REVISION)
            writer.add_uint32("mrt2.layout_version", 1)
            writer.add_string("mrt2.size", size)
            writer.add_string("mrt2.projection_encoding", output_type)

        def load(key):
            tensor = weights.get_tensor(key)
            # Each attention learns a scale per head dimension for its queries.
            # Folding it into the query projection leaves plain scaled
            # dot-product attention. Upstream scores the sink key against the
            # unscaled query, without the 1/sqrt(width) either, so its stored
            # key undoes both.
            block, _, name = key.partition("/attention/")
            if name == "query_projection/kernel":
                return (tensor * scales[block]).astype(np.float32)
            if name == "sink_key_embeddings":
                return (tensor * np.sqrt(tensor.shape[-1]) / scales[block]).astype(np.float32)
            return tensor

        write_transformer(weights, names, output, "mrt2", output_type, add_metadata, load, ggml_base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--outtype", choices=OUTPUT_TYPES, default="f32",
                        help="storage type for transformer projections")
    parser.add_argument("--ggml-base", type=Path, help="path to the pinned GGML base library for K-quants")
    args = parser.parse_args()
    export(args.checkpoint, args.gguf, args.outtype, args.ggml_base)
