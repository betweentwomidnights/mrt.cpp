#!/usr/bin/env python3
"""Convert the MRT3 base JAX checkpoint's transformer weights to GGUF."""

import argparse
import ctypes
import math
from pathlib import Path
import re
import tempfile

from gguf import GGUFWriter, GGMLQuantizationType, quantize
from gguf.quants import quant_shape_to_byte_shape
import numpy as np
from safetensors import safe_open

from mrt3_lora import PREFIX, checkpoint_digest, load_adapter

CHECKPOINT_REVISION = "d432ee581d834114ee99e1b11cca1b1d91f5b61b"


def gguf_name(key: str) -> str:
    name = key.removeprefix(PREFIX)
    special = {
        "decoder/decoder_embedding/embedding/embedding": "output_embd.weight",
        "encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/"
        "mulan_dequantizer/embedding": "style_embd.weight",
        "encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/"
        "depth_input_adapter/kernel": "style_proj.weight",
        "encoder/body/layers_1/branched_regular_embedder/regular_embedder/embedding":
            "input_embd.weight",
    }
    if name in special:
        return special[name]

    for old, new in (
        ("encoder/body/encoder_ln/", "encoder/norm/"),
        ("encoder/body/", "encoder/"),
        ("decoder/temporal_body/", "temporal/"),
        ("decoder/depth_body/", "depth/"),
        ("depth_input_adapter/", "input_proj/"),
        ("final_ln/", "norm/"),
        ("to_logits/", "logits/"),
        ("self_attention/", "self/"),
        ("cross_attention/", "cross/"),
        ("attention/query_projection/", "q/"),
        ("attention/key_projection/", "k/"),
        ("attention/value_projection/", "v/"),
        ("attention/sink_scalars", "sinks"),
        ("output_projection/", "o/"),
        ("ffn_layer1/", "up/"),
        ("ffn_layer2/", "down/"),
        ("/kernel", "/weight"),
        ("/scale", "/weight"),
    ):
        name = name.replace(old, new)
    name = re.sub(r"transformer/x_layers_(\d+)/", r"blk/\1/", name).replace("/", ".")
    if len(name) >= 64:
        raise ValueError(f"GGML tensor name is too long: {name}")
    return name


def weight_format(key: str, output_type: str, columns: int):
    # Keep embeddings, norm scales, biases and attention sinks in F32.
    if not key.endswith("/kernel") or output_type == "f32":
        return np.dtype("float32"), None
    if output_type == "f16":
        return np.dtype("float16"), None
    if output_type == "q4_k_m":
        name = gguf_name(key)
        if columns % 256 == 0 and not name.endswith("logits.weight") and name != "style_proj.weight":
            critical = name.endswith((".v.weight", ".down.weight"))
            return np.dtype("uint8"), GGMLQuantizationType.Q6_K if critical else GGMLQuantizationType.Q4_K
        if columns % 32:
            return np.dtype("float16"), None
    return np.dtype("uint8"), GGMLQuantizationType.Q8_0


def load_k_quantizer(library: Path):
    chunk = ctypes.CDLL(str(library.resolve())).ggml_quantize_chunk
    chunk.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                      ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p)
    chunk.restype = ctypes.c_size_t
    return chunk


def quantize_projection(tensor, quant_type, chunk):
    tensor = np.ascontiguousarray(tensor, dtype=np.float32)
    if quant_type == GGMLQuantizationType.Q8_0:
        return quantize(tensor, quant_type)
    result = np.empty(quant_shape_to_byte_shape(tensor.shape, quant_type), dtype=np.uint8)
    rows, columns = tensor.shape
    size = chunk(quant_type.value, tensor.ctypes.data, result.ctypes.data, 0, rows, columns, None)
    if size != result.nbytes:
        raise RuntimeError(f"unexpected GGML {quant_type.name} byte count: {size}")
    return result


def export(source: Path, output: Path, output_type: str = "f32", lora: Path | None = None,
           ggml_base: Path | None = None):
    if output.exists():
        raise FileExistsError(output)
    if output_type == "q4_k_m" and ggml_base is None:
        raise ValueError("q4_k_m requires --ggml-base from the pinned GGML build")
    chunk = load_k_quantizer(ggml_base) if output_type == "q4_k_m" else None
    with safe_open(source, framework="numpy") as weights:
        names = [key for key in weights.keys() if key.startswith(PREFIX)]
        if len(names) != 413:
            raise ValueError("expected all 413 MRT3 base transformer tensors")
        factors = load_adapter(lora, source, weights) if lora else {}

        # Keep peak scratch memory to one transformed matrix. The temporary file
        # stays on the destination filesystem so the final rename is atomic.
        with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
            temporary = Path(scratch) / output.name
            writer = GGUFWriter(temporary, "mrt3")
            writer.add_name("Magenta RealTime 3 Base")
            writer.add_string("mrt3.checkpoint.revision", CHECKPOINT_REVISION)
            writer.add_uint32("mrt3.layout_version", 1)
            writer.add_string("mrt3.projection_encoding", output_type)
            if lora:
                writer.add_string("mrt3.lora.sha256", checkpoint_digest(lora))
            for key in names:
                tensor = weights.get_slice(key)
                shape = tuple(tensor.get_shape())
                if tensor.get_dtype() != "F32":
                    raise ValueError(f"expected F32 tensor: {key}")
                if key.endswith("/kernel"):
                    if len(shape) not in (2, 3):
                        raise ValueError(f"unexpected projection rank: {key}")
                    if not key.endswith("/output_projection/kernel"):
                        shape = (math.prod(shape[1:]), shape[0])
                    else:
                        shape = (shape[0], math.prod(shape[1:]))
                dtype, quant_type = weight_format(key, output_type, shape[-1] if shape else 1)
                if quant_type is not None:
                    shape = quant_shape_to_byte_shape(shape, quant_type)
                writer.add_tensor_info(gguf_name(key), shape, dtype,
                                       math.prod(shape) * dtype.itemsize, quant_type)

            try:
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_ti_data_to_file()
                for key in names:
                    tensor = weights.get_tensor(key)
                    if key in factors:
                        a, b, scale = factors[key]
                        tensor = tensor + (scale * (a @ b)).reshape(tensor.shape)
                        if not np.isfinite(tensor).all():
                            raise ValueError(f"non-finite merged kernel: {key}")
                    if key.endswith("/kernel"):
                        tensor = tensor.reshape(tensor.shape[0], -1)
                        # JAX's head output projections are already [output, input].
                        if not key.endswith("/output_projection/kernel"):
                            tensor = tensor.T
                    dtype, quant_type = weight_format(key, output_type, tensor.shape[-1] if tensor.ndim else 1)
                    if quant_type is not None:
                        tensor = quantize_projection(tensor, quant_type, chunk)
                    writer.write_tensor_data(np.ascontiguousarray(tensor, dtype=dtype))
            finally:
                writer.close()

            # Link fails if another conversion already produced the destination.
            output.hardlink_to(temporary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--outtype", choices=("f32", "f16", "q8_0", "q4_k_m"), default="f32",
                        help="storage type for transformer projections")
    parser.add_argument("--ggml-base", type=Path, help="path to the pinned GGML base library for K-quants")
    parser.add_argument("--lora", type=Path, help="merge an MRT3 LoRA before projection quantization")
    args = parser.parse_args()
    export(args.checkpoint, args.gguf, args.outtype, args.lora, args.ggml_base)
