"""Shared GGUF export for the MRT2 and MRT3 depthformer checkpoints."""

import ctypes
import math
from pathlib import Path
import re
import tempfile

from gguf import GGUFWriter, GGMLQuantizationType, quantize
from gguf.quants import quant_shape_to_byte_shape
import numpy as np

OUTPUT_TYPES = ("f32", "f16", "q8_0", "q4_k_m")


def gguf_name(key: str) -> str:
    name = key.removeprefix("params/depthformer/")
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
        ("attention/sink_key_embeddings", "sink_k"),
        ("attention/sink_value_embeddings", "sink_v"),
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


def stored_shape(key, shape):
    if key.endswith("/kernel"):
        if len(shape) not in (2, 3):
            raise ValueError(f"unexpected projection rank: {key}")
        if key.endswith("/output_projection/kernel"):
            return shape[0], math.prod(shape[1:])
        return math.prod(shape[1:]), shape[0]
    if "/sink_key_embeddings" in key or "/sink_value_embeddings" in key:
        return (math.prod(shape),)
    return shape


def write_transformer(weights, names, output: Path, architecture: str, output_type: str,
                      add_metadata, load, ggml_base: Path | None = None):
    """Write the named checkpoint tensors. load(key) returns one in its JAX shape."""
    if output.exists():
        raise FileExistsError(output)
    if output_type == "q4_k_m" and ggml_base is None:
        raise ValueError("q4_k_m requires --ggml-base from the pinned GGML build")
    chunk = load_k_quantizer(ggml_base) if output_type == "q4_k_m" else None

    # Keep peak scratch memory to one transformed matrix. The temporary file
    # stays on the destination filesystem so the final rename is atomic.
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        temporary = Path(scratch) / output.name
        writer = GGUFWriter(temporary, architecture)
        add_metadata(writer)
        for key in names:
            tensor = weights.get_slice(key)
            if tensor.get_dtype() != "F32":
                raise ValueError(f"expected F32 tensor: {key}")
            shape = stored_shape(key, tuple(tensor.get_shape()))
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
                tensor = load(key)
                shape = stored_shape(key, tensor.shape)
                if key.endswith("/kernel") and not key.endswith("/output_projection/kernel"):
                    # JAX's head output projections are already [output, input].
                    tensor = tensor.reshape(tensor.shape[0], -1).T
                tensor = tensor.reshape(shape)
                dtype, quant_type = weight_format(key, output_type, shape[-1] if shape else 1)
                if quant_type is not None:
                    tensor = quantize_projection(tensor, quant_type, chunk)
                writer.write_tensor_data(np.ascontiguousarray(tensor, dtype=dtype))
        finally:
            writer.close()

        # Link fails if another conversion already produced the destination.
        output.hardlink_to(temporary)
