#!/usr/bin/env python3
"""Export the MRT3 checkpoint's FP32 SpectroStream codec to GGUF."""

import argparse
from pathlib import Path
import tempfile

from gguf import GGUFWriter
import numpy as np
from safetensors import safe_open


PREFIX = "params/soundstream/"


def export(source: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    with safe_open(source, framework="numpy") as weights:
        names = [key for key in weights.keys() if key.startswith(PREFIX)]
        if len(names) != 97:
            raise ValueError("expected all 97 SpectroStream checkpoint tensors")
        with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
            temporary = Path(scratch) / output.name
            writer = GGUFWriter(temporary, "spectrostream")
            writer.add_name("Magenta RealTime 3 SpectroStream")
            writer.add_uint32("spectrostream.layout_version", 1)
            writer.add_uint32("spectrostream.sample_rate", 48000)
            writer.add_uint32("spectrostream.frame_size", 1920)
            try:
                for key in names:
                    tensor = weights.get_tensor(key)
                    if tensor.dtype != np.float32:
                        raise ValueError(f"expected F32 tensor: {key}")
                    name = key.removeprefix(PREFIX).replace("/conv/", "/")
                    name = name.replace("/shortcut_layer/", "/skip/")
                    name = name.replace("input_layers_residual_unit", "input_residual")
                    if key.endswith("/kernel"):
                        # Flax convolutions correlate [time, freq, in, out]
                        # with the input, including when the input is dilated.
                        tensor = np.ascontiguousarray(tensor.transpose(3, 2, 0, 1))
                        name = name.removesuffix("/kernel") + "/weight"
                    name = name.replace("/", ".")
                    if len(name) >= 64:
                        raise ValueError(f"GGML tensor name is too long: {name}")
                    writer.add_tensor(name, tensor)
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
            finally:
                writer.close()
            output.hardlink_to(temporary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("gguf", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.gguf)
