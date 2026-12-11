"""Shared checkpoint conventions for MRT3 low-rank adapters."""

import hashlib
import math

import numpy as np
from safetensors import safe_open

PREFIX = "params/depthformer/"
FORMAT = "mrt3-lora-v1"


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def matrix_shape(shape):
    return shape[0], math.prod(shape[1:])


def load_adapter(path, checkpoint, weights):
    with safe_open(path, framework="numpy") as adapter:
        metadata = adapter.metadata() or {}
        if metadata.get("format") != FORMAT or metadata.get("base_sha256") != checkpoint_digest(checkpoint):
            raise ValueError("expected an MRT3 LoRA for this base checkpoint")
        alpha = float(metadata.get("alpha", "nan"))
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("invalid LoRA alpha")
        keys = set(adapter.keys())
        targets = {key.removesuffix(".lora_a") for key in keys if key.endswith(".lora_a")}
        if not targets or keys != {key + suffix for key in targets for suffix in (".lora_a", ".lora_b")}:
            raise ValueError("expected one pair of LoRA factors per target kernel")
        result = {}
        for key in targets:
            if not key.startswith(PREFIX) or not key.endswith("/kernel") or key not in weights.keys():
                raise ValueError(f"unknown LoRA target: {key}")
            rows, columns = matrix_shape(weights.get_slice(key).get_shape())
            a = adapter.get_tensor(key + ".lora_a")
            b = adapter.get_tensor(key + ".lora_b")
            if (a.ndim != 2 or b.ndim != 2 or a.shape[0] != rows or b.shape[1] != columns
                    or not 0 < a.shape[1] == b.shape[0] <= min(rows, columns)
                    or a.dtype != np.float32 or b.dtype != np.float32
                    or not np.isfinite(a).all() or not np.isfinite(b).all()):
                raise ValueError(f"invalid LoRA factors: {key}")
            result[key] = (a, b, alpha / a.shape[1])
    return result
