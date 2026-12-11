#!/usr/bin/env python3
"""Train an MRT3 accompaniment LoRA using the upstream JAX model."""

import argparse
import math
from pathlib import Path
import tempfile
from time import monotonic

from flax.traverse_util import unflatten_dict
import jax
import jax.numpy as jnp
from magenta_rt.jax.model import MagentaRTA2A
import numpy as np
import optax
from safetensors import safe_open
from safetensors.numpy import save_file
import sequence_layers.jax as sl

from mrt3_lora import FORMAT, PREFIX, checkpoint_digest, matrix_shape

LAST_CROSS = "decoder/temporal_body/transformer/x_layers_9/cross_attention/attention/"
DEFAULT_TARGETS = [LAST_CROSS + projection + "/kernel" for projection in ("query_projection", "value_projection")]
VOCAB = 1024
OFFSETS = 6 + VOCAB * np.arange(12, dtype=np.int32)


def load_windows(path, frames):
    pairs = []
    with np.load(path, allow_pickle=False) as data:
        for name in sorted(key for key in data if key.endswith(".conditioning")):
            condition = data[name]
            target = data[name.removesuffix(".conditioning") + ".targets"]
            if (condition.ndim != 2 or condition.shape[1] != 24 or target.shape != (len(condition), 12)
                    or not np.issubdtype(condition.dtype, np.integer)
                    or not np.issubdtype(target.dtype, np.integer)
                    or (condition < ([-1] * 21 + [0, 0, 0])).any()
                    or (condition > ([1023] * 20 + [6, 25, 20, 25])).any()
                    or ((target < 0) | (target >= VOCAB)).any()):
                raise ValueError(f"invalid MRT3 token data: {name}")
            if len(target) >= frames:
                pairs.append((condition, target))
    if not pairs:
        raise ValueError(f"no stem pair contains {frames} aligned frames")
    return pairs


def train(args):
    pairs = load_windows(args.dataset, args.frames)
    windows = np.cumsum([len(target) - args.frames + 1 for _, target in pairs])
    rng = np.random.default_rng(args.seed)
    config = MagentaRTA2A()
    config.compute_dtype = getattr(jnp, args.compute_dtype)
    model = config.depthformer_config().make()
    input_offsets = np.array([
        item.token_offset for item in config.input_configs for _ in range(item.rvq_truncation_level)
    ], dtype=np.int32)
    scale = args.alpha / args.rank

    def window():
        index = rng.integers(windows[-1])
        pair = int(np.searchsorted(windows, index, side="right"))
        start = index - (windows[pair - 1] if pair else 0)
        data = slice(start, start + args.frames)
        condition, target = pairs[pair]
        return jnp.asarray((condition[data] + input_offsets)[None, ...]), jnp.asarray(target[data][None, ...])

    selected = tuple(dict.fromkeys(args.target or DEFAULT_TARGETS))
    base, factors = {}, {}
    with safe_open(args.checkpoint, framework="numpy") as weights:
        names = [name for name in weights.keys() if name.startswith(PREFIX)]
        if len(names) != 413:
            raise ValueError("expected the MRT3 base transformer tensors")
        for name in selected:
            if not name.endswith("/kernel") or PREFIX + name not in names:
                raise ValueError(f"unknown transformer kernel: {name}")
            rows, columns = matrix_shape(weights.get_slice(PREFIX + name).get_shape())
            if args.rank > min(rows, columns):
                raise ValueError(f"rank exceeds matrix dimensions: {name}")
            a = rng.standard_normal((rows, args.rank), dtype=np.float32) / np.float32(math.sqrt(rows))
            factors[tuple(name.split("/"))] = jnp.asarray(a), jnp.zeros((args.rank, columns), dtype=jnp.float32)
        base.update({
            tuple(name.removeprefix(PREFIX).split("/")): jnp.asarray(weights.get_tensor(name))
            for name in names
        })
    count = sum(a.size + b.size for a, b in factors.values())
    optimizer = optax.chain(optax.clip_by_global_norm(1), optax.adam(args.learning_rate))
    state = optimizer.init(factors)

    def teacher_forced(module, condition, target):
        source = module.encoder.body.layer(sl.Sequence.from_values(condition), training=False)
        logits, _ = module.decoder.layer_with_emits(
            sl.Sequence.from_values(target + OFFSETS), training=False, constants={"source": source}
        )
        return logits.values

    def loss(adapter, frozen, condition, target):
        parameters = dict(frozen)
        for key, (a, b) in adapter.items():
            weight = frozen[key]
            parameters[key] = weight + (scale * (a @ b)).reshape(weight.shape)
        logits = model.apply({"params": unflatten_dict(parameters)}, condition, target, method=teacher_forced)
        # Each RVQ level samples from its own 1024-token slice at inference.
        logits = jnp.stack([
            logits[:, args.context_frames:, level, int(offset):int(offset) + VOCAB]
            for level, offset in enumerate(OFFSETS)
        ], axis=2).astype(jnp.float32)
        return optax.softmax_cross_entropy_with_integer_labels(logits, target[:, args.context_frames:]).mean()

    @jax.jit
    def update(adapter, frozen, opt_state, condition, target):
        value, gradient = jax.value_and_grad(loss)(adapter, frozen, condition, target)
        changes, opt_state = optimizer.update(gradient, opt_state, adapter)
        return optax.apply_updates(adapter, changes), opt_state, value

    print(f"{jax.devices()[0]} | {count:,} LoRA parameters | {len(pairs)} stem pairs", flush=True)
    started = monotonic()
    probe = window()
    for index in range(args.steps):
        batch = probe if index == 0 else window()
        factors, state, value = update(factors, base, state, *batch)
        nll = float(value)
        if not math.isfinite(nll):
            raise RuntimeError("non-finite training loss")
        if index == 0:
            initial_loss = nll
        print(f"step {index + 1}/{args.steps} | NLL {nll:.5f} | {monotonic() - started:.1f} s", flush=True)
    _, _, final_loss = update(factors, base, state, *probe)
    final_loss = float(final_loss)
    if not math.isfinite(final_loss):
        raise RuntimeError("non-finite final loss")
    print(f"first training window NLL {initial_loss:.5f} -> {final_loss:.5f}", flush=True)
    tensors = {PREFIX + "/".join(key) + suffix: np.asarray(value)
               for key, pair in factors.items()
               for suffix, value in zip((".lora_a", ".lora_b"), pair)}
    metadata = {"format": FORMAT, "base_sha256": checkpoint_digest(args.checkpoint), "alpha": str(args.alpha)}
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        path = Path(temporary) / args.output.name
        save_file(tensors, path, metadata=metadata)
        args.output.hardlink_to(path)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", action="append", help="kernel path relative to params/depthformer/")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--frames", type=int, default=128)
    parser.add_argument("--context-frames", type=int, default=16)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=8.0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--compute-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not (0 <= args.context_frames < args.frames and args.rank > 0 and args.steps > 0 and args.seed >= 0
            and math.isfinite(args.alpha) and args.alpha > 0
            and math.isfinite(args.learning_rate) and args.learning_rate > 0):
        parser.error("invalid training parameters")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    train(args)
