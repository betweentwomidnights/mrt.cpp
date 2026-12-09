#!/usr/bin/env python3
"""Generate forced-token FP32 logits using the upstream v3.0.0 JAX model."""

import argparse
from pathlib import Path

from flax.traverse_util import unflatten_dict
import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open
import sequence_layers.jax as sl

from magenta_rt.config import SILENT_SPECTROSTREAM_TOKENS
from magenta_rt.jax.model import MagentaRTA2A


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--frames", type=int, default=55)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("--frames must be at least 2")
    args.directory.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(43)
    conditions = np.empty((args.frames, 24), dtype=np.int32)
    conditions[:, :20] = rng.integers(0, 1024, (args.frames, 20))
    conditions[0, :20] = -1
    conditions[1, 12:20] = SILENT_SPECTROSTREAM_TOKENS[:8]
    conditions[:, 20] = (np.arange(args.frames) % 8) - 1
    conditions[:, 21:] = (12, 6, 23)
    targets = rng.integers(0, 1024, (args.frames, 12), dtype=np.int32)
    targets[0] = SILENT_SPECTROSTREAM_TOKENS[:12]
    np.savetxt(args.directory / "conditioning.txt", conditions, fmt="%d")
    np.savetxt(args.directory / "forced.txt", targets, fmt="%d")

    config = MagentaRTA2A()
    config.compute_dtype = jnp.float32
    model = config.depthformer_config().make()
    with safe_open(args.checkpoint, framework="numpy") as source:
        params = unflatten_dict({
            tuple(name.split("/")[2:]): jnp.asarray(source.get_tensor(name))
            for name in source.keys() if name.startswith("params/depthformer/")
        })
    conditions[:, :21] += 7
    conditions[:, 21:] += 6
    offsets = 6 + np.arange(12) * 1024
    targets += offsets
    inputs = sl.Sequence.from_values(jnp.asarray(conditions[None, ...]))
    outputs = sl.Sequence.from_values(jnp.asarray(targets[None, ...], dtype=jnp.int32))

    def teacher_forced(model, source, target):
        # Invoke the released layers directly so the full-vocabulary loss is
        # skipped and only the selected 1024-token slice crosses to NumPy.
        encoded = model.encoder.body.layer(source, training=False)
        logits, _ = model.decoder.layer_with_emits(
            target, training=False, constants={"source": encoded}
        )
        return logits.values

    print(f"Running upstream JAX on {jax.devices()[0]} ({args.frames} frames)", flush=True)
    logits = np.asarray(model.apply({"params": params}, inputs, outputs, method=teacher_forced))
    sliced = np.stack([logits[0, :, i, start:start+1024] for i, start in enumerate(offsets)], axis=1)
    sliced.astype("<f4").tofile(args.directory / "reference.f32")
    print(f"Wrote {sliced.shape} logits", flush=True)


if __name__ == "__main__":
    main()
