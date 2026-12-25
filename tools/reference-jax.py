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
from magenta_rt.jax.model import get_model_class


def mrt3_conditions(rng, frames):
    conditions = np.empty((frames, 24), dtype=np.int32)
    conditions[:, :20] = rng.integers(0, 1024, (frames, 20))
    conditions[0, :20] = -1
    conditions[1, 12:20] = SILENT_SPECTROSTREAM_TOKENS[:8]
    conditions[:, 20] = (np.arange(frames) % 8) - 1
    conditions[:, 21:] = (12, 6, 23)
    return conditions


def mrt2_conditions(rng, frames):
    """Style, 128 pitches, drums and three guidance bins, over their full ranges."""
    conditions = np.empty((frames, 144), dtype=np.int32)
    conditions[:, :12] = rng.integers(0, 1024, (frames, 12))
    conditions[:, 12:140] = rng.integers(-1, 4, (frames, 128))
    conditions[:, 140] = (np.arange(frames) % 3) - 1
    conditions[:, 141:143] = rng.integers(0, 41, (frames, 2))
    conditions[:, 143] = np.arange(frames) % 9
    conditions[0, :141] = -1
    return conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", choices=("mrt3_base", "mrt2_base", "mrt2_small"), default="mrt3_base")
    parser.add_argument("--frames", type=int, default=55)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("--frames must be at least 2")
    args.directory.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(43)
    mrt3 = args.model == "mrt3_base"
    conditions = (mrt3_conditions if mrt3 else mrt2_conditions)(rng, args.frames)
    targets = rng.integers(0, 1024, (args.frames, 12), dtype=np.int32)
    targets[0] = SILENT_SPECTROSTREAM_TOKENS[:12]
    np.savetxt(args.directory / "conditioning.txt", conditions, fmt="%d")
    np.savetxt(args.directory / "forced.txt", targets, fmt="%d")

    config = get_model_class(args.model)()
    config.compute_dtype = jnp.float32
    model = config.depthformer_config().make()
    with safe_open(args.checkpoint, framework="numpy") as source:
        params = unflatten_dict({
            tuple(name.split("/")[2:]): jnp.asarray(source.get_tensor(name))
            for name in source.keys() if name.startswith("params/depthformer/")
        })
    # The last three channels are guidance bins, which have no masked value.
    conditions[:, :-3] += 7
    conditions[:, -3:] += 6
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
