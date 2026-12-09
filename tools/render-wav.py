#!/usr/bin/env python3
"""Render MRT3 accompaniment using GGML generation and the upstream JAX codec."""

import argparse
from dataclasses import replace
import math
from pathlib import Path
import subprocess
import tempfile

from flax.traverse_util import unflatten_dict
import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open
from scipy.signal import resample_poly
import sequence_layers.jax as sl
import soundfile as sf

from magenta_rt.config import ROLE_NAMES
from magenta_rt.jax.spectrostream import stft_spectrostream_40ms_generic_48khz_stereo_config


RATE = 48000
FRAME = 1920
ANTICIPATION_FRAMES = 8


def load_audio(path: Path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    if audio.shape[1] != 2 or len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError("expected nonempty mono or stereo audio with finite samples")
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        audio = resample_poly(audio, RATE // divisor, rate // divisor, axis=0)
    return np.clip(audio, -1.0, 1.0)


def get_style(prompt, resources, seed):
    if prompt is None:
        return np.full(12, -1, dtype=np.int32)
    from magenta_rt.musiccoca import MusicCoCa

    style = MusicCoCa(resource_dir=resources)
    return np.asarray(style.tokenize(style.embed(prompt, use_mapper=True, seed=seed)))


def render(args):
    audio = load_audio(args.input)
    sample_count = len(audio)
    audio = np.pad(audio, ((0, -sample_count % FRAME), (0, 0)))
    config = stft_spectrostream_40ms_generic_48khz_stereo_config(
        rvq_truncation_level=12, encoded_truncation_level=8,
    )
    codec = config.make()
    # v3.0.0's STFT conversion supports stereo but declares a mono input spec.
    # Override the shape check on that stateless frontend only.
    stft = config.stft
    fft, convert, cast = stft.layers
    bins = config.stft_fft_length // 2 + 1
    convert = replace(convert, expected_input_spec=sl.ShapeDType((bins, 2), jnp.complex64))
    stereo_stft = replace(stft, layers=(fft, convert, cast)).make()
    with safe_open(args.checkpoint, framework="numpy") as source:
        params = unflatten_dict({
            tuple(key.split("/")[2:]): jnp.asarray(source.get_tensor(key))
            for key in source.keys() if key.startswith("params/soundstream/")
        })

    @jax.jit
    def encode(params, samples):
        features = stereo_stft.apply({}, sl.Sequence.from_values(samples), training=False)

        def quantize(model, spectrogram):
            embeddings = model.encoder.layer(spectrogram, training=False)
            return model.quantizer.embeddings_to_codes(embeddings)

        return codec.apply({"params": params}, features, method=quantize).values

    @jax.jit
    def decode(params, codes):
        return codec.apply({"params": params}, sl.Sequence.from_values(codes),
                           training=False, method=codec.codes_to_waveform).values

    codes = np.asarray(encode(params, jnp.asarray(audio[None])))[0]
    if codes.shape != (len(audio) // FRAME, 8):
        raise ValueError(f"unexpected SpectroStream input shape: {codes.shape}")
    style = get_style(args.prompt, args.musiccoca, args.seed)
    role = -1 if args.role is None else ROLE_NAMES.index(args.role)

    conditions = np.empty((len(codes), 24), dtype=np.int32)
    conditions[:, :12] = style
    conditions[:, 12:20] = codes
    conditions[:, 20:] = (role, 12, 6, 23)  # Guidance bins for 1.4, 0.6, 3.6.

    with tempfile.TemporaryDirectory(prefix="mrt-wav-") as scratch:
        conditioning = Path(scratch) / "input.txt"
        output_tokens = Path(scratch) / "tokens.txt"
        np.savetxt(conditioning, conditions, fmt="%d")
        with output_tokens.open("w") as output:
            subprocess.run(
                [str(args.bin.resolve()), str(args.gguf), str(conditioning),
                 "--backend", args.backend, "--seed", str(args.seed)],
                check=True, stdout=output,
            )
        tokens = np.loadtxt(output_tokens, dtype=np.int32, ndmin=2)

    if tokens.shape != (len(codes), 12):
        raise ValueError(f"unexpected generated token shape: {tokens.shape}")
    # Flush the decoder's final frame using the last generated code as lookahead.
    padded_tokens = np.pad(tokens, ((0, config.decoder_lookahead), (0, 0)), mode="edge")
    samples = np.asarray(decode(params, jnp.asarray(padded_tokens[None])))[0]
    if samples.shape != audio.shape or not np.isfinite(samples).all():
        raise ValueError(f"unexpected SpectroStream output: {samples.shape}")
    if not args.raw_timing:
        # Token frame i predicts accompaniment at input time i + 8.
        samples = np.pad(samples, ((ANTICIPATION_FRAMES * FRAME, 0), (0, 0)))
    with args.output.open("xb") as output:
        sf.write(output, np.clip(0.5 * samples[:sample_count], -1.0, 1.0),
                 RATE, format="WAV", subtype="PCM_16")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--role", choices=ROLE_NAMES)
    parser.add_argument("--prompt")
    parser.add_argument("--musiccoca", type=Path, help="MusicCoCa TFLite resource directory")
    parser.add_argument("--raw-timing", action="store_true", help="retain the model's 320 ms advance")
    args = parser.parse_args()
    if args.prompt is not None and args.musiccoca is None:
        parser.error("--prompt requires --musiccoca")
    if args.output.exists():
        parser.error("output already exists")
    render(args)
