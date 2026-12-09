#!/usr/bin/env python3
"""Write the upstream JAX SpectroStream reference for a 48 kHz WAV."""

import argparse
from dataclasses import replace
from pathlib import Path

from flax.traverse_util import unflatten_dict
import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open
import sequence_layers.jax as sl
import soundfile as sf

from magenta_rt.jax.spectrostream import stft_spectrostream_40ms_generic_48khz_stereo_config


def codec_functions(checkpoint, encode_levels=8, decode_levels=12):
    config = stft_spectrostream_40ms_generic_48khz_stereo_config(
        rvq_truncation_level=decode_levels, encoded_truncation_level=encode_levels,
    )
    codec = config.make()
    # The v3.0.0 converter supports stereo with a mono input spec.
    stft = config.stft
    fft, convert, cast = stft.layers
    bins = config.stft_fft_length // 2 + 1
    convert = replace(convert, expected_input_spec=sl.ShapeDType((bins, 2), jnp.complex64))
    stereo_stft = replace(stft, layers=(fft, convert, cast)).make()
    with safe_open(checkpoint, framework="numpy") as source:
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

    def encode_pcm(audio):
        return np.asarray(encode(params, jnp.asarray(audio[None])))[0]

    def decode_codes(tokens):
        padded = np.pad(tokens, ((0, config.decoder_lookahead), (0, 0)), mode="edge")
        return np.asarray(decode(params, jnp.asarray(padded[None], dtype=jnp.int32)))[0]

    return encode_pcm, decode_codes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--encode-levels", type=int, default=8)
    parser.add_argument("--decode-levels", type=int, default=12)
    args = parser.parse_args()

    audio, rate = sf.read(args.input, dtype="float32", always_2d=True)
    if rate != 48000 or len(audio) == 0 or audio.shape[1] not in (1, 2):
        parser.error("expected nonempty 48 kHz mono or stereo input")
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    audio = np.pad(np.clip(audio, -1, 1), ((0, -len(audio) % 1920), (0, 0)))

    encode, decode = codec_functions(args.checkpoint, args.encode_levels, args.decode_levels)
    args.directory.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.directory / "encoded.txt", encode(audio), fmt="%d")
    rng = np.random.default_rng(42)
    codes = rng.integers(0, 1024, size=(len(audio) // 1920, args.decode_levels), dtype=np.int32)
    np.savetxt(args.directory / "decode-input.txt", codes, fmt="%d")
    sf.write(args.directory / "decoded.wav", decode(codes), rate, subtype="FLOAT")


if __name__ == "__main__":
    main()
