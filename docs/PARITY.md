# checking against upstream

Clone the v3.0.0 tag into `.work/reference`. The JAX reference tools also use the source safetensors checkpoint from [checkpoint conversion](CLI.md#convert-the-checkpoint).

```sh
git clone --depth 1 --branch v3.0.0 https://github.com/magenta/magenta-realtime.git .work/reference
```

```sh
pip install 'sequence-layers>=0.3' flax jaxtyping soundfile scipy
```

## transformer

The default 55-frame fixture crosses the 51-slot KV window and changes input codes and roles across frames. Forced feedback makes it possible to compare the complete output distribution at every depth step.

```sh
parity_dir=$(mktemp -d .work/parity.XXXXXX)
PYTHONPATH=.work/reference JAX_PLATFORMS=cpu python tools/reference-jax.py \
  models/mrt3_base.safetensors "$parity_dir"
build-cuda/bin/mrt-generate models/magenta-realtime-3-base-F32.gguf "$parity_dir/conditioning.txt" \
  --backend cuda --force-tokens "$parity_dir/forced.txt" --logits "$parity_dir/cuda.f32" \
  > "$parity_dir/cuda-tokens.txt"
cmp "$parity_dir/forced.txt" "$parity_dir/cuda-tokens.txt"
python tools/check-parity.py "$parity_dir/reference.f32" "$parity_dir/cuda.f32"
```

On the Spark, both CPU and CUDA matched all 660 JAX greedy choices. The maximum absolute logit differences were 0.00030 on CPU and 0.00034 on CUDA. The reference runs the JAX model in FP32 with forced feedback. The shipping Apple runtime uses quantized MLX weights and its own sampling implementation.


### MRT2

Pass `--model mrt2_base` or `--model mrt2_small` to the reference tool. Its 144 conditioning values change every frame and cover every note state and guidance bin range, and 55 frames cross both models' windows (26 frames for base, 42 for small).

```sh
PYTHONPATH=.work/reference JAX_PLATFORMS=cpu python tools/reference-jax.py \
  models/mrt2_base.safetensors "$parity_dir" --model mrt2_base
```

Every FP32 run on the Spark matched all 660 JAX greedy choices.

| Checkpoint | CPU, maximum logit difference | CUDA, maximum logit difference |
|---|---:|---:|
| base | 0.000056 | 0.00037 |
| small | 0.000057 | 0.00021 |

The converter folds MRT2's learned query scales into the query projections, and rescales its sink keys to match, so attention runs without an extra step. The SpectroStream decoder tensors in both MRT2 checkpoints are bit-identical to MRT3's.

## SpectroStream

Use a 48 kHz mono or stereo fixture with more than 64 frames to check the chunk boundary. The reference tool extracts the encoder codes and decodes a fixed test sequence so their errors can be checked independently.

```sh
fixture=$(mktemp -d .work/codec-parity.XXXXXX)
PYTHONPATH=.work/reference JAX_PLATFORMS=cpu python tools/reference_spectrostream.py \
  models/mrt3_base.safetensors input-48k.wav "$fixture"
build-cuda/bin/mrt-codec encode models/spectrostream-mrt3-F32.gguf input-48k.wav \
  --backend cuda > "$fixture/cuda-encoded.txt"
build-cuda/bin/mrt-codec decode models/spectrostream-mrt3-F32.gguf "$fixture/decode-input.txt" \
  "$fixture/cuda-decoded.wav" --backend cuda --float
python tools/check-codec-parity.py "$fixture" "$fixture/cuda-encoded.txt" "$fixture/cuda-decoded.wav"
```

The four-second Spark fixture matched 800 of 800 encoder codes on each backend. The maximum absolute decoder error on this fixture was 0.0000242 on CPU and 0.0000373 on CUDA.


## MusicCoCa

The native and Python paths can be compared using the same released TFLite assets. Start with 16 kHz PCM for exact audio-prompt comparisons so both paths see identical input samples before clipping and pooling.

```sh
git clone --depth 1 --branch v3.0.0 https://github.com/magenta/magenta-realtime.git .work/reference
pip install sentencepiece soundfile scipy librosa resampy
PYTHONPATH=.work/reference python tools/check-musiccoca.py build-cuda/bin/mrt-musiccoca "$musiccoca" \
  --audio reference-16k.wav
```
