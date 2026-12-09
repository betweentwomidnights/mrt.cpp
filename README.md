# mrt.cpp

Offline Magenta RealTime 3 inference in C++ and GGML. The FP32 transformer runs on CPU and CUDA and implements the conditioning encoder, temporal decoder with streaming cross-attention, and autoregressive depth decoder. The standalone executable consumes conditioning tokens and emits SpectroStream codes. The optional WAV wrapper runs the released JAX SpectroStream codec and can obtain style tokens through MusicCoCa/LiteRT.

The first target is the NVIDIA DGX Spark (GB10, compute capability 12.1). GGML is pinned to the revision used by the sibling sa3.cpp checkout on the Spark. The port follows the [MRT3 v3.0.0 release](https://github.com/magenta/magenta-realtime/tree/v3.0.0), including its inference-time temporal attention weights.

## Build on the Spark

```sh
git submodule update --init --recursive
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j 4

PATH=/usr/local/cuda/bin:$PATH cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release -DMRT_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DGGML_CUDA_GRAPHS=OFF
cmake --build build-cuda -j 4
```

## Convert the checkpoint

```sh
mkdir -p models
python3 -m venv .work/python
. .work/python/bin/activate
pip install gguf numpy safetensors
curl --fail --location --output models/mrt3_base.safetensors \
  'https://huggingface.co/google/magenta-realtime-3/resolve/d432ee581d834114ee99e1b11cca1b1d91f5b61b/checkpoints/mrt3_base.safetensors?download=true'
echo '7cf961f6b16a21e51ed10832051a9a7f7147e0d869d54d16d040edb411ab1b96  models/mrt3_base.safetensors' | sha256sum -c
python tools/convert-mrt3.py models/mrt3_base.safetensors models/magenta-realtime-3-base-F32.gguf
```

The official model terms and weights are available from [Google DeepMind's model card](https://github.com/magenta/magenta-realtime/blob/v3.0.0/MODEL-MRT3.md).

## Run the native transformer

Write 24 integers per line to `conditioning.txt`. Each line describes one 40 ms frame in this order.

| Values | Meaning | Range |
|---:|---|---|
| 12 | MusicCoCa style codes | `0..1023`, or `-1` to mask |
| 8 | SpectroStream input codes | `0..1023`, or `-1` to mask |
| 1 | Target role | `0..6`, or `-1` to mask |
| 3 | Style, audio and role guidance bins | `0..25`, `0..20`, `0..25` |

Roles are bass, drums, other, bass+drums, bass+other, drums+other, and bass+drums+other in index order. Convert guidance bins with `-1 + 0.2 * bin` for style and role, and `0.1 * bin` for audio. The recommended bins are `12 6 23`.

```sh
build-cuda/bin/mrt-generate models/magenta-realtime-3-base-F32.gguf conditioning.txt \
  --backend cuda --seed 42 > accompaniment-tokens.txt
```

The result contains 12 raw codes per line, one per output codebook. Use `--temperature 0` for greedy generation. Use `--force-tokens FILE` to feed known output tokens back into the model when comparing logits. Pass `--logits FILE` to record little-endian FP32 logits in frame, level, code order.

## Render a WAV

For WAV rendering and parity checks, use the pinned upstream Python sources and install their runtime dependencies into the same environment.

```sh
git clone --depth 1 --branch v3.0.0 https://github.com/magenta/magenta-realtime.git .work/reference
pip install 'sequence-layers>=0.3' flax jaxtyping soundfile scipy
```

Add `ai-edge-litert sentencepiece librosa resampy` for text prompts. Pass `--musiccoca` the directory containing the released MusicCoCa TFLite files. The Spark's existing MRT2 MusicCoCa resource directory works with this wrapper. With the prompt and resource flags omitted, the style is masked.

```sh
PYTHONPATH=.work/reference JAX_PLATFORMS=cpu python tools/render-wav.py input.wav accompaniment.wav \
  --bin build-cuda/bin/mrt-generate --backend cuda \
  --checkpoint models/mrt3_base.safetensors --gguf models/magenta-realtime-3-base-F32.gguf \
  --prompt "acoustic drum kit" --role drums \
  --musiccoca "$HOME/magenta-rt2-data/magenta-rt-v2/resources/musiccoca" --seed 42
```

The wrapper writes a stereo 48 kHz accompaniment stem and adds 320 ms at the start to place the model's predictions on the source timeline. It pads the last input frame for codec processing and trims the result to the resampled source length. Use `--raw-timing` to keep the model's immediate output timing. WAV rendering currently buffers the clip for JAX codec processing.

## Verify against upstream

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
