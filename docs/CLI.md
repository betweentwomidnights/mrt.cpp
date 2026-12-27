# command line

these are the tools the runtime is built from: `mrt-generate`, `mrt-codec` and `mrt-musiccoca`. `darius-server` and the C ABI are covered in [the native server and C ABI](C_ABI_V1.md).

## build

these commands come from the DGX Spark, which is compute capability 12.1. Set `CMAKE_CUDA_ARCHITECTURES` for your GPU, such as `120` for an RTX 50-series card, or leave it out to let ggml choose.

```sh
git submodule update --init --recursive
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j 4

PATH=/usr/local/cuda/bin:$PATH cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release -DMRT_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DGGML_CUDA_GRAPHS=ON
cmake --build build-cuda -j 4
```

The depth decoder keeps one GGML graph per RVQ level so CUDA can replay it across frames. Set `GGML_CUDA_DISABLE_GRAPHS=1` before launch to measure direct dispatch with the same build.

For Vulkan, install Vulkan development headers, `glslc`, and the SPIR-V Headers CMake package, then configure with `-DMRT_VULKAN=ON`. Select `--backend vulkan` at runtime. It uses the first discrete GPU, or `Vulkan0` when there is none. `--backend Vulkan1` picks a device by name. The runtime sets `GGML_VK_DISABLE_NARROW_MUL_MAT=1` unless it is already set, because GGML's narrow coopmat2 tiles slow streaming SpectroStream on NVIDIA GPUs. Set `MRT_VULKAN_NARROW_MUL_MAT=1` to use those tiles. See [the benchmark and profiling commands](BENCHMARKS.md).

For darius, see [offline accompaniment and bar-aligned priming](OFFLINE.md), the [native server and C ABI](C_ABI_V1.md), and [runtime packages](DISTRIBUTION.md).

## convert the checkpoint

```sh
mkdir -p models
python3 -m venv .work/python
. .work/python/bin/activate
pip install gguf numpy safetensors
curl --fail --location --output models/mrt3_base.safetensors \
  'https://huggingface.co/google/magenta-realtime-3/resolve/d432ee581d834114ee99e1b11cca1b1d91f5b61b/checkpoints/mrt3_base.safetensors?download=true'
echo '7cf961f6b16a21e51ed10832051a9a7f7147e0d869d54d16d040edb411ab1b96  models/mrt3_base.safetensors' | sha256sum -c
python tools/convert-mrt3.py models/mrt3_base.safetensors models/magenta-realtime-3-base-F32.gguf
python tools/convert-spectrostream.py models/mrt3_base.safetensors models/spectrostream-mrt3-F32.gguf
```

Add `--outtype f16` or `--outtype q8_0` to the transformer converter for smaller projection weights. For `--outtype q4_k_m`, pass the shared GGML base library from this checkout with `--ggml-base`. Q4_K_M is the native server's first choice when the file is named `magenta-realtime-3-base-Q4_K_M.gguf`. SpectroStream uses the FP32 codec GGUF in each case.

Prebuilt Q4_K_M, Q8_0 and codec GGUFs are on [Hugging Face](https://huggingface.co/thepatch/Magenta-RealTime-3-GGUF). The official model terms and weights are available from [Google DeepMind's model card](https://github.com/magenta/magenta-realtime/blob/v3.0.0/MODEL-MRT3.md).

### MRT2

`tools/convert-mrt2.py` converts either Magenta RealTime 2 checkpoint, `mrt2_base` or `mrt2_small`, with the same `--outtype` choices.

```sh
revision=010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc
curl --fail --location --output models/mrt2_base.safetensors \
  "https://huggingface.co/google/magenta-realtime-2/resolve/$revision/checkpoints/mrt2_base.safetensors?download=true"
echo '60f3e813d9da4a41a166c734a3074e6d54254c2fc14b0817bad6b8d25cddc044  models/mrt2_base.safetensors' | sha256sum -c
python tools/convert-mrt2.py models/mrt2_base.safetensors models/magenta-realtime-2-base-Q8_0.gguf --outtype q8_0
```

The SHA-256 of `mrt2_small.safetensors` is `5dd1cbc7c606c512c21de0bcb04d4818bf0a3b873d7cbb9d1556d67d3b034de3`. Prebuilt base Q8_0, base Q4_K_M and small Q8_0 GGUFs are on [Hugging Face](https://huggingface.co/thepatch/Magenta-RealTime-2-GGUF). MRT2 and MRT3 share one SpectroStream decoder, so `spectrostream-mrt3-F32.gguf` works for both. See [what quantization costs](BENCHMARKS.md#quantization) before choosing a type.

## generate with MRT2

MRT3 accompanies input audio. MRT2 plays on its own, from a style, notes, drums on or off, or audio to continue.

```sh
build-cuda/bin/mrt-generate --generate models/magenta-realtime-2-base-Q8_0.gguf \
  models/spectrostream-mrt3-F32.gguf funk.wav --seconds 30 \
  --backend cuda --musiccoca "$musiccoca" --prompt "disco funk with slap bass" --seed 1
```

| Option | Meaning |
|---|---|
| `--seconds S` | Length, rounded up to 40 ms |
| `--guidance S,N,D` | Style, note and drum guidance, each -1 to 7. The default is `3,1,1`. Style and notes move in steps of 0.2, and drums in steps of 1 |
| `--notes FILE` | Notes to play, one per line: start and duration in seconds, then MIDI pitch |
| `--notes-only` | Silence every pitch that is not held. Without it, the model may add its own |
| `--note-onsets` | Strike each note when it starts and hold it until it ends. Without it, the model also decides when notes are struck |
| `--drums on\|off` | Ask for drums, or for none. The model decides if this is omitted |
| `--continue WAV` | Continue from the end of this audio. The output holds only the new part |
| `--temperature T`, `--top-k K` | Sampling, 1.3 and 40 by default |

The [style options](#native-musiccoca-prompts) work as they do for MRT3, including weights and precomputed `--style-tokens`. A continuation re-encodes its context, so its waveform does not meet the original sample for sample. Crossfade the two if you join them.

### play live

Pass `-` as the output to write stereo 48 kHz s16le to stdout as it is generated. `--pace` holds generation to realtime, `--buffer` blocks of 40 ms ahead of playback (2 by default), and reports missed deadlines at the end. Omit `--seconds` to play until `quit`.

```sh
build-cuda/bin/mrt-generate --generate models/magenta-realtime-2-base-Q8_0.gguf \
  models/spectrostream-mrt3-F32.gguf - --pace --backend cuda \
  --musiccoca "$musiccoca" --prompt "warm electric piano" \
  | ffplay -nodisp -f s16le -ar 48000 -ch_layout stereo -
```

stdin takes one command per line while it plays. An invalid command is reported and ignored.

| Command | Effect |
|---|---|
| `on PITCH`, `off PITCH`, `all-off` | Hold and release MIDI pitches |
| `drums on`, `drums off`, `drums auto` | Ask for drums, for none, or leave it to the model |
| `notes-only on\|off`, `note-onsets on\|off` | As the options above |
| `guidance S,N,D`, `temperature T`, `top-k K` | Change the sound controls |
| `quit` | Stop |

`--live-style` and `--style-weights` files are reloaded while it plays, as in [`--stream`](#blend-and-change-styles-during-a-stream). A change is heard from the block after next, plus whatever is buffered.

## run the native transformer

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

An MRT2 checkpoint takes 144 integers per line instead.

| Values | Meaning | Range |
|---:|---|---|
| 12 | MusicCoCa style codes | `0..1023`, or `-1` to mask |
| 128 | One state per MIDI pitch: off, sustained, struck, or held with the onset left to the model | `0..3`, or `-1` to leave the pitch to the model |
| 1 | Drums off or on | `0..1`, or `-1` to mask |
| 3 | Style, note and drum guidance bins | `0..40`, `0..40`, `0..8` |

Convert its bins with `-1 + 0.2 * bin` for style and notes, and `-1 + bin` for drums. The defaults are `20 10 2`.

The result contains 12 raw codes per line, one per output codebook. Use `--temperature 0` for greedy generation. Use `--force-tokens FILE` to feed known output tokens back into the model when comparing logits. Pass `--logits FILE` to record little-endian FP32 logits in frame, level, code order.

## render a WAV

Run the transformer and SpectroStream from C++ with the two GGUF files.

```sh
build-cuda/bin/mrt-generate --wav models/magenta-realtime-3-base-F32.gguf \
  models/spectrostream-mrt3-F32.gguf input.wav accompaniment.wav \
  --backend cuda --role drums --seed 42
```

The WAV path accepts mono or stereo PCM or IEEE float RIFF files, resamples to 48 kHz, and writes a 16-bit stereo accompaniment stem. It preserves the resampled input length and starts the output 320 ms later to align the model's predictions with the source timeline. Use `--raw-timing` to retain the advance. Pass `--style-tokens FILE` with one row of 12 MusicCoCa codes to use a precomputed style. The omitted role and style are masked.

## native MusicCoCa prompts

Enable `MRT_MUSICCOCA` to build with LiteRT, SentencePiece, and ICU. LiteRT runs the released MusicCoCa TFLite assets on CPU. The GGML backend selection controls the transformer and SpectroStream. Builds with MusicCoCa disabled still accept precomputed `--style-tokens`.

On Linux, install the SentencePiece and ICU development packages. Use a LiteRT 2.4.1 SDK and shared library, or use the matching source headers with the shared library from its wheel as on the Spark.

```sh
sudo apt install libsentencepiece-dev libicu-dev
pip install ai-edge-litert==2.4.1
git clone --depth 1 --filter=blob:none --sparse --branch v2.4.1 \
  https://github.com/google-ai-edge/LiteRT.git .work/litert-sdk
git -C .work/litert-sdk sparse-checkout set litert/c litert/build_common

litert="$(python -c 'import ai_edge_litert; from pathlib import Path; print(Path(ai_edge_litert.__file__).with_name("libLiteRt.so"))')"
PATH=/usr/local/cuda/bin:$PATH cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release -DMRT_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DGGML_CUDA_GRAPHS=ON -DMRT_MUSICCOCA=ON \
  -DMRT_LITERT_INCLUDE_DIR="$PWD/.work/litert-sdk" -DMRT_LITERT_LIBRARY="$litert"
cmake --build build-cuda -j 4
```

The Spark's existing MRT2 MusicCoCa resource directory also supplies the MRT3 assets.

```sh
musiccoca="$HOME/magenta-rt2-data/magenta-rt-v2/resources/musiccoca"

build-cuda/bin/mrt-generate --wav models/magenta-realtime-3-base-F32.gguf \
  models/spectrostream-mrt3-F32.gguf input.wav accompaniment.wav \
  --backend cuda --role drums --musiccoca "$musiccoca" \
  --prompt "acoustic drum kit" --seed 42

build-cuda/bin/mrt-musiccoca "$musiccoca" --text "acoustic drum kit" --seed 42
build-cuda/bin/mrt-musiccoca "$musiccoca" --audio style.wav
```

Pass `--style-audio style.wav` in place of `--prompt` to use a separate audio recording as the style reference. MusicCoCa averages the stereo channels, resamples to 16 kHz, and pools embeddings from 10-second clips. The text mapper is enabled by default and shares the generation seed. Use `--no-style-mapper` with `mrt-generate` or `--no-mapper` with `mrt-musiccoca` to omit it. The executables use the native runtime libraries directly. Python handles checkpoint conversion and reference checks.

### blend and change styles during a stream

Repeat `--prompt` or `--style-audio` to mix styles. List one finite, nonnegative weight per prompt or reference in command-line order. MusicCoCa caches the prompt embeddings, computes their weighted average and quantizes it into conditioning tokens. Omitting `--style-weights` gives every prompt equal weight. All-zero weights mask style conditioning.

```sh
printf '1 0\n' > style-weights.txt
build-cuda/bin/mrt-generate --stream models/magenta-realtime-3-base-Q8_0.gguf \
  models/spectrostream-mrt3-F32.gguf input.wav accompaniment.wav \
  --backend cuda --role bass+drums+other --musiccoca "$musiccoca" \
  --prompt 'jazz funk with Rhodes and electric bass' \
  --prompt 'synthwave with analog arpeggios and drum machine' \
  --style-weights style-weights.txt --pace
```

During `--stream`, including `- -` PCM streams, publish new weights by replacing the file atomically from the same directory. For example, run `printf '0.25 0.75\n' > style-weights.next && mv style-weights.next style-weights.txt` from a second shell. The next generated 40 ms frame uses the new style tokens while the model and codec carry their state forward. Missing or malformed runtime updates leave the last valid weights active. `--wav` uses the initial weights for the whole render.

## run SpectroStream separately

```sh
build-cuda/bin/mrt-codec encode models/spectrostream-mrt3-F32.gguf input.wav \
  --backend cuda --levels 12 > codes.txt
build-cuda/bin/mrt-codec decode models/spectrostream-mrt3-F32.gguf codes.txt reconstructed.wav \
  --backend cuda --levels 12
```

Both modes support 1 through 64 RVQ levels. Encode defaults to 8 levels for MRT3 conditioning. Decode defaults to 12 levels for MRT3 output. The last encode frame is zero-padded. The decoder repeats the final code frame for lookahead and produces 1,920 samples per input frame. Use `--float` to inspect decoder PCM before integer conversion.

Pass `--stream` to `mrt-generate` in place of `--wav` to process the codec one frame at a time. Use `--pace` for a playback deadline test. The `mrt-codec --stream` flag uses the same codec state with eight encode levels or twelve decode levels.

The WAV and codec commands disable TF32 on CUDA unless `GGML_CUDA_TF32` is already set. TF32 can change the nearest RVQ code. Codec graphs process at most 64 new frames at a time, with past overlap and decoder lookahead. Forward and inverse FFTs use the Signalsmith library vendored by sa3.cpp. The STFT and WAV I/O run on the CPU, and GGML handles the codec convolutions and RVQ.
