# mrt.cpp

Magenta RealTime 3 inference in C++ and GGML. The FP32 transformer runs on CPU and CUDA and implements the conditioning encoder, temporal decoder with streaming cross-attention, and autoregressive depth decoder. The native SpectroStream encoder and decoder run on the same backends. The executable accepts WAV files, live PCM, or conditioning tokens. The optional native MusicCoCa module supplies text and audio style prompts through the released LiteRT assets.

The first target is the NVIDIA DGX Spark (GB10, compute capability 12.1). GGML is pinned to the revision used by the sibling sa3.cpp checkout on the Spark. The port follows the [MRT3 v3.0.0 release](https://github.com/magenta/magenta-realtime/tree/v3.0.0), including its inference-time temporal attention weights.

The experimental [LoRA training guide](docs/LORA.md) covers synchronized stems and checkpoint merging. For accompaniment, use the base checkpoint while the training recipe is under evaluation.

## Build on the Spark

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

For Vulkan, install Vulkan development headers, `glslc`, and the SPIR-V Headers CMake package, then configure with `-DMRT_VULKAN=ON`. Select `--backend vulkan` at runtime. The runtime sets `GGML_VK_DISABLE_NARROW_MUL_MAT=1` unless it is already set, because GGML's narrow coopmat2 tiles slow streaming SpectroStream on NVIDIA GPUs. Set `MRT_VULKAN_NARROW_MUL_MAT=1` to use those tiles. See [the benchmark and profiling commands](docs/BENCHMARKS.md).

For darius, see [offline accompaniment and bar-aligned priming](docs/OFFLINE.md), the [native server and C ABI](docs/C_ABI_V1.md), and [runtime packages](docs/DISTRIBUTION.md).

## MRTIPlug2Demo on Windows

MRTIPlug2Demo is an iPlug2 app for playing through an ASIO interface, and a VST3 effect for DAWs. By default it connects to the darius service that gary4local runs on port 8008. To play through the Spark `mrt-live` service and SSH tunnel used by the browser interface below, set `MRT_JAM_PORT` to `8765` before launching it.

Build with Visual Studio 2022 and the Desktop development with C++ workload. The `jam` folder uses the same iPlug2 fork and revision as sa3.cpp-iplug2-demo. The VST3 also needs the VST3 SDK, which iPlug2's `download-iplug-sdks.sh` fetches from Git Bash, or which you can copy from another checkout of the same fork.

```powershell
git submodule update --init jam/vendor/iPlug2
cmake -S jam -B build-jam -G 'Visual Studio 17 2022' -A x64
cmake --build build-jam --config Release
& .\build-jam\out\MRTIPlug2Demo.exe
```

The build also writes `build-jam\out\MRTIPlug2Demo.vst3`. Copy that folder into `C:\Program Files\Common Files\VST3`. Hosts list it under the collabage patch, beside gary4juce. The plug-in always connects to a darius server, such as gary4local's on port 8008, so MRT3 never loads inside the DAW. Run the host at 48 kHz. **MRT3 hears** picks the source: the track the plug-in sits on, or its sidechain input. With **Sidechain**, put MRTIPlug2Demo on its own track and choose the source track in the device's sidechain menu. In Ableton Live, that menu also chooses Pre FX, Post FX or Post Mixer. The plug-in passes its own track through and adds the accompaniment. It pauses while the host bounces or freezes. Prompts and controls are saved with the project.

**Input gain** applies to what MRT3 hears in both builds. Raise it until the input meter peaks near 100%. A quiet microphone can leave the model too little to follow.

Under **File > Preferences**, choose ASIO, your interface, and 48 kHz. For a guitar plugged into the Focusrite's second jack, keep **Guitar input** on **Input 2**. Pick a checkpoint and the accompaniment **Role**, then click **Start**. **Drums** is the default. Try short prompts such as `roomy acoustic drums`, `liquid drum and bass`, or `laid-back and dusty`. For something like `warm Rhodes chords`, pick **Other** or a role that includes it.

Use **+** and **x** to add or remove up to four style rows. Click a field and press Enter to submit text, or use its dice to cycle through instrument, mood, and genre suggestions. Drag the weight sliders to morph between styles during a take. Weights are relative, so a single prompt is active at any positive setting. Empty rows and zero weights are skipped. Prompt edits apply in the background while the Spark keeps streaming. Run the server from this revision to use the new controls.

The **sound** sliders set MRT3's style, audio and role guidance, its temperature and its top-k, and they change the accompaniment while it plays. Hosts can automate them. **Defaults** returns them to MRT3's recommended values. They need a darius server from release 0.2.0 or later.

**Dry** adjusts local guitar monitoring. Leave it at zero when using the interface's direct monitor. Start with **Extra delay** at 0 ms and try 40 ms if the missed output counter rises. With a session running, **Record** and **Finish take** save a time-aligned stereo WAV in `Music/MRTIPlug2Demo`. The monitor levels and extra delay affect listening independently of the recording mix. The app reconnects to the Spark after a stream interruption. The same take keeps recording your input, with gaps in the accompaniment until it returns.

The audio callback exchanges timed PCM blocks with a worker. `build-jam/Release/mrt-jam-probe.exe` exercises the same queues with synthetic audio and runs without an audio device.

For dropout diagnostics, run `build-jam/Release/mrt-jam-probe.exe 60 8008 --timing-csv trace.csv` or set `MRT_JAM_TRACE_DIR` to an existing directory before launching the app. Both the native darius server and the current Spark bridge support these traces. The CSV splits each round trip into server queue time, reply assembly or engine exchange, and time outside the server. That last value includes both directions of the transport and client overhead. The CSV keeps the existing `spark_*` field names for either server. The `previous_*` columns report the previous wire block's codec and transformer work because MRT3 sends the audio reply before processing the current input. `slack_us` estimates the deadline at 0 ms extra delay from the capture timestamp. Blocks dropped before transmission appear as gaps in `input_sequence`.

### Connect to a managed darius server

MRTIPlug2Demo connects to port 8008 on the laptop by default, which is where gary4local runs darius. For a headless darius profile with a different `public_port`, launch the app with the same port. The Spark tunnel stays on 8765, so both can run at once. Both endpoints use the Jam `/stream` protocol.

```powershell
$env:MRT_JAM_PORT = '18772'
Remove-Item Env:MRT_JAM_LOCAL_RUNTIME -ErrorAction Ignore
& .\build-jam\out\MRTIPlug2Demo.exe
```

The address shown in the app identifies the selected server. Clear `MRT_JAM_PORT` and relaunch to use the default port. The probe uses the same environment setting when its port argument is omitted.

### Run MRTIPlug2Demo on this computer

To use the embedded runtime, start the app from a PowerShell session with the following variables. Point `MRT_JAM_LOCAL_RUNTIME` to the extracted Windows standalone runtime archive containing `mrt-runtime.dll`, or to a compatible build directory. Point `MRT_MODELS_DIR` to the base model and SpectroStream GGUFs. Q4_K_M is selected when present. For style prompts, set `MRT_MUSICCOCA` if the resources are outside `resources/musiccoca` under the model directory.

```powershell
$env:MRT_JAM_LOCAL_RUNTIME = 'C:\mrt-runtime'
$env:MRT_MODELS_DIR = 'C:\mrt-models'
$env:MRT_BACKEND = 'CUDA0'
& .\build-jam\out\MRTIPlug2Demo.exe
```

Click **Start** in the app. The **local tick** meter measures inference work per block. To trace local processing, use the same timing options. The local CSV records capture-to-reply time, each inference stage, where silence covered a missing capture block, and when a style edit took effect. Clear `MRT_JAM_LOCAL_RUNTIME` and relaunch to connect to the Spark.

## Use the browser interface

Build the CUDA image on the Spark after initializing the GGML submodule. The image builds MRT3 with CUDA Graphs and native MusicCoCa and uses the Q8_0 transformer by default. The model and MusicCoCa directories are mounted read-only.

```sh
docker build -t mrt-live:spark -f web/Dockerfile .
musiccoca="$HOME/magenta-rt2-data/magenta-rt-v2/resources/musiccoca"
docker run -d --init --gpus all --name mrt-live --restart unless-stopped \
  -p 127.0.0.1:8765:8765 \
  --mount "type=bind,source=$PWD/models,target=/models,readonly" \
  --mount "type=bind,source=$musiccoca,target=/musiccoca,readonly" \
  mrt-live:spark
```

Open a tunnel from the laptop and keep it running while you play.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 spark-c7ca
```

Open [MRT3 Live](http://127.0.0.1:8765) in Edge or Chrome.

- **Offline** imports a mono or stereo track that the browser can decode, up to 10 minutes and 256 MB. Pick a model, role, and optional prompt, then click **Render accompaniment**. The Spark returns an aligned accompaniment. Playback uses one playhead and separate levels for the input and accompaniment. The mix stays available when you switch tabs.
- **Realtime** uses your mic or audio interface. Click **Find devices**, allow microphone access, and select the input. Click **Test input** to check the local input meter. Choose a model, role, and optional style, then click **Start session**. The input meter works during model warm-up. **Stop session** or switch to Offline to release the mic.

Turn off **Use style prompt** or **Use style prompts** to generate from input audio and role alone. To add merged DnB LoRA checkpoints to the **Model** menu in both tabs, pass `-e MRT_DNB_LORA_10=/models/<10-percent>.gguf` and/or `-e MRT_DNB_LORA_FULL=/models/<full>.gguf` to `docker run`. Each checkpoint appears when its file is present in the mounted model directory.

Click **Record** during a live session, then **Stop recording** to review a take and download the mix or both tracks as stereo 48 kHz WAVs. The browser matches each input block with its accompaniment before either passes through the monitor gains or playback buffer. A take lasts up to 10 minutes and stays in the page until you replace it or reload. Download the WAVs to keep them.

The container runs one realtime session or offline render at a time. Offline playback uses the laptop's default audio output. In Realtime, raise **Input monitor** to hear your input through the selected output alongside the accompaniment. Input monitoring is local and defaults to 0%. Leave it at 0% when using direct monitoring on your interface. Use headphones for realtime accompaniment. To choose a different transformer, pass `-e MRT_MODEL=/models/<model>.gguf` to `docker run`.

MRT3 generates accompaniment ahead of the input timeline. Realtime sends five 40 ms blocks early so the browser can play them alongside the corresponding input at **0 ms** extra playback delay. If **Playback underruns** increase, add 40 ms of extra delay and restart the session. **Spark round trip** measures the time between sending a full input block and receiving its response through the tunnel. **Ready before playback** measures how long a received block waits in the browser before its target time. **Estimated device output** is the browser's estimate for output beyond the audio graph. The physical input and headphone path depends on the audio interface.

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
python tools/convert-spectrostream.py models/mrt3_base.safetensors models/spectrostream-mrt3-F32.gguf
```

Add `--outtype f16` or `--outtype q8_0` to the transformer converter for smaller projection weights. For `--outtype q4_k_m`, pass the shared GGML base library from this checkout with `--ggml-base`. Q4_K_M is the native server's first choice when the file is named `magenta-realtime-3-base-Q4_K_M.gguf`. SpectroStream uses the FP32 codec GGUF in each case.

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

Run the transformer and SpectroStream from C++ with the two GGUF files.

```sh
build-cuda/bin/mrt-generate --wav models/magenta-realtime-3-base-F32.gguf \
  models/spectrostream-mrt3-F32.gguf input.wav accompaniment.wav \
  --backend cuda --role drums --seed 42
```

The WAV path accepts mono or stereo PCM or IEEE float RIFF files, resamples to 48 kHz, and writes a 16-bit stereo accompaniment stem. It preserves the resampled input length and starts the output 320 ms later to align the model's predictions with the source timeline. Use `--raw-timing` to retain the advance. Pass `--style-tokens FILE` with one row of 12 MusicCoCa codes to use a precomputed style. The omitted role and style are masked.

## Native MusicCoCa prompts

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

### Blend and change styles during a stream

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

## Run SpectroStream separately

```sh
build-cuda/bin/mrt-codec encode models/spectrostream-mrt3-F32.gguf input.wav \
  --backend cuda --levels 12 > codes.txt
build-cuda/bin/mrt-codec decode models/spectrostream-mrt3-F32.gguf codes.txt reconstructed.wav \
  --backend cuda --levels 12
```

Both modes support 1 through 64 RVQ levels. Encode defaults to 8 levels for MRT3 conditioning. Decode defaults to 12 levels for MRT3 output. The last encode frame is zero-padded. The decoder repeats the final code frame for lookahead and produces 1,920 samples per input frame. Use `--float` to inspect decoder PCM before integer conversion.

Pass `--stream` to `mrt-generate` in place of `--wav` to process the codec one frame at a time. Use `--pace` for a playback deadline test. The `mrt-codec --stream` flag uses the same codec state with eight encode levels or twelve decode levels.

The WAV and codec commands disable TF32 on CUDA unless `GGML_CUDA_TF32` is already set. TF32 can change the nearest RVQ code. Codec graphs process at most 64 new frames at a time, with past overlap and decoder lookahead. Forward and inverse FFTs use the Signalsmith library vendored by sa3.cpp. The STFT and WAV I/O run on the CPU, and GGML handles the codec convolutions and RVQ.

## Verify against upstream

Clone the v3.0.0 tag into `.work/reference` as above. The JAX reference tools also use the source safetensors checkpoint.

```sh
pip install 'sequence-layers>=0.3' flax jaxtyping soundfile scipy
```

### Transformer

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


### SpectroStream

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


### MusicCoCa

The native and Python paths can be compared using the same released TFLite assets. Start with 16 kHz PCM for exact audio-prompt comparisons so both paths see identical input samples before clipping and pooling.

```sh
git clone --depth 1 --branch v3.0.0 https://github.com/magenta/magenta-realtime.git .work/reference
pip install sentencepiece soundfile scipy librosa resampy
PYTHONPATH=.work/reference python tools/check-musiccoca.py build-cuda/bin/mrt-musiccoca "$musiccoca" \
  --audio reference-16k.wav
```
