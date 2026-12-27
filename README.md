# mrt.cpp

this is [magenta-realtime-3](https://github.com/magenta/magenta-realtime/tree/v3.0.0) in C++ using ggml, and magenta-realtime-2 too. it uses the same shared [ggml fork](https://github.com/betweentwomidnights/ggml) as [sa3.cpp](https://github.com/betweentwomidnights/sa3.cpp), [yuey.cpp](https://github.com/betweentwomidnights/yuey.cpp), [audiocraft.cpp](https://github.com/betweentwomidnights/audiocraft.cpp), [stems.cpp](https://github.com/betweentwomidnights/stems.cpp), [heartcodec.cpp](https://github.com/betweentwomidnights/heartcodec.cpp) and [acemusic.cpp](https://github.com/betweentwomidnights/acemusic.cpp).

it runs faster than realtime on a 5070 laptop GPU with 8 GB of VRAM using the Q4_K_M model. each 40 ms block takes about 30 ms at p95 ([benchmarks](docs/BENCHMARKS.md#rtx-5070-laptop-gpu)).

MRT3 plays along with your audio. MRT2 plays on its own from a prompt, notes or a clip to continue, offline or live, and `base` also keeps up on that laptop ([how to run it](docs/CLI.md#generate-with-mrt2), [benchmarks](docs/BENCHMARKS.md#mrt2)). the darius server renders MRT2 from midi notes with [`/generate`](docs/OFFLINE.md#generate-with-mrt2), and [MRT2Keys](docs/JAM.md#mrt2keys) plays it live from a midi keyboard or a midi track. the MRTIPlug2 apps are MRT3 only.

this is mostly designed for downstream usage in [gary4local](https://github.com/betweentwomidnights/gary-localhost-installer), which runs it as the darius service. that server also supports MRTIPlug2Demo, the iPlug2 app in this repo, for live realtime jamming; MRTIPlug2Embedded does the same without a server. inside [gary4juce](https://github.com/betweentwomidnights/gary4juce), darius is used for offline accompaniment.

## built with mrt.cpp

| Application | What it uses | Download |
|---|---|---|
| [gary4local](https://github.com/betweentwomidnights/gary-localhost-installer) + [gary4juce](https://github.com/betweentwomidnights/gary4juce) | the darius server, for offline accompaniment in the daw, on your own GPU or the remote backend | [installer and setup](https://github.com/betweentwomidnights/gary-localhost-installer) |
| [MRTIPlug2Demo](docs/JAM.md#mrtiplug2demo) | live accompaniment for a guitar or any other input, as a standalone app or a VST3, through gary4local's darius server | [mrtiplug2 releases](https://github.com/betweentwomidnights/mrt.cpp/releases?q=mrtiplug2&expanded=true) |
| [MRTIPlug2Embedded](docs/JAM.md#mrtiplug2embedded) | the same live accompaniment as a standalone app or a VST3 that runs MRT3 itself and downloads its own models, no gary4local needed | [mrtiplug2 releases](https://github.com/betweentwomidnights/mrt.cpp/releases?q=mrtiplug2&expanded=true) |
| [MRT2Keys](docs/JAM.md#mrt2keys) | MRT2 as an instrument you play from midi, as a standalone app or a VST3 that downloads its own models, no gary4local needed | [mrtiplug2 releases](https://github.com/betweentwomidnights/mrt.cpp/releases?q=mrtiplug2&expanded=true) |

![MRTIPlug2Demo connected to gary4local's darius server, playing drums with two style prompts](docs/img/mrtiplug2demo.png)

## runtime packages

each [release](https://github.com/betweentwomidnights/mrt.cpp/releases) carries `darius-server` and the C ABI runtime for Windows (CUDA or Vulkan), Linux x64 and arm64 (Vulkan) and Apple Silicon (Metal). gary4local installs these for you. on Apple Silicon we only have a fanless M4 MacBook Air to test on. it renders at about 1.3 times the audio's length, but live jamming doesn't keep up there, just as upstream MRT3 needs a Pro or Max chip to stream in real time ([hardware table](https://github.com/magenta/magenta-realtime#hardware-requirements)). darius hasn't been tried on those chips yet.

## quickstart

you'll need CMake and a C++17 compiler. CUDA builds also need the CUDA Toolkit. For Vulkan, install the Vulkan SDK and configure with `-DMRT_VULKAN=ON` instead. The [command-line guide](docs/CLI.md#build) covers the other options, including text style prompts with MusicCoCa.

```bash
git clone --recurse-submodules https://github.com/betweentwomidnights/mrt.cpp.git
cd mrt.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMRT_CUDA=ON -DGGML_CUDA_GRAPHS=ON
cmake --build build --config Release -j 4

hf download thepatch/Magenta-RealTime-3-GGUF \
  magenta-realtime-3-base-Q4_K_M.gguf spectrostream-mrt3-F32.gguf --local-dir models
build/bin/mrt-generate --wav models/magenta-realtime-3-base-Q4_K_M.gguf \
  models/spectrostream-mrt3-F32.gguf input.wav accompaniment.wav \
  --backend cuda --role drums --seed 42
```

keep `-DGGML_CUDA_GRAPHS=ON`: ggml builds without CUDA graphs by default, and realtime depends on them. on Windows with the Visual Studio generator, the tools land in `build\bin\Release`. `accompaniment.wav` is a 48 kHz stereo stem aligned with `input.wav`. Roles are `bass`, `drums`, `other` and their combinations, such as `bass+drums`.

## docs

- [command line](docs/CLI.md) · [offline accompaniment and bar-aligned priming](docs/OFFLINE.md)
- [native server and C ABI](docs/C_ABI_V1.md) · [runtime packages](docs/DISTRIBUTION.md)
- [MRTIPlug2Demo](docs/JAM.md) · [browser interface on the Spark](docs/WEB.md)
- [benchmarks](docs/BENCHMARKS.md) · [checking against upstream](docs/PARITY.md)
- [LoRA training (experimental)](docs/LORA.md)

## credits and references

the port follows the [Magenta RealTime 3 v3.0.0 release](https://github.com/magenta/magenta-realtime/tree/v3.0.0) from Google DeepMind, including its inference-time temporal attention weights, and both models match the JAX reference's greedy tokens on the [parity fixtures](docs/PARITY.md). MusicCoCa runs through [LiteRT](https://github.com/google-ai-edge/LiteRT) with the released assets. the WAV reader, resampler and Signalsmith FFT come from [sa3.cpp](https://github.com/betweentwomidnights/sa3.cpp), and MRTIPlug2Demo is built on [iPlug2](https://github.com/iPlug2/iPlug2). see [third-party notices](THIRD_PARTY_NOTICES.md).

License: [MIT](LICENSE). Model weights have their own terms; see Google DeepMind's model cards for [MRT3](https://github.com/magenta/magenta-realtime/blob/v3.0.0/MODEL-MRT3.md) and [MRT2](https://huggingface.co/google/magenta-realtime-2).
