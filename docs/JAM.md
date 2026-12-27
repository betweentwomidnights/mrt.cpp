# MRTIPlug2Demo, MRTIPlug2Embedded and MRT2Keys

Three iPlug2 products share the `jam` folder. MRTIPlug2Demo and MRTIPlug2Embedded are live MRT3 accompaniment: they play along with a guitar or any other input, and differ in where MRT3 runs. MRT2Keys is an instrument that plays MRT2 from MIDI.

| Product | Formats | Where the model runs | Needs |
|---|---|---|---|
| **MRTIPlug2Demo** | standalone app and VST3 | a darius server, by default the one gary4local runs on port 8008 | gary4local, or another darius server |
| **MRTIPlug2Embedded** | standalone app and VST3 | inside the app or the DAW, through the bundled `mrt-runtime` | nothing else: it downloads its models itself |
| **[MRT2Keys](#mrt2keys)** | standalone app and VST3 | inside the app or the DAW, through the bundled `mrt-runtime` | a MIDI keyboard or track: it downloads its models itself |

The MRTIPlug2Embedded and MRT2Keys VST3s load their model and GGML inside the DAW, beside every other plug-in. Their runtime names each GGML library after the ggml commit, such as `mrt-3957decb-ggml-base.dll`, so they never share another plug-in's GGML. sa3.cpp's iPlug2 demo names its own the same way. Each instance loads its own copy of the model onto the GPU, so use one at a time. All three products build for Windows x64 and Apple Silicon Macs (macOS 14 or later).

## downloads

Releases tagged `mrtiplug2-v<version>` on the [releases page](https://github.com/betweentwomidnights/mrt.cpp/releases) carry:

Choose one archive for your host format and, for MRTIPlug2Embedded or MRT2Keys on Windows, your GPU. Vulkan runs on any recent NVIDIA, AMD or Intel GPU. CUDA is for NVIDIA GPUs and carries the NVIDIA CUDA runtime, so it is far larger. Each archive holds the one thing to install or run, a `README.txt` and a `licenses` folder.

| Archive | Contents |
|---|---|
| `MRTIPlug2Embedded-<version>-win-vulkan-vst3.zip` | `MRTIPlug2Embedded.vst3`, with the Vulkan runtime inside (about 20 MB) |
| `MRTIPlug2Embedded-<version>-win-cuda-vst3.zip` | `MRTIPlug2Embedded.vst3`, with the CUDA and Vulkan runtime inside (about 750 MB) |
| `MRTIPlug2Embedded-<version>-win-vulkan-standalone.zip` | `MRTIPlug2Embedded.exe` and its `runtime` folder, Vulkan |
| `MRTIPlug2Embedded-<version>-win-cuda-standalone.zip` | the same with CUDA |
| `MRT2Keys-<version>-win-{vulkan,cuda}-{vst3,standalone}.zip` | the same four archives for MRT2Keys |
| `MRTIPlug2Demo-<version>-win-vst3.zip` | `MRTIPlug2Demo.vst3` |
| `MRTIPlug2Demo-<version>-win-standalone.zip` | `MRTIPlug2Demo.exe` |
| `MRTIPlug2Embedded-<version>-macos-arm64.zip` | `MRTIPlug2Embedded.app` and `MRTIPlug2Embedded.vst3` with the Metal runtime inside, signed and notarized |
| `MRT2Keys-<version>-macos-arm64.zip` | `MRT2Keys.app` and `MRT2Keys.vst3` with the Metal runtime inside, signed and notarized |
| `MRTIPlug2Demo-<version>-macos-arm64.zip` | `MRTIPlug2Demo.app` and `MRTIPlug2Demo.vst3`, signed and notarized |

To install a VST3, copy the `.vst3` into `C:\Program Files\Common Files\VST3` on Windows, or `~/Library/Audio/Plug-Ins/VST3` on a Mac, and rescan plug-ins. Everything the plug-in needs is inside it.

`SHA256SUMS-mrtiplug2-windows` and `SHA256SUMS-mrtiplug2-macos` list the archives' checksums. On an RTX 5070 laptop, CUDA with Q4_K_M keeps up comfortably, at about 30 ms per 40 ms block at p95. Vulkan kept up on the same GPU through gary4local's darius as well ([benchmarks](BENCHMARKS.md)).

**Apple Silicon.** We only have a fanless M4 MacBook Air to test on. Real time is out of reach there for the moment: one 40 ms block takes about 85 ms with Q4_K_M, so the accompaniment falls behind and the missed-block counter climbs, in MRTIPlug2Embedded and in MRTIPlug2Demo against gary4local's darius on the same Mac. That matches upstream MRT3. Magenta's own [hardware table](https://github.com/magenta/magenta-realtime#hardware-requirements) needs a Pro or Max chip to stream MRT3 in real time, and lists no Air that can. We haven't been able to try darius on those chips yet. A Mac can still drive MRTIPlug2Demo against a darius server on a faster machine through an SSH tunnel; see [connect to a managed darius server](#connect-to-a-managed-darius-server).

## MRTIPlug2Embedded

The VST3 works like MRTIPlug2Demo's below: run the host at 48 kHz, pick what **MRT3 hears** (its own track or the sidechain), and set the **Dry** level of the track passing through. It pauses while the host bounces or freezes. The app and the plug-in share one models folder, so the models download once.

The first time it opens, the models strip shows how much it needs. Click **download** to fetch the pinned files from Hugging Face. They are the same files and revisions gary4local installs for darius:

- `magenta-realtime-3-base-Q4_K_M.gguf` (1.8 GB) from [`thepatch/Magenta-RealTime-3-GGUF`](https://huggingface.co/thepatch/Magenta-RealTime-3-GGUF/tree/c9924b9df4d30ead750c178499b590736fa69891), or `magenta-realtime-3-base-Q8_0.gguf` (2.7 GB) when **model** is set to Q8_0
- `spectrostream-mrt3-F32.gguf` (250 MB) from the same revision
- MusicCoCa's `spm.model`, `text_encoder.tflite`, `mapper.tflite` and `pretrained_vector_quantizer.tflite` (580 MB) from [Google's MRT3 revision](https://huggingface.co/google/magenta-realtime-3/tree/d432ee581d834114ee99e1b11cca1b1d91f5b61b/resources/musiccoca), as [DISTRIBUTION.md](DISTRIBUTION.md#gary4local-integration) lists them

The bar shows progress, and the button cancels. Each file downloads to `<name>.part` and resumes there after a cancel or a dropped connection. The app checks each file's size and SHA-256 against the pinned values before it moves it into place, and deletes a file that fails. Checked files are listed in the folder's `SHA256SUMS`. A file you copy into the folder yourself, for example from gary4local's `darius` models, is checked rather than downloaded again. The models live in a per-user folder:

- Windows: `%LOCALAPPDATA%\MRTIPlug2Embedded\models`
- macOS: `~/Library/Application Support/MRTIPlug2Embedded/models`

Hover over the strip's status to see the folder. The downloads use the system `curl`, which Windows 10 and later and macOS include.

**device** picks the GPU backend. On Windows, **auto** tries CUDA, then Vulkan. The Vulkan archive has no CUDA backend, so auto uses Vulkan there. On a Mac, **metal** is the default. **cpu** is far too slow to play live, but it shows the app works on a machine without a usable GPU. **model** switches between Q4_K_M and Q8_0. Q8_0 is a separate download, and both can be kept. While MRT3 plays, the status line names the backend in use, and the **local tick** meter shows the inference time per 40 ms block.

Everything else works as in MRTIPlug2Demo below, except that the checkpoint is always the MRT3 base model. Takes save to `Music/MRTIPlug2Embedded`.

`mrt-jam-models` downloads and checks the same files from the command line, the same way the app does. Without arguments it fills the app's own folder. `--q8` fetches Q8_0, `--mrt2-base-q8`, `--mrt2-base-q4` and `--mrt2-small` fetch MRT2Keys' models into its folder, and `--dir <folder>` puts the files elsewhere.

## MRTIPlug2Demo

MRTIPlug2Demo connects to a darius server: by default the darius service that gary4local runs on port 8008. To play through the Spark `mrt-live` service and SSH tunnel used by the [browser interface](WEB.md), set `MRT_JAM_PORT` to `8765` before launching it.

Copy `MRTIPlug2Demo.vst3` into `C:\Program Files\Common Files\VST3` on Windows, or `~/Library/Audio/Plug-Ins/VST3` on a Mac. Hosts list it under the collabage patch, beside gary4juce. The plug-in always connects to a darius server, such as gary4local's on port 8008, so MRT3 never loads inside the DAW; for that, use MRTIPlug2Embedded's VST3. Run the host at 48 kHz. **MRT3 hears** picks the source: the track the plug-in sits on, or its sidechain input. With **Sidechain**, put MRTIPlug2Demo on its own track and choose the source track in the device's sidechain menu. In Ableton Live, that menu also chooses Pre FX, Post FX or Post Mixer. The plug-in passes its own track through at the **Dry** level and adds the accompaniment. It pauses while the host bounces or freezes. Prompts and controls are saved with the project.

**Input gain** applies to what MRT3 hears in both builds. Raise it until the input meter peaks near 100%. A quiet microphone can leave the model too little to follow.

Under **File > Preferences**, choose ASIO (Core Audio on a Mac), your interface, and 48 kHz. The first time a Mac app starts, macOS asks for permission to use the microphone, which covers any audio input. For a guitar plugged into the Focusrite's second jack, keep **Guitar input** on **Input 2**. Pick a checkpoint and the accompaniment **Role**, then click **Start**. **Drums** is the default. Try short prompts such as `roomy acoustic drums`, `liquid drum and bass`, or `laid-back and dusty`. For something like `warm Rhodes chords`, pick **Other** or a role that includes it. The role is set when a session starts, so stop the session to change it.

Use **+** and **x** to add or remove up to four style rows. A new row starts at zero weight, so you can roll or type its prompt and then fade it in. Click a field and press Enter to submit text, or use its dice to cycle through instrument, mood, and genre suggestions. Drag the weight sliders to morph between styles during a take. Weights are relative, so a single prompt is active at any positive setting. Empty rows and zero weights are skipped. Prompt edits apply in the background while the Spark keeps streaming. Run the server from this revision to use the new controls.

The **sound** sliders set MRT3's style, audio and role guidance, its temperature and its top-k, and they change the accompaniment while it plays. Hosts can automate them. **Defaults** returns them to MRT3's recommended values. They need a darius server from release 0.2.0 or later.

**Presets** sit at the top of the window. A preset holds what MRT3 plays: the style prompts and their weights, the role, and the sound sliders. It leaves routing, levels, extra delay and the checkpoint alone. **save** asks for a name, the arrows step through your presets, and clicking the name lists them. A `*` after the name means you have changed something since loading it. Presets are text files in `Documents/MRTIPlug2/Presets`, shared by both apps, so you can copy them to another computer or edit them by hand. In a DAW the host also saves the whole plug-in, prompts included, with the project and in its own presets.

All of the sliders, the four style weights included, are host parameters, so a DAW can automate them or map them to MIDI controller knobs. The prompt text is not a parameter.

**Dry** adjusts local guitar monitoring. Leave it at zero when using the interface's direct monitor. Start with **Extra delay** at 0 ms and try 40 ms if the missed output counter rises. With a session running, **Record** and **Finish take** save a time-aligned stereo WAV in `Music/MRTIPlug2Demo` (`Music/MRTIPlug2Embedded` for the embedded app). The monitor levels and extra delay affect listening independently of the recording mix. The app reconnects to the Spark after a stream interruption. The same take keeps recording your input, with gaps in the accompaniment until it returns.

The audio callback exchanges timed PCM blocks with a worker. `mrt-jam-probe` exercises the same queues with synthetic audio and runs without an audio device. With the Visual Studio generator it is in `build-jam\Release`.

For dropout diagnostics, run `mrt-jam-probe 60 8008 --timing-csv trace.csv` or set `MRT_JAM_TRACE_DIR` to an existing directory before launching the app. Both the native darius server and the current Spark bridge support these traces. The CSV splits each round trip into server queue time, reply assembly or engine exchange, and time outside the server. That last value includes both directions of the transport and client overhead. The CSV keeps the existing `spark_*` field names for either server. The `previous_*` columns report the previous wire block's codec and transformer work because MRT3 sends the audio reply before processing the current input. `slack_us` estimates the deadline at 0 ms extra delay from the capture timestamp. Blocks dropped before transmission appear as gaps in `input_sequence`.

## connect to a managed darius server

MRTIPlug2Demo connects to port 8008 on the laptop by default, which is where gary4local runs darius. For a headless darius profile with a different `public_port`, launch the app with the same port. The Spark tunnel stays on 8765, so both can run at once. Both endpoints use the Jam `/stream` protocol.

```powershell
$env:MRT_JAM_PORT = '18772'
Remove-Item Env:MRT_JAM_LOCAL_RUNTIME -ErrorAction Ignore
& .\build-jam\out\MRTIPlug2Demo.exe
```

The address shown in the app identifies the selected server. Clear `MRT_JAM_PORT` and relaunch to use the default port. The probe uses the same environment setting when its port argument is omitted.

## run a development runtime in either app

`MRT_JAM_LOCAL_RUNTIME` points either app at a runtime folder, such as an extracted darius archive or a `mrt.cpp` build directory, and runs MRT3 in the app's process. MRTIPlug2Embedded uses this instead of its bundled runtime; MRTIPlug2Demo uses it instead of a server. Point `MRT_MODELS_DIR` at the base model and SpectroStream GGUFs. Q4_K_M is selected when present. For style prompts, set `MRT_MUSICCOCA` if the resources are outside `resources/musiccoca` under the model directory. `MRT_BACKEND` takes `auto`, `cuda`, `vulkan`, `metal`, `cpu` or a device name such as `CUDA0`. In MRTIPlug2Embedded, `MRT_MODELS_DIR` also replaces the per-user models folder.

```powershell
$env:MRT_JAM_LOCAL_RUNTIME = 'C:\mrt-runtime'
$env:MRT_MODELS_DIR = 'C:\mrt-models'
$env:MRT_BACKEND = 'CUDA0'
& .\build-jam\out\MRTIPlug2Demo.exe
```

Click **Start** in the app. The **local tick** meter measures inference work per block. To trace local processing, use the same timing options. The local CSV records capture-to-reply time, each inference stage, where silence covered a missing capture block, and when a style edit took effect. Clear `MRT_JAM_LOCAL_RUNTIME` and relaunch to connect to the server again.

## build from source

The `jam` folder uses the same iPlug2 fork and revision as sa3.cpp-iplug2-demo. The VST3s also need the VST3 SDK: `ci/jam-vst3-sdk.sh` fetches the pinned version into the iPlug2 checkout from Git Bash or a Mac terminal. One configure builds all three products, as apps and VST3s, plus `mrt-jam-probe`, `mrt-keys-probe` and `mrt-jam-models`.

On Windows, use Visual Studio 2022 with the Desktop development with C++ workload:

```powershell
git submodule update --init jam/vendor/iPlug2
bash ci/jam-vst3-sdk.sh
cmake -S jam -B build-jam -G 'Visual Studio 17 2022' -A x64
cmake --build build-jam --config Release
& .\build-jam\out\MRTIPlug2Demo.exe
```

On an Apple Silicon Mac, install Xcode, CMake and Ninja:

```sh
git submodule update --init jam/vendor/iPlug2
ci/jam-vst3-sdk.sh
cmake -S jam -B build-jam -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-jam
open build-jam/out/MRTIPlug2Demo.app
```

The apps and VST3s land in `build-jam/out`. A freshly built MRTIPlug2Embedded or MRT2Keys has no runtime beside it, so set `MRT_JAM_LOCAL_RUNTIME` as above, or package it.

`ci/package-jam.py` packages the products from a build. MRTIPlug2Embedded and MRT2Keys ship a darius runtime built from the same checkout with `MRT_PRIVATE_GGML`, which gives the GGML libraries their private names. Darius's own release archives keep the plain names gary4local expects, so they can't be used. Build the runtime first with the darius packaging script, as the [MRTIPlug2 workflow](../.github/workflows/mrtiplug2.yml) does: on Windows, configure as `release-windows.yml` does plus `-DMRT_PRIVATE_GGML=ON`, build, and run `ci/package-windows.ps1` (`ci/build-ggml-cuda.ps1 -PrivateGgml` builds the matching ggml-cuda); on a Mac, run `ci/package-macos.py --private-ggml`. Both write `darius-<version>-<platform>-plugin*.zip` archives and their checksums. `package-jam.py` checks that they come from this commit and have no plainly named GGML library, puts the runtime inside each of their bundles (`runtime\` beside the module on Windows, in a VST3 under `Contents\x86_64-win`; `Contents/Resources/runtime` on macOS, where GGML finds its Metal kernels beside its own dylib), and loads each copy once to check its C ABI and version:

```sh
python3 ci/package-jam.py --build-dir build-jam --runtime-dir dist-plugin-runtime --output-dir dist-jam
```

On a Mac it signs every library and bundle with the hardened runtime and the audio-input entitlement when `MRT_SIGN_IDENTITY` names a Developer ID Application identity, then notarizes the apps and VST3s with `MRT_NOTARY_KEY`, `MRT_NOTARY_KEY_ID` and `MRT_NOTARY_ISSUER` and staples the tickets. Without an identity it signs ad hoc, which only runs on the Mac that built it, or after clearing the quarantine flag.

## MRT2Keys

MRT2Keys is an instrument that plays Magenta RealTime 2 from MIDI, as a standalone app and a VST3. In a DAW, put it on a MIDI track. It builds for Apple Silicon too, but we've only played it on Windows, so we don't know yet which Macs keep up.

Pick a **model** and click **download** the first time. The files come from Hugging Face at pinned revisions and are checked and resumed the way [MRTIPlug2Embedded's](#mrtiplug2embedded) are:

- `magenta-realtime-2-base-Q8_0.gguf` (2.7 GB), `magenta-realtime-2-base-Q4_K_M.gguf` (1.7 GB) or `magenta-realtime-2-small-Q8_0.gguf` (310 MB) from [`thepatch/Magenta-RealTime-2-GGUF`](https://huggingface.co/thepatch/Magenta-RealTime-2-GGUF/tree/cb62ae9f625d50c84f3a0be24fc318cd8b47deb9)
- the SpectroStream codec and MusicCoCa files MRT3 uses too (830 MB)

They go to `%LOCALAPPDATA%\MRT2Keys\models` on Windows and `~/Library/Application Support/MRT2Keys/models` on a Mac. **folder...** picks another folder, which the app and the VST3 share. If gary4local already has darius's models, point it at `models/darius` in gary4local's storage folder and only the MRT2 file is left to download. `MRT_MODELS_DIR` overrides both. The runtime comes from `runtime` beside the module, or from `MRT_JAM_LOCAL_RUNTIME`.

Set the app or the host to 48 kHz. MRT2 ignores velocity.

| Control | What it does |
|---|---|
| notes | **my notes only** silences every other pitch. **mrt2 joins in** lets MRT2 add its own |
| attack | **as i play** strikes each note when you play it. **mrt2 phrases** leaves the attacks to MRT2 |
| drums | off, on, or up to MRT2 |
| pulse | strikes held notes again on the beat, which is what makes MRT2 keep a tempo. The app uses the tempo slider and the VST3 follows the host |
| memory | MRT2 keeps the feel of the last 20 seconds. **forget** starts afresh, **count-in** starts from four silent bars of drums at the tempo, and **clip...** continues from a WAV file |
| buffer | audio kept ready. Lower answers the keys sooner, until the **missed output blocks** count climbs |

`mrt-keys-probe` plays the same engine from a built-in score without an audio device, writes the result to a WAV and reports missed blocks. `mrt-keys-probe --self-test` checks the note, pulse and clip handling without a GPU.

## releasing

The [MRTIPlug2 workflow](../.github/workflows/mrtiplug2.yml) builds and packages the products for Windows and macOS on pull requests that touch them. The apps release on their own tags, `mrtiplug2-v<version>`, which must match `PLUG_VERSION_STR` in `jam/demo/config.h`, `jam/embedded/config.h` and `jam/keys/config.h`. The darius workflows skip those tags, and the MRTIPlug2 workflow skips darius's `v<version>` tags. Publishing an `mrtiplug2-v<version>` release builds the tag, signs and notarizes the macOS apps with the repository's `MACOS_CERT_*` and `APPLE_*` secrets, and attaches all thirteen archives and both checksum files. If no hosted macOS runner has started after 15 minutes, the workflow hands the build to the maintainer's Mac, as darius's macOS workflow does: it dispatches itself with `macos_runner=self-hosted` and `release_tag=<tag>` and cancels the waiting run. That dispatch can also be run by hand. The run builds the bundled runtime from the tag too, so it always matches the source. Its private ggml-cuda takes over an hour to compile, so the first run for a ggml pin keeps it as an attested artifact for 90 days and later runs reuse it, as darius's Windows release does.
