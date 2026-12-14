# MRTIPlug2Demo

MRTIPlug2Demo is an iPlug2 app for playing through an ASIO interface, and a VST3 effect for DAWs. By default it connects to the darius service that gary4local runs on port 8008. To play through the Spark `mrt-live` service and SSH tunnel used by the [browser interface](WEB.md), set `MRT_JAM_PORT` to `8765` before launching it.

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

## connect to a managed darius server

MRTIPlug2Demo connects to port 8008 on the laptop by default, which is where gary4local runs darius. For a headless darius profile with a different `public_port`, launch the app with the same port. The Spark tunnel stays on 8765, so both can run at once. Both endpoints use the Jam `/stream` protocol.

```powershell
$env:MRT_JAM_PORT = '18772'
Remove-Item Env:MRT_JAM_LOCAL_RUNTIME -ErrorAction Ignore
& .\build-jam\out\MRTIPlug2Demo.exe
```

The address shown in the app identifies the selected server. Clear `MRT_JAM_PORT` and relaunch to use the default port. The probe uses the same environment setting when its port argument is omitted.

## run MRTIPlug2Demo on this computer

To use the embedded runtime, start the app from a PowerShell session with the following variables. Point `MRT_JAM_LOCAL_RUNTIME` to the extracted Windows standalone runtime archive containing `mrt-runtime.dll`, or to a compatible build directory. Point `MRT_MODELS_DIR` to the base model and SpectroStream GGUFs. Q4_K_M is selected when present. For style prompts, set `MRT_MUSICCOCA` if the resources are outside `resources/musiccoca` under the model directory.

```powershell
$env:MRT_JAM_LOCAL_RUNTIME = 'C:\mrt-runtime'
$env:MRT_MODELS_DIR = 'C:\mrt-models'
$env:MRT_BACKEND = 'CUDA0'
& .\build-jam\out\MRTIPlug2Demo.exe
```

Click **Start** in the app. The **local tick** meter measures inference work per block. To trace local processing, use the same timing options. The local CSV records capture-to-reply time, each inference stage, where silence covered a missing capture block, and when a style edit took effect. Clear `MRT_JAM_LOCAL_RUNTIME` and relaunch to connect to the Spark.
