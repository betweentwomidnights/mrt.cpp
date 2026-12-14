# browser interface

the Spark development bridge in `web/`: a browser page for offline renders and realtime sessions against a CUDA container.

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
