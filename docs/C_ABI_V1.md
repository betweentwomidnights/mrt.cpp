# Darius offline C ABI

Resolve `mrt_get_api(MRT_ABI_VERSION_1)` from `mrt-runtime` and use the returned function table. The API follows the SA3 and Yuey convention of size-tagged structures and explicit initializers. Set each structure's `size` to its allocated byte count before calling its initializer. Runtime-owned results are released with `render_result_free`. The runtime copies context configuration strings and borrows request audio, prompt strings and callback state for the synchronous call. Serialize requests within one context.

`render` accepts finite interleaved mono or stereo float PCM and produces stereo float PCM at 48 kHz. It resamples the source before calculating the musical timeline. `frames` is the output sample count per channel, and `primed_frames` reports the prefix that was actually used. Prefix audio never appears in the result. Prompts are weighted relative to each other. Callers may also supply 12 MusicCoCa style tokens directly. Use `should_cancel` to cancel between model frames and stages. The codec processes each encode or decode stage as one call.

The Jam client currently uses the `/stream` endpoint. Its remote stream and the pipe CLI share the causal streaming engine. Local Jam embedding still needs a streaming ABI and the client adapter. The V1 table here covers offline accompaniment.

## Native server

Build `darius-server` with `MRT_MUSICCOCA=ON`. It binds loopback and accepts `MRT_PORT`, `MRT_MODELS_DIR`, `MRT_BACKEND`, `MRT_MODEL`, `MRT_CODEC`, and `MRT_MUSICCOCA`. The default port is 8765. Set `MRT_BACKEND` to `cpu`, `cuda`, `vulkan`, or an exact device name from `--props` such as `CUDA0` or `Vulkan1`. With no model override, it selects Q4_K_M when present, then Q8_0. `--version` and `--props` are package probes. `/health` lists the service and capabilities. `/render` and `/stream` share a single inference reservation. Offline rendering accepts mono or stereo PCM or float WAV and returns aligned stereo PCM16. The `X-MRT-Primed-Frames` response header is in samples per channel at 48 kHz.

The local native server currently exposes the base checkpoint and the ordinary Jam PCM protocol with live style edits. The optional detailed timing extension and the development web UI remain available through the Spark bridge while migration is in progress.
