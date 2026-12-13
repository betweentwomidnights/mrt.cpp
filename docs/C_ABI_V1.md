# Darius C ABI

Resolve `mrt_get_api(MRT_ABI_VERSION_1)` from `mrt-runtime` and use the returned function table. The API follows the SA3 and Yuey convention of size-tagged structures and explicit initializers. Set each structure's `size` to its allocated byte count before calling its initializer. Runtime-owned results are released with `render_result_free`. The runtime copies context configuration strings and borrows request audio, prompt strings and callback state for the synchronous call. Serialize requests within one context.

`render` accepts finite interleaved mono or stereo float PCM and produces stereo float PCM at 48 kHz. It determines which complete priming bars fit at the source sample rate and places the prefix boundary on the resampled timeline. `frames` is the output sample count per channel, and `primed_frames` reports the prefix that was actually used. Prefix audio never appears in the result. Prompts are weighted relative to each other. Callers may also supply 12 MusicCoCa style tokens directly. Use `should_cancel` to cancel between model frames and stages. The codec processes each encode or decode stage as one call.

## Streaming

A host can resolve `mrt_get_stream_api(MRT_STREAM_ABI_VERSION_1)` from the same runtime. Initialize a size-tagged `mrt_stream_config_v1` with `config_init` and create the stream on an inference worker. Creation loads the weights and warms up the graphs. The stream owns the resulting engine and can outlive the context that created it.

For each tick, call `reply` to take one accompaniment block, then call `advance` with one input block. Both are interleaved stereo float PCM, 1,920 frames at 48 kHz. Schedule the reply at the capture sequence plus `MRT_STREAM_LEAD_V1`, the same five-block lead reported to the Jam client. Apply monitor gain in the host. For the same output level as the native WebSocket use a gain of 0.5. The ABI processes every tick in order, so supply silence for missing capture blocks to keep the timeline moving.

Serialize calls on a worker and send PCM to and from the audio callback via queues. To change styles, use `encode_style` on a context owned by a style worker and pass the 12 resulting tokens to `set_style` on the inference worker. Call `set_style` with a null token pointer and a count of zero to clear the style. Pass the byte size in `mrt_stream_timing_v1.size` to receive codec encode, transformer, and codec decode durations in microseconds. A failed argument check leaves the tick available to retry. A runtime failure during `advance` requires a new stream.

Standalone Jam uses `/stream` for the Spark and this table for its [opt-in local mode](../README.md#run-jam-on-this-computer). Both paths use the same causal engine and playout timing.

## Native server

Build `darius-server` with `MRT_MUSICCOCA=ON`. It binds loopback and accepts `MRT_PORT`, `MRT_MODELS_DIR`, `MRT_BACKEND`, `MRT_MODEL`, `MRT_CODEC`, and `MRT_MUSICCOCA`. The default port is 8008, which gary4local also assigns to Darius. Set `MRT_BACKEND` to `cpu`, `cuda`, `vulkan`, or an exact device name from `--props` such as `CUDA0` or `Vulkan1`. With no model override, it selects Q4_K_M when present, then Q8_0. `--version` and `--props` are package probes. `/health` lists the service and capabilities. `/render` and `/stream` share a single inference reservation. Offline rendering accepts mono or stereo PCM or float WAV and returns aligned stereo PCM16. The `X-MRT-Primed-Frames` response header is in samples per channel at 48 kHz.

The native server exposes the base checkpoint and the Jam PCM protocol with live style edits. To request diagnostics, set `"timing": true` in the start message and check `timing` in the ready reply. Each timed binary reply appends five little-endian unsigned 32-bit durations in microseconds after the sequence and PCM. The first three report the previous input block's codec encode, transformer, and codec decode times. The first reply has zeros in those fields. The last two report time in the server receive queue and time assembling the current reply. Jam's existing timing CSV works with both the native server and the development Spark bridge.
