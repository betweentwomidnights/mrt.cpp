# performance benchmarks

Everything here measures MRT3, except the [MRT2](#mrt2) section.

## DGX Spark

The benchmark uses a 60-second WAV made by looping the 120 BPM companion-project fixture. The transformer pass runs 1,500 frames at 25 Hz with fixed conditioning and greedy sampling. The timing table excludes the first 60 frames. GGUF variants use the same checkpoint and differ in projection storage type. GPU allocations are from Nsight Systems CUDA memory events for a separate complete four-second WAV render, including codec buffers.

| Backend | Projections | Transformer p50 | Transformer p95 | Peak CUDA allocations for WAV | Greedy matches vs FP32 |
| --- | --- | ---: | ---: | ---: | ---: |
| CUDA | FP32 | 56.57 ms | 57.28 ms | 9.13 GiB | 660/660 |
| CUDA | FP16 | 30.67 ms | 31.24 ms | 4.97 GiB | 659/660 |
| CUDA | Q8_0 | 20.54 ms | 21.05 ms | 3.02 GiB | 621/660 |
| Vulkan | Q8_0 | 28.85 ms | 31.70 ms | | |

Greedy agreement uses a separate 55-frame forced-feedback fixture. Playback deadlines are evaluated with a separate paced WAV replay of the full streaming pipeline. A paced replay can measure processing delays and virtual underruns. Soundcard and OS I/O latency depends on the capture and playback setup.

| Backend | Projections | Processing tick p95 | 320 ms deadlines missed |
| --- | --- | ---: | ---: |
| CUDA | FP16 | 38.61 ms | 0/1,492 |
| CUDA | Q8_0 | 29.58 ms | 0/1,492 |
| Vulkan | Q8_0 | 47.68 ms | 1,492/1,492 |

On CUDA, p95 accompaniment readiness was 159.25 ms from the start of its source frame in FP16 and 150.12 ms in Q8_0. Vulkan's first tick included roughly 2.37 seconds of initialization, and the subsequent processing rate accumulated additional lag. Vulkan matched all 800 reference encoder codes on the codec parity fixture.

The native darius server on the Spark ran a separate 300-block Q4_K_M test over the Jam SSH tunnel. The p95 server queue was 0.35 ms, the p95 previous-block inference was 23.94 ms, and the p95 time outside the server was 46.42 ms. All replies arrived before scheduled playback with at least 107.68 ms of headroom. This probe used synthetic input and measured the transport and engine from the laptop.

## RTX 5070 Laptop GPU

The CUDA 13 build ran under WSL2 on an RTX 5070 Laptop GPU with 8,123 MiB visible to CUDA. Q8_0 ran all 1,500 frames of the same transformer fixture in 66.78 seconds after model load. Excluding the first 60 frames, transformer time was 37.81 ms p50 and 55.85 ms p95. A separate 16-second Q8_0 paced replay took 23.37 seconds after model load, with 72.76 ms p95 per processing tick and 392 of 392 playback deadlines missed.

The offline WAV path rendered 16 seconds of stereo PCM in 35.97 seconds of wall time including model load. Device-wide `nvidia-smi` usage was 1,195 MiB before launch and peaked at 4,441 MiB during rendering. These samples include desktop GPU use and driver allocations.

A native Windows CUDA 12.8 build using Q4_K_M and the F32 codec ran the streaming C ABI with a looped 84 BPM guitar take at 25 blocks per second. All 1,500 calls completed before the next 40 ms tick. Full block processing took 26.29 ms p50, 29.78 ms p95, and 34.75 ms at peak. The run included a style change halfway through and excluded model load and warm-up. It measured inference on a fixed schedule, with device and transport timing outside the test.

Two tests ran the standalone Jam app on Focusrite USB ASIO at 48 kHz with a 256-sample buffer and 0 ms extra delay. The input was quiet and both monitor levels were muted for the tests. Embedded CUDA processed 1,802 blocks with no missed output blocks, 26.99 ms p95 processing, and a 30.40 ms maximum. The gary4local-managed Vulkan session ran 1,814 blocks with no missed output blocks. Its largest round trip was 89.15 ms, including 88.89 ms in the server queue. Three preceding inference ticks took roughly 67 ms each, as both codec stages slowed while transformer time stayed near 19.5 ms.

## MRT2

`mrt-generate --generate` ran with `--pace` and the default two blocks (80 ms) of buffering, the prompt "disco funk with slap bass" and the F32 codec. No run missed a playback deadline. Times are p50 / p95 in milliseconds for each 40 ms block, after leaving out the first 50 blocks on the laptop and 60 on the Spark.

| Device | Backend | Model | Projections | Generate | Decode | Block | Blocks |
|---|---|---|---|---:|---:|---:|---:|
| RTX 5070 Laptop | CUDA | base | Q4_K_M | 13.97 / 17.79 | 3.77 / 5.67 | 17.69 / 23.44 | 1,500 |
| RTX 5070 Laptop | CUDA | base | Q8_0 | 14.56 / 17.39 | 3.22 / 3.48 | 17.83 / 20.72 | 1,500 |
| RTX 5070 Laptop | Vulkan | base | Q4_K_M | 22.50 / 27.19 | 4.26 / 5.03 | 26.88 / 31.83 | 1,500 |
| RTX 5070 Laptop | Vulkan | base | Q8_0 | 22.22 / 24.82 | 4.30 / 4.92 | 26.58 / 29.29 | 500 |
| RTX 5070 Laptop | CUDA | small | Q8_0 | 4.22 / 6.44 | 3.37 / 7.13 | 7.62 / 13.55 | 1,125 |
| RTX 5070 Laptop | Vulkan | small | Q8_0 | 9.16 / 11.68 | 4.38 / 5.84 | 13.71 / 16.90 | 1,125 |
| DGX Spark | CUDA | base | Q4_K_M | 14.73 / 14.93 | 3.31 / 3.33 | 18.05 / 18.28 | 1,500 |
| DGX Spark | CUDA | base | Q8_0 | 17.94 / 18.38 | 3.31 / 3.38 | 21.25 / 21.84 | 1,500 |
| DGX Spark | CUDA | small | Q8_0 | 3.17 / 3.50 | 3.35 / 3.44 | 6.53 / 6.96 | 1,500 |

The laptop ran native Windows with CUDA 12.8 and `GGML_CUDA_GRAPHS=ON`, where device memory peaked at 3,146 MiB for base Q8_0, 2,220 MiB for base Q4_K_M and 844 MiB for small Q8_0. Its timings vary between runs with the GPU's clocks: a 40-second run of base Q4_K_M took 16.10 / 16.55 ms per block. On Vulkan, base's slowest blocks took 41.3 ms with Q4_K_M and 49.7 ms with Q8_0, which the buffer absorbed.

### Quantization

Each FP32 model sampled 300 frames from two prompts at the default temperature and top-k. The quantized models then read the same tokens, and their full output distributions were compared with FP32's on the Spark.

| Model | Projections | Mean KL divergence | Same greedy choice |
|---|---|---:|---:|
| base | Q8_0 | 0.0017 nats | 95.7% |
| base | Q4_K_M | 0.053 nats | 78.8% |
| small | Q8_0 | 0.0030 nats | 94.3% |
| small | Q4_K_M | 0.112 nats | 68.9% |

Use Q8_0 unless memory is short. On the laptop, base ran as fast with it as with Q4_K_M, and small gains almost nothing from Q4_K_M.

## Reproduce the transformer timings

Convert FP16 and Q8_0 GGUF files with `tools/convert-mrt3.py --outtype f16` or `--outtype q8_0`. The converter retains F32 embeddings, norms, biases and attention sinks.

```sh
run="$(mktemp -d .work/bench.XXXXXX)"
model=models/magenta-realtime-3-base-Q8_0.gguf
codec=models/spectrostream-mrt3-F32.gguf

build-cuda/bin/mrt-codec encode "$codec" clip-60s.wav --backend cuda > "$run/input-codes.txt"
# style.txt contains one row of 12 raw MusicCoCa codes. Role 1 selects drums.
awk -v style="$(cat style.txt)" '{ print style, $0, "1 12 6 23" }' \
  "$run/input-codes.txt" > "$run/conditioning.txt"

GGML_CUDA_TF32=0 build-cuda/bin/mrt-generate "$model" "$run/conditioning.txt" \
  --backend cuda --temperature 0 --stats "$run/cuda.csv" > "$run/tokens.txt"
python tools/report-timings.py "$run/cuda.csv"
```

`--split-encoder` evaluates the conditioning encoder and temporal decoder as separate graphs for profiling. The regular benchmark retains the combined graph. With NVTX headers available, Nsight Systems labels frame, depth, sampling and logits-readback ranges.

```sh
head -125 "$run/conditioning.txt" > "$run/trace.txt"
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-memory-usage=true \
  -o "$run/transformer" build-cuda/bin/mrt-generate "$model" "$run/trace.txt" \
  --backend cuda --temperature 0 --split-encoder --stats "$run/split.csv" > "$run/trace-tokens.txt"
```

The FP32 trace spent about 91% of recorded GPU kernel time in matrix-vector kernels. CUDA API synchronization time includes the wait for those kernels. The separate logits readback averaged about 0.07 ms per frame on CUDA.

## Depth graph reuse on the Spark

Each of the 12 RVQ levels keeps its graph and scratch allocation across frames. The level determines the depth KV cache view and logits slice. The previous sampled token is uploaded to the same graph input before each evaluation.

The CUDA Q8_0 benchmark used 500 conditioning frames at seed 42 and excluded the first 60 from timing. The first row uses commit `11d098b`. The second row uses the cached graphs with `GGML_CUDA_GRAPHS=OFF`. The third row builds with `GGML_CUDA_GRAPHS=ON`.

| Depth execution | Mean time for all 12 depth steps | Transformer p95 |
| --- | ---: | ---: |
| Rebuild each frame | 8.82 ms | 20.94 ms |
| Reuse GGML graphs | 8.10 ms | 20.11 ms |
| Reuse and replay CUDA graphs | 7.38 ms | 19.67 ms |

All three runs sampled identical tokens. CUDA replay also reproduced all FP32 forced-feedback logits byte for byte. GGML model scratch grew by 611 KiB. An eight-second streaming trace counted 14 CUDA captures and 2,785 graph launches, including the codec, and produced a byte-identical WAV.

With CUDA replay enabled, the 60-second Q8_0 paced WAV run met all 1,492 playback deadlines. The p95 processing tick was 27.56 ms, and the peak tick was 149.36 ms during the run. Playback was scheduled 320 ms after each source frame started.

To compare the two dispatch paths on one build, run the transformer timing command with and without `GGML_CUDA_DISABLE_GRAPHS=1`. To count replay launches, profile the streaming command with `nsys profile --trace=cuda,nvtx --cuda-graph-trace=graph` and inspect `cudaGraphLaunch` and `cudaStreamBeginCapture` in the CUDA API summary.

### Streaming tick, before and after graph reuse

Native Windows on the same GPU, built with CUDA 12.8, Vulkan SDK 1.4.350 and `GGML_CUDA_GRAPHS=ON`, using Q4_K_M and the F32 codec. A 48-second guitar take went through `mrt-generate --stream MODEL CODEC - - --stream-timing --seed 42` one 40 ms block at a time, as fast as the engine replied. The first 61 ticks were excluded, leaving 1,139. Times are p50 / p95 in milliseconds.

| backend | build | encode | generate | decode | tick |
|---|---|---|---|---|---|
| CUDA | before | 4.30 / 6.11 | 16.60 / 18.32 | 6.55 / 7.76 | 27.78 / 30.43 |
| CUDA | after | 1.83 / 2.54 | 13.20 / 14.99 | 3.35 / 4.38 | 18.62 / 20.60 |
| CUDA, graphs off | before | 4.03 / 5.80 | 25.98 / 30.48 | 6.25 / 7.48 | 36.52 / 41.68 |
| CUDA, graphs off | after | 3.82 / 5.15 | 25.35 / 28.34 | 4.05 / 5.08 | 33.38 / 37.20 |
| Vulkan | before | 2.78 / 3.88 | 19.54 / 22.30 | 4.57 / 5.80 | 27.12 / 30.85 |
| Vulkan | after | 2.65 / 3.81 | 17.48 / 19.84 | 4.17 / 5.63 | 24.61 / 27.69 |

Four changes made the difference. The frame graph is built once after the 51-frame window fills, and the streaming codec graphs are built once per stream, so CUDA replays captured graphs instead of launching each kernel. KV rows are written with `SET_ROWS`, which both backends fuse with the key rotation. Transposed codec convolutions run as one regular convolution per output phase instead of convolving a zero-inserted input. Vulkan submits every 20 nodes instead of every 100. The output matched the earlier build to within one 16-bit step on both backends.

ggml leaves CUDA graphs off before Volta, so Pascal cards such as the Quadro P4000 run the "graphs off" path even when built with `GGML_CUDA_GRAPHS=ON`. Setting `GGML_CUDA_GRAPHS_PRE_VOLTA=1` turns them on there. It is untested on Pascal so far.

## Reproduce the streaming replay

```sh
build-cuda/bin/mrt-generate --stream "$model" "$codec" clip-60s.wav "$run/stream.wav" \
  --backend cuda --role drums --style-tokens style.txt --seed 42 --pace
```

The streaming codec retains causal convolution history on the backend, plus the STFT lookahead and inverse overlap state. It processes one 1,920-sample stereo frame at a time. The paced run reports missed 320 ms playback deadlines, p95 processing time per tick, and when each accompaniment frame was ready relative to its source frame. Late output frames are replaced with silence in the paced WAV.

For an actual audio-device pipeline, pass `- -` in place of the WAV filenames. The pipe accepts and emits stereo 48 kHz signed 16-bit little-endian PCM. Set capture and playback buffering in the programs connected to the pipes. The Spark used for development had no ALSA capture device.

Vulkan uses the same commands with the Vulkan build and `--backend vulkan`. The Spark benchmark selected the NVIDIA ICD and used the KHR cooperative-matrix shaders available with its shader compiler.

## Measure PCM input and playback deadlines

```sh
python3 tools/benchmark-stream-pipe.py clip-60s.wav --jitter-ms 5 -- \
  build-cuda/bin/mrt-generate --stream "$model" "$codec" - - \
  --backend cuda --role bass+drums+other --musiccoca "$musiccoca" \
  --prompt 'Jazz funk with electric bass and Rhodes' --seed 42
```

The benchmark warms the engine, then feeds a 48 kHz stereo PCM16 WAV as 40 ms capture blocks. It checks the independently scheduled output deadline for each block. The default deadline is 40 ms after the nominal end of each capture block. The CLI aligns output to input using MRT3's eight-frame prediction offset. The pipe measurement covers publication of the aligned playback block. Device capture and playback add their own buffering.

The Spark processed 1,500 live-paced Q8_0 input blocks with up to 5 ms of simulated capture jitter and met every deadline. Publishing the queued output before computing future accompaniment reduced p95 pipe handoff time from 30.23 ms to 0.87 ms. The comparison used the same one-minute input and 40 ms playback buffer. A separate 4.013-second input produced byte-identical output before and after the change, including its last partial block.

In a separate Nsight Systems trace of an eight-second Q8_0 CUDA render, the transformer took 22.1 ms per frame on average. The conditioning encoder and temporal decoder accounted for 12.2 ms, and the 12 depth steps accounted for 9.8 ms. SpectroStream encode and decode together took 9.1 ms per frame.
