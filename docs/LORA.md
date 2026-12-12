# Train an MRT3 accompaniment LoRA

Use the base MRT3 checkpoint for accompaniment. The training pipeline is experimental, and the current DnB adapters are not recommended for regular use. They have not shown reliable musical improvements in jam tests.

Google's v3.0.0 release includes the base checkpoint and JAX model. The upstream README lists supervised fine-tuning as a future update. This workflow uses the released JAX model and trains low-rank adapters on paired audio stems. [Upstream release](https://github.com/magenta/magenta-realtime/releases/tag/v3.0.0) [Training design](https://magenta.tensorflow.org/magenta-realtime-3)

## Prepare synchronized stems

Export each input and target from the same timeline with identical duration, keeping silence at either end. The input is what MRT3 should hear. The target is the companion part it should learn to play. The two should contain disjoint parts. For a bass LoRA, export the backing and the isolated bass as separate files.

Create a JSONL manifest with one pair per line. Paths are relative to the manifest. The role must describe the target, using the same names as `mrt-generate --role` or JSON `null` for a masked role. The optional `prompt` supplies text style conditioning.

```json
{"input":"keys-and-drums.wav","target":"bass.wav","role":"bass","prompt":"warm plucked electric bass"}
```

```sh
run=.work/lora/example
codec=models/spectrostream-mrt3-F32.gguf
musiccoca="$HOME/magenta-rt2-data/magenta-rt-v2/resources/musiccoca"

python tools/prepare-lora.py "$run/pairs.jsonl" "$run/train.npz" \
  --codec-bin build-cuda-graphs/bin/mrt-codec --codec "$codec" \
  --musiccoca-bin build-cuda-graphs/bin/mrt-musiccoca --musiccoca "$musiccoca"
```

Preparation uses the native SpectroStream encoder for eight input RVQ levels and twelve target levels. It pairs input frame `t` with target frame `t + 8` to match MRT3's 320 ms prediction. Prompt-free examples use masked style conditioning.

## Train

Run the trainer in a Python 3.12 environment with the v3.0.0 Magenta JAX code, CUDA-enabled JAX, Sequence Layers, Flax, Optax, NumPy, and safetensors.

```sh
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda \
  python tools/train-lora.py models/mrt3_base.safetensors "$run/train.npz" "$run/bass.safetensors" \
  --steps 100 --frames 128 --context-frames 16 --rank 8 --alpha 8
```

On the Spark, the existing `magenta-rt2:spark` image can run the trainer with the v3.0.0 source in `.work/reference` and Sequence Layers 0.3 mounted from `.work/python`. The tested Docker command runs from the repository root.

```sh
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e PYTHONPATH=/repo/.work/reference:/sequence \
  -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e JAX_PLATFORMS=cuda \
  -v "$PWD:/repo:ro" -v "$PWD/$run:/training" \
  -v "$PWD/.work/python/lib/python3.12/site-packages/sequence_layers:/sequence/sequence_layers:ro" \
  magenta-rt2:spark python -u /repo/tools/train-lora.py \
  /repo/models/mrt3_base.safetensors /training/train.npz /training/bass.safetensors \
  --steps 100 --frames 128 --context-frames 16
```

The default rank-8 adapter trains 98,304 parameters on the query and value kernels in the final temporal cross-attention layer. Repeat `--target` with a kernel path relative to `params/depthformer/` to select other projections. The trainer freezes the base and both tokenizers. It uses teacher forcing, the released model's inference settings, and a separate 1,024-class token loss for each RVQ level. Each window includes leading context frames excluded from loss. The log includes loss on the first training window before and after the run. Compare base and adapted renders on separate tracks when evaluating a trained adapter.

The Spark smoke test used a synthetic six-second keys and bass pair. After 16 updates with 32-frame windows, the first window's loss fell from 2.78532 to 2.44237. The 385 KiB adapter merged into Q8_0 and produced a different six-second bass render in the C++ engine. This run measures training and export on a single synthetic pair.

A matched paced comparison pinned both runs to CPU cores 0–7. The base and adapted models each met all 142 playback deadlines, with processing p95 of 28.75 ms and 28.45 ms respectively. An earlier unpinned adapted run missed 119 deadlines.

## Merge and listen

The adapter file records the base checkpoint's SHA-256. The converter validates the match and merges the update before encoding projections for GGML.

```sh
python tools/convert-mrt3.py models/mrt3_base.safetensors models/bass-lora-Q8_0.gguf \
  --outtype q8_0 --lora "$run/bass.safetensors"

build-cuda-graphs/bin/mrt-generate --wav models/bass-lora-Q8_0.gguf "$codec" input.wav bass.wav \
  --backend cuda --role bass --musiccoca "$musiccoca" --prompt 'warm plucked electric bass'
```

For browser auditioning, set `MRT_MODEL=/models/bass-lora-Q8_0.gguf` when starting the container. The merged model runs through the same Offline and Realtime paths as the base.
