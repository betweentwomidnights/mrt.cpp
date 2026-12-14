# Offline accompaniment for darius

Start with a single MRT3 stream conditioned on the guitar and a target role. Use `bass+drums+other` for one full-band accompaniment and blend prompts such as `liquid drum and bass` and `muted trumpet`. The existing Jam app can continue to use the same server for live accompaniment.

## Priming contract

Priming is optional. For DAW audio that starts on a downbeat, pass its BPM, the number of beats per bar at that tempo, and the requested number of prime bars. The renderer counts complete bars at the source sample rate, replays the selected bars once, then restarts at the beginning of the take. It keeps model and codec state continuously across that join. The response trims the lead-in after applying the model's accompaniment alignment, so it starts at the original timeline position and has exactly the same sample count as the normalized input. Partial final bars remain in the result. If the input cannot supply the requested prefix, the renderer uses the complete bars that fit. With no BPM, leave priming off.

```json
{
  "type": "start",
  "model": "base",
  "role": "bass+drums+other",
  "prompts": ["liquid drum and bass", "muted trumpet"],
  "mix": 0.35,
  "priming": {"bpm": 84, "bars": 2, "beatsPerBar": 4}
}
```

Send the percent-encoded JSON in `X-MRT-Settings` and the WAV as the body of `POST /render`. Use stereo 48 kHz PCM16 for the Spark development bridge. The native darius server also accepts other supported sample rates and mono. Omit `priming` or set `bars` to `0` for a baseline. The CLI exposes `--prime-bpm`, `--prime-bars`, and `--beats-per-bar` on `mrt-generate --wav`. No tempo is assumed for standalone files.

## Sound controls

The native server also reads optional sampling and guidance settings. Leaving them out gives the same result as earlier releases.

| Key | Default | Range | Effect |
|---|---|---|---|
| `seed` | 0 | 0 to 4294967295 | The same seed and settings repeat a render exactly. The response echoes it in `X-MRT-Seed`. |
| `temperature` | 1 | 0 to 10 | Lower is steadier and more repetitive. 0 always picks the most likely token. |
| `topK` | 30 | 1 to 1024 | How many candidates each step chooses from. |
| `styleGuidance` | 1.4 | -1 to 4, steps of 0.2 | How firmly MRT3 follows the style prompts. |
| `audioGuidance` | 0.6 | 0 to 2, steps of 0.1 | How closely MRT3 follows the input audio. |
| `roleGuidance` | 3.6 | -1 to 4, steps of 0.2 | How strictly MRT3 keeps to the role. |

MRT3 was trained across these guidance ranges, and each value rounds to the nearest step. The server rejects values outside them. The seed also seeds MusicCoCa's text mapper, so it changes how prompts are encoded as well as how tokens are sampled.

## Eight bars at 84 BPM

All three Spark comparisons returned 1,097,143 samples per channel. Two bars prepended 274,286 samples and four bars prepended 548,571. Both primed versions had accompaniment in the opening 320 ms, which was silent in the zero-bar version because of the normal model advance. Priming remains opt-in while the musical results are compared.

The RTX 5070 Laptop GPU completed the same two-bar test with native MusicCoCa text prompts in 26.39 s at Q8_0 and 19.35 s at Q4_K_M. Sampled total GPU memory peaked at 4,488 MiB and 3,607 MiB respectively. These numbers are from one run per encoding on an 8,151 MiB laptop GPU, with the same codec, prompt blend, and audio. The native server separately verified the original 44.1 kHz take through `POST /render`, then served the existing Jam streaming client.

## Integration order

1. Verify the zero, two, and four bar renders from the 84 BPM guitar take. Measure native CUDA memory and wall time on the 8 GB laptop for Q8_0 and Q4_K_M before selecting a model profile or priming default.
2. Exercise the [native darius runtime](C_ABI_V1.md) through the CLI, the offline C ABI, and the Jam protocol. Use the Jam transport boundary for a future local streaming ABI client.
3. Validate core and backend release archives, `--props`, `/health`, checksums, and clean-machine startup against the gary4local native runtime contract. Wire the packaged darius service into the installer and exercise both clients before retiring the development browser page.
