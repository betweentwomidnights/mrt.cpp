# Offline accompaniment for Darius

Start with a single MRT3 stream conditioned on the guitar and a target role. Use `bass+drums+other` for one full-band accompaniment and blend prompts such as `liquid drum and bass` and `muted trumpet`. The existing Jam app can continue to use the same server for live accompaniment.

## Priming contract

Priming is optional. For DAW audio that starts on a downbeat, pass its BPM, the number of beats per bar at that tempo, and the requested number of prime bars. The renderer replays the first complete bars once, then restarts at the beginning of the take. It keeps model and codec state continuously across that join. The response trims the lead-in after applying the model's accompaniment alignment, so it starts at the original timeline position and has exactly the same sample count as the normalized input. Partial final bars remain in the result. If the input cannot supply the requested prefix, use the complete bars that fit. With no BPM or no complete bar, users can render with priming off.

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

Send the percent-encoded JSON in `X-MRT-Settings` and the stereo 48 kHz PCM16 WAV as the body of `POST /render`. Omit `priming` or set `bars` to `0` for a baseline. The CLI exposes `--prime-bpm`, `--prime-bars`, and `--beats-per-bar` on `mrt-generate --wav`. No tempo is assumed for standalone files.

## Integration order

1. Verify the zero, two, and four bar renders from the 84 BPM guitar take. Measure native CUDA memory and wall time on the 8 GB laptop for Q8_0 and Q4_K_M before selecting a model profile or priming default.
2. Move model loading, rendering, and input/output alignment behind one reusable native library. Use the sibling SA3 and Yuey size-tagged V1 function table, explicit defaults and library-owned results. Route the CLI and Darius offline server through that library. Keep the existing Jam protocol available from the server and use the Jam transport boundary for a future local ABI client.
3. Validate core and backend release archives, `--props`, `/health`, checksums, and clean-machine startup against the gary4local native runtime contract. Wire the packaged Darius service into the installer and exercise both clients before retiring the development browser page.
