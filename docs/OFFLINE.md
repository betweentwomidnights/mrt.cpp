# Offline rendering for darius

`POST /render` accompanies a recording with MRT3, described first. [`POST /generate`](#generate-with-mrt2) plays MRT2 from MIDI notes, a style, or the end of a recording.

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

## Generate with MRT2

`POST /generate` takes a JSON object and returns stereo 48 kHz PCM16. Notes are in beats, as a DAW keeps them, so they need no conversion to seconds.

```json
{
  "bpm": 84,
  "bars": 8,
  "notes": [{"beat": 0, "beats": 4, "pitch": 60}, {"beat": 4, "beats": 4, "pitch": 63}],
  "styles": [{"text": "neo-soul band with Rhodes, bass and drums", "weight": 1}],
  "drums": "on",
  "pulse": 1,
  "countIn": 4,
  "seed": 1
}
```

| Key | Default | Effect |
|---|---|---|
| `model` | the first in `/health`'s `generateModels` | `mrt2-base` or `mrt2-small` |
| `styles` | none | Up to four prompts with weights from 0 to 1, which [can change over the render](#change-styles-over-time). `prompts` and `mix` work as they do for `/render`. |
| `notes` | none | `beat` counts from 0, `beats` is the length and `pitch` is 0 to 127. Without notes, MRT2 chooses what to play. |
| `bpm`, `beatsPerBar` | none, 4 | Notes, `bars` and the count-in need `bpm`, from 30 to 300. |
| `bars` or `seconds` | to the end of the last note's bar | Length. `MRT_MAX_SECONDS` limits it. |
| `pulse` | 0 | Strikes held notes again on every multiple of this many beats. |
| `countIn` | 0 | Bars of drums, up to 8, that MRT2 hears first. They are not in the result. |
| `audio_data` | none | A WAV in base64 to continue from, instead of a count-in. MRT2 hears its last 30 seconds. |
| `drums` | `auto` | `on`, `off`, or `auto` for MRT2 to decide. |
| `notesOnly` | true | Silences every pitch that is not in `notes`. With false, MRT2 adds its own. |
| `strike` | true | Strikes each note where it starts. With false, MRT2 phrases the held notes itself. |
| `seed` | 0 | The same seed and settings repeat a render exactly. |
| `temperature`, `topK` | 1.3, 40 | As for `/render`. |
| `styleGuidance`, `noteGuidance`, `drumGuidance` | 3, 5, 1 | How firmly MRT2 follows each, from -1 to 7. Lower note guidance leaves out some of the notes. |

The result has exactly the length asked for, and its first beat is its first sample. MRT2 works in 40 ms frames, so a note can sound up to about 20 ms before or after its place.

A continuation holds only the new audio, and beat 0 is where the recording ends. End the recording on a bar line, and give its tempo as `bpm` if you send notes. MRT2 plays about as loud as what it heard, and the result is only turned down to keep it from clipping. The two waveforms do not meet sample for sample, so crossfade them if you join them.

A request the server cannot render returns 400 with the reason. `/generate` shares the single inference reservation and `/health`'s `progress` with `/render`.

### Keep the tempo of the notes

MRT2 has no tempo input. For MIDI with drums or a groove, send `"pulse": 1` and `"countIn": 4`. In a test with one chord held per bar at 84, 110 and 140 BPM, 16 seconds and two seeds each on base Q8_0, these renders repeated within 1 BPM of the tempo asked for:

| Settings | Renders at the tempo |
|---|---:|
| Neither | 0 of 6 |
| `pulse` only | 4 of 6 |
| `countIn` only | 4 of 6, none at 84 BPM |
| Both | 6 of 6 |

The pulse strikes held chords again, so leave it out for pads that should ring. A continuation takes its tempo from the recording. Sparse single notes, such as a slow solo piano line, can come out very quiet.

### Change styles over time

Give a style's `weight` as a curve, a list of `[beat, weight]` points in order. This fades from one style to another over bars 5 to 8:

```json
{
  "styles": [
    {"text": "felt piano", "weight": [[16, 1], [32, 0]]},
    {"text": "disco funk", "weight": [[16, 0], [32, 1]]}
  ]
}
```

A curve is straight between its points and flat before the first and after the last. Two points on one beat are a jump. Weights are relative, so a style that fades alone changes nothing until it reaches 0. Where every weight is 0, MRT2 has no style to follow and plays what it likes.

Curves need `bpm`, and work the same with notes, a count-in or audio to continue from. `/health` has `"styleCurves": true` in versions that take them. Older ones reject the request.

## Notes from a recording

`POST /transcribe` turns a recording into notes for `/generate`. MRT2 mostly ignores the harmony of audio it continues from, but follows notes closely, so this is the way to have it play along with a recording.

It runs `yue2-transcribe` from [yue2.cpp](https://github.com/betweentwomidnights/yue2.cpp) with the SheetSage2 model, neither of which darius includes. Set `MRT_TRANSCRIBER` to the program and `MRT_TRANSCRIPTION_MODEL` to the GGUF. darius looks for them on each request, so they can be added while it runs, and `/health` has `"transcribes": true` when both are there. No yuey server is needed.

Send `audio_data`, a WAV in base64, and its `bpm`. The reply has the notes in beats at that tempo:

```json
{
  "seconds": 32.0,
  "bpm": 120.0,
  "melody": [{"beat": 0.5, "beats": 0.5, "pitch": 75}],
  "chords": [{"beat": 0.0, "beats": 4.0, "pitch": 36}]
}
```

Join the two lists, or pick one, for `notes`. The melody is one line, sung or played. Chords are voiced from their names over a bass note, not as the recording voiced them, and struck again in every bar. Drums and other parts are not transcribed. Notes snap to a quarter of a beat where they were heard, so a wrong guess at the tempo by SheetSage2 does not move them.

`/transcribe` shares the inference reservation and the `MRT_MAX_SECONDS` limit, but reports no `progress`. With `MRT_BACKEND=cpu` the transcriber uses the CPU too. Otherwise it picks its own device.

## Eight bars at 84 BPM

All three Spark comparisons returned 1,097,143 samples per channel. Two bars prepended 274,286 samples and four bars prepended 548,571. Both primed versions had accompaniment in the opening 320 ms, which was silent in the zero-bar version because of the normal model advance. Priming remains opt-in while the musical results are compared.

The RTX 5070 Laptop GPU completed the same two-bar test with native MusicCoCa text prompts in 26.39 s at Q8_0 and 19.35 s at Q4_K_M. Sampled total GPU memory peaked at 4,488 MiB and 3,607 MiB respectively. These numbers are from one run per encoding on an 8,151 MiB laptop GPU, with the same codec, prompt blend, and audio. The native server separately verified the original 44.1 kHz take through `POST /render`, then served the existing Jam streaming client.

## Integration order

1. Verify the zero, two, and four bar renders from the 84 BPM guitar take. Measure native CUDA memory and wall time on the 8 GB laptop for Q8_0 and Q4_K_M before selecting a model profile or priming default.
2. Exercise the [native darius runtime](C_ABI_V1.md) through the CLI, the offline C ABI, and the Jam protocol. Use the Jam transport boundary for a future local streaming ABI client.
3. Validate core and backend release archives, `--props`, `/health`, checksums, and clean-machine startup against the gary4local native runtime contract. Wire the packaged darius service into the installer and exercise both clients before retiring the development browser page.
