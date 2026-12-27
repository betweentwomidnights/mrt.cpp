# Third-party notices

- GGML is distributed under its included MIT license (`LICENSE-ggml.txt`).
- The WAV reader and resampler were adapted from `sa3.cpp`, whose MIT notice is in `vendor/sa3.LICENSE`.
- The darius server uses cpp-httplib and yyjson under their MIT licenses in `vendor/cpp-httplib/LICENSE` and `vendor/yyjson/LICENSE`.
- MusicCoCa's native runtime uses Google LiteRT 2.4.1 and SentencePiece 0.2.1. Both are distributed under the Apache License 2.0. A packaged native runtime includes the license files from the pinned source checkouts.
- Linux core packages include ICU. Its notices are in `LICENSE-ICU.txt`.
- The Windows standalone package includes the NVIDIA CUDA runtime under the accompanying NVIDIA CUDA EULA. Split packages use the shared gary4local CUDA runtime.
- Magenta RealTime model weights and MusicCoCa assets are distributed separately and are subject to their upstream model terms.
- MRTIPlug2Demo, MRTIPlug2Embedded and MRT2Keys are built with iPlug2, which includes WDL, RtAudio and RtMidi, under the licenses in `jam/vendor/iPlug2`. The app archives include iPlug2's `LICENSE-iPlug2.txt`, and the VST3s are built with the Steinberg VST3 SDK under its MIT license (`LICENSE-VST3-SDK.txt`). MRTIPlug2Embedded and MRT2Keys carry the darius runtime with that runtime's own notices.
