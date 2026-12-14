#!/usr/bin/env bash
# Fetch the VST3 SDK MRTIPlug2Demo's VST3 builds against, at a pinned tag,
# where iPlug2 looks for it. iPlug2's own download script follows master.
set -euo pipefail
TAG=v3.8.0_build_66
DEST="$(cd "$(dirname "$0")/.." && pwd)/jam/vendor/iPlug2/Dependencies/IPlug/VST3_SDK"
if [ -f "$DEST/pluginterfaces/vst/vsttypes.h" ]; then
  echo "VST3 SDK already at $DEST"
  exit 0
fi
rm -rf "$DEST"
git clone --depth 1 --branch "$TAG" https://github.com/steinbergmedia/vst3sdk.git "$DEST"
git -C "$DEST" submodule update --init --depth 1 base pluginterfaces public.sdk cmake
rm -rf "$DEST/.git" "$DEST"/*/.git "$DEST/public.sdk/samples"
