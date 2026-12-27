#pragma once
#include "IPlug_include_in_plug_hdr.h"
#include "KeysEngine.h"
#include "ModelStore.h"
#include "Presets.h"
#include "TakeRecorder.h"

// Hosts list the parameters in this order, which follows the window.
enum Params {
  kNotes, kAttack, kDrums, kPulse, kTempo,
  kStyleGuidance, kNoteGuidance, kDrumGuidance, kTemperature, kTopK, kVolume, kBuffer,
  kStyleWeight, kStyleWeightEnd = kStyleWeight + mrtjam::maxStyles - 1,
  kModel, kDevice,
  kParams
};

namespace iplug::igraphics { class IPopupMenu; }

// An instrument that plays MRT2 from MIDI notes, in its own process.
class MRT2Keys final : public iplug::Plugin {
public:
  explicit MRT2Keys(const iplug::InstanceInfo& info);
  void ProcessBlock(iplug::sample** inputs, iplug::sample** outputs, int frames) override;
  void ProcessMidiMsg(const iplug::IMidiMsg& msg) override;
  void OnReset() override;
  void OnIdle() override;
  bool SerializeState(iplug::IByteChunk& chunk) const override;
  int UnserializeState(const iplug::IByteChunk& chunk, int startPos) override;
  void OnRestoreState() override;
private:
  void layout(iplug::igraphics::IGraphics& graphics);
  void updateStyleRows(iplug::igraphics::IGraphics& graphics);
  void publishStyles();
  void rollStyle(int row);
  mrtjam::KeysControls controls() const;
  double tempo() const;
  void toggleTransport();
  void continueFromClip();

  // The MRT2 files live in one folder, which the app and plug-in share. A file
  // already there is used as it is, so only the ones that aren't are downloaded.
  void findModels();
  void chooseModels();
  std::filesystem::path models_;
  std::string modelError_;
  mrtjam::ModelDownloader downloader_;
  std::vector<mrtjam::ModelFile> missing_;
  int checkedModel_ = -1;

  // A preset holds what MRT2 plays: the prompts, the note settings and the sound.
  mrtjam::Preset currentPreset() const;
  void applyPreset(const mrtjam::Preset& preset);
  void loadPreset(const std::filesystem::path& path);
  void fillPresetMenu(iplug::igraphics::IPopupMenu& menu);
  void choosePresetMenuItem(int item);
  void savePreset();
  void updatePresetLabel();
  std::string presetName_, presetBaseline_;
  std::vector<std::filesystem::path> presetMenuFiles_;

  mrtjam::KeysEngine engine_;
  mrtjam::TakeRecorder recorder_;
  mrtjam::LivePrompts prompts_;
  std::array<bool, mrtjam::maxStyles> styleVisible_{true};
  std::array<int, mrtjam::maxStyles> diceCategory_{};
  std::array<int, mrtjam::maxStyles> publishedWeights_{};
  mrtjam::KeysControls publishedControls_;
  std::string notice_; // the last action that failed, shown until the next one

  std::atomic<bool> rateOkay_{false};
  std::atomic<double> hostTempo_{120};
  std::atomic<float> outputPeak_{0};
  // Audio thread.
  double beat_ = 0; // runs on while the transport is stopped
  mrtjam::StereoPacket take_{};
  int taken_ = 0;
};
