#pragma once
#include "IPlug_include_in_plug_hdr.h"
#include "SparkStream.h"
#include "TakeRecorder.h"
#if defined(MRT_JAM_EMBEDDED)
#include "ModelStore.h"
#endif

// One source builds two products. MRTIPlug2Demo connects to a darius server,
// such as gary4local's. MRTIPlug2Embedded runs MRT3 in its own process and
// downloads the models itself.
enum Params {
  kModel, kGuitarInput, kDelay, kDry, kWet, kRole, kStyleWeight,
  kInputGain = kStyleWeight + mrtjam::maxStyles, kSource,
  kStyleGuidance, kAudioGuidance, kRoleGuidance, kTemperature, kTopK,
#if defined(MRT_JAM_EMBEDDED)
  kQuant, kDevice,
#endif
  kParams
};

class MRTIPlug2Demo final : public iplug::Plugin {
public:
  explicit MRTIPlug2Demo(const iplug::InstanceInfo& info);
  void ProcessBlock(iplug::sample** inputs, iplug::sample** outputs, int frames) override;
  void OnReset() override;
  void OnIdle() override;
  bool SerializeState(iplug::IByteChunk& chunk) const override;
  int UnserializeState(const iplug::IByteChunk& chunk, int startPos) override;
  void OnRestoreState() override;
#if defined(VST3_API)
  void GetBusName(iplug::ERoute direction, int busIdx, int nBuses, WDL_String& name) const override;
#endif
private:
  void updateStyleRows(iplug::igraphics::IGraphics& graphics);
  void publishStyles();
  void rollStyle(int row);
  mrtjam::SoundControls soundControls() const;
  const std::filesystem::path localRuntime_ = runtimeDirectory();
  static std::filesystem::path runtimeDirectory();
#if defined(MRT_JAM_EMBEDDED)
  mrtjam::Quant quant() const;
  void refreshModels();
  std::filesystem::path models_;
  mrtjam::ModelDownloader downloader_;
  int64_t missing_ = 0;
  int checkedQuant_ = -1;
  std::string modelMessage_;
#endif
  const uint16_t loopbackPort_ = mrtjam::configuredLoopbackPort();
  const std::string endpoint_ = "127.0.0.1:" + std::to_string(loopbackPort_);
  mrtjam::SparkStream stream_;
  mrtjam::TakeRecorder recorder_;
  mrtjam::LivePrompts prompts_;
  std::array<bool, mrtjam::maxStyles> styleVisible_{true};
  std::array<int, mrtjam::maxStyles> diceCategory_{};
  // The weights last sent to the stream, so OnIdle can catch host changes.
  std::array<int, mrtjam::maxStyles> publishedWeights_{};
  mrtjam::Block captured_{};
  std::array<mrtjam::Block, mrtjam::slots> future_{};
  std::atomic<int> missed_{0};
  std::atomic<bool> rateOkay_{false};
  std::atomic<bool> offline_{false};
  std::atomic<float> inputPeak_{0};
  uint32_t epoch_ = 0;
  uint32_t sequence_ = 0;
  int offset_ = 0;
  bool recordingBlock_ = false;
  const mrtjam::Block* playing_ = nullptr;
};
