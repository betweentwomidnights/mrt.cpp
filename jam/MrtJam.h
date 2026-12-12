#pragma once
#include "IPlug_include_in_plug_hdr.h"
#include "SparkStream.h"
#include "TakeRecorder.h"

enum Params { kModel, kGuitarInput, kDelay, kDry, kWet, kRole, kStyleWeight, kParams = kStyleWeight + mrtjam::maxStyles };

class MrtJam final : public iplug::Plugin {
public:
  explicit MrtJam(const iplug::InstanceInfo& info);
  void ProcessBlock(iplug::sample** inputs, iplug::sample** outputs, int frames) override;
  void OnReset() override;
  void OnIdle() override;
private:
  void updateStyleRows(iplug::igraphics::IGraphics& graphics);
  void publishStyles();
  void rollStyle(int row);
  const std::filesystem::path localRuntime_ = mrtjam::localRuntimeDirectory();
  const uint16_t loopbackPort_ = mrtjam::configuredLoopbackPort();
  const std::string endpoint_ = "127.0.0.1:" + std::to_string(loopbackPort_);
  mrtjam::SparkStream stream_;
  mrtjam::TakeRecorder recorder_;
  mrtjam::LivePrompts prompts_;
  std::array<bool, mrtjam::maxStyles> styleVisible_{true};
  std::array<int, mrtjam::maxStyles> diceCategory_{};
  mrtjam::Block captured_{};
  std::array<mrtjam::Block, mrtjam::slots> future_{};
  std::atomic<int> missed_{0};
  std::atomic<bool> rateOkay_{false};
  std::atomic<float> inputPeak_{0};
  uint32_t epoch_ = 0;
  uint32_t sequence_ = 0;
  int offset_ = 0;
  bool recordingBlock_ = false;
  const mrtjam::Block* playing_ = nullptr;
};
