#include "MrtJam.h"
#include "IPlug_include_in_plug_src.h"
#include "IControls.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

using namespace iplug;
using namespace igraphics;
using namespace mrtjam;

namespace {
enum Tags { kStatus = 1, kTransport, kRecord, kMeter };
const IColor background{255, 19, 25, 27};
const IColor panel{255, 31, 40, 43};
const IColor textColor{255, 237, 243, 238};
const IColor muted{255, 167, 187, 180};
const IColor green{255, 169, 237, 173};
using Text = ITextControl;
}

MrtJam::MrtJam(const InstanceInfo& info) : Plugin(info, MakeConfig(kParams, 1)) {
  GetParam(kModel)->InitEnum("Checkpoint", 0, {"MRT3 base", "DnB LoRA 10%", "DnB LoRA full"});
  GetParam(kGuitarInput)->InitEnum("Input", 1, {"Input 1", "Input 2", "Stereo"});
  GetParam(kDelay)->InitEnum("Playout", 0, {"0 ms", "40 ms"});
  GetParam(kDry)->InitDouble("Dry", 0., 0., 100., 1., "%");
  GetParam(kWet)->InitDouble("Wet", 70., 0., 100., 1., "%");

  mMakeGraphicsFunc = [this] { return MakeGraphics(*this, PLUG_WIDTH, PLUG_HEIGHT, PLUG_FPS, GetScaleForScreen(PLUG_WIDTH, PLUG_HEIGHT)); };
  mLayoutFunc = [this](IGraphics* g) {
    g->LoadFont("Roboto-Regular", ROBOTO_FN);
    g->AttachPanelBackground(background);
    const auto title = IText(30, textColor, "Roboto-Regular", EAlign::Near);
    const auto label = IText(14, muted, "Roboto-Regular", EAlign::Near);
    const auto display = IText(15, textColor, "Roboto-Regular", EAlign::Near);
    const auto style = DEFAULT_STYLE.WithColor(kBG, panel).WithColor(kFG, green).WithColor(kFR, textColor)
        .WithLabelText(DEFAULT_LABEL_TEXT.WithFGColor(textColor));
    const auto sliderStyle = style.WithValueText(DEFAULT_VALUE_TEXT.WithFGColor(muted));
    const auto buttonStyle = style.WithLabelText(DEFAULT_LABEL_TEXT.WithFGColor(background));
    g->AttachControl(new Text(IRECT(24, 16, 540, 55), "MRT3 Jam", title));
    g->AttachControl(new Text(IRECT(24, 59, 545, 87), "", display), kStatus);
    g->AttachControl(new Text(IRECT(24, 94, 545, 117), "", label), kMeter);
    g->AttachControl(new IVSwitchControl(IRECT(24, 129, 204, 183), kModel, "Checkpoint", style));
    g->AttachControl(new IVSwitchControl(IRECT(214, 129, 390, 183), kGuitarInput, "Guitar input", style));
    g->AttachControl(new IVSwitchControl(IRECT(400, 129, 546, 183), kDelay, "Extra delay", style));
    g->AttachControl(new IVSliderControl(IRECT(24, 193, 273, 247), kDry, "Dry", sliderStyle, false, EDirection::Horizontal));
    g->AttachControl(new IVSliderControl(IRECT(292, 193, 546, 247), kWet, "Accompaniment", sliderStyle, false, EDirection::Horizontal));
    g->AttachControl(new IVButtonControl(IRECT(24, 259, 273, 309), [this](IControl*) {
      const auto state = stream_.phase();
      if (state == Phase::live || state == Phase::connecting || state == Phase::reconnecting) {
        recorder_.finish();
        stream_.stop();
      } else if (rateOkay_ && stream_.start({GetParam(kModel)->Int()})) {
        missed_ = 0;
      }
    }, "Start", buttonStyle), kTransport);
    g->AttachControl(new IVButtonControl(IRECT(292, 259, 546, 309), [this](IControl*) {
      if (recorder_.phase() == TakePhase::recording) recorder_.finish();
      else if (stream_.phase() == Phase::live) recorder_.start();
    }, "Record", buttonStyle), kRecord);
    g->AttachControl(new Text(IRECT(24, 316, 546, 338), "Audio devices in File > Preferences. Takes in Music/MRT3 Jam.", label));
  };
}

void MrtJam::OnReset() {
  recorder_.finish();
  stream_.stop();
  rateOkay_ = std::abs(GetSampleRate() - sampleRate) < 1.;
}

void MrtJam::OnIdle() {
  auto* g = GetUI();
  if (!g) return;
  const auto phase = stream_.phase();
  const char* status = "Spark at localhost:8765";
  const char* button = "Start";
  if (!rateOkay_) status = "Select 48 kHz in File > Preferences";
  if (phase == Phase::connecting) { status = "Warming up on Spark..."; button = "Cancel"; }
  if (phase == Phase::live) { status = "Live on Spark"; button = "Stop"; }
  if (phase == Phase::reconnecting) { status = "Reconnecting to Spark..."; button = "Stop"; }
  if (phase == Phase::closing) status = "Disconnecting...";
  const auto take = recorder_.phase();
  const auto error = take == TakePhase::failed ? recorder_.error() :
                     phase == Phase::failed ? stream_.message() : std::string{};
  static_cast<Text*>(g->GetControlWithTag(kStatus))->SetStr(error.empty() ? status : error.c_str());
  char meters[112];
  std::snprintf(meters, sizeof(meters), "Input %.0f%%     Spark %.1f ms     Missed output blocks %d",
                inputPeak_.load() * 100, stream_.roundTripTenths() / 10., missed_.load());
  static_cast<Text*>(g->GetControlWithTag(kMeter))->SetStr(meters);
  static_cast<IVButtonControl*>(g->GetControlWithTag(kTransport))->SetLabelStr(button);
  g->GetControlWithTag(kTransport)->SetDisabled(!rateOkay_ || phase == Phase::closing);
  const char* recordLabel = "Record";
  if (take == TakePhase::recording) recordLabel = "Finish take";
  if (take == TakePhase::saving) recordLabel = "Saving take...";
  static_cast<IVButtonControl*>(g->GetControlWithTag(kRecord))->SetLabelStr(recordLabel);
  g->GetControlWithTag(kRecord)->SetDisabled(take == TakePhase::saving ||
      (take != TakePhase::recording && phase != Phase::live));
}

void MrtJam::ProcessBlock(sample** inputs, sample** outputs, int frames) {
  const auto epoch = stream_.epoch();
  Block received;
  while (stream_.popPlayback(received)) {
    if (epoch && received.epoch == epoch)
      future_[received.sequence % slots] = received;
  }
  const int source = GetParam(kGuitarInput)->Int();
  const auto dry = GetParam(kDry)->Value() / 100.;
  const auto wet = GetParam(kWet)->Value() / 100.;
  const unsigned delay = GetParam(kDelay)->Int();
  const auto lead = stream_.lead();
  float peak = inputPeak_.load() * 0.97f;
  for (int i = 0; i < frames; ++i) {
    sample left = inputs[0][i];
    sample right = inputs[1][i];
    if (source == 0) right = left;
    if (source == 1) left = right;
    peak = std::max(peak, static_cast<float>(std::max(std::abs(left), std::abs(right))));
    if (offset_ == 0) {
      if (epoch != epoch_) {
        epoch_ = epoch;
        sequence_ = 0;
      }
      recordingBlock_ = recorder_.phase() == TakePhase::recording;
      playing_ = nullptr;
      if (epoch_ && sequence_ >= delay) {
        const auto target = sequence_ - delay;
        const auto& candidate = future_[target % slots];
        if (candidate.epoch == epoch && candidate.sequence == target) playing_ = &candidate;
        else if (target >= lead) ++missed_;
      }
    }
    const int at = 2 * offset_;
    const double wetLeft = playing_ ? playing_->pcm[at] / 32768. : 0.;
    const double wetRight = playing_ ? playing_->pcm[at + 1] / 32768. : 0.;
    outputs[0][i] = std::clamp(dry * left + wet * wetLeft, -1., 1.);
    outputs[1][i] = std::clamp(dry * right + wet * wetRight, -1., 1.);
    if (epoch_ || recordingBlock_) {
      captured_.pcm[at] = static_cast<int16_t>(32767. * std::clamp<double>(left, -1., 1.));
      captured_.pcm[at + 1] = static_cast<int16_t>(32767. * std::clamp<double>(right, -1., 1.));
    }
    if (++offset_ == framesPerPacket) {
      if (recordingBlock_) {
        // Match the guitar's timeline and give accompaniment the duration of this block to arrive.
        const auto& aligned = future_[sequence_ % slots];
        const bool matched = epoch_ && aligned.epoch == epoch_ && aligned.sequence == sequence_;
        recorder_.append(captured_.pcm, matched ? &aligned.pcm : nullptr);
      }
      if (epoch_ && epoch_ == epoch) {
        captured_.epoch = epoch_;
        captured_.sequence = sequence_++;
        stream_.pushCapture(captured_);
      }
      offset_ = 0;
    }
  }
  inputPeak_ = peak;
}
