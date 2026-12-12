#pragma once

#include "model.h"
#include "priming.h"

#include <iosfwd>
#include <functional>
#include <random>
#include <vector>

namespace mrt {

constexpr std::size_t accompaniment_advance_frames = 8;

struct Sampling {
    float temperature = 1;
    int top_k = 30;
    uint32_t seed = 0;
    bool split_encoder = false;
};

Tokens generate_frame(Model & model, const Conditioning & condition, const Sampling & sampling,
                      std::mt19937 & rng, const Tokens * forced = nullptr,
                      std::ostream * logits_out = nullptr, FrameTiming * timing = nullptr);

struct OfflineRender {
    std::string model_path;
    std::string codec_path;
    std::string backend = "cpu";
    int threads = 8;
    Sampling sampling;
    Priming priming;
    bool raw_timing = false;
};

struct OfflineResult {
    std::vector<float> stereo;
    std::size_t primed_samples_per_channel = 0;
    std::size_t model_frames = 0;
    double encode_seconds = 0;
    double generation_seconds = 0;
    double decode_seconds = 0;
};

enum class RenderStage { encode, generate, decode };
using RenderProgress = std::function<void(RenderStage, std::size_t, std::size_t)>;

// The caller supplies normalized 48 kHz interleaved stereo PCM and initial style/role conditioning.
OfflineResult render_offline(const OfflineRender & settings, std::vector<float> stereo, Conditioning condition,
                             const RenderProgress & progress = {});

}  // namespace mrt
