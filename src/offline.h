#pragma once

#include "model.h"
#include "priming.h"

#include <iosfwd>
#include <functional>
#include <random>
#include <vector>

namespace mrt {

constexpr std::size_t accompaniment_advance_frames = 8;

// MRT3 was trained with three guidance strengths as conditioning bins. Style
// and role bins are -1 + 0.2 * bin, and audio bins are 0.1 * bin.
struct Guidance {
    int style = 12;
    int audio = 6;
    int role = 23;
};
constexpr int max_style_guidance_bin = 25;
constexpr int max_audio_guidance_bin = 20;
constexpr int max_role_guidance_bin = 25;

// The nearest bin to a guidance strength. Throws outside the trained range.
int guidance_bin(float value, float origin, float step, int max, const char * name);

// The nearest bins to strengths in the model's units. Throws outside the trained range.
Guidance guidance_bins(float style, float audio, float role);

// Style codes, masked input audio, a role and guidance for one accompaniment frame.
Conditioning accompaniment_condition(int role, const std::array<int32_t, style_levels> & style, Guidance guidance = {});

struct Sampling {
    float temperature = 1;
    int top_k = 30;
    uint32_t seed = 0;
    bool split_encoder = false;
};

Tokens generate_frame(Model & model, const int32_t * condition, std::size_t condition_size, const Sampling & sampling,
                      std::mt19937 & rng, const Tokens * forced = nullptr,
                      std::ostream * logits_out = nullptr, FrameTiming * timing = nullptr);

template <std::size_t N>
Tokens generate_frame(Model & model, const std::array<int32_t, N> & condition, const Sampling & sampling,
                      std::mt19937 & rng) {
    return generate_frame(model, condition.data(), N, sampling, rng);
}

// Accompaniment needs MRT3's audio input. Throws for an MRT2 checkpoint.
void check_accompaniment_model(const Model & model);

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
