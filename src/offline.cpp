#include "offline.h"

#include "cli.h"
#include "profile.h"
#include "spectrostream.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <string>

namespace mrt {
namespace {
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

int sample(const Logits & logits, float temperature, int top_k, std::mt19937 & rng) {
    if (temperature == 0 || top_k == 1) {
        return std::max_element(logits.begin(), logits.end()) - logits.begin();
    }
    std::array<int, codebook_size> order{};
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    std::array<double, codebook_size> weights{};
    for (int i = 0; i < top_k; ++i) {
        weights[i] = std::exp((static_cast<double>(logits[order[i]]) - logits[order[0]]) / temperature);
    }
    std::discrete_distribution<int> draw(weights.begin(), weights.begin() + top_k);
    return order[draw(rng)];
}

}  // namespace

int guidance_bin(float value, float origin, float step, int max, const char * name) {
    const auto bin = std::isfinite(value) ? std::lround((value - origin) / step) : -1L;
    if (bin < 0 || bin > max) {
        throw std::invalid_argument(std::string(name) + " guidance is outside the range the model was trained on");
    }
    return static_cast<int>(bin);
}

Guidance guidance_bins(float style, float audio, float role) {
    return {guidance_bin(style, -1, 0.2f, max_style_guidance_bin, "style"),
            guidance_bin(audio, 0, 0.1f, max_audio_guidance_bin, "audio"),
            guidance_bin(role, -1, 0.2f, max_role_guidance_bin, "role")};
}

Conditioning accompaniment_condition(int role, const std::array<int32_t, style_levels> & style, Guidance guidance) {
    Conditioning condition{};
    std::copy(style.begin(), style.end(), condition.begin());
    constexpr auto control = style_levels + audio_levels;
    condition[control] = role;
    condition[control + 1] = guidance.style;
    condition[control + 2] = guidance.audio;
    condition[control + 3] = guidance.role;
    return condition;
}

void check_accompaniment_model(const Model & model) {
    if (model.condition_size() != Conditioning{}.size()) {
        throw std::invalid_argument("accompanying input audio needs an MRT3 checkpoint");
    }
}

Tokens generate_frame(Model & model, const int32_t * condition, std::size_t condition_size,
                           const Sampling & args, std::mt19937 & rng,
                           const Tokens * forced, std::ostream * logits_out,
                           FrameTiming * timing) {
    ProfileRange profile("mrt.frame");
    model.begin_frame(condition, condition_size, timing, args.split_encoder);
    Tokens tokens{};
    for (int level = 0; level < output_levels; ++level) {
        auto logits = model.depth_logits(timing);
        ProfileRange sample_profile("mrt.sample");
        if (!std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("non-finite logits");
        }
        if (logits_out && !logits_out->write(reinterpret_cast<const char *>(logits.data()), sizeof(logits))) {
            throw std::runtime_error("could not write logits");
        }
        const int override_token = forced ? (*forced)[level] : -1;
        tokens[level] = override_token < 0 ? sample(logits, args.temperature, args.top_k, rng)
                                           : override_token;
        model.accept_token(tokens[level]);
    }
    return tokens;
}

OfflineResult render_offline(const OfflineRender & settings, std::vector<float> stereo, Conditioning condition,
                             const RenderProgress & progress) {
    if (stereo.empty() || stereo.size() % 2 != 0) throw std::invalid_argument("expected 48 kHz stereo PCM");
    if (settings.raw_timing && settings.priming.bars) throw std::invalid_argument("priming requires aligned output");
    if (settings.threads <= 0 || !std::isfinite(settings.sampling.temperature) || settings.sampling.temperature < 0 ||
        settings.sampling.top_k < 1 || settings.sampling.top_k > codebook_size) {
        throw std::invalid_argument("invalid render sampling parameters");
    }
    default_codec_precision(settings.backend);
    OfflineResult result;
    const auto original_size = stereo.size();
    result.primed_samples_per_channel = prime_frames(original_size / 2, codec_sample_rate, settings.priming);
    const auto prefix = result.primed_samples_per_channel * 2;
    if (prefix) {
        stereo.resize(original_size + prefix);
        std::move_backward(stereo.begin(), stereo.begin() + original_size, stereo.end());
        std::copy_n(stereo.begin() + prefix, prefix, stereo.begin());
    }

    const auto encode_start = Clock::now();
    if (progress) progress(RenderStage::encode, 0, 1);
    SpectroStream codec(settings.codec_path, settings.backend, settings.threads);
    const auto encoded = codec.encode(stereo, audio_levels);
    result.model_frames = encoded.size() / audio_levels;
    result.encode_seconds = seconds_since(encode_start);
    if (progress) progress(RenderStage::encode, 1, 1);

    std::vector<int32_t> generated;
    generated.reserve(result.model_frames * output_levels);
    {
        std::mt19937 rng(settings.sampling.seed);
        if (progress) progress(RenderStage::generate, 0, result.model_frames);
        Model model(settings.model_path, settings.backend, settings.threads);
        check_accompaniment_model(model);
        const auto start = Clock::now();
        for (size_t frame = 0; frame < result.model_frames; ++frame) {
            std::copy_n(encoded.data() + frame * audio_levels, audio_levels, condition.begin() + style_levels);
            const auto codes = generate_frame(model, condition, settings.sampling, rng);
            generated.insert(generated.end(), codes.begin(), codes.end());
            if (progress) progress(RenderStage::generate, frame + 1, result.model_frames);
        }
        result.generation_seconds = seconds_since(start);
    }

    const auto decode_start = Clock::now();
    if (progress) progress(RenderStage::decode, 0, 1);
    const auto decoded = codec.decode(generated, output_levels);
    constexpr auto anticipation = accompaniment_advance_frames * codec_frame_samples * 2;
    const auto shift = settings.raw_timing ? 0 : std::min(anticipation, stereo.size());
    result.stereo.resize(original_size);
    for (size_t i = shift > prefix ? shift - prefix : 0; i < result.stereo.size(); ++i) {
        result.stereo[i] = 0.5f * decoded[prefix + i - shift];
    }
    result.decode_seconds = seconds_since(decode_start);
    if (progress) progress(RenderStage::decode, 1, 1);
    return result;
}

}  // namespace mrt
