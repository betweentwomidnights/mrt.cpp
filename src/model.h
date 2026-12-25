#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace mrt {

constexpr int style_levels = 12;
constexpr int audio_levels = 8;
constexpr int output_levels = 12;
constexpr int codebook_size = 1024;

// MRT3's conditioning. MRT2's is GenerationCondition in generation.h.
using Conditioning = std::array<int32_t, style_levels + audio_levels + 4>;
using Tokens = std::array<int32_t, output_levels>;
using Logits = std::array<float, codebook_size>;

struct FrameTiming {
    double encoder_temporal_ms = 0;
    double encoder_ms = 0;
    double temporal_ms = 0;
    double depth_ms = 0;
    double readback_ms = 0;
};

struct ModelMemory {
    size_t weights;
    size_t kv_state;
    size_t graph_scratch;
};

class Model {
public:
    Model(const std::string & path, const std::string & backend, int threads);
    ~Model();

    // How many conditioning values each frame takes: 24 for MRT3, 144 for MRT2.
    size_t condition_size() const;

    template <size_t N>
    void begin_frame(const std::array<int32_t, N> & condition, FrameTiming * timing = nullptr, bool split = false) {
        begin_frame(condition.data(), N, timing, split);
    }
    // Throws invalid_argument if the values do not fit this checkpoint.
    void begin_frame(const int32_t * condition, size_t count, FrameTiming * timing = nullptr, bool split = false);
    Logits depth_logits(FrameTiming * timing = nullptr);
    void accept_token(int32_t token);
    // Finishes a frame whose codes are already known, without the depth steps.
    void accept_frame(const Tokens & codes);
    ModelMemory memory() const;
    // Forgets every frame so far, keeping the weights loaded.
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mrt
