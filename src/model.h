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

    void begin_frame(const Conditioning & condition, FrameTiming * timing = nullptr, bool split = false);
    Logits depth_logits(FrameTiming * timing = nullptr);
    void accept_token(int32_t token);
    ModelMemory memory() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mrt
