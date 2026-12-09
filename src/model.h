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

class Model {
public:
    Model(const std::string & path, const std::string & backend, int threads);
    ~Model();

    void begin_frame(const Conditioning & condition);
    Logits depth_logits();
    void accept_token(int32_t token);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mrt
