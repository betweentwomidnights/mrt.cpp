#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mrt {

constexpr int codec_sample_rate = 48000;
constexpr int codec_frame_samples = 1920;
constexpr int codec_max_levels = 64;
constexpr int codec_book_size = 1024;

class SpectroStream {
public:
    SpectroStream(const std::string & path, const std::string & backend, int threads);
    ~SpectroStream();

    // Stereo samples are interleaved as [sample, channel]. Codes are
    // interleaved as [frame, level], with values in the per-level codebook.
    std::vector<int32_t> encode(const std::vector<float> & stereo, int levels);
    std::vector<float> decode(const std::vector<int32_t> & codes, int levels);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mrt
