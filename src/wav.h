#pragma once

#include <filesystem>
#include <string_view>
#include <vector>

namespace mrt {

// Reads mono or stereo RIFF/WAVE and returns interleaved stereo.
std::vector<float> read_wav_stereo(const std::filesystem::path & path, int sample_rate);
std::vector<float> read_wav_48k(const std::filesystem::path & path);
std::vector<float> decode_wav_stereo(std::string_view bytes, int sample_rate);
std::vector<float> resample_interleaved_stereo(std::vector<float> stereo, int rate, int target_rate);
std::string encode_wav_48k(const float * stereo, std::size_t count);
void write_wav_48k(const std::filesystem::path & path, const std::vector<float> & stereo,
                   bool floating_point = false);

}  // namespace mrt
