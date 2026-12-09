#pragma once

#include <filesystem>
#include <vector>

namespace mrt {

// Reads mono or stereo RIFF/WAVE and returns interleaved 48 kHz stereo.
std::vector<float> read_wav_48k(const std::filesystem::path & path);
void write_wav_48k(const std::filesystem::path & path, const std::vector<float> & stereo,
                   bool floating_point = false);

}  // namespace mrt
