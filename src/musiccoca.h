#pragma once

#include "model.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace mrt {

using StyleTokens = std::array<int32_t, style_levels>;

class MusicCoCa {
public:
    explicit MusicCoCa(const std::filesystem::path & resources);
    ~MusicCoCa();

    StyleTokens from_text(const std::string & text, uint32_t seed, bool map_to_audio = true);
    StyleTokens from_audio(const std::filesystem::path & path);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mrt
