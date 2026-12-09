#pragma once

#include "model.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace mrt {

using StyleTokens = std::array<int32_t, style_levels>;
using StyleEmbedding = std::array<float, 768>;

class MusicCoCa {
public:
    explicit MusicCoCa(const std::filesystem::path & resources);
    ~MusicCoCa();

    StyleTokens from_text(const std::string & text, uint32_t seed, bool map_to_audio = true);
    StyleTokens from_audio(const std::filesystem::path & path);

    StyleEmbedding embed_text(const std::string & text, uint32_t seed, bool map_to_audio = true);
    StyleEmbedding embed_audio(const std::filesystem::path & path);
    StyleTokens tokenize(const StyleEmbedding & embedding);

    // Embeddings are unit-normalized. All-zero weights mask style conditioning.
    StyleTokens blend(const std::vector<StyleEmbedding> & embeddings, const std::vector<float> & weights);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mrt
