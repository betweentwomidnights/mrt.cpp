#include "cli.h"
#include "musiccoca.h"

#include <chrono>
#include <iostream>

namespace {

void usage(std::ostream & out) {
    out << "Usage: mrt-musiccoca RESOURCES --text PROMPT [--text PROMPT ...] [--seed N] [--no-mapper]\n"
        << "       mrt-musiccoca RESOURCES --audio INPUT.wav\n"
        << "Writes one row of 12 MusicCoCa style codes.\n";
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        usage(std::cout);
        return 0;
    }
    if (argc < 4) {
        usage(std::cerr);
        return 2;
    }

    try {
        const std::string mode = argv[2];
        uint32_t seed = 0;
        bool mapper = true;
        std::vector<std::string> texts;
        if (mode == "--text") {
            texts.emplace_back(argv[3]);
            for (int i = 4; i < argc; ++i) {
                const std::string flag = argv[i];
                if (flag == "--no-mapper") {
                    mapper = false;
                } else if (flag == "--seed" && i + 1 < argc) {
                    seed = mrt::number<uint32_t>(argv[++i]);
                } else if (flag == "--text" && i + 1 < argc) {
                    texts.emplace_back(argv[++i]);
                } else {
                    throw std::runtime_error("invalid MusicCoCa option: " + flag);
                }
            }
        } else if (mode != "--audio" || argc != 4) {
            throw std::runtime_error("expected --text PROMPT or --audio INPUT.wav");
        }

        const auto start = std::chrono::steady_clock::now();
        mrt::MusicCoCa model(argv[1]);
        mrt::StyleTokens tokens;
        if (texts.size() == 1) {
            tokens = model.from_text(texts.front(), seed, mapper);
        } else if (mode == "--text") {
            std::vector<mrt::StyleEmbedding> embeddings;
            for (const auto & text : texts) embeddings.push_back(model.embed_text(text, seed, mapper));
            tokens = model.blend(embeddings, std::vector<float>(embeddings.size(), 1.f));
        } else {
            tokens = model.from_audio(argv[3]);
        }
        for (size_t i = 0; i < tokens.size(); ++i) {
            std::cout << tokens[i] << (i + 1 == tokens.size() ? '\n' : ' ');
        }
        if (!std::cout) {
            throw std::runtime_error("could not write MusicCoCa codes");
        }
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cerr << "MusicCoCa load and inference: " << seconds << " s\n";
    } catch (const std::exception & error) {
        std::cerr << "mrt-musiccoca: " << error.what() << '\n';
        return 1;
    }
}
