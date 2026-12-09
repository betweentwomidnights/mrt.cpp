#include "cli.h"
#include "spectrostream.h"
#include "wav.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace {

void usage(std::ostream & out) {
    out << "Usage: mrt-codec encode CODEC.gguf INPUT.wav [options]\n"
        << "       mrt-codec decode CODEC.gguf CODES.txt OUTPUT.wav [options]\n"
        << "  --backend cpu|cuda|vulkan  GGML backend (default cpu)\n"
        << "  --threads N        CPU threads (default 8)\n"
        << "  --levels N         Codebook levels (encode default 8, decode default 12)\n"
        << "  --stream           Use causal frame-by-frame codec state\n"
        << "  --float            Write raw 32-bit float PCM on decode\n";
}

std::vector<int32_t> read_codes(const std::string & path, int levels) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("could not open codes: " + path);
    }
    std::string line, extra;
    std::vector<int32_t> codes;
    size_t frame = 0;
    while (std::getline(input, line)) {
        ++frame;
        std::istringstream values(line);
        for (int i = 0; i < levels; ++i) {
            int code;
            if (!(values >> code) || code < 0 || code >= mrt::codec_book_size) {
                throw std::runtime_error("invalid or missing code at row " + std::to_string(frame));
            }
            codes.push_back(code);
        }
        if (values >> extra) {
            throw std::runtime_error("extra code at row " + std::to_string(frame));
        }
    }
    if (!input.eof() || codes.empty()) {
        throw std::runtime_error("could not read nonempty code sequence");
    }
    return codes;
}

std::vector<int32_t> encode_stream(mrt::SpectroStream & codec, const std::vector<float> & audio) {
    const size_t length = mrt::PCMFrame{}.size();
    const size_t frames = (audio.size() - 1) / length + 1;
    std::vector<int32_t> result;
    result.reserve(frames * mrt::InputCodes{}.size());
    for (size_t i = 0; i <= frames; ++i) {
        mrt::PCMFrame frame{};
        if (i < frames) {
            const size_t start = i * length;
            std::copy_n(audio.data() + start, std::min(length, audio.size() - start), frame.begin());
        }
        mrt::InputCodes codes{};
        if (codec.encode_frame(frame, codes)) {
            result.insert(result.end(), codes.begin(), codes.end());
        }
    }
    return result;
}

std::vector<float> decode_stream(mrt::SpectroStream & codec, const std::vector<int32_t> & codes) {
    constexpr auto levels = mrt::OutputCodes{}.size();
    const auto frames = codes.size() / levels;
    std::vector<float> result;
    result.reserve(frames * mrt::PCMFrame{}.size());
    for (size_t i = 0; i <= frames; ++i) {
        mrt::OutputCodes tokens{};
        std::copy_n(codes.data() + std::min(i, frames - 1) * levels, levels, tokens.begin());
        mrt::PCMFrame pcm{};
        if (codec.decode_frame(tokens, pcm)) {
            result.insert(result.end(), pcm.begin(), pcm.end());
        }
    }
    return result;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (argc == 2 && mode == "--help") {
        usage(std::cout);
        return 0;
    }
    const bool encode = mode == "encode";
    const int first_option = encode ? 4 : 5;
    if ((mode != "encode" && mode != "decode") || argc < first_option) {
        usage(std::cerr);
        return 2;
    }

    try {
        std::string backend = "cpu";
        int threads = 8;
        int levels = encode ? 8 : 12;
        bool float_output = false;
        bool stream = false;
        for (int i = first_option; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--stream") {
                stream = true;
                continue;
            }
            if (!encode && flag == "--float") {
                float_output = true;
                continue;
            }
            if (++i == argc) {
                throw std::runtime_error("missing value for " + flag);
            }
            const std::string value = argv[i];
            if (flag == "--backend") backend = value;
            else if (flag == "--threads") threads = mrt::number<int>(value);
            else if (flag == "--levels") levels = mrt::number<int>(value);
            else throw std::runtime_error("unknown option: " + flag);
        }
        if ((backend != "cpu" && backend != "cuda" && backend != "vulkan") || threads < 1 ||
            levels < 1 || levels > mrt::codec_max_levels) {
            throw std::runtime_error("invalid backend, thread count or RVQ level count");
        }
        if (stream && levels != (encode ? 8 : 12)) {
            throw std::runtime_error("streaming requires 8 levels for encode or 12 for decode");
        }
        mrt::default_codec_precision(backend);
        const auto start = std::chrono::steady_clock::now();
        size_t frames;
        if (encode) {
            const auto audio = mrt::read_wav_48k(argv[3]);
            mrt::SpectroStream codec(argv[2], backend, threads);
            const auto codes = stream ? encode_stream(codec, audio) : codec.encode(audio, levels);
            frames = codes.size() / levels;
            for (size_t frame = 0; frame < frames; ++frame) {
                for (int level = 0; level < levels; ++level) {
                    std::cout << codes[frame * levels + level] << (level + 1 == levels ? '\n' : ' ');
                }
            }
            if (!std::cout) {
                throw std::runtime_error("could not write codes");
            }
        } else {
            if (std::filesystem::exists(argv[4])) {
                throw std::runtime_error("WAV output already exists");
            }
            const auto codes = read_codes(argv[3], levels);
            mrt::SpectroStream codec(argv[2], backend, threads);
            const auto audio = stream ? decode_stream(codec, codes) : codec.decode(codes, levels);
            mrt::write_wav_48k(argv[4], audio, float_output);
            frames = codes.size() / levels;
        }
        const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cerr << frames << " codec frames in " << elapsed << " s\n";
    } catch (const std::exception & error) {
        std::cerr << "mrt-codec: " << error.what() << '\n';
        return 1;
    }
}
