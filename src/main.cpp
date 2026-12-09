#include "model.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

void usage(std::ostream & out) {
    out << "Usage: mrt-generate MODEL.gguf FRAMES.txt [options]\n"
        << "  --backend cpu|cuda     GGML backend (default cpu)\n"
        << "  --threads N           CPU thread count (default 8)\n"
        << "  --temperature T       Sampling temperature, 0 for greedy (default 1)\n"
        << "  --top-k K             Top-k, 1 to 1024 (default 30)\n"
        << "  --seed N              Sampling seed (default 0)\n"
        << "  --force-tokens FILE   One row of 12 output codes per input frame\n"
        << "  --logits FILE         Write post-softcap F32 logits for parity checks\n";
}

template <typename T>
T number(const std::string & value) {
    T result{};
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        throw std::runtime_error("invalid number: " + value);
    }
    return result;
}

template <size_t N>
std::array<int32_t, N> parse_row(const std::string & line, const std::string & location) {
    std::array<int32_t, N> values{};
    std::istringstream input(line);
    for (auto & value : values) {
        if (!(input >> value)) {
            throw std::runtime_error(location + ": expected " + std::to_string(N) + " integers");
        }
    }
    std::string extra;
    if (input >> extra) {
        throw std::runtime_error(location + ": expected exactly " + std::to_string(N) + " integers");
    }
    return values;
}

void check_condition(const mrt::Conditioning & row, size_t line) {
    constexpr int controls = mrt::style_levels + mrt::audio_levels;
    constexpr int max_control[] = {6, 25, 20, 25};
    for (size_t i = 0; i < row.size(); ++i) {
        const int min = i <= controls ? -1 : 0;
        const int max = i < controls ? mrt::codebook_size - 1 : max_control[i - controls];
        if (row[i] < min || row[i] > max) {
            throw std::runtime_error("conditioning row " + std::to_string(line)
                                     + ", column " + std::to_string(i + 1) + " is out of range");
        }
    }
}

int sample(const mrt::Logits & logits, float temperature, int top_k, std::mt19937 & rng) {
    std::array<int, mrt::codebook_size> order{};
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    if (temperature == 0 || top_k == 1) {
        return order[0];
    }
    std::array<double, mrt::codebook_size> weights{};
    for (int i = 0; i < top_k; ++i) {
        weights[i] = std::exp((static_cast<double>(logits[order[i]]) - logits[order[0]]) / temperature);
    }
    std::discrete_distribution<int> draw(weights.begin(), weights.begin() + top_k);
    return order[draw(rng)];
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        usage(std::cout);
        return 0;
    }
    if (argc < 3) {
        usage(std::cerr);
        return 2;
    }

    try {
        std::string backend = "cpu";
        std::string forced_path;
        std::string logits_path;
        float temperature = 1.0f;
        int top_k = 30;
        int threads = 8;
        uint32_t seed = 0;
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (++i == argc) {
                throw std::runtime_error("missing value for " + flag);
            }
            const std::string value = argv[i];
            if (flag == "--backend") backend = value;
            else if (flag == "--threads") threads = number<int>(value);
            else if (flag == "--temperature") temperature = number<float>(value);
            else if (flag == "--top-k") top_k = number<int>(value);
            else if (flag == "--seed") seed = number<uint32_t>(value);
            else if (flag == "--force-tokens") forced_path = value;
            else if (flag == "--logits") logits_path = value;
            else throw std::runtime_error("unknown option: " + flag);
        }
        if (backend != "cpu" && backend != "cuda") {
            throw std::runtime_error("backend must be cpu or cuda");
        }
        if (threads < 1 || !std::isfinite(temperature) || temperature < 0
            || top_k < 1 || top_k > mrt::codebook_size) {
            throw std::runtime_error("invalid threads, temperature or top-k");
        }
        if (!logits_path.empty() && std::filesystem::exists(logits_path)) {
            throw std::runtime_error("logits output already exists: " + logits_path);
        }

        std::ifstream frames(argv[2]);
        std::ifstream forced;
        if (!forced_path.empty()) {
            forced.open(forced_path);
        }
        if (!frames || (!forced_path.empty() && !forced)) {
            throw std::runtime_error("could not open frame input or forced tokens");
        }

        std::string line;
        if (!std::getline(frames, line)) {
            throw std::runtime_error("expected at least one conditioning frame");
        }
        std::mt19937 rng(seed);
        mrt::Model model(argv[1], backend, threads);
        std::ofstream logits_file;
        if (!logits_path.empty()) {
            logits_file.open(logits_path, std::ios::binary);
            if (!logits_file) {
                throw std::runtime_error("could not open logits output");
            }
        }

        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        size_t frame = 0;
        do {
            ++frame;
            auto condition = parse_row<mrt::Conditioning{}.size()>(line, "conditioning row " + std::to_string(frame));
            check_condition(condition, frame);
            mrt::Tokens override_tokens;
            override_tokens.fill(-1);
            if (forced.is_open()) {
                if (!std::getline(forced, line)) {
                    throw std::runtime_error("forced tokens ended before conditioning");
                }
                override_tokens = parse_row<mrt::output_levels>(line, "forced row " + std::to_string(frame));
                for (int token : override_tokens) {
                    if (token < -1 || token >= mrt::codebook_size) {
                        throw std::runtime_error("invalid forced token at row " + std::to_string(frame));
                    }
                }
            }
            model.begin_frame(condition);

            for (int level = 0; level < mrt::output_levels; ++level) {
                auto logits = model.depth_logits();
                if (!std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); })) {
                    throw std::runtime_error("non-finite logits");
                }
                if (logits_file.is_open()
                    && !logits_file.write(reinterpret_cast<const char *>(logits.data()), sizeof(logits))) {
                    throw std::runtime_error("could not write logits");
                }
                const int token = override_tokens[level] < 0
                    ? sample(logits, temperature, top_k, rng) : override_tokens[level];
                model.accept_token(token);
                std::cout << token << (level + 1 == mrt::output_levels ? '\n' : ' ');
            }
        } while (std::getline(frames, line));

        if (!frames.eof() || !std::cout || (forced.is_open() && (std::getline(forced, line) || !forced.eof()))) {
            throw std::runtime_error("frame I/O failure or extra forced token rows");
        }
        if (logits_file.is_open()) {
            logits_file.close();
            if (!logits_file) {
                throw std::runtime_error("could not finish logits output");
            }
        }
        const auto elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        std::cerr << frame << " frames in " << elapsed << " s after model load"
                  << " (" << elapsed / (0.04 * frame) << "x audio duration)\n";
    } catch (const std::exception & e) {
        std::cerr << "mrt-generate: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
