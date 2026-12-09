#include "cli.h"
#include "model.h"
#ifdef MRT_HAS_MUSICCOCA
#include "musiccoca.h"
#endif
#include "spectrostream.h"
#include "wav.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using mrt::number;
using mrt::parse_row;

constexpr std::array<const char *, 7> roles{{
    "bass", "drums", "other", "bass+drums", "bass+other", "drums+other", "bass+drums+other",
}};

void usage(std::ostream & out) {
    out << "Usage: mrt-generate MODEL.gguf FRAMES.txt [options]\n"
        << "       mrt-generate --wav MODEL.gguf CODEC.gguf INPUT.wav OUTPUT.wav [options]\n"
        << "  --backend cpu|cuda    GGML backend (default cpu)\n"
        << "  --threads N          CPU thread count (default 8)\n"
        << "  --temperature T      Sampling temperature, 0 for greedy (default 1)\n"
        << "  --top-k K            Top-k, 1 to 1024 (default 30)\n"
        << "  --seed N             Sampling seed (default 0)\n"
        << "  --force-tokens FILE  Token mode: 12 output codes per input frame\n"
        << "  --logits FILE        Token mode: record post-softcap FP32 logits\n"
        << "  --role NAME          WAV mode: target role (e.g. bass, drums, other)\n"
        << "  --style-tokens FILE  WAV mode: one row of 12 raw MusicCoCa codes\n"
#ifdef MRT_HAS_MUSICCOCA
        << "  --musiccoca DIR      MusicCoCa resource directory for native prompts\n"
        << "  --prompt TEXT        WAV mode text prompt\n"
        << "  --style-audio WAV    WAV mode audio style reference\n"
        << "  --no-style-mapper    Keep the raw text embedding for style quantization\n"
#endif
        << "  --raw-timing         WAV mode: retain the model's 320 ms advance\n";
}

struct Options {
    std::string backend = "cpu";
    std::string forced_path;
    std::string logits_path;
    std::string style_path;
    std::optional<std::string> prompt;
    std::string style_audio;
    std::string musiccoca;
    float temperature = 1.0f;
    int top_k = 30;
    int threads = 8;
    uint32_t seed = 0;
    int role = -1;
    bool raw_timing = false;
    bool style_mapper = true;
};

Options options(int argc, char ** argv, int first, bool wav) {
    Options result;
    for (int i = first; i < argc; ++i) {
        const std::string flag = argv[i];
        if (wav && flag == "--raw-timing") {
            result.raw_timing = true;
            continue;
        }
        if (wav && flag == "--no-style-mapper") {
            result.style_mapper = false;
            continue;
        }
        if (++i == argc) {
            throw std::runtime_error("missing value for " + flag);
        }
        const std::string value = argv[i];
        if (flag == "--backend") result.backend = value;
        else if (flag == "--threads") result.threads = number<int>(value);
        else if (flag == "--temperature") result.temperature = number<float>(value);
        else if (flag == "--top-k") result.top_k = number<int>(value);
        else if (flag == "--seed") result.seed = number<uint32_t>(value);
        else if (!wav && flag == "--force-tokens") result.forced_path = value;
        else if (!wav && flag == "--logits") result.logits_path = value;
        else if (wav && flag == "--style-tokens") result.style_path = value;
        else if (wav && flag == "--prompt") result.prompt = value;
        else if (wav && flag == "--style-audio") result.style_audio = value;
        else if (wav && flag == "--musiccoca") result.musiccoca = value;
        else if (wav && flag == "--role") {
            const auto role = std::find(roles.begin(), roles.end(), value);
            if (role == roles.end()) {
                throw std::runtime_error("invalid MRT3 role: " + value);
            }
            result.role = role - roles.begin();
        } else {
            throw std::runtime_error("unknown option: " + flag);
        }
    }
    if (result.backend != "cpu" && result.backend != "cuda") {
        throw std::runtime_error("backend must be cpu or cuda");
    }
    if (result.threads < 1 || !std::isfinite(result.temperature) || result.temperature < 0
        || result.top_k < 1 || result.top_k > mrt::codebook_size) {
        throw std::runtime_error("invalid threads, temperature or top-k");
    }
    const int style_inputs = int(result.prompt.has_value()) + int(!result.style_audio.empty())
                           + int(!result.style_path.empty());
    if (style_inputs > 1) {
        throw std::runtime_error("choose one of --prompt, --style-audio or --style-tokens");
    }
    if (result.prompt.has_value() || !result.style_audio.empty()) {
#ifndef MRT_HAS_MUSICCOCA
        throw std::runtime_error("native prompts require a build with MRT_MUSICCOCA=ON");
#else
        if (result.musiccoca.empty()) {
            throw std::runtime_error("native prompts require --musiccoca DIR");
        }
#endif
    }
    if (!result.style_mapper && !result.prompt.has_value()) {
        throw std::runtime_error("--no-style-mapper requires --prompt");
    }
    return result;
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
    if (temperature == 0 || top_k == 1) {
        return std::max_element(logits.begin(), logits.end()) - logits.begin();
    }
    std::array<int, mrt::codebook_size> order{};
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    std::array<double, mrt::codebook_size> weights{};
    for (int i = 0; i < top_k; ++i) {
        weights[i] = std::exp((static_cast<double>(logits[order[i]]) - logits[order[0]]) / temperature);
    }
    std::discrete_distribution<int> draw(weights.begin(), weights.begin() + top_k);
    return order[draw(rng)];
}

mrt::Tokens generate_frame(mrt::Model & model, const mrt::Conditioning & condition,
                           const Options & args, std::mt19937 & rng,
                           const mrt::Tokens * forced = nullptr, std::ostream * logits_out = nullptr) {
    model.begin_frame(condition);
    mrt::Tokens tokens{};
    for (int level = 0; level < mrt::output_levels; ++level) {
        auto logits = model.depth_logits();
        if (!std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("non-finite logits");
        }
        if (logits_out && !logits_out->write(reinterpret_cast<const char *>(logits.data()), sizeof(logits))) {
            throw std::runtime_error("could not write logits");
        }
        const int override_token = forced ? (*forced)[level] : -1;
        tokens[level] = override_token < 0 ? sample(logits, args.temperature, args.top_k, rng)
                                           : override_token;
        model.accept_token(tokens[level]);
    }
    return tokens;
}

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void report_generation(size_t frames, double elapsed) {
    const auto duration = static_cast<double>(frames) * mrt::codec_frame_samples / mrt::codec_sample_rate;
    std::cerr << frames << " frames in " << elapsed << " s after model load"
              << " (" << elapsed / duration << "x audio duration)\n";
}

void run_tokens(const char * model_path, const char * frames_path, const Options & args) {
    if (!args.logits_path.empty() && std::filesystem::exists(args.logits_path)) {
        throw std::runtime_error("logits output already exists: " + args.logits_path);
    }
    std::ifstream frames(frames_path);
    std::ifstream forced;
    if (!args.forced_path.empty()) {
        forced.open(args.forced_path);
    }
    if (!frames || (!args.forced_path.empty() && !forced)) {
        throw std::runtime_error("could not open frame input or forced tokens");
    }

    std::string line;
    if (!std::getline(frames, line)) {
        throw std::runtime_error("expected at least one conditioning frame");
    }
    std::mt19937 rng(args.seed);
    mrt::Model model(model_path, args.backend, args.threads);
    std::ofstream logits_out;
    if (!args.logits_path.empty()) {
        logits_out.open(args.logits_path, std::ios::binary);
        if (!logits_out) {
            throw std::runtime_error("could not open logits output");
        }
    }

    const auto start = Clock::now();
    size_t frame = 0;
    do {
        ++frame;
        const auto condition = parse_row<mrt::Conditioning{}.size()>(
            line, "conditioning row " + std::to_string(frame));
        check_condition(condition, frame);
        mrt::Tokens override_tokens{};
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
        const auto codes = generate_frame(model, condition, args, rng,
            forced.is_open() ? &override_tokens : nullptr, logits_out.is_open() ? &logits_out : nullptr);
        for (int level = 0; level < mrt::output_levels; ++level) {
            std::cout << codes[level] << (level + 1 == mrt::output_levels ? '\n' : ' ');
        }
    } while (std::getline(frames, line));

    if (!frames.eof() || !std::cout || (forced.is_open() && (std::getline(forced, line) || !forced.eof()))) {
        throw std::runtime_error("frame I/O failure or extra forced token rows");
    }
    if (logits_out.is_open()) {
        logits_out.close();
        if (!logits_out) throw std::runtime_error("could not finish logits output");
    }
    report_generation(frame, seconds_since(start));
}

void run_wav(const char * model_path, const char * codec_path, const char * input_path,
             const char * output_path, const Options & args) {
    if (std::filesystem::exists(output_path)) {
        throw std::runtime_error("WAV output already exists");
    }
    mrt::default_codec_precision(args.backend);
    const auto audio = mrt::read_wav_48k(input_path);
    std::array<int32_t, mrt::style_levels> style{};
    style.fill(-1);
#ifdef MRT_HAS_MUSICCOCA
    if (args.prompt.has_value() || !args.style_audio.empty()) {
        const auto start = Clock::now();
        mrt::MusicCoCa style_model(args.musiccoca);
        style = args.prompt.has_value()
            ? style_model.from_text(*args.prompt, args.seed, args.style_mapper)
            : style_model.from_audio(args.style_audio);
        std::cerr << "MusicCoCa load and inference: " << seconds_since(start) << " s\n";
    }
#endif
    if (!args.style_path.empty()) {
        std::ifstream input(args.style_path);
        std::string line, extra;
        if (!std::getline(input, line) || input >> extra || !input.eof()) {
            throw std::runtime_error("expected one row of MusicCoCa style tokens");
        }
        style = parse_row<mrt::style_levels>(line, args.style_path);
    }
    mrt::Conditioning condition{};
    std::copy(style.begin(), style.end(), condition.begin());
    constexpr int control = mrt::style_levels + mrt::audio_levels;
    condition[control] = args.role;
    condition[control + 1] = 12;
    condition[control + 2] = 6;
    condition[control + 3] = 23;
    check_condition(condition, 1);

    const auto encode_start = Clock::now();
    mrt::SpectroStream codec(codec_path, args.backend, args.threads);
    const auto encoded = codec.encode(audio, mrt::audio_levels);
    const size_t frames = encoded.size() / mrt::audio_levels;
    std::cerr << "SpectroStream encode and codec load: " << seconds_since(encode_start) << " s\n";

    std::vector<int32_t> generated;
    generated.reserve(frames * mrt::output_levels);
    {
        std::mt19937 rng(args.seed);
        mrt::Model model(model_path, args.backend, args.threads);
        const auto start = Clock::now();
        for (size_t frame = 0; frame < frames; ++frame) {
            std::copy_n(encoded.data() + frame * mrt::audio_levels, mrt::audio_levels,
                        condition.begin() + mrt::style_levels);
            const auto codes = generate_frame(model, condition, args, rng);
            generated.insert(generated.end(), codes.begin(), codes.end());
        }
        report_generation(frames, seconds_since(start));
    }

    const auto decode_start = Clock::now();
    const auto decoded = codec.decode(generated, mrt::output_levels);
    constexpr size_t anticipation = 8 * mrt::codec_frame_samples * 2;
    const size_t shift = args.raw_timing ? 0 : std::min(anticipation, audio.size());
    std::vector<float> output(audio.size());
    for (size_t i = shift; i < output.size(); ++i) {
        output[i] = 0.5f * decoded[i - shift];
    }
    mrt::write_wav_48k(output_path, output);
    std::cerr << "SpectroStream decode and WAV write: " << seconds_since(decode_start) << " s\n";
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        usage(std::cout);
        return 0;
    }
    const bool wav = argc > 1 && std::string(argv[1]) == "--wav";
    const int first_option = wav ? 6 : 3;
    if (argc < first_option) {
        usage(std::cerr);
        return 2;
    }
    try {
        const auto args = options(argc, argv, first_option, wav);
        if (wav) {
            run_wav(argv[2], argv[3], argv[4], argv[5], args);
        } else {
            run_tokens(argv[1], argv[2], args);
        }
    } catch (const std::exception & error) {
        std::cerr << "mrt-generate: " << error.what() << '\n';
        return 1;
    }
}
