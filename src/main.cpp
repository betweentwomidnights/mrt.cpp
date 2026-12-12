#include "cli.h"
#include "model.h"
#include "musiccoca.h"
#include "priming.h"
#include "spectrostream.h"
#include "profile.h"
#include "wav.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <thread>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;
using mrt::number;
using mrt::parse_row;

constexpr size_t anticipation_frames = 8;
// Two codec startup frames, plus the pipe writes before processing its input.
constexpr size_t max_stream_lead = anticipation_frames - 3;

constexpr std::array<const char *, 7> roles{{
    "bass", "drums", "other", "bass+drums", "bass+other", "drums+other", "bass+drums+other",
}};

void usage(std::ostream & out) {
    out << "Usage: mrt-generate MODEL.gguf FRAMES.txt [options]\n"
        << "       mrt-generate --wav MODEL.gguf CODEC.gguf INPUT.wav OUTPUT.wav [options]\n"
        << "       mrt-generate --stream MODEL.gguf CODEC.gguf INPUT.wav OUTPUT.wav [--pace] [options]\n"
        << "       mrt-generate --stream MODEL.gguf CODEC.gguf - - [options]\n"
        << "  --backend cpu|cuda|vulkan  GGML backend (default cpu)\n"
        << "  --threads N          CPU thread count (default 8)\n"
        << "  --temperature T      Sampling temperature, 0 for greedy (default 1)\n"
        << "  --top-k K            Top-k, 1 to 1024 (default 30)\n"
        << "  --seed N             Sampling seed (default 0)\n"
        << "  --stream-lead N      Pipe mode: deliver paired audio 0-5 frames early\n"
        << "  --stream-timing      Pipe mode: append previous tick's three uint32 LE stage times in microseconds\n"
        << "  --force-tokens FILE  Token mode: 12 output codes per input frame\n"
        << "  --logits FILE        Token mode: record post-softcap FP32 logits\n"
        << "  --stats FILE         Token mode: per-frame timings as CSV\n"
        << "  --split-encoder      Time the encoder and temporal decoder separately\n"
        << "  --role NAME          WAV mode: target role (e.g. bass, drums, other)\n"
        << "  --prime-bars N       Offline WAV: replay up to N complete opening bars before output\n"
        << "  --prime-bpm BPM      Tempo at the input's first downbeat\n"
        << "  --beats-per-bar N    Beats per bar at that tempo (default 4)\n"
        << "  --style-tokens FILE  WAV mode: one row of 12 raw MusicCoCa codes\n"
#ifdef MRT_HAS_MUSICCOCA
        << "  --musiccoca DIR      MusicCoCa resource directory for native prompts\n"
        << "  --prompt TEXT        Text style prompt (repeat to blend)\n"
        << "  --style-audio WAV    Audio style reference (repeat to blend)\n"
        << "  --style-weights FILE One row of weights in prompt order, reloadable in stream mode\n"
        << "  --live-style FILE   Stream mode: revision and weighted text prompts, reloaded in the background\n"
        << "  --no-style-mapper    Keep the raw text embedding for style quantization\n"
#endif
        << "  --raw-timing         WAV mode: retain the model's 320 ms advance\n";
}

struct StylePrompt {
    std::string value;
    bool audio;
};

struct Options {
    std::string backend = "cpu";
    std::string forced_path;
    std::string logits_path;
    std::string stats_path;
    std::string style_path;
    std::vector<StylePrompt> prompts;
    std::string style_weights;
    std::string live_style;
    std::string musiccoca;
    float temperature = 1.0f;
    int top_k = 30;
    int threads = 8;
    uint32_t seed = 0;
    int role = -1;
    mrt::Priming priming;
    size_t stream_lead = 0;
    bool raw_timing = false;
    bool split_encoder = false;
    bool pace = false;
    bool stream_timing = false;
    bool style_mapper = true;
};

Options options(int argc, char ** argv, int first, bool wav, bool stream) {
    Options result;
    for (int i = first; i < argc; ++i) {
        const std::string flag = argv[i];
        if (stream && flag == "--pace") {
            result.pace = true;
            continue;
        }
        if (stream && flag == "--stream-timing") {
            result.stream_timing = true;
            continue;
        }
        if (wav && flag == "--raw-timing") {
            result.raw_timing = true;
            continue;
        }
        if (wav && flag == "--no-style-mapper") {
            result.style_mapper = false;
            continue;
        }
        if (!wav && flag == "--split-encoder") {
            result.split_encoder = true;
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
        else if (stream && flag == "--stream-lead") result.stream_lead = number<size_t>(value);
        else if (!wav && flag == "--force-tokens") result.forced_path = value;
        else if (!wav && flag == "--logits") result.logits_path = value;
        else if (!wav && flag == "--stats") result.stats_path = value;
        else if (wav && flag == "--style-tokens") result.style_path = value;
        else if (wav && !stream && flag == "--prime-bars") result.priming.bars = number<unsigned>(value);
        else if (wav && !stream && flag == "--prime-bpm") result.priming.bpm = number<double>(value);
        else if (wav && !stream && flag == "--beats-per-bar") result.priming.beats_per_bar = number<unsigned>(value);
        else if (wav && flag == "--prompt") result.prompts.push_back({value, false});
        else if (wav && flag == "--style-audio") result.prompts.push_back({value, true});
        else if (wav && flag == "--style-weights") result.style_weights = value;
        else if (stream && flag == "--live-style") result.live_style = value;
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
    if (result.backend != "cpu" && result.backend != "cuda" && result.backend != "vulkan") {
        throw std::runtime_error("backend must be cpu, cuda or vulkan");
    }
    if (result.threads < 1 || !std::isfinite(result.temperature) || result.temperature < 0
        || result.top_k < 1 || result.top_k > mrt::codebook_size) {
        throw std::runtime_error("invalid threads, temperature or top-k");
    }
    if (!result.style_path.empty() && !result.prompts.empty()) {
        throw std::runtime_error("--style-tokens cannot be combined with native prompts");
    }
    if (!result.style_weights.empty() && result.prompts.empty()) {
        throw std::runtime_error("--style-weights requires --prompt or --style-audio");
    }
    if (!result.live_style.empty() && (!result.style_path.empty() || !result.prompts.empty())) {
        throw std::runtime_error("--live-style requires its own prompt file");
    }
    if (!result.prompts.empty() || !result.live_style.empty()) {
#ifndef MRT_HAS_MUSICCOCA
        throw std::runtime_error("native prompts require a build with MRT_MUSICCOCA=ON");
#else
        if (result.musiccoca.empty()) {
            throw std::runtime_error("native prompts require --musiccoca DIR");
        }
#endif
    }
    if (!result.style_mapper && std::none_of(result.prompts.begin(), result.prompts.end(),
                                             [](const auto & prompt) { return !prompt.audio; })) {
        throw std::runtime_error("--no-style-mapper requires --prompt");
    }
    if (result.pace && result.raw_timing) {
        throw std::runtime_error("paced playback uses the model's accompaniment offset");
    }
    mrt::validate_priming(result.priming);
    if (result.raw_timing && result.priming.bars) {
        throw std::runtime_error("priming requires aligned WAV output");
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
                           const mrt::Tokens * forced = nullptr, std::ostream * logits_out = nullptr,
                           mrt::FrameTiming * timing = nullptr) {
    mrt::ProfileRange profile("mrt.frame");
    model.begin_frame(condition, timing, args.split_encoder);
    mrt::Tokens tokens{};
    for (int level = 0; level < mrt::output_levels; ++level) {
        auto logits = model.depth_logits(timing);
        mrt::ProfileRange sample_profile("mrt.sample");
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
    const bool same_outputs = !args.stats_path.empty() && !args.logits_path.empty() &&
        std::filesystem::absolute(args.stats_path).lexically_normal() ==
        std::filesystem::absolute(args.logits_path).lexically_normal();
    if (!args.stats_path.empty() && (std::filesystem::exists(args.stats_path) || same_outputs)) {
        throw std::runtime_error("stats output already exists or is the logits output: " + args.stats_path);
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
    std::ofstream stats;
    if (!args.stats_path.empty()) {
        stats.open(args.stats_path);
        stats << "frame,frame_ms,encoder_temporal_ms,encoder_ms,temporal_ms,depth_ms,readback_ms,sample_ms\n";
        if (!stats) throw std::runtime_error("could not open stats output");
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
        mrt::FrameTiming timing;
        const auto frame_start = Clock::now();
        const auto codes = generate_frame(model, condition, args, rng,
            forced.is_open() ? &override_tokens : nullptr, logits_out.is_open() ? &logits_out : nullptr,
            stats.is_open() ? &timing : nullptr);
        if (stats.is_open()) {
            const auto total = seconds_since(frame_start) * 1000.0;
            const auto accounted = timing.encoder_temporal_ms + timing.encoder_ms + timing.temporal_ms
                                 + timing.depth_ms + timing.readback_ms;
            stats << frame << ',' << total << ',' << timing.encoder_temporal_ms << ',' << timing.encoder_ms
                  << ',' << timing.temporal_ms << ',' << timing.depth_ms << ',' << timing.readback_ms
                  << ',' << total - accounted << '\n';
        }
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
    if (stats.is_open()) {
        stats.close();
        if (!stats) throw std::runtime_error("could not finish stats output");
        const auto memory = model.memory();
        std::cerr << "GGML buffers (bytes): weights=" << memory.weights << " kv=" << memory.kv_state
                  << " graph=" << memory.graph_scratch << '\n';
    }
    report_generation(frame, seconds_since(start));
}

#ifdef MRT_HAS_MUSICCOCA
class LiveStyle {
public:
    explicit LiveStyle(const Options & args) : path_(args.live_style), resources_(args.musiccoca), seed_(args.seed) {
        tokens_.fill(-1);
        load();
        worker_ = std::thread([this] {
            while (!done_) {
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                if (done_) break;
                try {
                    load();
                } catch (const std::exception & error) {
                    std::cerr << "Could not update live MusicCoCa style: " << error.what() << '\n';
                }
            }
        });
    }

    ~LiveStyle() {
        done_ = true;
        worker_.join();
    }

    mrt::StyleTokens tokens() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return tokens_;
    }

private:
    void load() {
        std::ifstream file(path_);
        uint64_t revision;
        if (!(file >> revision) || revision == last_revision_) return;
        file.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        last_revision_ = revision;

        std::vector<mrt::StyleEmbedding> embeddings;
        std::vector<float> weights;
        for (std::string row; std::getline(file, row);) {
            const auto separator = row.find('\t');
            if (separator == std::string::npos) throw std::runtime_error("Invalid live style row");
            const auto weight = std::stof(row.substr(0, separator));
            if (!std::isfinite(weight) || weight < 0 || weight > 1)
                throw std::runtime_error("Invalid live style weight");
            if (weight == 0) continue;
            const auto prompt = row.substr(separator + 1);
            if (!model_) model_ = std::make_unique<mrt::MusicCoCa>(resources_);
            auto embedding = cache_.find(prompt);
            if (embedding == cache_.end()) {
                if (cache_.size() >= 32) cache_.clear();
                embedding = cache_.emplace(prompt, model_->embed_text(prompt, seed_)).first;
            }
            embeddings.push_back(embedding->second);
            weights.push_back(weight);
        }

        mrt::StyleTokens style;
        style.fill(-1);
        if (!embeddings.empty()) style = model_->blend(embeddings, weights);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            tokens_ = style;
        }
        std::cerr << "Live style revision " << revision << " active (" << weights.size() << " prompts)\n";
    }

    std::filesystem::path path_, resources_;
    uint32_t seed_;
    uint64_t last_revision_ = 0;
    std::unique_ptr<mrt::MusicCoCa> model_;
    std::unordered_map<std::string, mrt::StyleEmbedding> cache_;
    mutable std::mutex mutex_;
    mrt::StyleTokens tokens_{};
    std::atomic<bool> done_{false};
    std::thread worker_;
};
#endif

class StyleControl {
public:
    explicit StyleControl(const Options & args) {
        tokens_.fill(-1);
        if (!args.style_path.empty()) {
            std::ifstream input(args.style_path);
            std::string line, extra;
            if (!std::getline(input, line) || input >> extra || !input.eof()) {
                throw std::runtime_error("expected one row of MusicCoCa style tokens");
            }
            tokens_ = parse_row<mrt::style_levels>(line, args.style_path);
        }
#ifdef MRT_HAS_MUSICCOCA
        if (!args.live_style.empty()) {
            live_ = std::make_unique<LiveStyle>(args);
            tokens_ = live_->tokens();
            return;
        }
        if (args.prompts.empty()) return;
        weights_path_ = args.style_weights;
        std::vector<float> weights(args.prompts.size(), 1.0f);
        if (!weights_path_.empty() && !read_weights(weights)) {
            throw std::runtime_error("expected " + std::to_string(weights.size())
                                     + " finite nonnegative style weights in " + args.style_weights);
        }

        const auto start = Clock::now();
        auto model = std::make_unique<mrt::MusicCoCa>(args.musiccoca);
        std::vector<mrt::StyleEmbedding> embeddings;
        embeddings.reserve(args.prompts.size());
        for (const auto & prompt : args.prompts) {
            embeddings.push_back(prompt.audio ? model->embed_audio(prompt.value)
                : model->embed_text(prompt.value, args.seed, args.style_mapper));
        }
        tokens_ = model->blend(embeddings, weights);
        std::cerr << "MusicCoCa load and inference: " << seconds_since(start) << " s\n";
        if (!weights_path_.empty()) {
            model_ = std::move(model);
            embeddings_ = std::move(embeddings);
            weights_ = std::move(weights);
            next_weights_.resize(weights_.size());
        }
#endif
    }

    const mrt::StyleTokens & tokens() const { return tokens_; }

    void refresh() {
#ifdef MRT_HAS_MUSICCOCA
        if (live_) {
            tokens_ = live_->tokens();
            return;
        }
        if (!model_) return;
        if (!read_weights(next_weights_)) {
            if (!invalid_weights_) {
                std::cerr << "Ignoring invalid style weights in " << weights_path_ << '\n';
            }
            invalid_weights_ = true;
            return;
        }
        invalid_weights_ = false;
        if (next_weights_ != weights_) {
            mrt::ProfileRange profile("mrt.style_blend");
            tokens_ = model_->blend(embeddings_, next_weights_);
            weights_.swap(next_weights_);
        }
#endif
    }

private:
    mrt::StyleTokens tokens_{};
#ifdef MRT_HAS_MUSICCOCA
    std::unique_ptr<LiveStyle> live_;
    std::filesystem::path weights_path_;
    std::vector<mrt::StyleEmbedding> embeddings_;
    std::vector<float> weights_, next_weights_;
    std::unique_ptr<mrt::MusicCoCa> model_;
    bool invalid_weights_ = false;

    bool read_weights(std::vector<float> & result) const {
        std::error_code error;
        if (!std::filesystem::is_regular_file(weights_path_, error)) return false;
        std::ifstream input(weights_path_);
        for (auto & weight : result) {
            if (!(input >> weight) || !std::isfinite(weight) || weight < 0.0f) return false;
        }
        input >> std::ws;
        return input.eof() && !input.bad();
    }
#endif
};

mrt::Conditioning wav_conditioning(const Options & args, const mrt::StyleTokens & style) {
    mrt::Conditioning condition{};
    std::copy(style.begin(), style.end(), condition.begin());
    constexpr int control = mrt::style_levels + mrt::audio_levels;
    condition[control] = args.role;
    condition[control + 1] = 12;
    condition[control + 2] = 6;
    condition[control + 3] = 23;
    check_condition(condition, 1);
    return condition;
}

void run_wav(const char * model_path, const char * codec_path, const char * input_path,
             const char * output_path, const Options & args) {
    if (std::filesystem::exists(output_path)) {
        throw std::runtime_error("WAV output already exists");
    }
    mrt::default_codec_precision(args.backend);
    auto audio = mrt::read_wav_48k(input_path);
    const size_t original_size = audio.size();
    const size_t prefix = 2 * mrt::prime_frames(original_size / 2, 48000, args.priming);
    if (prefix) {
        audio.resize(original_size + prefix);
        std::move_backward(audio.begin(), audio.begin() + original_size, audio.end());
        std::copy_n(audio.begin() + prefix, prefix, audio.begin());
        std::cerr << "Priming with " << prefix / 2 << " input samples per channel\n";
    }
    auto condition = wav_conditioning(args, StyleControl(args).tokens());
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
    constexpr size_t anticipation = anticipation_frames * mrt::codec_frame_samples * 2;
    const size_t shift = args.raw_timing ? 0 : std::min(anticipation, audio.size());
    std::vector<float> output(original_size);
    for (size_t i = shift > prefix ? shift - prefix : 0; i < output.size(); ++i) {
        output[i] = 0.5f * decoded[prefix + i - shift];
    }
    mrt::write_wav_48k(output_path, output);
    std::cerr << "SpectroStream decode and WAV write: " << seconds_since(decode_start) << " s\n";
}


using StreamTiming = std::array<uint32_t, 3>;

class AccompanimentStream {
public:
    AccompanimentStream(const char * model_path, const char * codec_path,
                        const Options & args, StyleControl & style)
        : args_(args), style_(style), condition_(wav_conditioning(args, style.tokens())), rng_(args.seed),
          codec_(codec_path, args.backend, args.threads), model_(model_path, args.backend, args.threads) {}

    bool push(const mrt::PCMFrame & input, mrt::PCMFrame & result, StreamTiming * timing = nullptr) {
        const auto begin = timing ? Clock::now() : Clock::time_point{};
        mrt::InputCodes codes{};
        {
            mrt::ProfileRange profile("mrt.codec_encode");
            if (!codec_.encode_frame(input, codes)) {
                if (timing) *timing = {elapsed_us(begin), 0, 0};
                return false;
            }
        }
        const auto encoded = timing ? Clock::now() : Clock::time_point{};
        style_.refresh();
        std::copy(style_.tokens().begin(), style_.tokens().end(), condition_.begin());
        std::copy(codes.begin(), codes.end(), condition_.begin() + mrt::style_levels);
        last_ = generate_frame(model_, condition_, args_, rng_);
        const auto generated = timing ? Clock::now() : Clock::time_point{};
        mrt::ProfileRange profile("mrt.codec_decode");
        const bool ready = codec_.decode_frame(last_, result);
        if (timing) *timing = {elapsed_us(begin, encoded), elapsed_us(encoded, generated), elapsed_us(generated)};
        return ready;
    }

    bool flush_decoder(mrt::PCMFrame & result) {
        return codec_.decode_frame(last_, result);
    }

private:
    static uint32_t elapsed_us(Clock::time_point begin, Clock::time_point end = Clock::now()) {
        return static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count());
    }

    const Options & args_;
    StyleControl & style_;
    mrt::Conditioning condition_;
    std::mt19937 rng_;
    mrt::SpectroStream codec_;
    mrt::Model model_;
    mrt::OutputCodes last_{};
};

void stream_file(AccompanimentStream & stream, const std::vector<float> & input,
                 const char * output_path, const Options & args) {
    constexpr size_t frame_samples = mrt::PCMFrame{}.size();
    constexpr auto period = std::chrono::milliseconds(40);
    const size_t frames = (input.size() - 1) / frame_samples + 1;
    const size_t offset = args.raw_timing ? 0 : anticipation_frames;
    size_t decoded = 0, misses = 0, scheduled = 0;
    double max_late = 0, max_processing = 0;
    std::vector<double> tick_times, ready_times;
    tick_times.reserve(frames);
    ready_times.reserve(frames);
    std::vector<float> output(input.size());
    mrt::PCMFrame pcm{};
    const auto start = Clock::now();

    auto write_frame = [&] {
        const auto source_frame = decoded++;
        const size_t slot = source_frame + offset;
        if (slot >= frames) return;
        const size_t first = slot * frame_samples;
        const size_t count = std::min(frame_samples, output.size() - first);
        ++scheduled;
        if (args.pace) {
            const auto ready = Clock::now();
            const auto source = start + period * static_cast<int64_t>(source_frame);
            const auto deadline = start + period * static_cast<int64_t>(slot);
            ready_times.push_back(std::chrono::duration<double, std::milli>(ready - source).count());
            const auto lateness = std::chrono::duration<double, std::milli>(ready - deadline).count();
            if (lateness > 0) {
                ++misses;
                max_late = std::max(max_late, lateness);
                return;
            }
        }
        std::transform(pcm.begin(), pcm.begin() + count, output.begin() + first,
                       [](float sample) { return sample * 0.5f; });
    };

    for (size_t i = 0; i < frames; ++i) {
        if (args.pace) std::this_thread::sleep_until(start + period * static_cast<int64_t>(i + 1));
        mrt::PCMFrame frame{};
        const size_t first = i * frame_samples;
        const size_t count = std::min(frame_samples, input.size() - first);
        std::copy_n(input.data() + first, count, frame.begin());
        const auto step = Clock::now();
        if (stream.push(frame, pcm)) write_frame();
        const auto time_ms = seconds_since(step) * 1000.0;
        max_processing = std::max(max_processing, time_ms);
        tick_times.push_back(time_ms);
    }
    if (stream.push(mrt::PCMFrame{}, pcm)) write_frame();
    if (stream.flush_decoder(pcm)) write_frame();
    if (decoded != frames) throw std::runtime_error("streaming codec produced an unexpected frame count");
    const auto elapsed = seconds_since(start);
    mrt::write_wav_48k(output_path, output);
    if (args.pace) {
        std::cerr << misses << '/' << scheduled << " playback deadlines missed, "
                  << max_late << " ms maximum lateness, " << max_processing << " ms slowest processing tick\n";
        auto p95 = [](std::vector<double> & times) {
            if (times.empty()) return 0.0;
            const auto at = times.begin() + (times.size() - 1) * 95 / 100;
            std::nth_element(times.begin(), at, times.end());
            return *at;
        };
        std::cerr << "p95 processing tick " << p95(tick_times) << " ms, p95 PCM ready "
                  << p95(ready_times) << " ms from input frame start, playout offset "
                  << period.count() * anticipation_frames << " ms\n";
    }
    std::cerr << frames << " streaming frames in " << elapsed << " s after model load\n";
}

void stream_pipe(AccompanimentStream & stream, size_t lead, bool timed) {
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) < 0 || _setmode(_fileno(stdout), _O_BINARY) < 0) {
        throw std::runtime_error("could not configure binary audio pipes");
    }
#endif
    constexpr size_t values = mrt::PCMFrame{}.size();
    std::deque<mrt::PCMFrame> queue;
    std::array<uint8_t, values * 2> bytes{};
    StreamTiming previous{};
    size_t tick = 0;
    while (std::cin.read(reinterpret_cast<char *>(bytes.data()), bytes.size()) || std::cin.gcount()) {
        const size_t n = std::cin.gcount();
        if (n % 4 || std::cin.bad()) throw std::runtime_error("invalid stereo s16le input");
        mrt::PCMFrame input{}, pcm{};
        for (size_t i = 0; i < n / 2; ++i) {
            const auto code = uint16_t(bytes[2*i]) | uint16_t(bytes[2*i + 1]) << 8;
            input[i] = int16_t(code) / 32768.0f;
        }
        bytes.fill(0);
        if (tick >= anticipation_frames - lead && !queue.empty()) {
            for (size_t i = 0; i < n / 2; ++i) {
                const auto value = std::clamp(0.5f * queue.front()[i], -1.0f, 1.0f);
                const auto sample = static_cast<uint16_t>(std::min(std::lround(value * 32768.0f), 32767L));
                bytes[2*i] = sample & 255;
                bytes[2*i + 1] = sample >> 8;
            }
            queue.pop_front();
        }
        std::cout.write(reinterpret_cast<const char *>(bytes.data()), n);
        if (timed) {
            // PCM is intentionally sent before computing this input tick. Its timing rides on the next reply.
            std::array<uint8_t, 12> trailer{};
            for (size_t i = 0; i < previous.size(); ++i) {
                for (size_t byte = 0; byte < 4; ++byte)
                    trailer[4 * i + byte] = (previous[i] >> (8 * byte)) & 255;
            }
            std::cout.write(reinterpret_cast<const char *>(trailer.data()), trailer.size());
        }
        std::cout.flush();
        if (!std::cout) throw std::runtime_error("could not write stereo s16le output");
        // The model anticipates eight frames. Deliver the queued output for
        // input frame tick + lead before computing future accompaniment.
        if (stream.push(input, pcm, timed ? &previous : nullptr)) queue.push_back(pcm);
        ++tick;
    }
    if (!std::cin.eof()) throw std::runtime_error("could not read stereo s16le input");
}

void run_stream(const char * model_path, const char * codec_path, const char * input_path,
                const char * output_path, const Options & args) {
    const bool pipe = std::string(input_path) == "-" && std::string(output_path) == "-";
    if ((!pipe && (std::string(input_path) == "-" || std::string(output_path) == "-")) ||
        (pipe && (args.pace || args.raw_timing))) {
        throw std::runtime_error("use two WAV paths or both '-' for stereo 48 kHz s16le streaming");
    }
    if (args.stream_lead > max_stream_lead || (!pipe && args.stream_lead != 0)) {
        throw std::runtime_error("--stream-lead must be between 0 and 5 and requires streaming pipes");
    }
    if (!pipe && args.stream_timing) throw std::runtime_error("--stream-timing requires streaming pipes");
    if (!pipe && std::filesystem::exists(output_path)) {
        throw std::runtime_error("WAV output already exists");
    }
    mrt::default_codec_precision(args.backend);
    StyleControl style(args);
    AccompanimentStream stream(model_path, codec_path, args, style);
    if (pipe) {
        stream_pipe(stream, args.stream_lead, args.stream_timing);
    } else {
        stream_file(stream, mrt::read_wav_48k(input_path), output_path, args);
    }
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        usage(std::cout);
        return 0;
    }
    const bool stream = argc > 1 && std::string(argv[1]) == "--stream";
    const bool wav = argc > 1 && std::string(argv[1]) == "--wav";
    const int first_option = wav || stream ? 6 : 3;
    if (argc < first_option) {
        usage(std::cerr);
        return 2;
    }
    try {
        const auto args = options(argc, argv, first_option, wav || stream, stream);
        if (stream) {
            run_stream(argv[2], argv[3], argv[4], argv[5], args);
        } else if (wav) {
            run_wav(argv[2], argv[3], argv[4], argv[5], args);
        } else {
            run_tokens(argv[1], argv[2], args);
        }
    } catch (const std::exception & error) {
        std::cerr << "mrt-generate: " << error.what() << '\n';
        return 1;
    }
}
