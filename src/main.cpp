#include "cli.h"
#include "generation.h"
#include "model.h"
#include "musiccoca.h"
#include "offline.h"
#include "spectrostream.h"
#include "stream.h"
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
#include <sstream>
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
using mrt::parse_values;

constexpr auto anticipation_frames = mrt::accompaniment_advance_frames;
// Two codec startup frames, plus the pipe writes before processing its input.
using mrt::max_stream_lead;

constexpr std::array<const char *, 7> roles{{
    "bass", "drums", "other", "bass+drums", "bass+other", "drums+other", "bass+drums+other",
}};

void usage(std::ostream & out) {
    out << "Usage: mrt-generate MODEL.gguf FRAMES.txt [options]\n"
        << "       mrt-generate --wav MODEL.gguf CODEC.gguf INPUT.wav OUTPUT.wav [options]\n"
        << "       mrt-generate --stream MODEL.gguf CODEC.gguf INPUT.wav OUTPUT.wav [--pace] [options]\n"
        << "       mrt-generate --stream MODEL.gguf CODEC.gguf - - [options]\n"
        << "       mrt-generate --generate MRT2.gguf CODEC.gguf OUTPUT.wav --seconds S [options]\n"
        << "       mrt-generate --generate MRT2.gguf CODEC.gguf - [--pace] [options]\n"
        << "  --backend cpu|cuda|vulkan|metal  GGML backend (default cpu)\n"
        << "  --threads N          CPU thread count (default 8)\n"
        << "  --temperature T      Sampling temperature, 0 for greedy (default 1, or 1.3 with --generate)\n"
        << "  --top-k K            Top-k, 1 to 1024 (default 30, or 40 with --generate)\n"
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
        << "  --guidance S,A,R     WAV mode: style, audio and role guidance (default 1.4,0.6,3.6)\n"
        << "  --raw-timing         WAV mode: retain the model's 320 ms advance\n"
        << "MRT2 generation (--generate):\n"
        << "  --seconds S          Length, rounded up to 40 ms. Required for a WAV\n"
        << "  --guidance S,N,D     Style, note and drum guidance, -1 to 7 (default 3,1,1)\n"
        << "  --notes FILE         One note per line: start and duration in seconds, then MIDI pitch\n"
        << "  --notes-only         Silence every pitch that is not held\n"
        << "  --note-onsets        Strike notes when they start, instead of leaving that to the model\n"
        << "  --drums on|off       Ask for drums, or for none\n"
        << "  --continue WAV       Continue from the end of this audio\n"
        << "  --pace               Generate in realtime and report missed deadlines\n"
        << "  --buffer N           Blocks of 40 ms to stay ahead when paced (default 2)\n"
        << "  --stats FILE         Per-block timings as CSV\n"
        << "With - as the output, stereo 48 kHz s16le goes to stdout and stdin takes one command per line:\n"
        << "  on PITCH, off PITCH, all-off, drums on|off|auto, notes-only on|off, note-onsets on|off,\n"
        << "  guidance S,N,D, temperature T, top-k K, quit\n";
}

struct StylePrompt {
    std::string value;
    bool audio;
};

struct Options : mrt::Sampling {
    std::string backend = "cpu";
    std::string forced_path;
    std::string logits_path;
    std::string stats_path;
    std::string style_path;
    std::vector<StylePrompt> prompts;
    std::string style_weights;
    std::string live_style;
    std::string musiccoca;
    int threads = 8;
    int role = -1;
    mrt::Priming priming;
    size_t stream_lead = 0;
    bool raw_timing = false;
    bool pace = false;
    bool stream_timing = false;
    bool style_mapper = true;
    mrt::Guidance guidance;
    // MRT2 generation.
    double seconds = 0;
    std::array<float, 3> strengths{3, 1, 1};
    std::string notes_path;
    std::string continue_path;
    mrt::NoteOptions notes;
    int drums = -1;
    size_t buffer = 2;
};

std::array<float, 3> parse_strengths(const std::string & value) {
    std::istringstream input(value);
    std::array<float, 3> result{};
    char comma1 = 0, comma2 = 0;
    if (!(input >> result[0] >> comma1 >> result[1] >> comma2 >> result[2]) || comma1 != ',' || comma2 != ',' ||
        !(input >> std::ws).eof()) {
        throw std::runtime_error("guidance takes three numbers, such as 1.4,0.6,3.6");
    }
    return result;
}

int parse_drums(const std::string & value) {
    if (value == "on") return 1;
    if (value == "off") return 0;
    if (value == "auto") return -1;
    throw std::runtime_error("drums must be on, off or auto");
}

bool parse_switch(const std::string & name, const std::string & value) {
    if (value != "on" && value != "off") throw std::runtime_error(name + " must be on or off");
    return value == "on";
}

Options options(int argc, char ** argv, int first, bool wav, bool stream, bool generate) {
    // Generation shares the style options with the WAV modes, but takes no input audio.
    const bool accompany = wav;
    wav = wav || generate;
    Options result;
    if (generate) {
        result.temperature = 1.3f;
        result.top_k = 40;
    }
    for (int i = first; i < argc; ++i) {
        const std::string flag = argv[i];
        if (generate && flag == "--notes-only") {
            result.notes.only = true;
            continue;
        }
        if (generate && flag == "--note-onsets") {
            result.notes.onsets = true;
            continue;
        }
        if ((stream || generate) && flag == "--pace") {
            result.pace = true;
            continue;
        }
        if (stream && flag == "--stream-timing") {
            result.stream_timing = true;
            continue;
        }
        if (accompany && flag == "--raw-timing") {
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
        else if (wav && flag == "--guidance") {
            result.strengths = parse_strengths(value);
            if (accompany) {
                result.guidance = mrt::guidance_bins(result.strengths[0], result.strengths[1], result.strengths[2]);
            }
        }
        else if (generate && flag == "--seconds") result.seconds = number<double>(value);
        else if (generate && flag == "--notes") result.notes_path = value;
        else if (generate && flag == "--drums") result.drums = parse_drums(value);
        else if (generate && flag == "--continue") result.continue_path = value;
        else if (generate && flag == "--buffer") result.buffer = number<size_t>(value);
        else if (stream && flag == "--stream-lead") result.stream_lead = number<size_t>(value);
        else if (!wav && flag == "--force-tokens") result.forced_path = value;
        else if (!wav && flag == "--logits") result.logits_path = value;
        else if (!accompany && flag == "--stats") result.stats_path = value;
        else if (wav && flag == "--style-tokens") result.style_path = value;
        else if (accompany && !stream && flag == "--prime-bars") result.priming.bars = number<unsigned>(value);
        else if (accompany && !stream && flag == "--prime-bpm") result.priming.bpm = number<double>(value);
        else if (accompany && !stream && flag == "--beats-per-bar") result.priming.beats_per_bar = number<unsigned>(value);
        else if (wav && flag == "--prompt") result.prompts.push_back({value, false});
        else if (wav && flag == "--style-audio") result.prompts.push_back({value, true});
        else if (wav && flag == "--style-weights") result.style_weights = value;
        else if ((stream || generate) && flag == "--live-style") result.live_style = value;
        else if (wav && flag == "--musiccoca") result.musiccoca = value;
        else if (accompany && flag == "--role") {
            const auto role = std::find(roles.begin(), roles.end(), value);
            if (role == roles.end()) {
                throw std::runtime_error("invalid MRT3 role: " + value);
            }
            result.role = role - roles.begin();
        } else {
            throw std::runtime_error("unknown option: " + flag);
        }
    }
    if (mrt::backend_device_name(result.backend).empty()) {
        throw std::runtime_error("backend must be cpu, cuda, vulkan, metal, or an exact CUDA/Vulkan/MTL device name");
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
        const auto row = "conditioning row " + std::to_string(frame);
        const auto condition = parse_values(line, row, model.condition_size());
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
        mrt::Tokens codes;
        try {
            codes = generate_frame(model, condition.data(), condition.size(), args, rng,
                forced.is_open() ? &override_tokens : nullptr, logits_out.is_open() ? &logits_out : nullptr,
                stats.is_open() ? &timing : nullptr);
        } catch (const std::invalid_argument & error) {
            throw std::runtime_error(row + ": " + error.what());
        }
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
    if (std::any_of(style.begin(), style.end(), [](int32_t code) { return code < -1 || code >= mrt::codebook_size; })) {
        throw std::runtime_error("style codes must be -1 to 1023");
    }
    return mrt::accompaniment_condition(args.role, style, args.guidance);
}

void run_wav(const char * model_path, const char * codec_path, const char * input_path,
             const char * output_path, const Options & args) {
    if (std::filesystem::exists(output_path)) {
        throw std::runtime_error("WAV output already exists");
    }
    mrt::OfflineRender settings{model_path, codec_path, args.backend, args.threads,
                                args, args.priming, args.raw_timing};
    const auto condition = wav_conditioning(args, StyleControl(args).tokens());
    mrt::WavExtent source;
    auto audio = mrt::read_wav_48k(input_path, &source);
    settings.priming.bars = mrt::complete_prime_bars(source.frames, source.sample_rate, settings.priming);
    const auto result = mrt::render_offline(settings, std::move(audio), condition);
    if (result.primed_samples_per_channel) {
        std::cerr << "Priming with " << result.primed_samples_per_channel << " input samples per channel\n";
    }
    std::cerr << "SpectroStream encode and codec load: " << result.encode_seconds << " s\n";
    report_generation(result.model_frames, result.generation_seconds);
    const auto started = Clock::now();
    mrt::write_wav_48k(output_path, result.stereo);
    std::cerr << "SpectroStream decode and WAV write: " << result.decode_seconds + seconds_since(started) << " s\n";
}


using mrt::AccompanimentStream;
using mrt::StreamTiming;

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
    mrt::EarlyStream early(stream, lead);
    std::array<uint8_t, values * 2> bytes{};
    StreamTiming previous{};
    while (std::cin.read(reinterpret_cast<char *>(bytes.data()), bytes.size()) || std::cin.gcount()) {
        const size_t n = std::cin.gcount();
        if (n % 4 || std::cin.bad()) throw std::runtime_error("invalid stereo s16le input");
        mrt::PCMFrame input{};
        for (size_t i = 0; i < n / 2; ++i) {
            const auto code = uint16_t(bytes[2*i]) | uint16_t(bytes[2*i + 1]) << 8;
            input[i] = int16_t(code) / 32768.0f;
        }
        const auto pcm = early.reply();
        for (size_t i = 0; i < n / 2; ++i) {
            const auto value = std::clamp(0.5f * pcm[i], -1.0f, 1.0f);
            const auto sample = static_cast<uint16_t>(std::min(std::lround(value * 32768.0f), 32767L));
            bytes[2*i] = sample & 255;
            bytes[2*i + 1] = sample >> 8;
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
        early.advance(input, timed ? &previous : nullptr);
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
    const mrt::OfflineRender settings{model_path, codec_path, args.backend, args.threads, args};
    wav_conditioning(args, style.tokens());  // Checks the role and style codes.
    AccompanimentStream stream(settings, args.role, [&] {
        style.refresh();
        return mrt::StreamControls{style.tokens(), args.guidance, args.temperature, args.top_k};
    });
    if (pipe) {
        stream_pipe(stream, args.stream_lead, args.stream_timing);
    } else {
        stream_file(stream, mrt::read_wav_48k(input_path), output_path, args);
    }
}

std::vector<mrt::TimedNote> read_notes(const std::string & path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("could not open the notes file: " + path);
    std::vector<mrt::TimedNote> notes;
    size_t row = 0;
    for (std::string line; std::getline(input, line);) {
        ++row;
        std::istringstream fields(line);
        if ((fields >> std::ws).eof() || fields.peek() == '#') continue;
        mrt::TimedNote note;
        if (!(fields >> note.start >> note.duration >> note.pitch) || !(fields >> std::ws).eof()) {
            throw std::runtime_error(path + " line " + std::to_string(row) + ": expected start, duration and pitch");
        }
        notes.push_back(note);
    }
    return notes;
}

// What a player can change while MRT2 plays. A reader thread applies commands
// from stdin, and the generator takes a copy for each block.
class LiveControls {
public:
    explicit LiveControls(const Options & args) : options_(args.notes) {
        controls_.temperature = args.temperature;
        controls_.top_k = args.top_k;
        controls_.drums = args.drums;
        set_guidance(args.strengths);
    }

    // Returns false for quit.
    bool apply(const std::string & line) {
        std::istringstream fields(line);
        std::string name, value, extra;
        if (!(fields >> name)) return true;
        fields >> value;
        if (fields >> extra) throw std::runtime_error("unexpected text after " + name + " " + value);
        if (name == "quit") return false;
        if (name == "on") notes_.on(number<int>(value));
        else if (name == "off") notes_.off(number<int>(value));
        else if (name == "all-off") notes_.all_off();
        else {
            std::lock_guard<std::mutex> lock(mutex_);
            auto next = controls_;
            if (name == "drums") next.drums = parse_drums(value);
            else if (name == "notes-only") options_.only = parse_switch(name, value);
            else if (name == "note-onsets") options_.onsets = parse_switch(name, value);
            else if (name == "temperature") next.temperature = number<float>(value);
            else if (name == "top-k") next.top_k = number<int>(value);
            else if (name == "guidance") {
                const auto strengths = parse_strengths(value);
                next.style_guidance = strengths[0];
                next.note_guidance = strengths[1];
                next.drum_guidance = strengths[2];
            } else throw std::runtime_error("unknown command: " + name);
            if (!std::isfinite(next.temperature) || next.temperature < 0 || next.top_k < 1 ||
                next.top_k > mrt::codebook_size) {
                throw std::runtime_error("invalid temperature or top-k");
            }
            mrt::generation_condition(next);  // Checks the guidance ranges.
            controls_ = next;
        }
        return true;
    }

    mrt::GenerationControls next_block(const mrt::StyleTokens & style) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto result = controls_;
        result.style = style;
        result.notes = notes_.next_frame(options_);
        return result;
    }

private:
    void set_guidance(const std::array<float, 3> & strengths) {
        controls_.style_guidance = strengths[0];
        controls_.note_guidance = strengths[1];
        controls_.drum_guidance = strengths[2];
        mrt::generation_condition(controls_);
    }

    std::mutex mutex_;
    mrt::GenerationControls controls_;
    mrt::NoteOptions options_;
    mrt::NoteTracker notes_;
};

struct LiveInput {
    LiveControls controls;
    std::atomic<bool> quit{false};
    explicit LiveInput(const Options & args) : controls(args) {}
};

double percentile(std::vector<double> values, size_t percent) {
    if (values.empty()) return 0;
    const auto at = values.begin() + (values.size() - 1) * percent / 100;
    std::nth_element(values.begin(), at, values.end());
    return *at;
}

void write_pcm16(const mrt::PCMFrame & pcm) {
    std::array<uint8_t, mrt::PCMFrame{}.size() * 2> bytes;
    for (size_t i = 0; i < pcm.size(); ++i) {
        const auto value = std::clamp(pcm[i], -1.0f, 1.0f);
        const auto sample = static_cast<uint16_t>(std::min(std::lround(value * 32768.0f), 32767L));
        bytes[2 * i] = sample & 255;
        bytes[2 * i + 1] = sample >> 8;
    }
    std::cout.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    std::cout.flush();
}

// Returns whether a thread may still be reading stdin.
bool run_generate(const char * model_path, const char * codec_path, const char * output_path, const Options & args) {
    const bool pipe = std::string(output_path) == "-";
    if (!std::isfinite(args.seconds) || args.seconds < 0 || args.seconds > 86400 || (!pipe && args.seconds == 0)) {
        throw std::runtime_error("--generate needs --seconds, up to 86400");
    }
    if (args.pace && args.buffer < 1) throw std::runtime_error("--buffer must be at least 1");
    if (!pipe && std::filesystem::exists(output_path)) throw std::runtime_error("WAV output already exists");
    if (!args.stats_path.empty() && std::filesystem::exists(args.stats_path)) {
        throw std::runtime_error("stats output already exists: " + args.stats_path);
    }
    const auto frames = static_cast<size_t>(
        std::ceil(args.seconds * mrt::codec_sample_rate / mrt::codec_frame_samples - 1e-6));
    if (!pipe && !frames) throw std::runtime_error("--generate needs --seconds, up to 86400");
    if (pipe && !frames && !args.notes_path.empty()) throw std::runtime_error("--notes needs --seconds");
    mrt::default_codec_precision(args.backend);

    std::vector<mrt::Notes> notes;
    if (!args.notes_path.empty()) notes = mrt::note_frames(read_notes(args.notes_path), frames + 1, args.notes);
    std::vector<float> context;
    if (!args.continue_path.empty()) context = mrt::read_wav_48k(args.continue_path);
    const auto input = std::make_shared<LiveInput>(args);
    StyleControl style(args);
    auto controls = [&](size_t frame) {
        style.refresh();
        auto result = input->controls.next_block(style.tokens());
        if (!notes.empty()) result.notes = notes[frame];
        return result;
    };
    const mrt::OfflineRender settings{model_path, codec_path, args.backend, args.threads, args};

    if (!pipe && !args.pace && args.stats_path.empty()) {
        const auto result = mrt::render_generation(settings, frames, controls, std::move(context));
        report_generation(result.model_frames, result.generation_seconds);
        const auto started = Clock::now();
        mrt::write_wav_48k(output_path, result.stereo);
        std::cerr << "SpectroStream decode and WAV write: " << result.decode_seconds + seconds_since(started) << " s\n";
        return false;
    }

#ifdef _WIN32
    if (pipe && _setmode(_fileno(stdout), _O_BINARY) < 0) {
        throw std::runtime_error("could not configure the binary audio pipe");
    }
#endif
    std::ofstream stats;
    if (!args.stats_path.empty()) {
        stats.open(args.stats_path);
        stats << "frame,frame_ms,generate_ms,decode_ms\n";
        if (!stats) throw std::runtime_error("could not open stats output");
    }
    mrt::GenerationStream stream(settings);
    stream.start(controls(0), std::move(context));
    if (pipe) {
        std::cerr << "ready\n";
        // Reading stdin cannot be interrupted, so the thread owns what it touches.
        std::thread([input] {
            for (std::string line; std::getline(std::cin, line);) {
                try {
                    if (!input->controls.apply(line)) {
                        input->quit = true;
                        return;
                    }
                } catch (const std::exception & error) {
                    std::cerr << "Ignoring command: " << error.what() << '\n';
                }
            }
        }).detach();
    }

    // Playback starts once the buffer is full. From then on each block has a
    // deadline, and the generator never works further ahead than the buffer.
    constexpr auto period = std::chrono::milliseconds(40);
    std::vector<float> output;
    std::vector<double> ticks;
    Clock::time_point playback{};
    size_t late = 0, frame = 0;
    double max_late = 0;
    for (; (!frames || frame < frames) && !input->quit; ++frame) {
        if (args.pace && frame >= args.buffer) {
            std::this_thread::sleep_until(playback + period * (static_cast<int64_t>(frame) - static_cast<int64_t>(args.buffer)));
        }
        mrt::PCMFrame pcm;
        mrt::StreamTiming timing{};
        const auto start = Clock::now();
        stream.next(controls(frame + 1), pcm, &timing);
        const auto ready = Clock::now();
        const auto tick = std::chrono::duration<double, std::milli>(ready - start).count();
        if (ticks.size() < 1000000) ticks.push_back(tick);
        if (stats.is_open()) {
            stats << frame + 1 << ',' << tick << ',' << timing[1] / 1000.0 << ',' << timing[2] / 1000.0 << '\n';
        }
        if (args.pace) {
            if (frame + 1 == args.buffer) playback = ready;
            if (frame >= args.buffer) {
                const auto over = std::chrono::duration<double, std::milli>(
                    ready - (playback + period * static_cast<int64_t>(frame))).count();
                if (over > 0) ++late;
                max_late = std::max(max_late, over);
            }
        }
        if (pipe) {
            write_pcm16(pcm);
            if (!std::cout) break;  // The player closed the pipe.
        } else {
            output.insert(output.end(), pcm.begin(), pcm.end());
        }
    }
    if (!pipe) mrt::write_wav_48k(output_path, output);
    if (stats.is_open() && !stats.flush()) throw std::runtime_error("could not finish stats output");
    std::cerr << frame << " blocks, p50 " << percentile(ticks, 50) << " ms, p95 " << percentile(ticks, 95)
              << " ms, slowest " << percentile(ticks, 100) << " ms of 40 ms\n";
    if (args.pace) {
        std::cerr << late << '/' << (frame > args.buffer ? frame - args.buffer : 0) << " playback deadlines missed with "
                  << args.buffer * period.count() << " ms buffered, " << max_late << " ms maximum lateness\n";
    }
    return pipe;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        usage(std::cout);
        return 0;
    }
    const bool stream = argc > 1 && std::string(argv[1]) == "--stream";
    const bool wav = argc > 1 && std::string(argv[1]) == "--wav";
    const bool generate = argc > 1 && std::string(argv[1]) == "--generate";
    const int first_option = wav || stream ? 6 : generate ? 5 : 3;
    if (argc < first_option) {
        usage(std::cerr);
        return 2;
    }
    try {
        const auto args = options(argc, argv, first_option, wav || stream, stream, generate);
        if (stream) {
            run_stream(argv[2], argv[3], argv[4], argv[5], args);
        } else if (generate) {
            if (run_generate(argv[2], argv[3], argv[4], args)) {
                // A normal exit would wait on stdin if its reader is blocked.
                std::cout.flush();
                std::cerr.flush();
                std::_Exit(0);
            }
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
