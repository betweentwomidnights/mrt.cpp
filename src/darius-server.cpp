#include "cli.h"
#include "mrt/c_api_v1.h"
#include "runtime.h"
#include "score.h"
#include "stream.h"
#include "transcribe.h"
#include "wav.h"

#include "httplib.h"
#include "yyjson.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace {

constexpr std::size_t max_body = 256 * 1024 * 1024;
// The longest MRT_MAX_SECONDS may be.
constexpr int max_render_seconds = 600;
constexpr std::size_t max_notes = 100000;
constexpr std::size_t max_curve_points = 1000;
// MRT2 remembers about 20 seconds, so longer audio only takes longer to read.
constexpr int context_seconds = 30;
constexpr std::size_t audio_bytes = 2 * mrt::PCMFrame{}.size();
using Json = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>;
using MutableJson = std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)>;
using Styles = std::vector<std::pair<std::string, float>>;
using StyleCurves = std::vector<std::pair<std::string, mrt::Curve>>;

std::string env(const char *name, std::string missing = {}) {
    if (const char *value = std::getenv(name)) return value;
    return missing;
}

// How much of a source an offline render accompanies. Longer audio is rendered
// up to this many seconds, so a host can bound how long one request holds the
// GPU.
int max_seconds() {
    const auto value = env("MRT_MAX_SECONDS");
    if (value.empty()) return max_render_seconds;
    const int seconds = mrt::number<int>(value);
    if (seconds < 1 || seconds > max_render_seconds)
        throw std::invalid_argument("MRT_MAX_SECONDS must be between 1 and 600");
    return seconds;
}

Json parse(std::string_view json) {
    Json doc(yyjson_read(json.data(), json.size(), 0), yyjson_doc_free);
    if (!doc || !yyjson_is_obj(yyjson_doc_get_root(doc.get()))) throw std::invalid_argument("expected a JSON object");
    return doc;
}

std::string string(yyjson_val *value) {
    return yyjson_is_str(value) ? std::string(yyjson_get_str(value), yyjson_get_len(value)) : std::string{};
}

double number(yyjson_val *value) {
    if (!yyjson_is_num(value) || !std::isfinite(yyjson_get_num(value))) throw std::invalid_argument("expected a finite number");
    return yyjson_get_num(value);
}

uint32_t bounded_int(yyjson_val *object, const char *key, uint32_t default_value, uint32_t max) {
    auto *value = yyjson_obj_get(object, key);
    if (!value) return default_value;
    if (!yyjson_is_uint(value) || yyjson_get_uint(value) > max) throw std::invalid_argument(std::string("invalid ") + key);
    return static_cast<uint32_t>(yyjson_get_uint(value));
}

float weight(yyjson_val *value) {
    const auto level = number(value);
    if (level < 0 || level > 1) throw std::invalid_argument("style weights must be between zero and one");
    return static_cast<float>(level);
}

std::string prompt(yyjson_val *value) {
    const auto text = string(value);
    if (text.empty() || text.size() > 1120 || text.find('\0') != std::string::npos ||
        text.find_first_not_of(" \r\n\t") == std::string::npos) throw std::invalid_argument("invalid style prompt text");
    return text;
}

Styles live_styles(yyjson_val *items) {
    if (!yyjson_is_arr(items) || yyjson_arr_size(items) > 4) throw std::invalid_argument("expected up to four live styles");
    Styles styles;
    for (size_t i = 0; i < yyjson_arr_size(items); ++i) {
        auto *item = yyjson_arr_get(items, i);
        styles.emplace_back(prompt(yyjson_obj_get(item, "text")), weight(yyjson_obj_get(item, "weight")));
    }
    return styles;
}

Styles legacy_styles(yyjson_val *root) {
    auto *items = yyjson_obj_get(root, "prompts");
    if (!items) return {};
    if (!yyjson_is_arr(items) || yyjson_arr_size(items) > 4) throw std::invalid_argument("expected up to four prompts");
    Styles styles;
    for (size_t i = 0; i < yyjson_arr_size(items); ++i) styles.emplace_back(prompt(yyjson_arr_get(items, i)), 1);
    if (styles.size() == 2) {
        auto *mix = yyjson_obj_get(root, "mix");
        if (mix) {
            styles[1].second = weight(mix);
            styles[0].second = 1 - styles[1].second;
        }
    }
    return styles;
}

// For /generate, a weight is a number or its curve: [[beat, weight], ...].
StyleCurves style_curves(yyjson_val *root) {
    StyleCurves styles;
    auto *items = yyjson_obj_get(root, "styles");
    if (!items) {
        for (auto &[text, value] : legacy_styles(root)) styles.push_back({text, {{0, value}}});
        return styles;
    }
    if (!yyjson_is_arr(items) || yyjson_arr_size(items) > 4) throw std::invalid_argument("expected up to four styles");
    size_t index, count;
    yyjson_val *item;
    yyjson_arr_foreach(items, index, count, item) {
        mrt::Curve curve;
        auto *level = yyjson_obj_get(item, "weight");
        if (yyjson_is_arr(level)) {
            if (yyjson_arr_size(level) > max_curve_points) throw std::invalid_argument("a style's curve has too many points");
            size_t at, points;
            yyjson_val *point;
            yyjson_arr_foreach(level, at, points, point) {
                if (!yyjson_is_arr(point) || yyjson_arr_size(point) != 2) {
                    throw std::invalid_argument("a style's curve is a list of [beat, weight] points");
                }
                curve.push_back({number(yyjson_arr_get(point, 0)), weight(yyjson_arr_get(point, 1))});
            }
        } else {
            curve.push_back({0, weight(level)});
        }
        mrt::validate_curve(curve);
        styles.emplace_back(prompt(yyjson_obj_get(item, "text")), std::move(curve));
    }
    return styles;
}

int role(yyjson_val *root) {
    constexpr std::array<std::string_view, 7> roles{{"bass", "drums", "other", "bass+drums", "bass+other", "drums+other", "bass+drums+other"}};
    const auto requested = string(yyjson_obj_get(root, "role"));
    if (requested.empty()) return MRT_ROLE_ALL;
    const auto found = std::find(roles.begin(), roles.end(), requested);
    if (found == roles.end()) throw std::invalid_argument("invalid accompaniment role");
    return static_cast<int>(found - roles.begin());
}

// Sampling and guidance a client may set at the start of a render or stream,
// and change during a stream. Absent keys keep their current values.
struct Tuning {
    float temperature = 1;
    uint32_t top_k = 30;
    float style_guidance = 1.4f;
    float audio_guidance = 0.6f;
    float role_guidance = 3.6f;

    Tuning updated(yyjson_val *root) const {
        Tuning next = *this;
        auto read = [&](const char *key, float &value) {
            if (auto *item = yyjson_obj_get(root, key)) value = static_cast<float>(number(item));
        };
        read("temperature", next.temperature);
        read("styleGuidance", next.style_guidance);
        read("audioGuidance", next.audio_guidance);
        read("roleGuidance", next.role_guidance);
        next.top_k = bounded_int(root, "topK", top_k, mrt::codebook_size);
        if (next.temperature < 0 || next.temperature > 10) throw std::invalid_argument("temperature must be between 0 and 10");
        if (next.top_k < 1) throw std::invalid_argument("invalid topK");
        next.guidance();
        return next;
    }

    mrt::Guidance guidance() const { return mrt::guidance_bins(style_guidance, audio_guidance, role_guidance); }

    mrt::StreamControls controls(const mrt::StyleTokens &style) const {
        return {style, guidance(), temperature, static_cast<int>(top_k)};
    }
};

uint32_t seed(yyjson_val *root) {
    return bounded_int(root, "seed", 0, std::numeric_limits<uint32_t>::max());
}

std::string decode_base64(std::string_view text) {
    std::string bytes;
    bytes.reserve(text.size() / 4 * 3);
    uint32_t bits = 0;
    int count = 0;
    std::size_t padding = 0;
    for (const char c : text) {
        const int value = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 :
                          c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' ? 62 : c == '/' ? 63 : -1;
        if (c == '=') { ++padding; continue; }
        if (value < 0 || padding) throw std::invalid_argument("audio_data is not base64");
        bits = bits << 6 | static_cast<uint32_t>(value);
        if ((count += 6) >= 8) bytes.push_back(static_cast<char>(bits >> (count -= 8) & 255));
    }
    if (text.size() % 4 || padding > 2) throw std::invalid_argument("audio_data is not base64");
    return bytes;
}

bool boolean(yyjson_val *root, const char *key, bool missing) {
    auto *value = yyjson_obj_get(root, key);
    if (!value) return missing;
    if (!yyjson_is_bool(value)) throw std::invalid_argument(std::string("invalid ") + key);
    return yyjson_get_bool(value);
}

// What POST /generate asks MRT2 to play.
mrt::ScoreRender score_request(yyjson_val *root, int max_seconds) {
    mrt::ScoreRender score;
    auto real = [&](const char *key, double missing) {
        auto *value = yyjson_obj_get(root, key);
        return value ? number(value) : missing;
    };
    if (auto *notes = yyjson_obj_get(root, "notes")) {
        if (!yyjson_is_arr(notes) || yyjson_arr_size(notes) > max_notes) throw std::invalid_argument("invalid notes");
        size_t index, count;
        yyjson_val *note;
        yyjson_arr_foreach(notes, index, count, note) {
            score.notes.push_back({number(yyjson_obj_get(note, "beat")), number(yyjson_obj_get(note, "beats")),
                                   static_cast<int>(bounded_int(note, "pitch", mrt::note_count, mrt::note_count - 1))});
        }
    }
    score.bpm = real("bpm", 0);
    score.beats_per_bar = static_cast<int>(bounded_int(root, "beatsPerBar", 4, 32));
    score.pulse = real("pulse", 0);
    score.count_in_bars = static_cast<int>(bounded_int(root, "countIn", 0, 8));
    score.note_options.only = boolean(root, "notesOnly", true);
    score.note_options.onsets = boolean(root, "strike", true);

    auto &controls = score.controls;
    controls.temperature = static_cast<float>(real("temperature", controls.temperature));
    controls.top_k = static_cast<int>(bounded_int(root, "topK", controls.top_k, mrt::codebook_size));
    controls.style_guidance = static_cast<float>(real("styleGuidance", controls.style_guidance));
    // The model's own default of 1 leaves out some of the notes.
    controls.note_guidance = static_cast<float>(real("noteGuidance", 5));
    controls.drum_guidance = static_cast<float>(real("drumGuidance", controls.drum_guidance));
    if (controls.temperature < 0 || controls.temperature > 10) throw std::invalid_argument("temperature must be between 0 and 10");
    if (controls.top_k < 1) throw std::invalid_argument("invalid topK");
    if (auto *value = yyjson_obj_get(root, "drums")) {
        const auto drums = string(value);
        if (drums != "on" && drums != "off" && drums != "auto") throw std::invalid_argument("drums must be on, off or auto");
        controls.drums = drums == "on" ? 1 : drums == "off" ? 0 : -1;
    }

    const auto seconds = [&] {
        if (yyjson_obj_get(root, "seconds")) return real("seconds", 0);
        double bars = real("bars", 0);
        if (!yyjson_obj_get(root, "bars")) {
            for (const auto &note : score.notes) bars = std::max(bars, std::ceil((note.beat + note.beats) / score.beats_per_bar - 1e-6));
            if (!bars) throw std::invalid_argument("give the length in bars or seconds");
        }
        if (!(score.bpm >= 30 && score.bpm <= 300)) throw std::invalid_argument("bpm must be between 30 and 300");
        return bars * score.beats_per_bar * 60 / score.bpm;
    }();
    if (!(seconds > 0) || seconds > max_seconds) {
        throw std::invalid_argument("the length must be more than 0 and at most " + std::to_string(max_seconds) + " seconds");
    }
    score.samples = static_cast<std::size_t>(std::llround(seconds * mrt::codec_sample_rate));
    if (auto *audio = yyjson_obj_get(root, "audio_data")) {
        if (!yyjson_is_str(audio)) throw std::invalid_argument("audio_data is not base64");
        score.context = mrt::decode_wav_stereo(decode_base64({yyjson_get_str(audio), yyjson_get_len(audio)}), mrt::codec_sample_rate);
        if (score.context.empty()) throw std::invalid_argument("there is no audio to continue from");
        const auto keep = 2 * static_cast<std::size_t>(context_seconds) * mrt::codec_sample_rate;
        if (score.context.size() > keep) score.context.erase(score.context.begin(), score.context.end() - keep);
    }
    mrt::validate_score(score);
    return score;
}

std::string write_json(yyjson_mut_doc *doc) {
    std::unique_ptr<char, decltype(&std::free)> text(yyjson_mut_write(doc, 0, nullptr), std::free);
    if (!text) throw std::runtime_error("could not create JSON response");
    return text.get();
}

std::string props() {
    mrt::load_backends();
    MutableJson doc(yyjson_mut_doc_new(nullptr), yyjson_mut_doc_free);
    auto *root = yyjson_mut_obj(doc.get());
    yyjson_mut_doc_set_root(doc.get(), root);
    yyjson_mut_obj_add_str(doc.get(), root, "service", "darius");
    yyjson_mut_obj_add_str(doc.get(), root, "version", MRT_RUNTIME_VERSION);
    auto *devices = yyjson_mut_obj_add_arr(doc.get(), root, "devices");
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const auto device = ggml_backend_dev_get(i);
        struct ggml_backend_dev_props p{};
        ggml_backend_dev_get_props(device, &p);
        auto *item = yyjson_mut_obj(doc.get());
        yyjson_mut_arr_append(devices, item);
        yyjson_mut_obj_add_str(doc.get(), item, "backend", ggml_backend_reg_name(ggml_backend_dev_backend_reg(device)));
        yyjson_mut_obj_add_str(doc.get(), item, "name", p.name);
        yyjson_mut_obj_add_str(doc.get(), item, "description", p.description);
        // The same names as audiocraft.cpp's probe, which gary4local reads.
        yyjson_mut_obj_add_str(doc.get(), item, "type", p.type == GGML_BACKEND_DEVICE_TYPE_CPU ? "cpu" :
                               p.type == GGML_BACKEND_DEVICE_TYPE_IGPU ? "igpu" :
                               p.type == GGML_BACKEND_DEVICE_TYPE_GPU ? "gpu" : "accel");
        yyjson_mut_obj_add_uint(doc.get(), item, "memory_total_bytes", p.memory_total);
    }
    return write_json(doc.get());
}

struct Paths {
    const std::filesystem::path models = env("MRT_MODELS_DIR", "models");
    const std::string q4 = (models / "magenta-realtime-3-base-Q4_K_M.gguf").string();
    const std::string model = env("MRT_MODEL", std::filesystem::is_regular_file(q4) ? q4 :
        (models / "magenta-realtime-3-base-Q8_0.gguf").string());
    const std::string codec = env("MRT_CODEC", (models / "spectrostream-mrt3-F32.gguf").string());
    const std::string musiccoca = env("MRT_MUSICCOCA", (models / "musiccoca").string());
    const std::string backend = env("MRT_BACKEND", "cuda");
    const std::string mrt2_base = env("MRT2_MODEL", generation_model("base"));
    const std::string mrt2_small = generation_model("small");
    const mrt::Transcriber transcriber{env("MRT_TRANSCRIBER"), env("MRT_TRANSCRIPTION_MODEL"), backend == "cpu"};

    // MRT2 runs without MRT3, so MRT3 may not be there.
    bool has_mrt3() const {
        std::error_code ignored;
        return std::filesystem::is_regular_file(model, ignored);
    }

    // The MRT2 checkpoints /generate can use, best first.
    std::vector<std::array<std::string, 3>> generation_models() const {
        std::vector<std::array<std::string, 3>> found;
        std::error_code ignored;
        if (std::filesystem::is_regular_file(mrt2_base, ignored)) found.push_back({"mrt2-base", "MRT2 base", mrt2_base});
        if (std::filesystem::is_regular_file(mrt2_small, ignored)) found.push_back({"mrt2-small", "MRT2 small", mrt2_small});
        return found;
    }

private:
    std::string generation_model(const std::string &size) const {
        const auto stem = "magenta-realtime-2-" + size;
        const auto reduced = models / (stem + "-Q4_K_M.gguf");
        std::error_code ignored;
        return (std::filesystem::is_regular_file(reduced, ignored) ? reduced : models / (stem + "-Q8_0.gguf")).string();
    }
};

bool local_origin(const httplib::Request &request) {
    const auto host = request.get_header_value("Host");
    const auto colon = host.find(':');
    const auto name = host.substr(0, colon);
    const auto origin = request.get_header_value("Origin");
    return (name == "localhost" || name == "127.0.0.1") && (origin.empty() || origin == "http://" + host);
}

class StyleWorker {
public:
    StyleWorker(const std::string & directory, const Styles & initial, uint32_t seed)
        : directory_(directory), seed_(seed) {
        tokens_ = encode(initial);
        worker_ = std::thread([this] { work(); });
    }

    ~StyleWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            done_ = true;
        }
        ready_.notify_one();
        worker_.join();
    }

    mrt::StyleTokens tokens() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return tokens_;
    }

    void submit(Styles styles) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            pending_ = std::move(styles);
        }
        ready_.notify_one();
    }

private:
    mrt::StyleTokens encode(const Styles &styles) {
        std::vector<mrt::StyleEmbedding> embeddings;
        std::vector<float> weights;
        for (const auto &[text, value] : styles) {
            if (value == 0) continue;
            if (!model_) model_ = std::make_unique<mrt::MusicCoCa>(directory_);
            auto found = cache_.find(text);
            if (found == cache_.end()) {
                if (cache_.size() >= 32) cache_.clear();
                found = cache_.emplace(text, model_->embed_text(text, seed_)).first;
            }
            embeddings.push_back(found->second);
            weights.push_back(value);
        }
        if (!embeddings.empty()) return model_->blend(embeddings, weights);
        mrt::StyleTokens masked{};
        masked.fill(-1);
        return masked;
    }

    void work() {
        for (;;) {
            Styles selected;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                ready_.wait(lock, [this] { return done_ || pending_.has_value(); });
                if (done_) return;
                selected = std::move(*pending_);
                pending_.reset();
            }
            try {
                const auto next = encode(selected);
                std::lock_guard<std::mutex> lock(mutex_);
                if (!pending_) tokens_ = next;
            } catch (const std::exception &exception) {
                std::cerr << "Could not apply live style: " << exception.what() << '\n';
            }
        }
    }

    std::string directory_;
    uint32_t seed_;
    std::unique_ptr<mrt::MusicCoCa> model_;
    std::unordered_map<std::string, mrt::StyleEmbedding> cache_;
    mutable std::mutex mutex_;
    std::condition_variable ready_;
    std::optional<Styles> pending_;
    mrt::StyleTokens tokens_{};
    bool done_ = false;
    std::thread worker_;
};

mrt::PCMFrame pcm_input(std::string_view source) {
    mrt::PCMFrame frame{};
    for (size_t i = 0; i < frame.size(); ++i) {
        const auto value = static_cast<uint8_t>(source[2*i]) | uint16_t(static_cast<uint8_t>(source[2*i+1])) << 8;
        frame[i] = static_cast<int16_t>(value) / 32768.f;
    }
    return frame;
}

void append_u32(std::string &packet, uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) packet.push_back(static_cast<char>((value >> (8*i)) & 255));
}

using StreamClock = std::chrono::steady_clock;

uint32_t elapsed_us(StreamClock::time_point from, StreamClock::time_point to) {
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(to - from).count();
    return static_cast<uint32_t>(std::min<int64_t>(us, std::numeric_limits<uint32_t>::max()));
}

struct LiveMessage {
    httplib::ws::ReadResult opcode = httplib::ws::ReadResult::Fail;
    std::string body;
    StreamClock::time_point arrived{};
};

class LiveMessages {
public:
    LiveMessages(httplib::ws::WebSocket &socket, bool timed) : socket_(socket) {
        if (timed) reader_ = std::thread([this] { read_ahead(); });
    }

    ~LiveMessages() {
        if (!reader_.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            if (!done_) socket_.interrupt();
        }
        changed_.notify_all();
        reader_.join();
    }

    LiveMessage next() {
        if (!reader_.joinable()) {
            LiveMessage message;
            message.opcode = socket_.read(message.body);
            return message;
        }
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [this] { return done_ || !queue_.empty(); });
        if (queue_.empty()) {
            if (error_) std::rethrow_exception(error_);
            return {};
        }
        auto message = std::move(queue_.front());
        queue_.pop_front();
        changed_.notify_one();
        return message;
    }
private:
    void read_ahead() {
        std::exception_ptr error;
        try {
            for (;;) {
                LiveMessage message;
                if (!(message.opcode = socket_.read(message.body))) break;
                message.arrived = StreamClock::now();
                std::unique_lock<std::mutex> lock(mutex_);
                changed_.wait(lock, [this] { return stopping_ || queue_.size() < 16; });
                if (stopping_) break;
                queue_.push_back(std::move(message));
                changed_.notify_one();
            }
        } catch (...) {
            error = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            error_ = error;
            done_ = true;
        }
        changed_.notify_all();
    }

    httplib::ws::WebSocket &socket_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<LiveMessage> queue_;
    std::exception_ptr error_;
    bool stopping_ = false;
    bool done_ = false;
    std::thread reader_;
};

void exchange_live(httplib::ws::WebSocket &socket, mrt::EarlyStream &stream, StyleWorker &style,
                   Styles &styles, Tuning &tuning, bool live, bool timed) {
    LiveMessages messages(socket, timed);
    mrt::StreamTiming previous{};
    uint32_t next = 0;
    try {
        for (auto message = messages.next(); message.opcode; message = messages.next()) {
            if (message.opcode == httplib::ws::ReadResult::Text) {
                const auto change = parse(message.body);
                auto *value = yyjson_doc_get_root(change.get());
                const auto type = string(yyjson_obj_get(value, "type"));
                if (type == "controls") {
                    // Keep playing through a bad value, as with a style that fails to encode.
                    try {
                        tuning = tuning.updated(value);
                    } catch (const std::invalid_argument &error) {
                        std::cerr << "Ignoring live controls: " << error.what() << '\n';
                    }
                } else if (live && type == "style") {
                    style.submit(live_styles(yyjson_obj_get(value, "styles")));
                } else if (!live && styles.size() == 2 && type == "mix") {
                    styles[1].second = weight(yyjson_obj_get(value, "value"));
                    styles[0].second = 1 - styles[1].second;
                    style.submit(styles);
                } else {
                    throw std::invalid_argument("unexpected style control");
                }
                continue;
            }
            const auto started = timed ? StreamClock::now() : StreamClock::time_point{};
            std::string reply;
            reply.reserve(4 + audio_bytes + (timed ? 20 : 0));
            append_u32(reply, next++);
            if (message.body.size() != audio_bytes + 4 || message.body.compare(0, 4, reply)) {
                throw std::invalid_argument("expected an ordered stereo PCM block");
            }
            const auto output = stream.reply();
            for (const auto value : output) {
                const auto clamped = std::clamp(0.5f * value, -1.f, 1.f);
                const auto sample = static_cast<uint16_t>(std::min(std::lround(clamped * 32768.f), 32767L));
                reply.push_back(static_cast<char>(sample & 255));
                reply.push_back(static_cast<char>(sample >> 8));
            }
            if (timed) {
                for (const auto us : previous) append_u32(reply, us);
                append_u32(reply, elapsed_us(message.arrived, started));
                append_u32(reply, elapsed_us(started, StreamClock::now()));
            }
            if (!socket.send(reply.data(), reply.size())) return;
            stream.advance(pcm_input(std::string_view(message.body).substr(4)), timed ? &previous : nullptr);
        }
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        socket.send(std::string("{\"type\":\"error\",\"message\":\"darius could not continue streaming\"}"));
    }
}

void run_live(httplib::ws::WebSocket & socket, const Paths &paths) {
    std::string message;
    if (socket.read(message) != httplib::ws::ReadResult::Text) throw std::invalid_argument("expected start settings");
    const auto doc = parse(message);
    auto *root = yyjson_doc_get_root(doc.get());
    if (string(yyjson_obj_get(root, "type")) != "start") throw std::invalid_argument("expected start settings");
    if (yyjson_obj_get(root, "priming")) throw std::invalid_argument("priming is available for offline renders");
    const auto model = string(yyjson_obj_get(root, "model"));
    if (!model.empty() && model != "base") throw std::invalid_argument("choose an available model");
    if (!paths.has_mrt3()) {
        socket.send(std::string("{\"type\":\"error\",\"message\":\"darius has no MRT3 model yet\"}"));
        return;
    }
    const bool live = yyjson_obj_get(root, "styles") != nullptr;
    auto styles = live ? live_styles(yyjson_obj_get(root, "styles")) : legacy_styles(root);
    const auto lead = yyjson_is_true(yyjson_obj_get(root, "earlyOutput")) ? mrt::max_stream_lead : 0;
    const bool timed = yyjson_is_true(yyjson_obj_get(root, "timing"));
    auto tuning = Tuning{}.updated(root);
    mrt::OfflineRender settings{paths.model, paths.codec, paths.backend};
    settings.sampling.seed = seed(root);
    const auto target = role(root);
    if (!socket.send(std::string("{\"type\":\"loading\"}"))) return;

    StyleWorker style(paths.musiccoca, styles, settings.sampling.seed);
    mrt::default_codec_precision(paths.backend);
    mrt::AccompanimentStream engine(settings, target, [&] { return tuning.controls(style.tokens()); });
    mrt::EarlyStream stream(engine, lead);
    stream.warm_up();
    if (!socket.send("{\"type\":\"ready\",\"outputLead\":" + std::to_string(lead) +
                     ",\"liveStyles\":" + (live ? "true" : "false") + ",\"controls\":true,\"timing\":" +
                     (timed ? "true}" : "false}"))) return;
    exchange_live(socket, stream, style, styles, tuning, live, timed);
}

// What /health reports while an offline render runs, so a client waiting on
// /render can show progress. Encoding and decoding are single calls with fixed
// shares; generation advances with each model frame.
class RenderProgress {
public:
    void start() { percent_ = 0; stage_ = MRT_RENDER_ENCODING; active_ = true; }
    void stop() { active_ = false; }

    static void MRT_CALL update(void *self, uint32_t stage, uint64_t completed, uint64_t total) {
        auto &progress = *static_cast<RenderProgress *>(self);
        constexpr int start[]{0, 5, 90}, share[]{5, 85, 10};
        if (stage > MRT_RENDER_DECODING || total == 0) return;
        const int percent = start[stage] + static_cast<int>(share[stage] * std::min(completed, total) / total);
        progress.stage_ = static_cast<int>(stage);
        int previous = progress.percent_.load();
        while (percent > previous && !progress.percent_.compare_exchange_weak(previous, percent)) {}
    }

    // A ",\"progress\":{...}" member for /health, or nothing when idle.
    std::string member() const {
        if (!active_) return {};
        constexpr const char *stages[]{"encoding", "generating", "decoding"};
        return ",\"progress\":{\"stage\":\"" + std::string(stages[stage_.load()]) +
               "\",\"percent\":" + std::to_string(percent_.load()) + "}";
    }

private:
    std::atomic<bool> active_{false};
    std::atomic<int> stage_{MRT_RENDER_ENCODING};
    std::atomic<int> percent_{0};
};

class OfflineEndpoint {
public:
    OfflineEndpoint(const Paths &paths, int max_seconds)
        : api_(mrt_get_api(MRT_ABI_VERSION_1)), paths_(paths), max_seconds_(max_seconds) {
        mrt_context_config_v1 config{sizeof(config)};
        api_->context_config_init(&config);
        config.model_path = paths.model.c_str();
        config.codec_path = paths.codec.c_str();
        config.backend = paths.backend.c_str();
        config.musiccoca_directory = paths.musiccoca.c_str();
        mrt_error_v1 error{sizeof(error)};
        if (api_->context_create(&config, &context_, &error) != MRT_OK) throw std::runtime_error(error.message);
    }

    ~OfflineEndpoint() { api_->context_destroy(context_); }

    void render(const httplib::Request &request, httplib::Response &response, RenderProgress &progress) {
        const auto header = request.get_header_value("X-MRT-Settings");
        if (header.empty()) throw std::invalid_argument("provide X-MRT-Settings for the render");
        const auto doc = parse(httplib::decode_uri_component(header));
        auto *root = yyjson_doc_get_root(doc.get());
        const auto model = string(yyjson_obj_get(root, "model"));
        if (!model.empty() && model != "base") throw std::invalid_argument("choose an available model");
        if (!paths_.has_mrt3()) throw std::invalid_argument("darius has no MRT3 model yet");
        const auto styles = yyjson_obj_get(root, "styles") ? live_styles(yyjson_obj_get(root, "styles")) : legacy_styles(root);
        mrt::WavExtent source;
        auto audio = mrt::decode_wav_stereo(request.body, mrt::codec_sample_rate, &source);
        const auto limit = static_cast<std::size_t>(max_seconds_) * mrt::codec_sample_rate;
        const bool truncated = audio.size() / 2 > limit;
        if (truncated) {
            audio.resize(2 * limit);
            source.frames = std::min<std::size_t>(source.frames, static_cast<std::size_t>(max_seconds_) * source.sample_rate);
        }
        mrt_render_request_v1 options{sizeof(options)};
        api_->render_request_init(&options);
        options.audio = audio.data();
        options.input_frames = audio.size() / 2;
        options.role = role(root);
        options.seed = seed(root);
        const auto tuning = Tuning{}.updated(root);
        options.temperature = tuning.temperature;
        options.top_k = tuning.top_k;
        options.style_guidance = tuning.style_guidance;
        options.audio_guidance = tuning.audio_guidance;
        options.role_guidance = tuning.role_guidance;
        if (auto *prime = yyjson_obj_get(root, "priming")) {
            if (!yyjson_is_obj(prime)) throw std::invalid_argument("invalid priming settings");
            options.prime_bars = bounded_int(prime, "bars", 0, 32);
            options.beats_per_bar = bounded_int(prime, "beatsPerBar", 4, 32);
            if (auto *bpm = yyjson_obj_get(prime, "bpm")) options.bpm = number(bpm);
            const mrt::Priming requested{options.bpm, options.prime_bars, options.beats_per_bar};
            options.prime_bars = mrt::complete_prime_bars(source.frames, source.sample_rate, requested);
        }
        const auto prompts = style_prompts(styles);
        options.prompts = prompts.data();
        options.prompt_count = static_cast<uint32_t>(prompts.size());

        options.progress = &RenderProgress::update;
        options.callback_user = &progress;

        mrt_error_v1 error{sizeof(error)};
        mrt_render_result_v1 result{sizeof(result)};
        progress.start();
        const auto status = api_->render(context_, &options, &result, &error);
        progress.stop();
        if (status == MRT_INVALID_ARGUMENT) throw std::invalid_argument(error.message);
        if (status != MRT_OK) throw std::runtime_error(error.message);
        std::unique_ptr<mrt_render_result_v1, decltype(api_->render_result_free)> release(&result, api_->render_result_free);
        response.set_header("X-MRT-Primed-Frames", std::to_string(result.primed_frames));
        response.set_header("X-MRT-Seed", std::to_string(options.seed));
        if (truncated) response.set_header("X-MRT-Truncated-Seconds", std::to_string(max_seconds_));
        response.set_content(mrt::encode_wav_48k(result.audio, result.frames * result.channels), "audio/wav");
    }

    void generate(const httplib::Request &request, httplib::Response &response, RenderProgress &progress) {
        const auto doc = parse(request.body);
        auto *root = yyjson_doc_get_root(doc.get());
        const auto models = paths_.generation_models();
        const auto wanted = string(yyjson_obj_get(root, "model"));
        const auto model = std::find_if(models.begin(), models.end(),
                                        [&](const auto &item) { return wanted.empty() || item[0] == wanted; });
        if (model == models.end()) throw std::invalid_argument("choose an installed MRT2 model");
        auto score = score_request(root, max_seconds_);
        mrt::OfflineRender settings{(*model)[2], paths_.codec, paths_.backend};
        settings.sampling.seed = seed(root);

        const auto curves = style_curves(root);
        const bool changes = std::any_of(curves.begin(), curves.end(), [](const auto &style) { return style.second.size() > 1; });
        Styles styles;
        const auto encode = [&](double beat) {
            Styles next;
            for (const auto &[text, curve] : curves) next.emplace_back(text, static_cast<float>(mrt::curve_at(curve, beat)));
            if (changes) {
                // Only the balance counts. In steps this small, a slow fade needs few new styles.
                float total = 0;
                for (const auto &style : next) total += style.second;
                for (auto &style : next) style.second = total > 0 ? std::round(100 * style.second / total) / 100 : 0;
                if (next == styles) return score.controls.style;
            }
            styles = std::move(next);
            const auto prompts = style_prompts(styles);
            mrt_error_v1 error{sizeof(error)};
            const auto status = mrt_get_stream_api(MRT_STREAM_ABI_VERSION_1)->encode_style(
                context_, prompts.data(), static_cast<uint32_t>(prompts.size()), sizeof(mrt_prompt_v1),
                settings.sampling.seed, score.controls.style.data(), mrt::style_levels, &error);
            if (status == MRT_INVALID_ARGUMENT) throw std::invalid_argument(error.message);
            if (status != MRT_OK) throw std::runtime_error(error.message);
            return score.controls.style;
        };
        progress.start();
        struct Stop { RenderProgress &progress; ~Stop() { progress.stop(); } } stop{progress};
        encode(0);
        if (changes) score.style_at = encode;
        mrt::validate_score(score);
        const auto result = mrt::render_score(settings, score, [&](mrt::RenderStage stage, size_t completed, size_t total) {
            RenderProgress::update(&progress, static_cast<uint32_t>(stage), completed, total);
        });
        response.set_header("X-MRT-Seed", std::to_string(settings.sampling.seed));
        response.set_content(mrt::encode_wav_48k(result.stereo.data(), result.stereo.size()), "audio/wav");
    }

    // The notes in a recording, ready to send to /generate.
    void transcribe(const httplib::Request &request, httplib::Response &response, RenderProgress &) {
        if (!paths_.transcriber.available()) throw std::invalid_argument("darius has no transcriber installed");
        const auto doc = parse(request.body);
        auto *root = yyjson_doc_get_root(doc.get());
        auto *audio = yyjson_obj_get(root, "audio_data");
        auto *tempo = yyjson_obj_get(root, "bpm");
        const double bpm = tempo ? number(tempo) : 0;
        if (!(bpm >= 30 && bpm <= 300)) throw std::invalid_argument("bpm must be between 30 and 300");
        if (!yyjson_is_str(audio)) throw std::invalid_argument("audio_data is not base64");
        const auto stereo = mrt::decode_wav_stereo(decode_base64({yyjson_get_str(audio), yyjson_get_len(audio)}), mrt::codec_sample_rate);
        const double seconds = static_cast<double>(stereo.size() / 2) / mrt::codec_sample_rate;
        if (stereo.empty()) throw std::invalid_argument("there is no audio to transcribe");
        if (seconds > max_seconds_) throw std::invalid_argument("darius transcribes at most " + std::to_string(max_seconds_) + " seconds");
        const auto heard = mrt::transcribe(paths_.transcriber, stereo, bpm);

        MutableJson result(yyjson_mut_doc_new(nullptr), yyjson_mut_doc_free);
        auto *out = yyjson_mut_obj(result.get());
        yyjson_mut_doc_set_root(result.get(), out);
        yyjson_mut_obj_add_real(result.get(), out, "seconds", seconds);
        yyjson_mut_obj_add_real(result.get(), out, "bpm", bpm);
        const auto add = [&](const char *name, const std::vector<mrt::BeatNote> &notes) {
            auto *list = yyjson_mut_obj_add_arr(result.get(), out, name);
            for (const auto &note : notes) {
                auto *item = yyjson_mut_arr_add_obj(result.get(), list);
                yyjson_mut_obj_add_real(result.get(), item, "beat", note.beat);
                yyjson_mut_obj_add_real(result.get(), item, "beats", note.beats);
                yyjson_mut_obj_add_int(result.get(), item, "pitch", note.pitch);
            }
        };
        add("melody", heard.melody);
        add("chords", heard.chords);
        response.set_content(write_json(result.get()), "application/json");
    }

private:
    static std::vector<mrt_prompt_v1> style_prompts(const Styles &styles) {
        std::vector<mrt_prompt_v1> prompts;
        for (const auto &[text, value] : styles) prompts.push_back({sizeof(mrt_prompt_v1), text.c_str(), value});
        return prompts;
    }

    const mrt_api_v1 *api_;
    const Paths &paths_;
    const int max_seconds_;
    mrt_context *context_{};
};

// The MRT2 models for /health, listed apart from the MRT3 model that /render and /stream use.
std::string generation_models(const Paths &paths) {
    std::string list;
    for (const auto &[id, label, path] : paths.generation_models()) {
        list += (list.empty() ? "" : ",") + ("{\"id\":\"" + id) + "\",\"label\":\"" + label + "\"}";
    }
    return "[" + list + "]";
}

class Reservation {
public:
    explicit Reservation(std::atomic<bool> &busy) : busy_(busy) {
        bool idle = false;
        held_ = busy_.compare_exchange_strong(idle, true);
    }
    ~Reservation() { if (held_) busy_.store(false); }
    explicit operator bool() const { return held_; }
private:
    std::atomic<bool> &busy_;
    bool held_;
};

}  // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--version") {
            std::cout << MRT_RUNTIME_VERSION << '\n';
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--props") {
            std::cout << props() << '\n';
            return 0;
        }
        if (argc != 1) throw std::invalid_argument("usage: darius-server [--version | --props]");
        const int port = mrt::number<int>(env("MRT_PORT", "8008"));
        if (port < 1 || port > 65535) throw std::invalid_argument("invalid MRT_PORT");
        Paths paths;
        const int limit = max_seconds();
        OfflineEndpoint offline(paths, limit);
        std::atomic<bool> busy{false};
        RenderProgress progress;
        httplib::Server server;
        server.set_payload_max_length(max_body);
        server.Get("/health", [&](const auto &, auto &response) {
            response.set_content(std::string("{\"service\":\"darius\",\"version\":\"") + MRT_RUNTIME_VERSION +
                "\",\"busy\":" + (busy ? "true" : "false") +
                ",\"models\":" + (paths.has_mrt3() ? "[{\"id\":\"base\",\"label\":\"MRT3 base\"}]" : "[]") +
                ",\"offline\":true,\"live\":true" +
                ",\"generateModels\":" + generation_models(paths) + ",\"styleCurves\":true" +
                ",\"transcribes\":" + (paths.transcriber.available() ? "true" : "false") +
                ",\"maxSeconds\":" + std::to_string(limit) +
                progress.member() + "}", "application/json");
        });
        server.Get("/props", [&](const auto &, auto &response) { response.set_content(props(), "application/json"); });
        const auto offline_post = [&](const char *path, auto operation, const char *failure) {
            server.Post(path, [&, operation, failure](const httplib::Request &request, httplib::Response &response) {
                if (!local_origin(request)) { response.status = 403; return; }
                const Reservation reservation(busy);
                if (!reservation) { response.status = 503; return; }
                try {
                    (offline.*operation)(request, response, progress);
                } catch (const std::invalid_argument &exception) {
                    response.status = 400;
                    response.set_content(exception.what(), "text/plain");
                } catch (const std::exception &exception) {
                    response.status = 500;
                    std::cerr << exception.what() << '\n';
                    response.set_content(failure, "text/plain");
                }
            });
        };
        offline_post("/render", &OfflineEndpoint::render, "darius could not render this audio");
        offline_post("/generate", &OfflineEndpoint::generate, "darius could not render this audio");
        offline_post("/transcribe", &OfflineEndpoint::transcribe, "darius could not transcribe this audio");
        server.WebSocket("/stream", [&](const httplib::Request &request, httplib::ws::WebSocket &socket) {
            if (!local_origin(request)) { socket.close(httplib::ws::CloseStatus::PolicyViolation); return; }
            const Reservation reservation(busy);
            if (!reservation) { socket.send(std::string("{\"type\":\"error\",\"message\":\"darius is busy\"}")); return; }
            try {
                run_live(socket, paths);
            } catch (const std::exception &exception) {
                std::cerr << exception.what() << '\n';
                socket.send(std::string("{\"type\":\"error\",\"message\":\"darius could not continue streaming\"}"));
            }
        });
        if (!server.listen("127.0.0.1", port)) throw std::runtime_error("could not listen on loopback");
        return 0;
    } catch (const std::exception &exception) {
        std::cerr << "darius-server: " << exception.what() << '\n';
        return 1;
    }
}
