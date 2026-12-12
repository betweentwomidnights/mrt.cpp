#include "cli.h"
#include "mrt/c_api_v1.h"
#include "stream.h"
#include "wav.h"

#include "ggml-backend.h"
#include "httplib.h"
#include "yyjson.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace {

constexpr std::size_t max_body = 256 * 1024 * 1024;
constexpr std::size_t max_frames = 600 * mrt::codec_sample_rate;
constexpr std::size_t audio_bytes = 2 * mrt::PCMFrame{}.size();
using Json = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>;
using MutableJson = std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)>;
using Styles = std::vector<std::pair<std::string, float>>;

std::string env(const char *name, std::string missing = {}) {
    if (const char *value = std::getenv(name)) return value;
    return missing;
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

int role(yyjson_val *root) {
    constexpr std::array<std::string_view, 7> roles{{"bass", "drums", "other", "bass+drums", "bass+other", "drums+other", "bass+drums+other"}};
    const auto requested = string(yyjson_obj_get(root, "role"));
    if (requested.empty()) return MRT_ROLE_ALL;
    const auto found = std::find(roles.begin(), roles.end(), requested);
    if (found == roles.end()) throw std::invalid_argument("invalid accompaniment role");
    return static_cast<int>(found - roles.begin());
}

std::string write_json(yyjson_mut_doc *doc) {
    std::unique_ptr<char, decltype(&std::free)> text(yyjson_mut_write(doc, 0, nullptr), std::free);
    if (!text) throw std::runtime_error("could not create JSON response");
    return text.get();
}

std::string props() {
    ggml_backend_load_all();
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
        yyjson_mut_obj_add_str(doc.get(), item, "type", p.type == GGML_BACKEND_DEVICE_TYPE_CPU ? "CPU" : "GPU");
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
    StyleWorker(const std::string & directory, const Styles & initial) : directory_(directory) {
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
                found = cache_.emplace(text, model_->embed_text(text, 0)).first;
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

std::string sequence_header(uint32_t sequence) {
    std::string header(4, '\0');
    for (unsigned i = 0; i < 4; ++i) header[i] = static_cast<char>((sequence >> (8*i)) & 255);
    return header;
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
    const bool live = yyjson_obj_get(root, "styles") != nullptr;
    auto styles = live ? live_styles(yyjson_obj_get(root, "styles")) : legacy_styles(root);
    const auto lead = yyjson_is_true(yyjson_obj_get(root, "earlyOutput")) ? mrt::max_stream_lead : 0;
    if (!socket.send(std::string("{\"type\":\"loading\"}"))) return;

    StyleWorker style(paths.musiccoca, styles);
    mrt::Conditioning condition{};
    constexpr auto role_pos = mrt::style_levels + mrt::audio_levels;
    condition[role_pos] = role(root);
    condition[role_pos + 1] = 12;
    condition[role_pos + 2] = 6;
    condition[role_pos + 3] = 23;
    mrt::default_codec_precision(paths.backend);
    mrt::AccompanimentStream engine({paths.model, paths.codec, paths.backend}, condition, [&] { return style.tokens(); });
    mrt::EarlyStream stream(engine, lead);
    for (int warm = 0; warm < 16; ++warm) {
        stream.reply();
        stream.advance({});
    }
    if (!socket.send("{\"type\":\"ready\",\"outputLead\":" + std::to_string(lead) +
                     ",\"liveStyles\":" + (live ? "true" : "false") + ",\"timing\":false}")) return;

    uint32_t next = 0;
    while (const auto opcode = socket.read(message)) {
        if (opcode == httplib::ws::ReadResult::Text) {
            const auto change = parse(message);
            auto *value = yyjson_doc_get_root(change.get());
            const auto type = string(yyjson_obj_get(value, "type"));
            if (live && type == "style") {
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
        auto reply = sequence_header(next++);
        if (message.size() != audio_bytes + 4 || message.compare(0, 4, reply)) {
            throw std::invalid_argument("expected an ordered stereo PCM block");
        }
        const auto output = stream.reply();
        reply.resize(4 + audio_bytes);
        for (size_t i = 0; i < output.size(); ++i) {
            const auto clamped = std::clamp(0.5f * output[i], -1.f, 1.f);
            const auto sample = static_cast<uint16_t>(std::min(std::lround(clamped * 32768.f), 32767L));
            reply[4 + 2*i] = static_cast<char>(sample & 255);
            reply[5 + 2*i] = static_cast<char>(sample >> 8);
        }
        if (!socket.send(reply.data(), reply.size())) return;
        stream.advance(pcm_input(std::string_view(message).substr(4)));
    }
}

class OfflineEndpoint {
public:
    explicit OfflineEndpoint(const Paths &paths) : api_(mrt_get_api(MRT_ABI_VERSION_1)) {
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

    void render(const httplib::Request &request, httplib::Response &response) {
        const auto header = request.get_header_value("X-MRT-Settings");
        if (header.empty()) throw std::invalid_argument("provide X-MRT-Settings for the render");
        const auto doc = parse(httplib::decode_uri_component(header));
        auto *root = yyjson_doc_get_root(doc.get());
        const auto model = string(yyjson_obj_get(root, "model"));
        if (!model.empty() && model != "base") throw std::invalid_argument("choose an available model");
        const auto styles = yyjson_obj_get(root, "styles") ? live_styles(yyjson_obj_get(root, "styles")) : legacy_styles(root);
        const auto audio = mrt::decode_wav_stereo(request.body, mrt::codec_sample_rate);
        if (audio.size() / 2 > max_frames) throw std::invalid_argument("maximum input is ten minutes");
        mrt_render_request_v1 options{sizeof(options)};
        api_->render_request_init(&options);
        options.audio = audio.data();
        options.input_frames = audio.size() / 2;
        options.role = role(root);
        if (auto *prime = yyjson_obj_get(root, "priming")) {
            if (!yyjson_is_obj(prime)) throw std::invalid_argument("invalid priming settings");
            options.prime_bars = bounded_int(prime, "bars", 0, 32);
            options.beats_per_bar = bounded_int(prime, "beatsPerBar", 4, 32);
            if (auto *bpm = yyjson_obj_get(prime, "bpm")) options.bpm = number(bpm);
        }
        std::vector<mrt_prompt_v1> prompts;
        for (const auto &[text, value] : styles) prompts.push_back({sizeof(mrt_prompt_v1), text.c_str(), value});
        options.prompts = prompts.data();
        options.prompt_count = static_cast<uint32_t>(prompts.size());

        mrt_error_v1 error{sizeof(error)};
        mrt_render_result_v1 result{sizeof(result)};
        const auto status = api_->render(context_, &options, &result, &error);
        if (status == MRT_INVALID_ARGUMENT) throw std::invalid_argument(error.message);
        if (status != MRT_OK) throw std::runtime_error(error.message);
        std::unique_ptr<mrt_render_result_v1, decltype(api_->render_result_free)> release(&result, api_->render_result_free);
        response.set_header("X-MRT-Primed-Frames", std::to_string(result.primed_frames));
        response.set_content(mrt::encode_wav_48k(result.audio, result.frames * result.channels), "audio/wav");
    }

private:
    const mrt_api_v1 *api_;
    mrt_context *context_{};
};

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
        const int port = mrt::number<int>(env("MRT_PORT", "8765"));
        if (port < 1 || port > 65535) throw std::invalid_argument("invalid MRT_PORT");
        Paths paths;
        OfflineEndpoint offline(paths);
        std::atomic<bool> busy{false};
        httplib::Server server;
        server.set_payload_max_length(max_body);
        server.Get("/health", [&](const auto &, auto &response) {
            response.set_content(std::string("{\"service\":\"darius\",\"version\":\"") + MRT_RUNTIME_VERSION +
                "\",\"busy\":" + (busy ? "true" : "false") +
                ",\"models\":[{\"id\":\"base\",\"label\":\"MRT3 base\"}],\"offline\":true,\"live\":true}", "application/json");
        });
        server.Get("/props", [&](const auto &, auto &response) { response.set_content(props(), "application/json"); });
        server.Post("/render", [&](const auto &request, auto &response) {
            if (!local_origin(request)) { response.status = 403; return; }
            const Reservation reservation(busy);
            if (!reservation) { response.status = 503; return; }
            try {
                offline.render(request, response);
            } catch (const std::invalid_argument &exception) {
                response.status = 400;
                response.set_content(exception.what(), "text/plain");
            } catch (const std::exception &exception) {
                response.status = 500;
                std::cerr << exception.what() << '\n';
                response.set_content("Darius could not render this audio", "text/plain");
            }
        });
        server.WebSocket("/stream", [&](const httplib::Request &request, httplib::ws::WebSocket &socket) {
            if (!local_origin(request)) { socket.close(httplib::ws::CloseStatus::PolicyViolation); return; }
            const Reservation reservation(busy);
            if (!reservation) { socket.send(std::string("{\"type\":\"error\",\"message\":\"Darius is busy\"}")); return; }
            try {
                run_live(socket, paths);
            } catch (const std::exception &exception) {
                std::cerr << exception.what() << '\n';
                socket.send(std::string("{\"type\":\"error\",\"message\":\"Darius could not continue streaming\"}"));
            }
        });
        if (!server.listen("127.0.0.1", port)) throw std::runtime_error("could not listen on loopback");
        return 0;
    } catch (const std::exception &exception) {
        std::cerr << "darius-server: " << exception.what() << '\n';
        return 1;
    }
}
