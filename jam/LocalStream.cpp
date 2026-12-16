#include "LocalStream.h"
#include "Platform.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mrtjam {
namespace {

static_assert(sampleRate == MRT_STREAM_SAMPLE_RATE_V1);
static_assert(framesPerPacket == MRT_STREAM_BLOCK_FRAMES_V1);
static_assert(samplesPerPacket == MRT_STREAM_CHANNELS_V1 * MRT_STREAM_BLOCK_FRAMES_V1);
static_assert(MRT_STREAM_LEAD_V1 < slots);

#if defined(_WIN32)
constexpr const char* runtimeFile = "mrt-runtime.dll";
#elif defined(__APPLE__)
constexpr const char* runtimeFile = "libmrt-runtime.dylib";
#else
constexpr const char* runtimeFile = "libmrt-runtime.so";
#endif

std::filesystem::path environmentPath(const char* name, const std::filesystem::path& fallback) {
  auto value = mrtjam::environmentPath(name);
  return value.empty() ? fallback : value;
}

class Library {
public:
  Library() = default;
  ~Library() {
#if defined(_WIN32)
    if (handle_) FreeLibrary(handle_);
#else
    if (handle_) dlclose(handle_);
#endif
  }
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;

  // Load with the library's own folder on the dependency search path.
  bool open(const std::filesystem::path& path, std::string& error) {
#if defined(_WIN32)
    handle_ = LoadLibraryExW(path.c_str(), nullptr,
                             LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!handle_) error = "Could not load " + utf8(path.filename()) + " (" + std::to_string(GetLastError()) + ")";
#else
    handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle_) {
      const char* detail = dlerror();
      error = "Could not load " + utf8(path.filename()) + (detail ? std::string(": ") + detail : std::string());
    }
#endif
    return handle_ != nullptr;
  }

  void load(const std::filesystem::path& path) {
    std::string error;
    if (!open(path, error)) throw std::runtime_error(error);
  }

  template <typename T>
  const T* api(const char* symbol, uint32_t version) {
    using Getter = const T* (MRT_CALL *)(uint32_t);
#if defined(_WIN32)
    const auto get = reinterpret_cast<Getter>(GetProcAddress(handle_, symbol));
#else
    const auto get = reinterpret_cast<Getter>(dlsym(handle_, symbol));
#endif
    const T* result = get ? get(version) : nullptr;
    if (!result || result->abi_version != version || result->size < sizeof(T))
      throw std::runtime_error("Local MRT runtime needs " + std::string(symbol) + " V" + std::to_string(version));
    return result;
  }
private:
#if defined(_WIN32)
  HMODULE handle_ = nullptr;
#else
  void* handle_ = nullptr;
#endif
};

// The devices auto tries, fastest first. The embedded app's device menu
// names one of them or cpu.
std::vector<std::string> candidateBackends(const std::string& requested) {
  if (!requested.empty() && requested != "auto") return {requested};
#if defined(__APPLE__)
  return {"metal"};
#else
  return {"cuda", "vulkan"};
#endif
}

using StyleTokens = std::array<int32_t, MRT_STYLE_LEVELS_V1>;

void check(mrt_status_v1 status, const mrt_error_v1& error) {
  if (status != MRT_OK) throw std::runtime_error(error.message);
}

class StyleWorker {
public:
  StyleWorker(const mrt_stream_api_v1& api, mrt_context& context) : api_(api), context_(context) {}
  ~StyleWorker() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    available_.notify_one();
    if (thread_.joinable()) thread_.join();
  }

  StyleTokens encode(const LivePrompts& prompts) {
    std::array<mrt_prompt_v1, maxStyles> active;
    uint32_t count = 0;
    for (const auto& prompt : prompts) {
      if (prompt.text.empty() || prompt.weight <= 0) continue;
      active[count++] = {sizeof(mrt_prompt_v1), prompt.text.c_str(), std::min(prompt.weight, 100) / 100.f};
    }
    mrt_error_v1 error{sizeof(error)};
    StyleTokens tokens;
    check(api_.encode_style(&context_, active.data(), count, sizeof(active[0]), 0, tokens.data(), tokens.size(), &error), error);
    return tokens;
  }

  void start() { thread_ = std::thread(&StyleWorker::run, this); }

  void submit(LivePrompts prompts) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      pending_ = std::move(prompts);
      result_.reset();
      ++revision_;
    }
    available_.notify_one();
  }

  struct Result {
    StyleTokens tokens{};
    std::string error;
  };

  std::optional<Result> take() {
    std::lock_guard<std::mutex> lock(mutex_);
    auto next = std::move(result_);
    result_.reset();
    return next;
  }
private:
  void run() {
    for (;;) {
      LivePrompts selected;
      uint64_t revision;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        available_.wait(lock, [this] { return stopping_ || pending_.has_value(); });
        if (stopping_) return;
        selected = std::move(*pending_);
        pending_.reset();
        revision = revision_;
      }
      Result result;
      try {
        result.tokens = encode(selected);
      } catch (const std::exception& error) {
        result.error = error.what();
      }
      std::lock_guard<std::mutex> lock(mutex_);
      if (revision == revision_) result_ = std::move(result);
    }
  }

  const mrt_stream_api_v1& api_;
  mrt_context& context_;
  std::mutex mutex_;
  std::condition_variable available_;
  std::optional<LivePrompts> pending_;
  std::optional<Result> result_;
  uint64_t revision_ = 0;
  bool stopping_ = false;
  std::thread thread_;
};

}

std::filesystem::path localRuntimeDirectory() { return mrtjam::environmentPath("MRT_JAM_LOCAL_RUNTIME"); }

struct LocalStream::Impl {
  Library runtime;
  std::vector<std::unique_ptr<Library>> acceleration;
  const mrt_stream_api_v1* api = nullptr;
  std::unique_ptr<mrt_context, decltype(mrt_api_v1::context_destroy)> context{nullptr, nullptr};
  std::unique_ptr<mrt_stream, decltype(mrt_stream_api_v1::destroy)> stream{nullptr, nullptr};
  std::unique_ptr<StyleWorker> styles;
  std::array<float, samplesPerPacket> pcm{};
  std::string device;

  Impl(const StartOptions& options, const LivePrompts& prompts) {
    if (options.model != 0) throw std::invalid_argument("Local Jam uses the MRT3 base checkpoint");
    const auto directory = std::filesystem::absolute(options.localRuntime);
    const auto requested = options.backend.empty() ? environmentText("MRT_BACKEND") : options.backend;
    const auto models = std::filesystem::absolute(environmentPath("MRT_MODELS_DIR", directory / "models"));
    const auto q4 = models / "magenta-realtime-3-base-Q4_K_M.gguf";
    const auto fallback = std::filesystem::is_regular_file(q4) ? q4 : models / "magenta-realtime-3-base-Q8_0.gguf";
    const auto model = std::filesystem::absolute(
        !options.modelFile.empty() ? options.modelFile : environmentPath("MRT_MODEL", fallback));
    const auto codec = std::filesystem::absolute(
        !options.codecFile.empty() ? options.codecFile : environmentPath("MRT_CODEC", models / "spectrostream-mrt3-F32.gguf"));
    const auto musiccoca = std::filesystem::absolute(
        !options.musiccocaDirectory.empty() ? options.musiccocaDirectory
                                            : environmentPath("MRT_MUSICCOCA", models / "resources/musiccoca"));
    if (!std::filesystem::is_regular_file(model) || !std::filesystem::is_regular_file(codec))
      throw std::runtime_error(options.modelFile.empty() ? "Point MRT_MODELS_DIR at the local MRT3 model and codec GGUFs"
                                                         : "Download the models before starting");

    runtime.load(directory / runtimeFile);
    const auto* offline = runtime.api<mrt_api_v1>("mrt_get_api", MRT_ABI_VERSION_1);
    api = runtime.api<mrt_stream_api_v1>("mrt_get_stream_api", MRT_STREAM_ABI_VERSION_1);
#if defined(_WIN32)
    // Load each GPU backend with its own folder on the dependency search path.
    // GGML then discovers the already loaded module beside mrt-runtime.dll. A
    // backend whose driver is missing fails to load, which only rules it out.
    // The plug-in's runtime names them mrt-<ggml commit>-ggml-cuda.dll.
    std::error_code ignoredError;
    for (const auto& entry : std::filesystem::directory_iterator(directory, ignoredError)) {
      const auto name = entry.path().filename().wstring();
      const bool backend = [&] {
        for (const std::wstring suffix : {L"ggml-cuda.dll", L"ggml-vulkan.dll"})
          if (name.size() >= suffix.size() && _wcsicmp(name.c_str() + name.size() - suffix.size(), suffix.c_str()) == 0)
            return true;
        return false;
      }();
      if (!backend || !entry.is_regular_file(ignoredError)) continue;
      auto library = std::make_unique<Library>();
      std::string ignored;
      if (library->open(entry.path(), ignored)) acceleration.push_back(std::move(library));
    }
#endif

    const auto modelPath = utf8(model), codecPath = utf8(codec), stylePath = utf8(musiccoca);
    std::string failures;
#if defined(__APPLE__)
    const char* platformDefault = "metal";
#else
    const char* platformDefault = "cuda";
#endif
    for (const auto& backend : candidateBackends(requested.empty() ? platformDefault : requested)) {
      mrt_context_config_v1 config{sizeof(config)};
      offline->context_config_init(&config);
      config.model_path = modelPath.c_str();
      config.codec_path = codecPath.c_str();
      config.musiccoca_directory = stylePath.c_str();
      config.backend = backend.c_str();
      mrt_error_v1 error{sizeof(error)};
      mrt_context* createdContext = nullptr;
      if (offline->context_create(&config, &createdContext, &error) == MRT_OK) {
        context = {createdContext, offline->context_destroy};
        device = backend;
        break;
      }
      failures += (failures.empty() ? "" : "; ") + backend + ": " + error.message;
    }
    if (!context) throw std::runtime_error(failures);
    styles = std::make_unique<StyleWorker>(*api, *context);

    mrt_stream_config_v1 initial{sizeof(initial)};
    api->config_init(&initial);
    initial.role = options.role;
    initial.temperature = options.controls.temperature;
    initial.top_k = static_cast<uint32_t>(options.controls.topK);
    initial.style_guidance = options.controls.styleGuidance;
    initial.audio_guidance = options.controls.audioGuidance;
    initial.role_guidance = options.controls.roleGuidance;
    const auto tokens = styles->encode(prompts);
    std::copy(tokens.begin(), tokens.end(), initial.style_tokens);
    mrt_error_v1 error{sizeof(error)};
    mrt_stream* createdStream = nullptr;
    check(api->create(context.get(), &initial, &createdStream, &error), error);
    stream = {createdStream, api->destroy};
    styles->start();
  }
};

LocalStream::LocalStream(const StartOptions& options, const LivePrompts& prompts)
    : impl_(std::make_unique<Impl>(options, prompts)) {}
LocalStream::~LocalStream() = default;

std::string LocalStream::device() const { return impl_->device; }

void LocalStream::setStyles(LivePrompts prompts) { impl_->styles->submit(std::move(prompts)); }

std::optional<std::string> LocalStream::applyStyles() {
  auto next = impl_->styles->take();
  if (!next) return std::nullopt;
  if (!next->error.empty()) return "Could not apply style. " + next->error;
  mrt_error_v1 error{sizeof(error)};
  check(impl_->api->set_style(impl_->stream.get(), next->tokens.data(), next->tokens.size(), &error), error);
  return std::string{};
}

void LocalStream::setControls(const SoundControls& controls) {
  mrt_stream_controls_v1 next{sizeof(next)};
  impl_->api->controls_init(&next);
  next.temperature = controls.temperature;
  next.top_k = static_cast<uint32_t>(controls.topK);
  next.style_guidance = controls.styleGuidance;
  next.audio_guidance = controls.audioGuidance;
  next.role_guidance = controls.roleGuidance;
  mrt_error_v1 error{sizeof(error)};
  check(impl_->api->set_controls(impl_->stream.get(), &next, &error), error);
}

StereoPacket LocalStream::reply() {
  mrt_error_v1 error{sizeof(error)};
  check(impl_->api->reply(impl_->stream.get(), impl_->pcm.data(), framesPerPacket, &error), error);
  StereoPacket out;
  std::transform(impl_->pcm.begin(), impl_->pcm.end(), out.begin(), [](float value) {
    const auto clamped = std::clamp(value * .5f, -1.f, 1.f);
    return static_cast<int16_t>(std::min(std::lround(clamped * 32768.f), 32767L));
  });
  return out;
}

void LocalStream::advance(const StereoPacket& input, mrt_stream_timing_v1* timing) {
  std::transform(input.begin(), input.end(), impl_->pcm.begin(), [](int16_t sample) { return sample / 32768.f; });
  mrt_error_v1 error{sizeof(error)};
  check(impl_->api->advance(impl_->stream.get(), impl_->pcm.data(), framesPerPacket, timing, &error), error);
}

}
