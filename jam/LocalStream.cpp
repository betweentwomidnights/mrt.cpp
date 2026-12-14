#include "LocalStream.h"

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <optional>
#include <stdexcept>
#include <utility>

namespace mrtjam {
namespace {

static_assert(sampleRate == MRT_STREAM_SAMPLE_RATE_V1);
static_assert(framesPerPacket == MRT_STREAM_BLOCK_FRAMES_V1);
static_assert(samplesPerPacket == MRT_STREAM_CHANNELS_V1 * MRT_STREAM_BLOCK_FRAMES_V1);
static_assert(MRT_STREAM_LEAD_V1 < slots);

std::filesystem::path environmentPath(const wchar_t* name, const std::filesystem::path& fallback = {}) {
  const DWORD capacity = GetEnvironmentVariableW(name, nullptr, 0);
  if (!capacity) return fallback;
  std::wstring value(capacity, L'\0');
  const auto size = GetEnvironmentVariableW(name, value.data(), capacity);
  if (!size || size >= capacity) return fallback;
  value.resize(size);
  return value;
}

class Library {
public:
  Library() = default;
  ~Library() { if (handle_) FreeLibrary(handle_); }
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;

  void load(const std::filesystem::path& path) {
    handle_ = LoadLibraryExW(path.c_str(), nullptr,
                            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!handle_) {
      const auto code = GetLastError();
      throw std::runtime_error("Could not load " + path.filename().u8string() + " (" + std::to_string(code) + ")");
    }
  }

  template <typename T>
  const T* api(const char* symbol, uint32_t version) {
    using Getter = const T* (MRT_CALL *)(uint32_t);
    const auto get = reinterpret_cast<Getter>(GetProcAddress(handle_, symbol));
    const T* result = get ? get(version) : nullptr;
    if (!result || result->abi_version != version || result->size < sizeof(T))
      throw std::runtime_error("Local MRT runtime needs " + std::string(symbol) + " V" + std::to_string(version));
    return result;
  }
private:
  HMODULE handle_ = nullptr;
};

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

std::filesystem::path localRuntimeDirectory() { return environmentPath(L"MRT_JAM_LOCAL_RUNTIME"); }

struct LocalStream::Impl {
  Library runtime;
  Library acceleration;
  const mrt_stream_api_v1* api = nullptr;
  std::unique_ptr<mrt_context, decltype(mrt_api_v1::context_destroy)> context{nullptr, nullptr};
  std::unique_ptr<mrt_stream, decltype(mrt_stream_api_v1::destroy)> stream{nullptr, nullptr};
  std::unique_ptr<StyleWorker> styles;
  std::array<float, samplesPerPacket> pcm{};

  Impl(const StartOptions& options, const LivePrompts& prompts) {
    if (options.model != 0) throw std::invalid_argument("Local Jam uses the MRT3 base checkpoint");
    const auto directory = std::filesystem::absolute(options.localRuntime);
    const auto backend = environmentPath(L"MRT_BACKEND", "cuda").u8string();
    const auto models = std::filesystem::absolute(environmentPath(L"MRT_MODELS_DIR", directory / "models"));
    const auto q4 = models / "magenta-realtime-3-base-Q4_K_M.gguf";
    const auto fallback = std::filesystem::is_regular_file(q4) ? q4 : models / "magenta-realtime-3-base-Q8_0.gguf";
    const auto model = std::filesystem::absolute(environmentPath(L"MRT_MODEL", fallback));
    const auto codec = std::filesystem::absolute(environmentPath(L"MRT_CODEC", models / "spectrostream-mrt3-F32.gguf"));
    const auto musiccoca = std::filesystem::absolute(environmentPath(L"MRT_MUSICCOCA", models / "resources/musiccoca"));
    if (!std::filesystem::is_regular_file(model) || !std::filesystem::is_regular_file(codec))
      throw std::runtime_error("Point MRT_MODELS_DIR at the local MRT3 model and codec GGUFs");

    runtime.load(directory / "mrt-runtime.dll");
    const auto* offline = runtime.api<mrt_api_v1>("mrt_get_api", MRT_ABI_VERSION_1);
    api = runtime.api<mrt_stream_api_v1>("mrt_get_stream_api", MRT_STREAM_ABI_VERSION_1);
    // Load the selected plugin with its own directory on the dependency search path.
    // GGML then discovers the already loaded module beside mrt-runtime.dll.
    std::filesystem::path plugin;
    if (backend == "cuda" || backend.rfind("CUDA", 0) == 0) plugin = directory / "ggml-cuda.dll";
    if (backend == "vulkan" || backend.rfind("Vulkan", 0) == 0) plugin = directory / "ggml-vulkan.dll";
    if (!plugin.empty() && std::filesystem::is_regular_file(plugin)) acceleration.load(plugin);

    const auto modelPath = model.u8string(), codecPath = codec.u8string(), stylePath = musiccoca.u8string();
    mrt_context_config_v1 config{sizeof(config)};
    offline->context_config_init(&config);
    config.model_path = modelPath.c_str();
    config.codec_path = codecPath.c_str();
    config.musiccoca_directory = stylePath.c_str();
    config.backend = backend.c_str();
    mrt_error_v1 error{sizeof(error)};
    mrt_context* createdContext = nullptr;
    check(offline->context_create(&config, &createdContext, &error), error);
    context = {createdContext, offline->context_destroy};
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
    mrt_stream* createdStream = nullptr;
    check(api->create(context.get(), &initial, &createdStream, &error), error);
    stream = {createdStream, api->destroy};
    styles->start();
  }
};

LocalStream::LocalStream(const StartOptions& options, const LivePrompts& prompts)
    : impl_(std::make_unique<Impl>(options, prompts)) {}
LocalStream::~LocalStream() = default;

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
