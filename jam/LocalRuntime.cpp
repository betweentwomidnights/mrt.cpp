#include "LocalRuntime.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <system_error>
#include <utility>

namespace mrtjam {
namespace {

#if defined(_WIN32)
constexpr const char* runtimeFile = "mrt-runtime.dll";
#elif defined(__APPLE__)
constexpr const char* runtimeFile = "libmrt-runtime.dylib";
#else
constexpr const char* runtimeFile = "libmrt-runtime.so";
#endif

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

}

Library::~Library() {
#if defined(_WIN32)
  if (handle_) FreeLibrary(static_cast<HMODULE>(handle_));
#else
  if (handle_) dlclose(handle_);
#endif
}

bool Library::open(const std::filesystem::path& path, std::string& error) {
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

void* Library::find(const char* symbol) const {
#if defined(_WIN32)
  return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle_), symbol));
#else
  return dlsym(handle_, symbol);
#endif
}

LocalRuntime::LocalRuntime(const std::filesystem::path& directory, const RuntimeModels& models, const std::string& backend) {
  std::string error;
  if (!runtime_.open(directory / runtimeFile, error)) throw std::runtime_error(error);
  const auto* offline = runtime_.api<mrt_api_v1>("mrt_get_api", MRT_ABI_VERSION_1);
#if defined(_WIN32)
  // Load each GPU backend with its own folder on the dependency search path.
  // GGML then discovers the already loaded module beside mrt-runtime.dll. A
  // backend whose driver is missing fails to load, which only rules it out.
  // The plug-in's runtime names them mrt-<ggml commit>-ggml-cuda.dll.
  bool cuda = false;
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
    if (!library->open(entry.path(), ignored)) continue;
    if (const auto count = reinterpret_cast<int (*)()>(library->find("ggml_backend_cuda_get_device_count"))) cuda = cuda || count() > 0;
    acceleration_.push_back(std::move(library));
  }
#endif

  const auto modelPath = utf8(models.model), codecPath = utf8(models.codec), stylePath = utf8(models.musiccoca);
  std::string failures;
#if defined(__APPLE__)
  const char* platformDefault = "metal";
#else
  const char* platformDefault = "cuda";
#endif
  auto candidates = candidateBackends(backend.empty() ? platformDefault : backend);
#if defined(_WIN32)
  // A context only opens its device when it is first used, so creating one
  // can't tell auto that CUDA is missing.
  if (!cuda && candidates.size() > 1) candidates.erase(candidates.begin());
#endif
  for (const auto& candidate : candidates) {
    mrt_context_config_v1 config{sizeof(config)};
    offline->context_config_init(&config);
    config.model_path = modelPath.c_str();
    config.codec_path = codecPath.c_str();
    config.musiccoca_directory = stylePath.c_str();
    config.backend = candidate.c_str();
    mrt_error_v1 error{sizeof(error)};
    mrt_context* createdContext = nullptr;
    if (offline->context_create(&config, &createdContext, &error) == MRT_OK) {
      context_ = {createdContext, offline->context_destroy};
      device_ = candidate;
      break;
    }
    failures += (failures.empty() ? "" : "; ") + candidate + ": " + error.message;
  }
  if (!context_) throw std::runtime_error(failures);
}

void check(mrt_status_v1 status, const mrt_error_v1& error) {
  if (status != MRT_OK) throw std::runtime_error(error.message);
}

StyleWorker::~StyleWorker() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  available_.notify_one();
  if (thread_.joinable()) thread_.join();
}

StyleTokens StyleWorker::encode(const LivePrompts& prompts) {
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

void StyleWorker::submit(LivePrompts prompts) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_ = std::move(prompts);
    result_.reset();
    ++revision_;
  }
  available_.notify_one();
}

std::optional<StyleWorker::Result> StyleWorker::take() {
  std::lock_guard<std::mutex> lock(mutex_);
  auto next = std::move(result_);
  result_.reset();
  return next;
}

void StyleWorker::run() {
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

}
