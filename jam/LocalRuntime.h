#pragma once

#include "Platform.h"
#include "SparkStream.h"
#include "mrt/c_api_v1.h"

#include <condition_variable>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

// Loads mrt-runtime and its GPU backends into this process, for LocalStream
// and KeysEngine.
namespace mrtjam {

class Library {
public:
  Library() = default;
  ~Library();
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;
  // Load with the library's own folder on the dependency search path.
  bool open(const std::filesystem::path& path, std::string& error);

  template <typename T>
  const T* api(const char* symbol, uint32_t version) const {
    using Getter = const T* (MRT_CALL *)(uint32_t);
    const auto get = reinterpret_cast<Getter>(find(symbol));
    const T* result = get ? get(version) : nullptr;
    if (!result || result->abi_version != version || result->size < sizeof(T))
      throw std::runtime_error("Local MRT runtime needs " + std::string(symbol) + " V" + std::to_string(version));
    return result;
  }
  // Null when the library has no such symbol.
  void* find(const char* symbol) const;
private:
  void* handle_ = nullptr;
};

struct RuntimeModels {
  std::filesystem::path model, codec, musiccoca;
};

// The runtime in a folder, with a context on the first device that works.
// backend is auto, cuda, vulkan, metal, cpu or a device name. Empty means the
// platform's own, cuda or metal.
class LocalRuntime {
public:
  LocalRuntime(const std::filesystem::path& directory, const RuntimeModels& models, const std::string& backend);
  template <typename T>
  const T* api(const char* symbol, uint32_t version) const { return runtime_.api<T>(symbol, version); }
  mrt_context& context() const { return *context_; }
  const std::string& device() const { return device_; }
private:
  Library runtime_;
  std::vector<std::unique_ptr<Library>> acceleration_;
  std::unique_ptr<mrt_context, decltype(mrt_api_v1::context_destroy)> context_{nullptr, nullptr};
  std::string device_;
};

using StyleTokens = std::array<int32_t, MRT_STYLE_LEVELS_V1>;

// Throws the runtime's message unless the call succeeded.
void check(mrt_status_v1 status, const mrt_error_v1& error);

// Encodes style prompts in the background, keeping only the latest request.
class StyleWorker {
public:
  struct Result {
    StyleTokens tokens{};
    std::string error;
  };

  StyleWorker(const mrt_stream_api_v1& api, mrt_context& context) : api_(api), context_(context) {}
  ~StyleWorker();
  // Encodes on the calling thread, for use before start.
  StyleTokens encode(const LivePrompts& prompts);
  void start() { thread_ = std::thread(&StyleWorker::run, this); }
  void submit(LivePrompts prompts);
  std::optional<Result> take();
private:
  void run();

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
