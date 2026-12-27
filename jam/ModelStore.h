#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace mrtjam {

// The MRT3 transformer the embedded app runs. Q4_K_M is the default; Q8_0 is
// an optional, larger download.
enum class Quant { q4, q8 };

// The MRT2 transformer MRT2Keys runs.
enum class Mrt2 { baseQ8, baseQ4, smallQ8 };

// One pinned file: where Hugging Face serves it, where it goes under the
// models folder, and the size and SHA-256 it must have. These are the
// revisions and checksums gary4local pins for darius.
struct ModelFile {
  const char* repo;
  const char* revision;
  const char* remotePath;
  const char* localPath;
  const char* sha256;
  int64_t bytes;
  const char* what;
};

// The codec and MusicCoCa files, then the transformer. MRT2 and MRT3 share
// everything but the transformer.
std::vector<ModelFile> modelFiles(Quant quant);
std::vector<ModelFile> modelFiles(Mrt2 model);
std::string quantName(Quant quant);
std::string modelUrl(const ModelFile& file);

// <per-user application data>/<product>/models, unless MRT_MODELS_DIR is set.
std::filesystem::path modelsDirectory(const std::string& product);
std::filesystem::path transformerPath(const std::filesystem::path& models, Quant quant);
std::filesystem::path codecPath(const std::filesystem::path& models);
std::filesystem::path musiccocaPath(const std::filesystem::path& models);

// Bytes still to download or check. A file counts as present when it has its
// pinned size and the models folder's SHA256SUMS lists it with the pinned
// checksum, which only a checked file gets.
int64_t missingBytes(const std::filesystem::path& models, const std::vector<ModelFile>& files);
std::string humanBytes(int64_t bytes);

// SHA-256 of a file as lowercase hex, or empty when cancelled. Throws on a
// read error.
std::string fileSha256(const std::filesystem::path& file, const std::atomic<bool>& cancel,
                       const std::function<void(int64_t)>& progress = {});

// Downloads the missing files with the system curl, off the UI thread.
// Each file goes to <name>.part, resumes there after a cancel or failure, and
// is renamed only once its size and SHA-256 match the pinned ones.
class ModelDownloader {
public:
  ~ModelDownloader();
  bool start(const std::filesystem::path& models, std::vector<ModelFile> files);
  void cancel() { cancel_ = true; }
  bool busy() const { return busy_; }
  float progress() const { return progress_; }
  std::string status() const;
  // True once after a download ends; ok means every file is in place.
  bool takeResult(bool& ok, std::string& message);

private:
  void run(std::filesystem::path models, std::vector<ModelFile> wanted);
  void setStatus(std::string text);
  void finish(bool ok, std::string message);

  std::thread worker_;
  std::atomic<bool> busy_{false}, cancel_{false};
  std::atomic<float> progress_{0.f};
  mutable std::mutex mutex_;
  std::string status_;
  bool hasResult_ = false, resultOk_ = false;
  std::string resultMessage_;
};

}
