#include "ModelStore.h"
#include "Platform.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#else
#include <CommonCrypto/CommonDigest.h>
#include <csignal>
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#endif

namespace fs = std::filesystem;
using namespace std::chrono_literals;

namespace mrtjam {
namespace {
constexpr const char* gguf = "thepatch/Magenta-RealTime-3-GGUF";
constexpr const char* ggufRevision = "c9924b9df4d30ead750c178499b590736fa69891";
constexpr const char* mrt2 = "thepatch/Magenta-RealTime-2-GGUF";
constexpr const char* mrt2Revision = "cb62ae9f625d50c84f3a0be24fc318cd8b47deb9";
constexpr const char* official = "google/magenta-realtime-3";
constexpr const char* officialRevision = "d432ee581d834114ee99e1b11cca1b1d91f5b61b";

// The same pins as gary4local's darius model catalog.
const ModelFile shared[]{
  {gguf, ggufRevision, "spectrostream-mrt3-F32.gguf", "spectrostream-mrt3-F32.gguf",
   "0b50429710294f3340f9e97c4322e1a750d3dc779fc15ecf0154227fe85aa088", 246862816, "SpectroStream codec"},
  {official, officialRevision, "resources/musiccoca/spm.model", "resources/musiccoca/spm.model",
   "ff325a99b61ba5726cf6437cde6eefbb633dbaa363a684f7a97ed99b55202cca", 517448, "MusicCoCa vocabulary"},
  {official, officialRevision, "resources/musiccoca/text_encoder.tflite", "resources/musiccoca/text_encoder.tflite",
   "e1222e3418cbe8cc2623939571bae8e9ab6f0d511404b0d83da69f4e6e11b272", 418674324, "MusicCoCa text encoder"},
  {official, officialRevision, "resources/musiccoca/mapper.tflite", "resources/musiccoca/mapper.tflite",
   "2f9743cc8f121a588b69c7f4d79a2a4111ce81864cbde8830054cd5e97f3d717", 86166664, "MusicCoCa mapper"},
  {official, officialRevision, "resources/musiccoca/pretrained_vector_quantizer.tflite",
   "resources/musiccoca/pretrained_vector_quantizer.tflite",
   "7a8a19e2119ad405818eae84a331a970f1a582b3389d4bfd27814f75b455a444", 72422108, "MusicCoCa quantizer"},
};
const ModelFile q4{gguf, ggufRevision, "magenta-realtime-3-base-Q4_K_M.gguf", "magenta-realtime-3-base-Q4_K_M.gguf",
                   "9763ff83cb0dc56fe204fa95ffa0cc9207cb6edff71490ac45d664abb52a32c0", 1769569984, "MRT3 Q4_K_M"};
const ModelFile q8{gguf, ggufRevision, "magenta-realtime-3-base-Q8_0.gguf", "magenta-realtime-3-base-Q8_0.gguf",
                   "b55b57cba8b8302d884b2038a3badef439814e2689782977eb274ba08d9c7c2b", 2667577024, "MRT3 Q8_0"};
const ModelFile mrt2Models[]{ // in the order of Mrt2
  {mrt2, mrt2Revision, "magenta-realtime-2-base-Q8_0.gguf", "magenta-realtime-2-base-Q8_0.gguf",
   "37f36969be3c9563164e8b033fdb10244910a950b5243c380bafb053f81498f1", 2703298720, "MRT2 base Q8_0"},
  {mrt2, mrt2Revision, "magenta-realtime-2-base-Q4_K_M.gguf", "magenta-realtime-2-base-Q4_K_M.gguf",
   "aa3cfe94118d72cb482f1522519fcf9ed77c9faaea379b970d78fb5caee612ef", 1734267072, "MRT2 base Q4_K_M"},
  {mrt2, mrt2Revision, "magenta-realtime-2-small-Q8_0.gguf", "magenta-realtime-2-small-Q8_0.gguf",
   "dcb32b6d1459399bd63a88a01d4a0209c7b0b1b3b629f3f788681765e66408aa", 310778016, "MRT2 small Q8_0"},
};
constexpr const char* checksums = "SHA256SUMS";

int64_t fileBytes(const fs::path& path) {
  std::error_code error;
  const auto size = fs::file_size(path, error);
  return error ? -1 : static_cast<int64_t>(size);
}

// The files this folder has checked: SHA256SUMS lines, "<hex>  <local path>".
std::map<std::string, std::string> readChecked(const fs::path& models) {
  std::map<std::string, std::string> checked;
  std::ifstream in(models / checksums);
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.size() > 66 && line[64] == ' ' && line[65] == ' ') checked[line.substr(66)] = line.substr(0, 64);
  }
  return checked;
}

void recordChecked(const fs::path& models, const ModelFile& file) {
  auto checked = readChecked(models);
  checked[file.localPath] = file.sha256;
  const auto temporary = models / (std::string(checksums) + ".tmp");
  {
    std::ofstream out(temporary, std::ios::trunc);
    for (const auto& [path, hash] : checked) out << hash << "  " << path << '\n';
    if (!out) throw std::runtime_error("Could not write " + utf8(models / checksums));
  }
  std::error_code error;
  fs::rename(temporary, models / checksums, error);
  if (error) throw std::runtime_error("Could not write " + utf8(models / checksums) + ": " + error.message());
}

bool present(const fs::path& models, const ModelFile& file, const std::map<std::string, std::string>& checked) {
  const auto entry = checked.find(file.localPath);
  return entry != checked.end() && entry->second == file.sha256 &&
         fileBytes(models / fs::u8path(file.localPath)) == file.bytes;
}

// A child curl. Windows puts each in a kill-on-close job, so curl ends with
// the app even if the app crashes mid-download.
struct Process {
#if defined(_WIN32)
  HANDLE handle = nullptr;
#else
  pid_t pid = -1;
#endif
  bool valid = false;
};

#if defined(_WIN32)
HANDLE downloadJob() {
  static HANDLE job = [] {
    HANDLE created = CreateJobObjectW(nullptr, nullptr);
    if (created) {
      JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
      limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
      SetInformationJobObject(created, JobObjectExtendedLimitInformation, &limits, sizeof(limits));
    }
    return created;
  }();
  return job;
}

std::wstring quote(const std::wstring& argument) {
  if (!argument.empty() && argument.find_first_of(L" \t\"") == std::wstring::npos) return argument;
  std::wstring result = L"\"";
  size_t slashes = 0;
  for (const wchar_t c : argument) {
    if (c == L'\\') {
      ++slashes;
      continue;
    }
    result.append(c == L'"' ? slashes * 2 + 1 : slashes, L'\\');
    slashes = 0;
    result.push_back(c);
  }
  result.append(slashes * 2, L'\\');
  return result + L'"';
}

// System32's curl, never one earlier on PATH.
fs::path curl() {
  wchar_t system[MAX_PATH];
  const UINT size = GetSystemDirectoryW(system, MAX_PATH);
  return fs::path(std::wstring(system, size)) / L"curl.exe";
}

Process spawn(const std::vector<fs::path>& arguments, std::string& error) {
  Process process;
  std::wstring command;
  for (const auto& argument : arguments) command += (command.empty() ? L"" : L" ") + quote(argument.wstring());
  STARTUPINFOW startup{};
  startup.cb = sizeof(startup);
  PROCESS_INFORMATION info{};
  if (!CreateProcessW(arguments[0].c_str(), command.data(), nullptr, nullptr, FALSE,
                      CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr, nullptr, &startup, &info)) {
    error = "Could not run curl (" + std::to_string(GetLastError()) + ")";
    return process;
  }
  if (HANDLE job = downloadJob()) AssignProcessToJobObject(job, info.hProcess);
  ResumeThread(info.hThread);
  CloseHandle(info.hThread);
  process.handle = info.hProcess;
  process.valid = true;
  return process;
}

bool exited(Process& process, int& code) {
  if (WaitForSingleObject(process.handle, 0) != WAIT_OBJECT_0) return false;
  DWORD status = 1;
  GetExitCodeProcess(process.handle, &status);
  code = static_cast<int>(status);
  CloseHandle(process.handle);
  process.valid = false;
  return true;
}

void kill(Process& process) {
  TerminateProcess(process.handle, 1);
  WaitForSingleObject(process.handle, 5000);
  CloseHandle(process.handle);
  process.valid = false;
}
#else
fs::path curl() { return "/usr/bin/curl"; }

Process spawn(const std::vector<fs::path>& arguments, std::string& error) {
  Process process;
  std::vector<std::string> text;
  for (const auto& argument : arguments) text.push_back(argument.string());
  std::vector<char*> argv;
  for (auto& argument : text) argv.push_back(argument.data());
  argv.push_back(nullptr);
  if (const int result = posix_spawn(&process.pid, argv[0], nullptr, nullptr, argv.data(), environ); result != 0) {
    error = "Could not run curl (" + std::to_string(result) + ")";
    return process;
  }
  process.valid = true;
  return process;
}

bool exited(Process& process, int& code) {
  int status = 0;
  const pid_t result = waitpid(process.pid, &status, WNOHANG);
  if (result == 0) return false;
  code = result > 0 && WIFEXITED(status) ? WEXITSTATUS(status) : 1;
  process.valid = false;
  return true;
}

void kill(Process& process) {
  ::kill(process.pid, SIGTERM);
  int status = 0;
  waitpid(process.pid, &status, 0);
  process.valid = false;
}
#endif

std::string curlFailure(int code) {
  switch (code) {
    case 5: case 6: case 7: return "could not reach Hugging Face. check your internet connection";
    case 22: return "Hugging Face refused the request";
    case 23: return "could not write the file. check the free disk space";
    case 28: return "the connection stalled";
    case 35: case 60: return "a secure connection to Hugging Face failed";
    default: return "curl stopped with error " + std::to_string(code);
  }
}

#if defined(_WIN32)
class Sha256 {
public:
  Sha256() {
    if (BCryptOpenAlgorithmProvider(&algorithm_, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0 ||
        BCryptCreateHash(algorithm_, &hash_, nullptr, 0, nullptr, 0, 0) != 0)
      throw std::runtime_error("Could not start SHA-256");
  }
  ~Sha256() {
    if (hash_) BCryptDestroyHash(hash_);
    if (algorithm_) BCryptCloseAlgorithmProvider(algorithm_, 0);
  }
  void update(const char* data, size_t bytes) {
    BCryptHashData(hash_, reinterpret_cast<PUCHAR>(const_cast<char*>(data)), static_cast<ULONG>(bytes), 0);
  }
  std::array<unsigned char, 32> finish() {
    std::array<unsigned char, 32> digest{};
    BCryptFinishHash(hash_, digest.data(), static_cast<ULONG>(digest.size()), 0);
    return digest;
  }
private:
  BCRYPT_ALG_HANDLE algorithm_ = nullptr;
  BCRYPT_HASH_HANDLE hash_ = nullptr;
};
#else
class Sha256 {
public:
  Sha256() { CC_SHA256_Init(&context_); }
  void update(const char* data, size_t bytes) { CC_SHA256_Update(&context_, data, static_cast<CC_LONG>(bytes)); }
  std::array<unsigned char, 32> finish() {
    std::array<unsigned char, 32> digest{};
    CC_SHA256_Final(digest.data(), &context_);
    return digest;
  }
private:
  CC_SHA256_CTX context_;
};
#endif
}

std::vector<ModelFile> modelFiles(Quant quant) {
  std::vector<ModelFile> files(std::begin(shared), std::end(shared));
  files.push_back(quant == Quant::q8 ? q8 : q4);
  return files;
}

std::vector<ModelFile> modelFiles(Mrt2 model) {
  std::vector<ModelFile> files(std::begin(shared), std::end(shared));
  files.push_back(mrt2Models[static_cast<int>(model)]);
  return files;
}

std::string quantName(Quant quant) { return quant == Quant::q8 ? "Q8_0" : "Q4_K_M"; }

std::string modelUrl(const ModelFile& file) {
  return std::string("https://huggingface.co/") + file.repo + "/resolve/" + file.revision + "/" + file.remotePath;
}

fs::path modelsDirectory(const std::string& product) {
  const auto override = environmentPath("MRT_MODELS_DIR");
  return override.empty() ? applicationDataDirectory(product) / "models" : override;
}

fs::path transformerPath(const fs::path& models, Quant quant) {
  return models / fs::u8path(quant == Quant::q8 ? q8.localPath : q4.localPath);
}
fs::path codecPath(const fs::path& models) { return models / fs::u8path(shared[0].localPath); }
fs::path musiccocaPath(const fs::path& models) { return models / "resources" / "musiccoca"; }

int64_t missingBytes(const fs::path& models, const std::vector<ModelFile>& files) {
  const auto checked = readChecked(models);
  int64_t missing = 0;
  for (const auto& file : files)
    if (!present(models, file, checked)) missing += file.bytes;
  return missing;
}

std::string humanBytes(int64_t bytes) {
  char text[32];
  if (bytes >= 1000LL * 1000 * 1000) std::snprintf(text, sizeof(text), "%.1f GB", bytes / 1e9);
  else std::snprintf(text, sizeof(text), "%.0f MB", bytes / 1e6);
  return text;
}

std::string fileSha256(const fs::path& file, const std::atomic<bool>& cancel, const std::function<void(int64_t)>& progress) {
  std::ifstream in(file, std::ios::binary);
  if (!in) throw std::runtime_error("Could not read " + utf8(file.filename()));
  Sha256 hash;
  std::vector<char> buffer(4 << 20);
  int64_t done = 0;
  while (in) {
    if (cancel) return {};
    in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    const auto got = in.gcount();
    if (got <= 0) break;
    hash.update(buffer.data(), static_cast<size_t>(got));
    done += got;
    if (progress) progress(done);
  }
  if (in.bad()) throw std::runtime_error("Could not read " + utf8(file.filename()));
  static constexpr char digits[] = "0123456789abcdef";
  std::string hex;
  for (const auto byte : hash.finish()) {
    hex += digits[byte >> 4];
    hex += digits[byte & 15];
  }
  return hex;
}

ModelDownloader::~ModelDownloader() {
  cancel();
  if (worker_.joinable()) worker_.join();
}

bool ModelDownloader::start(const fs::path& models, std::vector<ModelFile> files) {
  if (busy_.exchange(true)) return false;
  if (worker_.joinable()) worker_.join();
  cancel_ = false;
  progress_ = 0.f;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    hasResult_ = false;
    status_ = "starting the download";
  }
  worker_ = std::thread(&ModelDownloader::run, this, models, std::move(files));
  return true;
}

std::string ModelDownloader::status() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return status_;
}

bool ModelDownloader::takeResult(bool& ok, std::string& message) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!hasResult_) return false;
  hasResult_ = false;
  ok = resultOk_;
  message = resultMessage_;
  return true;
}

void ModelDownloader::setStatus(std::string text) {
  std::lock_guard<std::mutex> lock(mutex_);
  status_ = std::move(text);
}

void ModelDownloader::finish(bool ok, std::string message) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    hasResult_ = true;
    resultOk_ = ok;
    resultMessage_ = message;
    status_ = std::move(message);
  }
  busy_ = false;
}

void ModelDownloader::run(fs::path models, std::vector<ModelFile> wanted) {
  const std::string cancelled = "download cancelled. it resumes where it stopped";
  try {
    const auto checked = readChecked(models);
    std::vector<ModelFile> files;
    int64_t total = 0;
    for (const auto& file : wanted)
      if (!present(models, file, checked)) {
        files.push_back(file);
        total += file.bytes;
      }
    int64_t done = 0;
    const auto report = [&](int64_t current) {
      progress_ = total > 0 ? static_cast<float>(std::clamp(static_cast<double>(done + current) / total, 0., 1.)) : 1.f;
    };
    for (size_t index = 0; index < files.size(); ++index) {
      const auto& file = files[index];
      const auto target = models / fs::u8path(file.localPath);
      const auto part = fs::path(target).concat(".part");
      fs::create_directories(target.parent_path());
      const auto counter = " (" + std::to_string(index + 1) + "/" + std::to_string(files.size()) + ")";
      // A file put in place by hand is checked rather than downloaded again.
      auto candidate = fileBytes(target) == file.bytes ? target : part;
      if (candidate == part && fileBytes(part) > file.bytes) fs::remove(part);
      if (candidate == part && fileBytes(part) != file.bytes) {
        std::string error;
        auto process = spawn({curl(), "--fail", "--location", "--silent", "--show-error", "--retry", "3",
                              "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "60",
                              "--continue-at", "-", "--output", part, modelUrl(file)}, error);
        if (!process.valid) return finish(false, error);
        int code = 1;
        for (;;) {
          const bool ended = exited(process, code);
          const auto now = std::max<int64_t>(0, fileBytes(part));
          report(now);
          setStatus("downloading " + std::string(file.what) + counter + ". " + humanBytes(done + now) + " of " +
                    humanBytes(total));
          if (ended) break;
          if (cancel_) {
            kill(process);
            return finish(false, cancelled);
          }
          std::this_thread::sleep_for(200ms);
        }
        if (code != 0) return finish(false, "could not download " + std::string(file.what) + ": " + curlFailure(code));
        if (fileBytes(part) != file.bytes) {
          fs::remove(part);
          return finish(false, std::string(file.what) + " arrived with the wrong size. download again");
        }
      }
      const auto hash = fileSha256(candidate, cancel_, [&](int64_t hashed) {
        setStatus("checking " + std::string(file.what) + counter + ". " +
                  std::to_string(static_cast<int>(100. * hashed / file.bytes)) + "%");
      });
      if (hash.empty()) return finish(false, cancelled);
      if (hash != file.sha256) {
        fs::remove(candidate);
        return finish(false, std::string(file.what) + " failed its SHA-256 check and was deleted. download again");
      }
      if (candidate == part) {
        std::error_code error;
        fs::remove(target, error);
        fs::rename(part, target, error);
        if (error) return finish(false, "could not move " + std::string(file.what) + " into place: " + error.message());
      }
      recordChecked(models, file);
      done += file.bytes;
      report(0);
    }
    progress_ = 1.f;
    finish(true, "models ready");
  } catch (const std::exception& error) {
    finish(false, error.what());
  }
}

}
