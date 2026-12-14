#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <mutex>
#include <string>
#include <thread>

namespace mrtjam {
constexpr int sampleRate = 48000;
constexpr int framesPerPacket = 1920;
constexpr int samplesPerPacket = 2 * framesPerPacket;
constexpr unsigned slots = 16;
// gary4local runs darius on 8008. The Spark bridge in web/ listens on 8765.
constexpr uint16_t defaultLoopbackPort = 8008;
using StereoPacket = std::array<int16_t, samplesPerPacket>;

struct Block {
  uint32_t epoch = 0;
  uint32_t sequence = 0;
  StereoPacket pcm{};
  int64_t capturedAtUs = 0;
};

class BlockQueue {
public:
  bool push(const Block& block);
  bool pop(Block& block);
private:
  std::array<Block, slots> blocks_{};
  std::atomic<unsigned> read_{0}, write_{0};
};

enum class Phase { stopped, connecting, live, reconnecting, closing, failed };
constexpr int maxStyles = 4;
struct LivePrompt {
  std::string text;
  int weight = 100;
};
using LivePrompts = std::array<LivePrompt, maxStyles>;

// Sampling and guidance, which can change while the stream plays.
struct SoundControls {
  float temperature = 1.f;
  int topK = 30;
  float styleGuidance = 1.4f;
  float audioGuidance = .6f;
  float roleGuidance = 3.6f;
  bool operator==(const SoundControls& other) const {
    return temperature == other.temperature && topK == other.topK && styleGuidance == other.styleGuidance &&
           audioGuidance == other.audioGuidance && roleGuidance == other.roleGuidance;
  }
};

struct StartOptions {
  int model = 0;
  uint16_t port = defaultLoopbackPort;
  int role = 1;
  bool liveStyles = false;
  SoundControls controls;
  std::filesystem::path traceCsv;
  // A folder holding the MRT runtime runs MRT3 in this process instead of
  // connecting to a server. The embedded app also names its model files and
  // device; when these are empty, the MRT_* environment variables apply.
  std::filesystem::path localRuntime;
  std::filesystem::path modelFile, codecFile, musiccocaDirectory;
  std::string backend;
};

std::filesystem::path localRuntimeDirectory();
// Zero indicates an invalid override.
uint16_t configuredLoopbackPort();

class SparkStream {
public:
  SparkStream() = default;
  ~SparkStream();
  bool start(StartOptions options);
  void stop();
  void setStyles(const LivePrompts& prompts);
  void setControls(const SoundControls& controls);
  bool popPlayback(Block& block) { return playback_.pop(block); }
  bool pushCapture(Block& block);
  Phase phase() const { return phase_.load(); }
  uint32_t epoch() const { return phase() == Phase::live ? liveEpoch_.load() : 0; }
  uint32_t lead() const { return lead_.load(); }
  int blockTimeTenths() const { return blockTime_.load(); }
  std::string message() const;
  // The device a local session runs on, such as cuda or metal.
  std::string device() const;
private:
  void run(StartOptions options);
  void runLocal(const StartOptions& options, std::ofstream& trace);
  uint32_t beginSession(uint32_t lead);
  LivePrompts styles(uint64_t& revision);
  std::string styleJson(uint64_t& revision);
  SoundControls controls(uint64_t& revision);
  BlockQueue capture_, playback_;
  std::atomic<Phase> phase_{Phase::stopped};
  std::atomic<uint64_t> latestCapture_{0};
  std::atomic<bool> traceEnabled_{false};
  std::atomic<uint32_t> liveEpoch_{0}, lead_{0};
  std::atomic<int> blockTime_{0};
  uint32_t nextEpoch_ = 0;
  std::thread worker_;
  mutable std::mutex messageMutex_;
  std::string message_;
  std::string device_;
  std::mutex stylesMutex_;
  LivePrompts styles_;
  std::atomic<uint64_t> styleRevision_{0};
  std::mutex controlsMutex_;
  SoundControls controls_;
  std::atomic<uint64_t> controlsRevision_{0};
};
}
