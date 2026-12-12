#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

namespace mrtjam {
constexpr int sampleRate = 48000;
constexpr int framesPerPacket = 1920;
constexpr int samplesPerPacket = 2 * framesPerPacket;
constexpr unsigned slots = 16;
using StereoPacket = std::array<int16_t, samplesPerPacket>;

struct Block {
  uint32_t epoch = 0;
  uint32_t sequence = 0;
  StereoPacket pcm{};
};

class BlockQueue {
public:
  bool push(const Block& block);
  bool pop(Block& block);
private:
  std::array<Block, slots> blocks_{};
  std::atomic<unsigned> read_{0}, write_{0};
};

enum class Phase { stopped, connecting, live, closing, failed };
struct StartOptions {
  int model = 0;
};

class SparkStream {
public:
  SparkStream() = default;
  ~SparkStream();
  bool start(StartOptions options);
  void stop();
  void setRecording(bool value) { recordRequested_.store(value); }
  bool recordRequested() const { return recordRequested_.load(); }
  bool popPlayback(Block& block) { return playback_.pop(block); }
  bool pushCapture(const Block& block);
  Phase phase() const { return phase_.load(); }
  uint32_t epoch() const { return phase() == Phase::live ? liveEpoch_.load() : 0; }
  uint32_t lead() const { return lead_.load(); }
  int roundTripTenths() const { return rtt_.load(); }
  std::string message() const;
private:
  void run(StartOptions options, uint32_t epoch);
  BlockQueue capture_, playback_;
  std::atomic<Phase> phase_{Phase::stopped};
  std::atomic<bool> recordRequested_{false}, overflow_{false};
  std::atomic<uint32_t> liveEpoch_{0}, lead_{0};
  std::atomic<int> rtt_{0};
  uint32_t nextEpoch_ = 0;
  std::thread worker_;
  mutable std::mutex messageMutex_;
  std::string message_;
};
}
