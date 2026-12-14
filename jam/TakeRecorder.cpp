#include "TakeRecorder.h"
#include "Platform.h"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

using namespace std::chrono_literals;

namespace mrtjam {
namespace {
class Take {
public:
  void open(std::filesystem::path directory) {
    if (directory.empty()) directory = musicDirectory() / "MRTIPlug2Demo";
    std::filesystem::create_directories(directory);
    const auto now = std::chrono::system_clock::now();
    const auto seconds = std::chrono::system_clock::to_time_t(now);
    const auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
    std::tm local{};
#if defined(_WIN32)
    localtime_s(&local, &seconds);
#else
    localtime_r(&seconds, &local);
#endif
    char filename[64];
    std::snprintf(filename, sizeof(filename), "Take-%04d%02d%02d-%02d%02d%02d-%03d.wav", local.tm_year + 1900,
                  local.tm_mon + 1, local.tm_mday, local.tm_hour, local.tm_min, local.tm_sec, static_cast<int>(milliseconds));
    file_.open(directory / filename, std::ios::binary | std::ios::trunc);
    if (!file_) throw std::runtime_error("Could not open a WAV in Music/" + utf8(directory.filename()));
    bytes_ = 0;
    file_.write("RIFF", 4);
    value<uint32_t>(36);
    file_.write("WAVEfmt ", 8);
    value<uint32_t>(16);
    value<uint16_t>(1);
    value<uint16_t>(2);
    value<uint32_t>(sampleRate);
    value<uint32_t>(sampleRate * 4);
    value<uint16_t>(4);
    value<uint16_t>(16);
    file_.write("data", 4);
    value<uint32_t>(0);
  }
  void append(const StereoPacket& mix) {
    if (bytes_ > std::numeric_limits<uint32_t>::max() - 36 - sizeof(mix))
      throw std::runtime_error("WAV size limit reached. Take saved.");
    file_.write(reinterpret_cast<const char*>(mix.data()), sizeof(mix));
    if (!file_) throw std::runtime_error("Recording write failed");
    bytes_ += sizeof(mix);
  }
  ~Take() { close(); }
  void close() {
    if (!file_.is_open()) return;
    file_.seekp(4);
    value<uint32_t>(36 + bytes_);
    file_.seekp(40);
    value<uint32_t>(bytes_);
    file_.close();
  }
private:
  template<class T> void value(T v) { file_.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
  std::ofstream file_;
  uint32_t bytes_ = 0;
};
}

TakeRecorder::~TakeRecorder() {
  finish();
  if (worker_.joinable()) worker_.join();
}

void TakeRecorder::start(std::filesystem::path directory) {
  if (phase() != TakePhase::idle && phase() != TakePhase::failed) return;
  if (worker_.joinable()) worker_.join();
  Block stale;
  while (blocks_.pop(stale)) {}
  overflow_ = false;
  phase_ = TakePhase::recording;
  worker_ = std::thread(&TakeRecorder::run, this, std::move(directory));
}

void TakeRecorder::finish() {
  auto active = TakePhase::recording;
  phase_.compare_exchange_strong(active, TakePhase::saving);
}

void TakeRecorder::append(const StereoPacket& dry, const StereoPacket* wet) {
  writing_ = true;
  if (phase() == TakePhase::recording) {
    Block mixed;
    for (int i = 0; i < samplesPerPacket; ++i)
      mixed.pcm[i] = static_cast<int16_t>((static_cast<int>(dry[i]) + (wet ? (*wet)[i] : 0)) / 2);
    if (!blocks_.push(mixed)) overflow_ = true;
  }
  writing_ = false;
}

std::string TakeRecorder::error() const {
  std::lock_guard<std::mutex> lock(errorMutex_);
  return error_;
}

void TakeRecorder::run(std::filesystem::path directory) {
  try {
    Take take;
    take.open(std::move(directory));
    Block mixed;
    for (;;) {
      // A producer already publishing when Finish was clicked still belongs to this take.
      const bool finalDrain = phase() == TakePhase::saving && !writing_;
      if (blocks_.pop(mixed)) take.append(mixed.pcm);
      else if (finalDrain) break;
      else std::this_thread::sleep_for(4ms);
      if (overflow_) finish();
    }
    take.close();
    if (overflow_) throw std::runtime_error("Disk could not keep up. Partial take saved.");
    phase_ = TakePhase::idle;
  } catch (const std::exception& e) {
    // Stop the producer before a subsequent take clears the queue.
    finish();
    while (writing_) std::this_thread::sleep_for(1ms);
    std::lock_guard<std::mutex> lock(errorMutex_);
    error_ = e.what();
    phase_ = TakePhase::failed;
  }
}
}
