#pragma once

#include "SparkStream.h"

#include <filesystem>

namespace mrtjam {
enum class TakePhase { idle, recording, saving, failed };

class TakeRecorder {
public:
  ~TakeRecorder();
  void start(std::filesystem::path directory = {});
  void finish();
  void append(const StereoPacket& dry, const StereoPacket* wet);
  TakePhase phase() const { return phase_.load(); }
  std::string error() const;

private:
  void run(std::filesystem::path directory);
  BlockQueue blocks_;
  std::atomic<TakePhase> phase_{TakePhase::idle};
  std::atomic<bool> writing_{false}, overflow_{false};
  std::thread worker_;
  mutable std::mutex errorMutex_;
  std::string error_;
};
}
