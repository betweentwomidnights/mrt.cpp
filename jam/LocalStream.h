#pragma once

#include "SparkStream.h"
#include "mrt/c_api_v1.h"

#include <memory>
#include <optional>

namespace mrtjam {

// Used only by the Jam inference worker.
class LocalStream {
public:
  LocalStream(const StartOptions& options, const LivePrompts& prompts);
  ~LocalStream();
  std::string device() const;
  void setStyles(LivePrompts prompts);
  void setControls(const SoundControls& controls);
  std::optional<std::string> applyStyles();
  StereoPacket reply();
  void advance(const StereoPacket& input, mrt_stream_timing_v1* timing);
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
