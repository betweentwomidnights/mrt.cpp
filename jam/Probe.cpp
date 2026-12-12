#include "SparkStream.h"
#include <chrono>
#include <cmath>
#include <iostream>

using namespace std::chrono_literals;
using namespace mrtjam;
int main() {
  SparkStream stream;
  stream.start({});
  auto wait = std::chrono::steady_clock::now() + 25s;
  while (stream.phase() == Phase::connecting && std::chrono::steady_clock::now() < wait)
    std::this_thread::sleep_for(10ms);
  if (stream.phase() != Phase::live) {
    std::cerr << stream.message() << '\n';
    return 1;
  }
  const auto start = std::chrono::steady_clock::now();
  int replies = 0, nonzero = 0;
  for (uint32_t index = 0; index < 125 && stream.phase() == Phase::live; ++index) {
    Block packet{stream.epoch(), index};
    for (int i = 0; i < framesPerPacket; ++i) {
      const int tick = (index * framesPerPacket + i) % 24000;
      const auto value = static_cast<int16_t>(2800. * std::sin(tick * .061) * std::exp(-tick / 900.));
      packet.pcm[2 * i] = packet.pcm[2 * i + 1] = value;
    }
    stream.pushCapture(packet);
    std::this_thread::sleep_until(start + (index + 1) * 40ms);
    Block result;
    while (stream.popPlayback(result)) {
      if (result.sequence != static_cast<uint32_t>(replies) + stream.lead()) return 2;
      ++replies;
      for (const auto sample : result.pcm) if (sample) { ++nonzero; break; }
    }
  }
  std::cout << replies << " replies, " << nonzero << " non-silent, lead " << stream.lead()
            << ", last RTT " << stream.roundTripTenths() / 10. << " ms\n";
  if (stream.phase() == Phase::failed) std::cerr << stream.message() << '\n';
  return replies >= 120 && nonzero > 100 ? 0 : 3;
}
