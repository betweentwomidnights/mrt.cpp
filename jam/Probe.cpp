#include "SparkStream.h"
#include "TakeRecorder.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>

using namespace std::chrono_literals;
using namespace mrtjam;
int main(int argc, char** argv) {
  const int seconds = argc > 1 ? std::atoi(argv[1]) : 5;
  const int port = argc > 2 ? std::atoi(argv[2]) : 8765;
  if (seconds < 1 || seconds > 3600 || port < 1 || port > 65535 || argc > 4) {
    std::cerr << "Usage: mrt-jam-probe [seconds] [port] [recording-directory]\n";
    return 1;
  }
  SparkStream stream;
  TakeRecorder recorder;
  stream.start({0, static_cast<uint16_t>(port)});
  auto wait = std::chrono::steady_clock::now() + 25s;
  while (stream.phase() == Phase::connecting && std::chrono::steady_clock::now() < wait)
    std::this_thread::sleep_for(10ms);
  if (stream.phase() != Phase::live) {
    std::cerr << stream.message() << '\n';
    return 1;
  }
  if (argc > 3) recorder.start(argv[3]);
  const auto start = std::chrono::steady_clock::now();
  const auto count = static_cast<uint32_t>(seconds * 25);
  int replies = 0, nonzero = 0, sessions = 0, noConnection = 0, gaps = 0, peakRtt = 0;
  uint32_t epoch = 0, sequence = 0, lastReplyEpoch = 0, nextReply = 0;
  for (uint32_t index = 0; index < count; ++index) {
    const auto current = stream.epoch();
    if (current != epoch) {
      sequence = 0;
      epoch = current;
      if (epoch) ++sessions;
    }
    Block packet{epoch, sequence++};
    for (int i = 0; i < framesPerPacket; ++i) {
      const int tick = (index * framesPerPacket + i) % 24000;
      const auto value = static_cast<int16_t>(2800. * std::sin(tick * .061) * std::exp(-tick / 900.));
      packet.pcm[2 * i] = packet.pcm[2 * i + 1] = value;
    }
    if (epoch) stream.pushCapture(packet);
    else ++noConnection;
    if (argc > 3) recorder.append(packet.pcm, nullptr);
    std::this_thread::sleep_until(start + (index + 1) * 40ms);
    Block result;
    while (stream.popPlayback(result)) {
      if (result.epoch != lastReplyEpoch) {
        lastReplyEpoch = result.epoch;
        nextReply = stream.lead();
      }
      if (result.sequence < nextReply) return 2;
      gaps += result.sequence - nextReply;
      nextReply = result.sequence + 1;
      ++replies;
      for (const auto sample : result.pcm) if (sample) { ++nonzero; break; }
    }
    peakRtt = std::max(peakRtt, stream.roundTripTenths());
  }
  recorder.finish();
  while (recorder.phase() == TakePhase::saving) std::this_thread::sleep_for(4ms);
  if (recorder.phase() == TakePhase::failed) {
    std::cerr << recorder.error() << '\n';
    return 4;
  }
  std::cout << replies << " replies, " << nonzero << " non-silent, lead " << stream.lead()
            << ", " << sessions << " connections, " << noConnection << " blocks during reconnect"
            << ", " << gaps << " skipped stale inputs"
            << ", peak RTT " << peakRtt / 10. << " ms\n";
  if (stream.phase() == Phase::failed) std::cerr << stream.message() << '\n';
  return stream.phase() == Phase::live && replies > static_cast<int>(count / 2) && nonzero > 0 ? 0 : 3;
}
