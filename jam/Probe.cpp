#include "SparkStream.h"
#include "TakeRecorder.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string_view>

using namespace std::chrono_literals;
using namespace mrtjam;
int main(int argc, char** argv) {
  const int seconds = argc > 1 ? std::atoi(argv[1]) : 5;
  const auto usage = [] {
    std::cerr << "Usage: mrt-jam-probe [seconds] [port] [recording-directory] "
                 "[--timing-csv file] [--prompt text] [--change-prompt text] "
                 "[--skip-capture index] [--model base|dnb-lora-10|dnb-lora-full]\n";
    return 1;
  };
  StartOptions options;
  options.localRuntime = localRuntimeDirectory();
  if (seconds < 1 || seconds > 3600) return usage();
  int firstOption = 2;
  if (argc > 2 && std::string_view(argv[2]).rfind("--", 0) != 0) {
    const std::string_view value = argv[2];
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, options.port);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !options.port) return usage();
    ++firstOption;
  } else {
    options.port = configuredLoopbackPort();
    if (!options.port && options.localRuntime.empty()) {
      std::cerr << "Set MRT_JAM_PORT to 1–65535 or supply a port on the command line.\n";
      return 1;
    }
  }
  LivePrompts prompts;
  std::string changedPrompt;
  int skipCapture = -1;
  std::filesystem::path recording;
  for (int i = firstOption; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--timing-csv" && i + 1 < argc) options.traceCsv = argv[++i];
    else if (arg == "--prompt" && i + 1 < argc) {
      prompts[0].text = argv[++i];
      options.liveStyles = true;
    } else if (arg == "--change-prompt" && i + 1 < argc) {
      changedPrompt = argv[++i];
      options.liveStyles = true;
    } else if (arg == "--skip-capture" && i + 1 < argc) {
      const std::string_view value = argv[++i];
      const auto end = value.data() + value.size();
      const auto parsed = std::from_chars(value.data(), end, skipCapture);
      if (parsed.ec != std::errc{} || parsed.ptr != end || skipCapture < 0 || skipCapture >= seconds * 25) return usage();
    } else if (arg == "--model" && i + 1 < argc) {
      const std::string model = argv[++i];
      if (model == "dnb-lora-10") options.model = 1;
      else if (model == "dnb-lora-full") options.model = 2;
      else if (model != "base") return usage();
    } else if (recording.empty() && arg.rfind("--", 0) != 0) recording = arg;
    else return usage();
  }
  SparkStream stream;
  TakeRecorder recorder;
  stream.setStyles(prompts);
  stream.start(options);
  auto wait = std::chrono::steady_clock::now() + 25s;
  while (stream.phase() == Phase::connecting && std::chrono::steady_clock::now() < wait)
    std::this_thread::sleep_for(10ms);
  if (stream.phase() != Phase::live) {
    std::cerr << stream.message() << '\n';
    return 1;
  }
  if (!recording.empty()) recorder.start(recording);
  const auto start = std::chrono::steady_clock::now();
  const auto count = static_cast<uint32_t>(seconds * 25);
  int replies = 0, nonzero = 0, sessions = 0, noConnection = 0, gaps = 0, peakTime = 0;
  uint32_t epoch = 0, sequence = 0, lastReplyEpoch = 0, nextReply = 0;
  const auto drainPlayback = [&] {
    Block result;
    while (stream.popPlayback(result)) {
      if (result.epoch != lastReplyEpoch) {
        lastReplyEpoch = result.epoch;
        nextReply = stream.lead();
      }
      if (result.sequence < nextReply) return false;
      gaps += result.sequence - nextReply;
      nextReply = result.sequence + 1;
      ++replies;
      for (const auto sample : result.pcm) if (sample) { ++nonzero; break; }
    }
    peakTime = std::max(peakTime, stream.blockTimeTenths());
    return true;
  };
  for (uint32_t index = 0; index < count; ++index) {
    if (index == count / 2 && !changedPrompt.empty()) {
      prompts[0].text = changedPrompt;
      stream.setStyles(prompts);
    }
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
    if (!epoch) ++noConnection;
    else if (static_cast<int>(index) != skipCapture) stream.pushCapture(packet);
    if (!recording.empty()) recorder.append(packet.pcm, nullptr);
    std::this_thread::sleep_until(start + (index + 1) * 40ms);
    if (!drainPlayback()) return 2;
  }
  // The final reply can arrive after capture stops and still meet its playout deadline.
  const auto tail = start + (count - 1 + stream.lead()) * 40ms;
  while (replies < static_cast<int>(count) && stream.phase() == Phase::live && std::chrono::steady_clock::now() < tail) {
    std::this_thread::sleep_for(1ms);
    if (!drainPlayback()) return 2;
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
            << (options.localRuntime.empty() ? ", peak RTT " : ", peak local tick ") << peakTime / 10. << " ms\n";
  if (stream.phase() == Phase::failed) std::cerr << stream.message() << '\n';
  return stream.phase() == Phase::live && replies > static_cast<int>(count / 2) && nonzero > 0 ? 0 : 3;
}
