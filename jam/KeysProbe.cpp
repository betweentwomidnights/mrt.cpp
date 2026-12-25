#include "KeysEngine.h"
#include <algorithm>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string_view>

using namespace std::chrono_literals;
using namespace mrtjam;

// Plays KeysEngine without an audio device or window: a clock stands in for the
// audio callback and a score for the keyboard. --self-test checks the note,
// pulse and WAV code without a model.
namespace {

#define CHECK(expression) \
  do { \
    if (!(expression)) { \
      std::cerr << "line " << __LINE__ << ": " << #expression << '\n'; \
      return 1; \
    } \
  } while (0)

int selfTest() {
  KeysControls controls;
  KeyTracker keys;
  auto states = keys.next(controls, false);
  for (const auto state : states) CHECK(state == MRT_NOTE_OFF);
  controls.onlyMyNotes = false;
  CHECK(keys.next(controls, true)[60] == MRT_NOTE_FREE);
  // A tap shorter than a block still sounds for one.
  keys.apply({NoteEvent::on, 60});
  keys.apply({NoteEvent::off, 60});
  CHECK(keys.next(controls, false)[60] == MRT_NOTE_ONSET);
  CHECK(keys.next(controls, false)[60] == MRT_NOTE_FREE);
  // The pulse strikes held notes again, but not ones struck a moment ago.
  keys.apply({NoteEvent::on, 64});
  CHECK(keys.next(controls, true)[64] == MRT_NOTE_ONSET);
  CHECK(keys.next(controls, true)[64] == MRT_NOTE_HELD);
  for (int i = 0; i < 4; ++i) CHECK(keys.next(controls, false)[64] == MRT_NOTE_HELD);
  CHECK(keys.next(controls, true)[64] == MRT_NOTE_ONSET);
  // Without strikes the model phrases the notes, and only the pulse strikes.
  controls.strike = false;
  keys.apply({NoteEvent::on, 67});
  CHECK(keys.next(controls, false)[67] == MRT_NOTE_HELD);
  // The pedal holds released notes until it lifts, and keys still down after that.
  controls.strike = true;
  keys.apply({NoteEvent::pedalDown});
  keys.apply({NoteEvent::off, 64});
  CHECK(keys.next(controls, false)[64] == MRT_NOTE_HELD);
  keys.apply({NoteEvent::pedalUp});
  states = keys.next(controls, false);
  CHECK(states[64] == MRT_NOTE_FREE && states[67] == MRT_NOTE_HELD);
  keys.apply({NoteEvent::allOff});
  CHECK(keys.next(controls, false)[67] == MRT_NOTE_FREE);

  // Every beat gets one strike, heard within half a block of it.
  for (const double bpm : {60., 84., 110., 137.3, 200.}) {
    for (const double beats : {.5, 1., 2., 4.}) {
      Pulse pulse;
      BeatClock clock{1000, 3.21, bpm / 60 / sampleRate};
      int strikes = 0;
      const int blocks = 2000;
      for (int block = 0; block < blocks; ++block) {
        const uint64_t start = 5000 + static_cast<uint64_t>(block) * framesPerPacket;
        if (block % 7 == 0) clock = {start - 3000, clock.at(start - 3000), clock.beatsPerSample};
        if (!pulse.next(clock, start, beats)) continue;
        ++strikes;
        const double heard = clock.at(start + 1440) / beats;
        CHECK(std::abs(heard - std::round(heard)) * beats / clock.beatsPerSample <= 1000);
      }
      const double expected = blocks * framesPerPacket * clock.beatsPerSample / beats;
      CHECK(std::abs(strikes - expected) <= 1.5);
    }
  }
  // Nothing strikes when the host jumps between beats.
  Pulse pulse;
  BeatClock clock{0, .3, 2. / sampleRate};
  pulse.next(clock, 0, 1);
  clock.beat = 100.5;
  CHECK(!pulse.next(clock, 0, 1));

  const auto drums = countIn(110, 4);
  CHECK(drums.samples.size() == static_cast<size_t>(std::llround(16 * 60. / 110 * sampleRate)));
  for (const auto sample : drums.samples) CHECK(std::abs(sample) <= 1);

  // Extensible 24-bit stereo with an odd-sized chunk before the audio; only the tail is kept.
  const auto path = std::filesystem::temp_directory_path() / "mrt-keys-probe-test.wav";
  {
    std::ofstream file(path, std::ios::binary);
    auto number = [&](uint32_t value, int bytes) { file.write(reinterpret_cast<const char*>(&value), bytes); };
    file.write("RIFF", 4); number(0, 4); file.write("WAVEfmt ", 8); number(40, 4);
    number(0xFFFE, 2); number(2, 2); number(44100, 4); number(44100 * 6, 4); number(6, 2); number(24, 2);
    number(22, 2); number(24, 2); number(3, 4); number(1, 2);
    for (int i = 0; i < 14; ++i) number(0, 1);
    file.write("junk", 4); number(3, 4); number(0, 4);
    file.write("data", 4); number(44100 * 6, 4);
    for (int i = 0; i < 44100; ++i) { number(static_cast<uint32_t>(-i) & 0xFFFFFF, 3); number(0x400000, 3); }
  }
  const auto clip = readWavTail(path, .5);
  std::filesystem::remove(path);
  CHECK(clip.channels == 2 && clip.rate == 44100 && clip.samples.size() == 44100);
  CHECK(std::abs(clip.samples[0] + 22050 / 8388608.) < 1e-9 && clip.samples[1] == .5f);
  std::cout << "self-test passed\n";
  return 0;
}

struct Score {
  double beat;
  NoteEvent event;
};

}

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--self-test") return selfTest();
  if (argc < 4) {
    std::cerr << "Usage: mrt-keys-probe --self-test\n"
                 "       mrt-keys-probe RUNTIME-DIR MODELS-DIR OUTPUT.wav [--model FILE] [--seconds S] [--bpm B]\n"
                 "         [--backend NAME] [--pulse BEATS] [--count-in] [--clip WAV] [--buffer MS] [--block FRAMES]\n"
                 "         [--drums on|off|auto] [--jam] [--phrase] [--note-guidance G] [--prompt TEXT] [--score held|taps|none]\n"
                 "         [--restart-at S] [--seed N] [--log FILE]\n";
    return 1;
  }
  const auto models = std::filesystem::u8path(argv[2]);
  KeysOptions options;
  options.runtime = std::filesystem::absolute(std::filesystem::u8path(argv[1]));
  options.models = {models / "magenta-realtime-2-base-Q8_0.gguf", models / "spectrostream-mrt3-F32.gguf", models / "resources/musiccoca"};
  options.seed = 1;
  KeysControls controls;
  LivePrompts prompts;
  prompts[0].text = "warm Rhodes electric piano";
  double seconds = 16, bpm = 110, restartAt = -1;
  bool withCountIn = false;
  int hostBlock = 512;
  std::filesystem::path clip, log;
  std::string score = "held";
  try {
    for (int i = 4; i < argc; ++i) {
      const std::string flag = argv[i];
      auto value = [&]() -> std::string {
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + flag);
        return argv[++i];
      };
      if (flag == "--model") options.models.model = models / value();
      else if (flag == "--seconds") seconds = std::stod(value());
      else if (flag == "--bpm") bpm = std::stod(value());
      else if (flag == "--backend") options.backend = value();
      else if (flag == "--pulse") controls.pulseBeats = std::stod(value());
      else if (flag == "--count-in") withCountIn = true;
      else if (flag == "--clip") clip = value();
      else if (flag == "--buffer") controls.bufferFrames = static_cast<int>(std::stod(value()) * sampleRate / 1000);
      else if (flag == "--block") hostBlock = std::stoi(value());
      else if (flag == "--drums") { const auto v = value(); controls.drums = v == "on" ? 1 : v == "off" ? 0 : -1; }
      else if (flag == "--jam") controls.onlyMyNotes = false;
      else if (flag == "--phrase") controls.strike = false;
      else if (flag == "--note-guidance") controls.noteGuidance = std::stof(value());
      else if (flag == "--prompt") prompts[0].text = value();
      else if (flag == "--score") score = value();
      else if (flag == "--restart-at") restartAt = std::stod(value());
      else if (flag == "--seed") options.seed = static_cast<uint32_t>(std::stoul(value()));
      else if (flag == "--log") log = value();
      else throw std::runtime_error("unknown option " + flag);
    }
    if (hostBlock < 16 || hostBlock > 8192 || bpm < 20 || bpm > 400 || seconds <= 0 || seconds > 3600)
      throw std::runtime_error("a value is out of range");

    std::vector<Score> events;
    const double beats = seconds * bpm / 60;
    static constexpr int chords[4][4]{{48, 60, 63, 67}, {44, 56, 60, 63}, {51, 58, 63, 67}, {46, 58, 62, 65}};
    if (score == "held") {
      for (int bar = 0; bar * 4 < beats; ++bar)
        for (const int pitch : chords[bar % 4]) {
          events.push_back({bar * 4., {NoteEvent::on, static_cast<uint8_t>(pitch)}});
          events.push_back({bar * 4 + 3.9, {NoteEvent::off, static_cast<uint8_t>(pitch)}});
        }
    } else if (score == "taps") {
      static constexpr int taps[]{48, 62, 53, 71, 57, 66};
      for (int i = 0; 1 + i * 3.37 < beats; ++i) {
        events.push_back({1 + i * 3.37, {NoteEvent::on, static_cast<uint8_t>(taps[i % 6])}});
        events.push_back({1 + i * 3.37 + .8, {NoteEvent::off, static_cast<uint8_t>(taps[i % 6])}});
      }
    }
    std::stable_sort(events.begin(), events.end(), [](const Score& a, const Score& b) { return a.beat < b.beat; });

    KeysEngine engine;
    engine.setControls(controls);
    engine.setStyles(prompts);
    if (withCountIn) engine.restartWithCountIn(bpm);
    else if (!clip.empty()) engine.restart(readWavTail(clip, 20));
    const auto loading = std::chrono::steady_clock::now();
    engine.start(options);

    std::vector<float> output;
    std::vector<float> buffer(static_cast<size_t>(hostBlock) * 2);
    std::ofstream logFile;
    if (!log.empty()) logFile.open(log);
    const double perFrame = bpm / 60 / sampleRate;
    std::vector<int> blockTimes;
    size_t nextEvent = 0;
    uint64_t frame = 0, first = 0;
    bool live = false, restarted = false;
    const auto start = std::chrono::steady_clock::now();
    // Beat zero is where this clock's audio starts, whether or not the engine is up yet.
    for (;;) {
      if (engine.phase() == Phase::failed) throw std::runtime_error(engine.message());
      if (!live && engine.phase() == Phase::live) {
        live = true;
        // Start the score on the next bar.
        first = static_cast<uint64_t>(std::ceil(frame * perFrame / 4 + .05) * 4 / perFrame);
        std::cout << "live on " << engine.device() << " after "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - loading).count() << " s\n";
      }
      const double beat = frame * perFrame;
      if (live) {
        while (nextEvent < events.size() && events[nextEvent].beat + first * perFrame < beat + hostBlock * perFrame) {
          engine.note(events[nextEvent].event);
          if (logFile && events[nextEvent].event.kind == NoteEvent::on)
            logFile << (static_cast<double>(frame) - static_cast<double>(first)) / sampleRate << ' '
                    << static_cast<int>(events[nextEvent].event.pitch) << '\n';
          ++nextEvent;
        }
        if (restartAt >= 0 && !restarted && frame > first + restartAt * sampleRate) {
          restarted = true;
          if (withCountIn) engine.restartWithCountIn(bpm);
          else engine.restart();
        }
      }
      engine.render(buffer.data(), hostBlock, beat, bpm);
      if (live && frame >= first) {
        output.insert(output.end(), buffer.begin(), buffer.end());
        blockTimes.push_back(engine.blockTimeTenths());
        if (output.size() >= 2 * seconds * sampleRate) break;
      }
      frame += hostBlock;
      std::this_thread::sleep_until(start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                                std::chrono::duration<double>(static_cast<double>(frame) / sampleRate)));
    }
    std::sort(blockTimes.begin(), blockTimes.end());
    std::printf("missed %d   block ms p50 %.1f p95 %.1f max %.1f\n", engine.missed(), blockTimes[blockTimes.size() / 2] / 10.,
                blockTimes[blockTimes.size() * 95 / 100] / 10., blockTimes.back() / 10.);
    engine.stop();

    std::ofstream file(std::filesystem::u8path(argv[3]), std::ios::binary);
    auto number = [&](uint32_t value, int bytes) { file.write(reinterpret_cast<const char*>(&value), bytes); };
    const auto bytes = static_cast<uint32_t>(output.size() * 4);
    file.write("RIFF", 4); number(36 + bytes, 4); file.write("WAVEfmt ", 8); number(16, 4);
    number(3, 2); number(2, 2); number(sampleRate, 4); number(sampleRate * 8, 4); number(8, 2); number(32, 2);
    file.write("data", 4); number(bytes, 4);
    file.write(reinterpret_cast<const char*>(output.data()), bytes);
    if (!file) throw std::runtime_error("Could not write the WAV");
  } catch (const std::exception& error) {
    std::cerr << "mrt-keys-probe: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
