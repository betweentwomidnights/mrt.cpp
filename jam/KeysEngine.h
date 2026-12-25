#pragma once

#include "LocalRuntime.h"

#include <bitset>

namespace mrtjam {

inline constexpr int noteCount = MRT_NOTE_COUNT_V1;

// What a running session may change.
struct KeysControls {
  float temperature = 1.3f;
  int topK = 40;
  float styleGuidance = 3.f;
  // MRT2's own default is 1, which leaves out some of the notes played.
  float noteGuidance = 5.f;
  float drumGuidance = 1.f;
  int drums = MRT_DRUMS_OFF;
  bool onlyMyNotes = true; // otherwise MRT2 may add its own
  bool strike = true;      // strike each note as it is played, instead of leaving that to MRT2
  double pulseBeats = 0;   // strike held notes again every so many beats, 0 for never
  int bufferFrames = 1920; // audio kept ready, in samples at 48 kHz
};

struct NoteEvent {
  enum Kind : uint8_t { on, off, pedalDown, pedalUp, allOff } kind = allOff;
  uint8_t pitch = 0;
};

// Turns note and pedal events into one state per pitch for each 40 ms block.
// A note released before its first block still sounds for that block.
class KeyTracker {
public:
  using States = std::array<int32_t, noteCount>;
  void apply(NoteEvent event);
  // pulse strikes every held note again, except the ones struck just now.
  States next(const KeysControls& controls, bool pulse);
private:
  std::bitset<noteCount> down_, pedalled_, struck_;
  std::array<int, noteCount> age_{};
  bool pedal_ = false;
};

// Where the music is: beat at an output sample, and how fast it moves.
struct BeatClock {
  uint64_t sample = 0;
  double beat = 0;
  double beatsPerSample = 120. / 60 / sampleRate;
  double at(uint64_t position) const {
    return beat + (static_cast<double>(position) - static_cast<double>(sample)) * beatsPerSample;
  }
};

// Decides which block strikes each beat, allowing for the time a struck note
// takes to be heard.
class Pulse {
public:
  bool next(const BeatClock& clock, uint64_t blockStart, double beats);
private:
  int64_t last_ = INT64_MIN;
};

// Interleaved stereo at any rate, such as audio to continue from.
struct AudioClip {
  std::vector<float> samples;
  int channels = 2;
  int rate = sampleRate;
  bool empty() const { return samples.empty(); }
};

// PCM or float WAV, mono or stereo. Keeps the last seconds. Throws on failure.
AudioClip readWavTail(const std::filesystem::path& path, double seconds);
// A plain drum loop that tells MRT2 the tempo.
AudioClip countIn(double bpm, int bars);

struct KeysOptions {
  std::filesystem::path runtime;
  RuntimeModels models;
  std::string backend = "auto";
  uint32_t seed = 0;
};

// Plays MRT2 from live notes. One worker thread generates blocks just ahead of
// the audio callback, which only touches lock-free queues.
class KeysEngine {
public:
  KeysEngine() = default;
  ~KeysEngine();
  bool start(KeysOptions options);
  void stop();
  void setStyles(const LivePrompts& prompts);
  void setControls(const KeysControls& controls);
  // Forget everything played so far, or continue from a clip instead.
  void restart(AudioClip context = {});
  // The same with a drum count-in, and come in on the beat.
  void restartWithCountIn(double bpm, int bars = 4);

  Phase phase() const { return phase_.load(); }
  std::string message() const;
  std::string device() const;
  int blockTimeTenths() const { return blockTime_.load(); }
  int missed() const { return missed_.load(); }
  void clearMissed() { missed_ = 0; }
  bool restarting() const { return restarting_.load(); }

  // Audio thread. note returns false if the queue is full. render writes 48 kHz
  // stereo, with silence where the model has nothing ready.
  bool note(NoteEvent event);
  void render(float* interleaved, int frames, double beat, double bpm);
  // Whether render has this much audio to give. A host bouncing faster than
  // real time can wait for it.
  bool ready(int frames) const { return written_.load() - read_.load() >= static_cast<uint64_t>(frames); }

private:
  static constexpr uint64_t ringFrames = 1 << 17;
  struct Memory {
    AudioClip clip;
    bool onBeat = false;
  };
  void run(KeysOptions options);
  void generate(const KeysOptions& options);
  void request(Memory memory);
  void publishClock(const BeatClock& clock);
  BeatClock clock() const;
  void push(const float* interleaved, uint64_t frames);
  void setMessage(std::string message);

  std::vector<float> ring_ = std::vector<float>(ringFrames * 2);
  std::atomic<uint64_t> written_{0}, read_{0};
  std::atomic<bool> playing_{false}; // the first block of a run has been queued
  std::array<NoteEvent, 1024> notes_{};
  std::atomic<uint32_t> noteWrite_{0}, noteRead_{0};
  // A sequence lock: odd while the audio thread is writing.
  std::atomic<uint32_t> clockVersion_{0};
  std::atomic<uint64_t> clockSample_{0};
  std::atomic<double> clockBeat_{0}, clockRate_{120. / 60 / sampleRate};

  std::atomic<Phase> phase_{Phase::stopped};
  std::atomic<int> blockTime_{0}, missed_{0};
  std::atomic<bool> restarting_{false};
  std::thread worker_;
  mutable std::mutex mutex_; // everything below
  std::string message_, device_;
  LivePrompts styles_;
  KeysControls controls_;
  std::optional<Memory> memory_;
  std::atomic<uint64_t> styleRevision_{1}, controlsRevision_{1};
};

}
