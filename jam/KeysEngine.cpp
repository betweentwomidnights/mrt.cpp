#include "KeysEngine.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>

namespace mrtjam {
namespace {

constexpr int blockFrames = MRT_STREAM_BLOCK_FRAMES_V1;
constexpr double blockSeconds = static_cast<double>(blockFrames) / sampleRate;
// MRT2 remembers about 20 seconds.
constexpr double memorySeconds = 20;
constexpr int fadeFrames = 480;
static_assert(blockFrames == framesPerPacket);

// Waits a millisecond. Windows rounds plain sleeps up to its timer tick, which
// can be 16 ms, too coarse for a 40 ms block.
class ShortWait {
public:
#if defined(_WIN32)
  ShortWait() {
    timer_ = CreateWaitableTimerExW(nullptr, nullptr, 0x2 /* CREATE_WAITABLE_TIMER_HIGH_RESOLUTION */, TIMER_ALL_ACCESS);
  }
  ~ShortWait() { if (timer_) CloseHandle(timer_); }
  void operator()() {
    LARGE_INTEGER due;
    due.QuadPart = -10000;
    if (timer_ && SetWaitableTimer(timer_, &due, 0, nullptr, nullptr, FALSE)) WaitForSingleObject(timer_, 20);
    else Sleep(1);
  }
private:
  HANDLE timer_ = nullptr;
#else
  void operator()() { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
#endif
};

int64_t nowUs() {
  return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}

void KeyTracker::apply(NoteEvent event) {
  if (event.pitch >= noteCount) return;
  switch (event.kind) {
    case NoteEvent::on:
      down_.set(event.pitch);
      pedalled_.reset(event.pitch);
      struck_.set(event.pitch);
      break;
    case NoteEvent::off:
      if (down_[event.pitch] && pedal_) pedalled_.set(event.pitch);
      down_.reset(event.pitch);
      break;
    case NoteEvent::pedalDown:
      pedal_ = true;
      break;
    case NoteEvent::pedalUp:
      pedal_ = false;
      pedalled_.reset();
      break;
    case NoteEvent::allOff:
      down_.reset();
      pedalled_.reset();
      struck_.reset();
      pedal_ = false;
      break;
  }
}

KeyTracker::States KeyTracker::next(const KeysControls& controls, bool pulse) {
  // A chord played just before the beat already is that beat.
  constexpr int recentBlocks = 4;
  States states;
  for (int pitch = 0; pitch < noteCount; ++pitch) {
    const bool held = down_[pitch] || pedalled_[pitch];
    const bool again = pulse && held && !struck_[pitch] && age_[pitch] >= recentBlocks;
    age_[pitch] = struck_[pitch] || again ? 0 : std::min(age_[pitch] + 1, 1 << 20);
    if (!held && !struck_[pitch]) states[pitch] = controls.onlyMyNotes ? MRT_NOTE_OFF : MRT_NOTE_FREE;
    else if (again || (struck_[pitch] && controls.strike)) states[pitch] = MRT_NOTE_ONSET;
    else states[pitch] = MRT_NOTE_HELD; // MRT_NOTE_SUSTAINED lets decaying sounds die within half a second
  }
  struck_.reset();
  return states;
}

bool Pulse::next(const BeatClock& clock, uint64_t blockStart, double beats) {
  if (beats <= 0) {
    last_ = INT64_MIN;
    return false;
  }
  // A struck note is heard about 30 ms into its block, so a block takes the
  // beats from 10 to 50 ms after it starts.
  const double end = clock.at(blockStart) + (.010 + blockSeconds) * sampleRate * clock.beatsPerSample;
  const double index = std::floor(end / beats + 1e-6);
  if (static_cast<int64_t>(index) == last_) return false;
  last_ = static_cast<int64_t>(index);
  // After a jump the beat may already be behind this block. Wait for the next one.
  return end - index * beats <= 1.02 * blockSeconds * sampleRate * clock.beatsPerSample;
}

AudioClip readWavTail(const std::filesystem::path& path, double seconds) {
  const auto name = utf8(path.filename());
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("Could not open " + name);
  auto number = [&](int bytes) {
    unsigned char raw[4]{};
    file.read(reinterpret_cast<char*>(raw), bytes);
    return raw[0] | raw[1] << 8 | raw[2] << 16 | static_cast<uint32_t>(raw[3]) << 24;
  };
  char tag[4];
  auto next = [&](const char* expected) { return file.read(tag, 4) && !std::memcmp(tag, expected, 4); };
  if (!next("RIFF") || (number(4), !next("WAVE"))) throw std::runtime_error(name + " is not a WAV file");
  uint32_t format = 0, channels = 0, rate = 0, bits = 0;
  while (file.read(tag, 4)) {
    const uint32_t size = number(4);
    const auto start = file.tellg();
    if (!std::memcmp(tag, "fmt ", 4)) {
      format = number(2);
      channels = number(2);
      rate = number(4);
      number(4);
      number(2);
      bits = number(2);
      if (format == 0xFFFE && size >= 26) { // extensible: the real format starts the GUID
        number(4);
        number(4);
        format = number(2);
      }
    } else if (!std::memcmp(tag, "data", 4)) {
      const bool isFloat = format == 3 && bits == 32;
      const bool isPcm = format == 1 && (bits == 16 || bits == 24 || bits == 32);
      if ((!isFloat && !isPcm) || (channels != 1 && channels != 2) || rate < 8000 || rate > 384000)
        throw std::runtime_error(name + " must be a mono or stereo WAV, 16 to 32-bit");
      file.seekg(0, std::ios::end);
      const auto available = static_cast<uint64_t>(file.tellg() - start);
      const uint64_t frameBytes = static_cast<uint64_t>(channels) * bits / 8;
      const uint64_t frames = std::min<uint64_t>(size, available) / frameBytes;
      const uint64_t kept = std::min(frames, static_cast<uint64_t>(seconds * rate));
      if (!kept) throw std::runtime_error(name + " has no audio");
      std::vector<unsigned char> raw(static_cast<size_t>(kept * frameBytes));
      file.seekg(start + static_cast<std::streamoff>((frames - kept) * frameBytes));
      if (!file.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size())))
        throw std::runtime_error("Could not read " + name);
      AudioClip clip;
      clip.channels = static_cast<int>(channels);
      clip.rate = static_cast<int>(rate);
      clip.samples.resize(static_cast<size_t>(kept * channels));
      const int bytes = static_cast<int>(bits / 8);
      for (size_t i = 0; i < clip.samples.size(); ++i) {
        const auto* at = raw.data() + i * bytes;
        if (isFloat) {
          std::memcpy(&clip.samples[i], at, 4);
          if (!std::isfinite(clip.samples[i])) clip.samples[i] = 0;
        } else {
          uint32_t value = 0;
          for (int b = 0; b < bytes; ++b) value |= static_cast<uint32_t>(at[b]) << (8 * (4 - bytes + b));
          clip.samples[i] = static_cast<float>(static_cast<int32_t>(value) / 2147483648.);
        }
      }
      return clip;
    }
    file.seekg(start + static_cast<std::streamoff>(uint64_t{size} + (size & 1)));
  }
  throw std::runtime_error(name + " has no audio");
}

AudioClip countIn(double bpm, int bars) {
  const double beatFrames = 60. / bpm * sampleRate;
  const auto frames = static_cast<size_t>(std::llround(bars * 4 * beatFrames));
  std::vector<double> mix(frames);
  std::mt19937 random(0);
  auto noise = [&] { return random() / 2147483648. - 1.; };
  auto add = [&](double beat, double seconds, auto&& sample) {
    const auto first = static_cast<size_t>(std::llround(beat * beatFrames));
    const auto count = static_cast<size_t>(seconds * sampleRate);
    for (size_t i = 0; i < count && first + i < frames; ++i) mix[first + i] += sample(static_cast<double>(i) / sampleRate);
  };
  constexpr double turn = 6.283185307179586;
  for (int bar = 0; bar < bars; ++bar) {
    for (const double beat : {0., 1.5, 2.})
      add(4 * bar + beat, .25, [&](double t) { return .8 * std::sin(turn * (50 * t + 4 * (1 - std::exp(-30 * t)))) * std::exp(-14 * t); });
    for (const double beat : {1., 3.})
      add(4 * bar + beat, .25, [&](double t) { return (.6 * noise() + .3 * std::sin(turn * 190 * t)) * std::exp(-22 * t); });
    for (int half = 0; half < 8; ++half) {
      double before = 0;
      add(4 * bar + half * .5, .05, [&](double t) {
        const double now = noise(), high = now - before;
        before = now;
        return .2 * high * std::exp(-90 * t);
      });
    }
  }
  AudioClip clip;
  clip.channels = 1;
  clip.samples.resize(frames);
  std::transform(mix.begin(), mix.end(), clip.samples.begin(), [](double value) { return static_cast<float>(std::clamp(.6 * value, -1., 1.)); });
  return clip;
}

KeysEngine::~KeysEngine() {
  stop();
  if (worker_.joinable()) worker_.join();
}

bool KeysEngine::start(KeysOptions options) {
  if (phase() != Phase::stopped && phase() != Phase::failed) return false;
  if (worker_.joinable()) worker_.join();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    message_.clear();
    device_.clear();
  }
  blockTime_ = 0;
  missed_ = 0;
  phase_ = Phase::connecting;
  worker_ = std::thread(&KeysEngine::run, this, std::move(options));
  return true;
}

void KeysEngine::stop() {
  auto state = phase();
  while (state == Phase::live || state == Phase::connecting)
    if (phase_.compare_exchange_weak(state, Phase::closing)) break;
}

void KeysEngine::setStyles(const LivePrompts& prompts) {
  std::lock_guard<std::mutex> lock(mutex_);
  styles_ = prompts;
  ++styleRevision_;
}

void KeysEngine::setControls(const KeysControls& controls) {
  std::lock_guard<std::mutex> lock(mutex_);
  controls_ = controls;
  ++controlsRevision_;
}

void KeysEngine::request(Memory memory) {
  std::lock_guard<std::mutex> lock(mutex_);
  memory_ = std::move(memory);
  restarting_ = true;
}

void KeysEngine::restart(AudioClip context) { request({std::move(context), false}); }
void KeysEngine::restartWithCountIn(double bpm, int bars) { request({countIn(bpm, bars), true}); }

std::string KeysEngine::message() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return message_;
}

std::string KeysEngine::device() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return device_;
}

void KeysEngine::setMessage(std::string message) {
  std::lock_guard<std::mutex> lock(mutex_);
  message_ = std::move(message);
}

bool KeysEngine::note(NoteEvent event) {
  const auto at = noteWrite_.load(std::memory_order_relaxed);
  if (at - noteRead_.load(std::memory_order_acquire) == notes_.size()) return false;
  notes_[at % notes_.size()] = event;
  noteWrite_.store(at + 1, std::memory_order_release);
  return true;
}

void KeysEngine::publishClock(const BeatClock& clock) {
  const auto version = clockVersion_.load(std::memory_order_relaxed);
  clockVersion_.store(version + 1);
  clockSample_.store(clock.sample);
  clockBeat_.store(clock.beat);
  clockRate_.store(clock.beatsPerSample);
  clockVersion_.store(version + 2);
}

BeatClock KeysEngine::clock() const {
  for (;;) {
    const auto version = clockVersion_.load();
    const BeatClock clock{clockSample_.load(), clockBeat_.load(), clockRate_.load()};
    if (!(version & 1) && clockVersion_.load() == version) return clock;
  }
}

void KeysEngine::render(float* interleaved, int frames, double beat, double bpm) {
  const auto at = read_.load(std::memory_order_relaxed);
  publishClock({at, beat, bpm / 60 / sampleRate});
  const auto ready = static_cast<int>(std::min<uint64_t>(written_.load(std::memory_order_acquire) - at, frames));
  for (int i = 0; i < ready; ++i) {
    const auto slot = 2 * ((at + i) % ringFrames);
    interleaved[2 * i] = ring_[slot];
    interleaved[2 * i + 1] = ring_[slot + 1];
  }
  std::fill(interleaved + 2 * ready, interleaved + 2 * frames, 0.f);
  if (ready < frames && playing_ && phase() == Phase::live) ++missed_;
  read_.store(at + ready, std::memory_order_release);
}

void KeysEngine::push(const float* interleaved, uint64_t frames) {
  const auto at = written_.load(std::memory_order_relaxed);
  for (uint64_t i = 0; i < frames; ++i) {
    const auto slot = 2 * ((at + i) % ringFrames);
    ring_[slot] = interleaved ? interleaved[2 * i] : 0.f;
    ring_[slot + 1] = interleaved ? interleaved[2 * i + 1] : 0.f;
  }
  written_.store(at + frames, std::memory_order_release);
}

void KeysEngine::run(KeysOptions options) {
#if defined(_WIN32)
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#endif
  try {
    generate(options);
  } catch (const std::exception& error) {
    setMessage(error.what());
    playing_ = false;
    auto state = phase();
    if ((state == Phase::connecting || state == Phase::live) && phase_.compare_exchange_strong(state, Phase::failed)) return;
  }
  playing_ = false;
  phase_ = Phase::stopped;
}

void KeysEngine::generate(const KeysOptions& options) {
  const auto& models = options.models;
  for (const auto& file : {models.model, models.codec})
    if (!std::filesystem::is_regular_file(file)) throw std::runtime_error("Missing " + utf8(file.filename()));
  LocalRuntime runtime(options.runtime, models, options.backend);
  const auto* api = runtime.api<mrt_generation_api_v1>("mrt_get_generation_api", MRT_GENERATION_ABI_VERSION_1);
  StyleWorker styles(*runtime.api<mrt_stream_api_v1>("mrt_get_stream_api", MRT_STREAM_ABI_VERSION_1), runtime.context());
  {
    std::lock_guard<std::mutex> lock(mutex_);
    device_ = runtime.device();
  }

  uint64_t sentStyle = 0, sentControls = 0;
  KeysControls controls;
  auto readControls = [&] {
    std::lock_guard<std::mutex> lock(mutex_);
    controls = controls_;
    sentControls = controlsRevision_;
    mrt_generation_controls_v1 next{sizeof(next)};
    api->controls_init(&next);
    next.temperature = controls.temperature;
    next.top_k = static_cast<uint32_t>(controls.topK);
    next.drums = controls.drums;
    next.style_guidance = controls.styleGuidance;
    next.note_guidance = controls.noteGuidance;
    next.drum_guidance = controls.drumGuidance;
    return next;
  };
  auto readStyles = [&] {
    std::lock_guard<std::mutex> lock(mutex_);
    sentStyle = styleRevision_;
    return styles_;
  };

  mrt_error_v1 error{sizeof(error)};
  std::unique_ptr<mrt_generator, decltype(mrt_generation_api_v1::destroy)> generator{nullptr, api->destroy};
  {
    const auto initial = readControls();
    const auto tokens = styles.encode(readStyles());
    mrt_generator* created = nullptr;
    check(api->create(&runtime.context(), &initial, options.seed, &created, &error), error);
    generator.reset(created);
    check(api->set_style(generator.get(), tokens.data(), static_cast<uint32_t>(tokens.size()), &error), error);
  }
  styles.start();

  KeyTracker keys;
  Pulse pulse;
  std::array<float, samplesPerPacket> block{};
  auto drainNotes = [&] {
    auto at = noteRead_.load(std::memory_order_relaxed);
    for (const auto end = noteWrite_.load(std::memory_order_acquire); at != end; ++at) keys.apply(notes_[at % notes_.size()]);
    noteRead_.store(at, std::memory_order_release);
  };
  auto nextBlock = [&](bool struck) {
    const auto states = keys.next(controls, struck);
    const auto begin = nowUs();
    check(api->next(generator.get(), states.data(), noteCount, block.data(), blockFrames, nullptr, &error), error);
    blockTime_ = static_cast<int>((nowUs() - begin) / 100);
  };
  bool fadeIn = false;
  auto begin = [&](Memory memory) {
    playing_ = false;
    drainNotes();
    mrt_generation_context_v1 context{sizeof(context)};
    api->context_init(&context);
    context.audio = memory.clip.samples.data();
    context.channels = static_cast<uint32_t>(memory.clip.channels);
    context.sample_rate = static_cast<uint32_t>(memory.clip.rate);
    context.frames = memory.clip.samples.size() / memory.clip.channels;
    const auto states = keys.next(controls, false);
    check(api->start(generator.get(), memory.clip.empty() ? nullptr : &context, states.data(), noteCount, &error), error);
    if (memory.onBeat) {
      // The count-in ends on a beat, so hold the first block until the next one.
      const auto now = clock();
      const double beat = now.at(written_.load()) + .02 * sampleRate * now.beatsPerSample;
      const auto wait = (std::ceil(beat) - beat) / now.beatsPerSample + .02 * sampleRate;
      push(nullptr, std::min<uint64_t>(static_cast<uint64_t>(std::llround(wait)), ringFrames / 2));
    }
    fadeIn = true;
    restarting_ = false;
  };

  // Notes from before this session would all sound at once.
  drainNotes();
  keys.apply({});
  {
    std::unique_lock<std::mutex> lock(mutex_);
    auto memory = std::move(memory_).value_or(Memory{});
    memory_.reset();
    lock.unlock();
    begin(std::move(memory));
  }
  auto connecting = Phase::connecting;
  if (!phase_.compare_exchange_strong(connecting, Phase::live)) return;

  ShortWait wait;
  while (phase() == Phase::live) {
    if (written_.load() - read_.load(std::memory_order_acquire) > static_cast<uint64_t>(controls.bufferFrames)) {
      wait();
      continue;
    }
    if (restarting_) {
      // Fade the last block out rather than cutting it.
      std::optional<Memory> memory;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        memory.swap(memory_);
      }
      if (memory) {
        nextBlock(false);
        for (int i = 0; i < samplesPerPacket; ++i) block[i] *= 1.f - static_cast<float>(i / 2) / blockFrames;
        push(block.data(), blockFrames);
        begin(std::move(*memory));
      }
    }
    if (controlsRevision_ != sentControls) {
      const auto next = readControls();
      check(api->set_controls(generator.get(), &next, &error), error);
    }
    if (styleRevision_ != sentStyle) styles.submit(readStyles());
    if (auto style = styles.take()) {
      if (style->error.empty())
        check(api->set_style(generator.get(), style->tokens.data(), static_cast<uint32_t>(style->tokens.size()), &error), error);
      setMessage(style->error.empty() ? std::string{} : "Could not apply style. " + style->error);
    }
    drainNotes();
    // These notes are heard one block after the one this call returns.
    nextBlock(pulse.next(clock(), written_.load() + blockFrames, controls.pulseBeats));
    if (fadeIn) {
      for (int i = 0; i < 2 * fadeFrames; ++i) block[i] *= static_cast<float>(i / 2) / fadeFrames;
      fadeIn = false;
    }
    push(block.data(), blockFrames);
    playing_ = true;
  }
}

}
