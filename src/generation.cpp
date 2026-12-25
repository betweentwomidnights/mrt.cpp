#include "generation.h"

#include "cli.h"
#include "profile.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace mrt {
namespace {
using Clock = std::chrono::steady_clock;

constexpr double frames_per_second = static_cast<double>(codec_sample_rate) / codec_frame_samples;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

uint32_t elapsed_us(Clock::time_point begin, Clock::time_point end = Clock::now()) {
    return static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count());
}

void check_pitch(int pitch) {
    if (pitch < 0 || pitch >= note_count) throw std::invalid_argument("a note's pitch must be 0 to 127");
}

void check_model(const Model & model) {
    if (model.condition_size() != GenerationCondition{}.size()) {
        throw std::invalid_argument("generating without input audio needs an MRT2 checkpoint");
    }
}

Tokens generate(Model & model, const GenerationControls & controls, Sampling & sampling, std::mt19937 & rng) {
    if (!std::isfinite(controls.temperature) || controls.temperature < 0 ||
        controls.top_k < 1 || controls.top_k > codebook_size) {
        throw std::invalid_argument("invalid temperature or top-k");
    }
    sampling.temperature = controls.temperature;
    sampling.top_k = controls.top_k;
    return generate_frame(model, generation_condition(controls), sampling, rng);
}

// Codes for audio to continue from, ending exactly where the audio does.
std::vector<int32_t> encode_context(SpectroStream & codec, std::vector<float> stereo) {
    if (stereo.size() % 2) throw std::invalid_argument("expected 48 kHz stereo PCM");
    const auto partial = stereo.size() % PCMFrame{}.size();
    if (partial) stereo.insert(stereo.begin(), PCMFrame{}.size() - partial, 0.0f);
    return codec.encode(stereo, output_levels);
}

// Upstream leaves the style and notes masked here: the audio already carries
// its own, and steering it a second way makes the continuation jump.
void feed_context(Model & model, const std::vector<int32_t> & codes) {
    const auto condition = generation_condition({});
    for (size_t at = 0; at < codes.size(); at += output_levels) {
        Tokens frame;
        std::copy_n(codes.begin() + at, frame.size(), frame.begin());
        model.begin_frame(condition);
        model.accept_frame(frame);
    }
}

}  // namespace

Notes free_notes() {
    Notes notes;
    notes.fill(note_free);
    return notes;
}

GenerationControls::GenerationControls() : notes(free_notes()) { style.fill(-1); }

GenerationCondition generation_condition(const GenerationControls & controls) {
    if (std::any_of(controls.style.begin(), controls.style.end(),
                    [](int32_t code) { return code < -1 || code >= codebook_size; })) {
        throw std::invalid_argument("style codes must be -1 to 1023");
    }
    if (std::any_of(controls.notes.begin(), controls.notes.end(),
                    [](int32_t state) { return state < note_free || state > note_held; })) {
        throw std::invalid_argument("note states must be -1 to 3");
    }
    if (controls.drums < -1 || controls.drums > 1) throw std::invalid_argument("drums must be -1, 0 or 1");
    GenerationCondition condition;
    auto next = std::copy(controls.style.begin(), controls.style.end(), condition.begin());
    next = std::copy(controls.notes.begin(), controls.notes.end(), next);
    *next++ = controls.drums;
    *next++ = guidance_bin(controls.style_guidance, -1, 0.2f, 40, "style");
    *next++ = guidance_bin(controls.note_guidance, -1, 0.2f, 40, "note");
    *next++ = guidance_bin(controls.drum_guidance, -1, 1, 8, "drum");
    return condition;
}

void NoteTracker::on(int pitch) {
    check_pitch(pitch);
    std::lock_guard<std::mutex> lock(mutex_);
    held_.set(pitch);
    struck_.set(pitch);
}

void NoteTracker::off(int pitch) {
    check_pitch(pitch);
    std::lock_guard<std::mutex> lock(mutex_);
    held_.reset(pitch);
}

void NoteTracker::all_off() {
    std::lock_guard<std::mutex> lock(mutex_);
    held_.reset();
    struck_.reset();
}

Notes NoteTracker::next_frame(NoteOptions options) {
    std::lock_guard<std::mutex> lock(mutex_);
    Notes notes;
    for (int pitch = 0; pitch < note_count; ++pitch) {
        if (!held_[pitch] && !struck_[pitch]) {
            notes[pitch] = options.only ? note_off : note_free;
        } else if (options.onsets) {
            // Sustaining lets sounds that decay stop within half a second.
            notes[pitch] = struck_[pitch] ? note_onset : note_held;
        } else {
            notes[pitch] = note_held;
        }
    }
    struck_.reset();
    return notes;
}

std::vector<Notes> note_frames(const std::vector<TimedNote> & notes, std::size_t frames, NoteOptions options) {
    struct Event {
        std::size_t frame;
        bool on;
        int pitch;
    };
    std::vector<Event> events;
    events.reserve(notes.size() * 2);
    for (const auto & note : notes) {
        check_pitch(note.pitch);
        if (!std::isfinite(note.start) || !std::isfinite(note.duration) || note.start < 0 || note.duration <= 0) {
            throw std::invalid_argument("a note needs a start of 0 or later and a positive duration");
        }
        const auto frame_at = [&](double seconds) {
            return static_cast<std::size_t>(std::llround(std::min(seconds * frames_per_second, static_cast<double>(frames) + 1)));
        };
        const auto first = frame_at(note.start);
        events.push_back({first, true, note.pitch});
        events.push_back({std::max(first + 1, frame_at(note.start + note.duration)), false, note.pitch});
    }
    // Ends come first, so a repeated note is struck again on its next start.
    std::stable_sort(events.begin(), events.end(), [](const Event & a, const Event & b) {
        return a.frame != b.frame ? a.frame < b.frame : a.on < b.on;
    });
    NoteTracker tracker;
    std::array<int, note_count> sounding{};  // Overlapping notes on one pitch end with the last of them.
    std::vector<Notes> result;
    result.reserve(frames);
    auto event = events.begin();
    for (std::size_t frame = 0; frame < frames; ++frame) {
        for (; event != events.end() && event->frame == frame; ++event) {
            if (event->on) {
                ++sounding[event->pitch];
                tracker.on(event->pitch);
            } else if (--sounding[event->pitch] == 0) {
                tracker.off(event->pitch);
            }
        }
        result.push_back(tracker.next_frame(options));
    }
    return result;
}

GenerationStream::GenerationStream(const OfflineRender & settings)
    : sampling_(settings.sampling), rng_(sampling_.seed),
      codec_(settings.codec_path, settings.backend, settings.threads),
      model_(settings.model_path, settings.backend, settings.threads) {
    check_model(model_);
}

void GenerationStream::start(const GenerationControls & controls, std::vector<float> context) {
    if (started_) {
        started_ = false;
        model_.reset();
        codec_.reset();
    }
    PCMFrame discarded;
    if (!context.empty()) {
        const auto codes = encode_context(codec_, std::move(context));
        feed_context(model_, codes);
        for (size_t at = 0; at < codes.size(); at += output_levels) {
            OutputCodes frame;
            std::copy_n(codes.begin() + at, frame.size(), frame.begin());
            codec_.decode_frame(frame, discarded);
        }
    }
    // After context, this returns the context's own last frame.
    codec_.decode_frame(generate(model_, controls, sampling_, rng_), discarded);
    started_ = true;
}

void GenerationStream::next(const GenerationControls & controls, PCMFrame & output, StreamTiming * timing) {
    if (!started_) throw std::logic_error("start the stream first");
    const auto begin = Clock::now();
    const auto codes = generate(model_, controls, sampling_, rng_);
    const auto generated = Clock::now();
    {
        ProfileRange profile("mrt.codec_decode");
        codec_.decode_frame(codes, output);
    }
    for (auto & sample : output) sample *= output_gain;
    if (timing) *timing = {0, elapsed_us(begin, generated), elapsed_us(generated)};
}

OfflineResult render_generation(const OfflineRender & settings, std::size_t frames,
                                const std::function<GenerationControls(std::size_t)> & controls,
                                std::vector<float> context, const RenderProgress & progress) {
    if (!frames) throw std::invalid_argument("expected at least one frame to generate");
    default_codec_precision(settings.backend);
    OfflineResult result;
    result.model_frames = frames;

    const auto encode_start = Clock::now();
    SpectroStream codec(settings.codec_path, settings.backend, settings.threads);
    std::vector<int32_t> codes;
    if (!context.empty()) {
        if (progress) progress(RenderStage::encode, 0, 1);
        codes = encode_context(codec, std::move(context));
        if (progress) progress(RenderStage::encode, 1, 1);
    }
    const auto prefix = codes.size() / output_levels;
    result.encode_seconds = seconds_since(encode_start);

    {
        auto sampling = settings.sampling;
        std::mt19937 rng(sampling.seed);
        Model model(settings.model_path, settings.backend, settings.threads);
        check_model(model);
        const auto start = Clock::now();
        feed_context(model, codes);
        if (progress) progress(RenderStage::generate, 0, frames);
        for (std::size_t frame = 0; frame <= frames; ++frame) {
            const auto generated = generate(model, controls(frame), sampling, rng);
            codes.insert(codes.end(), generated.begin(), generated.end());
            if (progress) progress(RenderStage::generate, std::min(frame + 1, frames), frames);
        }
        result.generation_seconds = seconds_since(start);
    }

    const auto decode_start = Clock::now();
    if (progress) progress(RenderStage::decode, 0, 1);
    result.stereo = codec.decode(codes, output_levels);
    result.stereo.resize((prefix + frames) * PCMFrame{}.size());
    result.stereo.erase(result.stereo.begin(), result.stereo.begin() + prefix * PCMFrame{}.size());
    for (auto & sample : result.stereo) sample *= output_gain;
    result.decode_seconds = seconds_since(decode_start);
    if (progress) progress(RenderStage::decode, 1, 1);
    return result;
}

}  // namespace mrt
