#pragma once

#include "musiccoca.h"
#include "offline.h"
#include "spectrostream.h"
#include "stream.h"

#include <bitset>
#include <functional>
#include <mutex>
#include <random>
#include <vector>

// MRT2 writes music from a style, notes and drums, with no input to accompany.
namespace mrt {

constexpr int note_count = 128;
constexpr float output_gain = 0.5f;  // Headroom applied to everything MRT2 generates.
using GenerationCondition = std::array<int32_t, style_levels + note_count + 4>;

// What MRT2 can be told about a pitch in one frame.
enum NoteState : int32_t {
    note_free = -1,     // The model decides.
    note_off = 0,
    note_sustained = 1,
    note_onset = 2,
    note_held = 3,      // Sounding, and the model decides whether it is struck.
};
using Notes = std::array<int32_t, note_count>;

// Every pitch left to the model.
Notes free_notes();

struct GenerationControls {
    StyleTokens style;
    Notes notes;
    int drums = -1;  // 0 without, 1 with, -1 for the model to decide.
    // How firmly to follow each input, from -1 to 7. Style and notes move in steps of 0.2, drums of 1.
    float style_guidance = 3;
    float note_guidance = 1;
    float drum_guidance = 1;
    float temperature = 1.3f;
    int top_k = 40;

    GenerationControls();
};

// Throws invalid_argument for a value the model was not trained on.
GenerationCondition generation_condition(const GenerationControls & controls);

struct NoteOptions {
    bool only = false;     // Silence every pitch that is not held, instead of leaving it to the model.
    bool onsets = false;   // Strike notes when they start, instead of leaving that to the model.
};

// Turns note-on and note-off events from any thread into per-frame states. A
// note released before the next frame still sounds for that frame.
class NoteTracker {
public:
    void on(int pitch);
    void off(int pitch);
    void all_off();
    Notes next_frame(NoteOptions options);

private:
    std::mutex mutex_;
    std::bitset<note_count> held_, struck_;
};

struct TimedNote {
    double start = 0;  // Seconds.
    double duration = 0;
    int pitch = 0;
};

// One state per pitch for every 40 ms frame. Each note covers at least one frame.
std::vector<Notes> note_frames(const std::vector<TimedNote> & notes, std::size_t frames, NoteOptions options);

// Generates one 40 ms block of 48 kHz stereo at a time.
class GenerationStream {
public:
    explicit GenerationStream(const OfflineRender & settings);

    // Generates the first frame, which the decoder holds until it has seen the
    // second. With context, it continues from the end of that 48 kHz
    // interleaved stereo, which is padded at the front to whole frames.
    // Starting again forgets what came before but keeps the random sequence
    // going, so the same controls do not repeat the same music.
    void start(const GenerationControls & controls, std::vector<float> context = {});

    // Generates one more frame and returns the audio of the one before, so new
    // controls are heard from the following block.
    void next(const GenerationControls & controls, PCMFrame & output, StreamTiming * timing = nullptr);

private:
    Sampling sampling_;
    std::mt19937 rng_;
    SpectroStream codec_;
    Model model_;
    bool started_ = false;
};

// Renders whole frames in one go. controls returns the settings for each frame,
// and for one more after the last, which the decoder needs but does not output.
OfflineResult render_generation(const OfflineRender & settings, std::size_t frames,
                                const std::function<GenerationControls(std::size_t)> & controls,
                                std::vector<float> context = {}, const RenderProgress & progress = {});

}  // namespace mrt
