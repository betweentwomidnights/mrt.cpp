#pragma once

#include "generation.h"

#include <functional>
#include <vector>

// Renders MRT2 from notes written in beats, as a DAW keeps them.
namespace mrt {

struct BeatNote {
    double beat = 0;  // From the start of the render, in quarter notes or whatever unit the BPM counts.
    double beats = 0;
    int pitch = 0;
};

// A value that changes over a render, linear between its points and flat past
// either end. Two points on one beat are a jump.
struct CurvePoint {
    double beat = 0;
    double value = 0;
};
using Curve = std::vector<CurvePoint>;

// Throws invalid_argument unless the points are in order, from beat 0 on.
void validate_curve(const Curve & curve);
double curve_at(const Curve & curve, double beat);

struct ScoreRender {
    GenerationControls controls;  // Its notes are replaced by the ones below.
    std::vector<BeatNote> notes;  // Without any, MRT2 chooses what to play.
    NoteOptions note_options{true, true};
    std::function<StyleTokens(double beat)> style_at;  // Replaces the controls' style, asked once a frame in order.
    double bpm = 0;               // Notes, a changing style, the pulse and the count-in need it.
    int beats_per_bar = 4;
    // MRT2 has no tempo input. These two keep it with the notes.
    double pulse = 0;             // Strike held notes again on every multiple of this many beats. 0 for never.
    int count_in_bars = 0;        // Bars of drums it hears first, which are not in the result.
    std::vector<float> context;   // 48 kHz stereo to continue from, instead of a count-in.
    std::size_t samples = 0;      // Length per channel at 48 kHz.
};

// Throws invalid_argument if the settings cannot be rendered.
void validate_score(const ScoreRender & score);

// The notes in seconds, with held ones cut where the pulse strikes them again.
std::vector<TimedNote> score_notes(const ScoreRender & score);

// Exactly score.samples long. The first beat is at the start, or where the context ends.
OfflineResult render_score(const OfflineRender & settings, const ScoreRender & score, const RenderProgress & progress = {});

}  // namespace mrt
