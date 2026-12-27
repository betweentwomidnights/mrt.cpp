#include "score.h"

#include "count_in.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace mrt {
namespace {
// MRT2 sounds a struck note about 30 ms into its frame.
constexpr std::size_t strike_delay_samples = 1440;
constexpr double strike_delay = static_cast<double>(strike_delay_samples) / codec_sample_rate;
// A note played just before the pulse already is that beat.
constexpr double recent_strike = 0.16;
}  // namespace

void validate_curve(const Curve & curve) {
    if (curve.empty()) throw std::invalid_argument("a curve needs at least one point");
    double last = 0;
    for (const auto & point : curve) {
        if (!std::isfinite(point.beat) || !std::isfinite(point.value) || point.beat < last) {
            throw std::invalid_argument("a curve's points must be in order, from beat 0 on");
        }
        last = point.beat;
    }
}

double curve_at(const Curve & curve, double beat) {
    const auto next = std::upper_bound(curve.begin(), curve.end(), beat,
                                       [](double at, const CurvePoint & point) { return at < point.beat; });
    if (next == curve.begin()) return next->value;
    const auto & from = *(next - 1);
    if (next == curve.end()) return from.value;
    return from.value + (next->value - from.value) * (beat - from.beat) / (next->beat - from.beat);
}

void validate_score(const ScoreRender & score) {
    if (!score.samples) throw std::invalid_argument("expected a length to render");
    if (!std::isfinite(score.pulse) || score.pulse < 0 || (score.pulse > 0 && score.pulse < 0.25)) {
        throw std::invalid_argument("the pulse must be 0, or at least a quarter of a beat");
    }
    if (score.count_in_bars < 0 || score.count_in_bars > 8) throw std::invalid_argument("the count-in must be 0 to 8 bars");
    if (score.count_in_bars && !score.context.empty()) {
        throw std::invalid_argument("audio to continue from already sets the tempo, so leave out the count-in");
    }
    if (score.beats_per_bar < 1 || score.beats_per_bar > 32) throw std::invalid_argument("a bar must have 1 to 32 beats");
    const bool timed = !score.notes.empty() || score.count_in_bars || score.style_at;
    if (timed && !(score.bpm >= 30 && score.bpm <= 300)) throw std::invalid_argument("bpm must be between 30 and 300");
    for (const auto & note : score.notes) {
        if (!std::isfinite(note.beat) || !std::isfinite(note.beats) || note.beat < 0 || note.beats <= 0 ||
            note.pitch < 0 || note.pitch >= note_count) {
            throw std::invalid_argument("a note needs a beat of 0 or later, a positive length and a pitch of 0 to 127");
        }
    }
    generation_condition(score.controls);
}

std::vector<TimedNote> score_notes(const ScoreRender & score) {
    const double beat = 60 / score.bpm;
    // Nothing after the render, and its one spare frame, is heard.
    const double limit = static_cast<double>(score.samples) / codec_sample_rate + 1;
    std::vector<TimedNote> result;
    for (const auto & note : score.notes) {
        double start = note.beat * beat;
        const double end = std::min((note.beat + note.beats) * beat, limit);
        if (start >= end) continue;
        if (score.pulse > 0) {
            for (double index = std::floor(note.beat / score.pulse) + 1;; ++index) {
                const double strike = index * score.pulse * beat;
                if (strike > end - recent_strike) break;
                if (strike < start + recent_strike) continue;
                result.push_back({start, strike - start, note.pitch});
                start = strike;
            }
        }
        result.push_back({start, end - start, note.pitch});
    }
    return result;
}

OfflineResult render_score(const OfflineRender & settings, const ScoreRender & score, const RenderProgress & progress) {
    validate_score(score);
    const bool continues = !score.context.empty();
    auto notes = score.notes.empty() ? std::vector<TimedNote>{} : score_notes(score);
    auto context = score.context;
    // Strikes are heard late. After audio, send them early. Otherwise start
    // that much before the first beat and drop it again below.
    const std::size_t lead = continues ? 0 : strike_delay_samples;
    if (continues) {
        for (auto & note : notes) {
            const double end = std::max(note.start + note.duration - strike_delay, 0.0);
            note.start = std::max(note.start - strike_delay, 0.0);
            note.duration = std::max(end - note.start, 0.001);
        }
    } else if (score.count_in_bars) {
        auto drums = count_in(score.bpm, score.count_in_bars, score.beats_per_bar, codec_sample_rate);
        drums.resize(drums.size() - lead);
        for (const auto sample : drums) context.insert(context.end(), 2, sample);
    }

    const auto frames = (score.samples + lead + codec_frame_samples - 1) / codec_frame_samples;
    const auto states = notes.empty() ? std::vector<Notes>{} : note_frames(notes, frames + 1, score.note_options);
    auto result = render_generation(settings, frames, [&](std::size_t frame) {
        auto controls = score.controls;
        controls.notes = states.empty() ? free_notes() : states[frame];
        if (score.style_at) {
            const double middle = (frame + 0.5) * codec_frame_samples - lead;
            controls.style = score.style_at(std::max(middle, 0.0) / codec_sample_rate * score.bpm / 60);
        }
        return controls;
    }, std::move(context), progress);

    auto & stereo = result.stereo;
    stereo.erase(stereo.begin(), stereo.begin() + 2 * lead);
    stereo.resize(2 * score.samples);
    if (continues) {
        // MRT2 plays as loud as what it heard, so undo the headroom, short of clipping.
        float peak = 0;
        for (const auto sample : stereo) peak = std::max(peak, std::abs(sample));
        const float gain = std::min(1 / output_gain, 1 / std::max(peak, 1e-6f));
        for (auto & sample : stereo) sample *= gain;
    }
    return result;
}

}  // namespace mrt
