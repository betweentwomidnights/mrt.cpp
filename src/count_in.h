#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

namespace mrt {

// A plain mono drum loop. MRT2 takes no tempo, but it keeps the one it hears
// before it starts to play.
inline std::vector<float> count_in(double bpm, int bars, int beats_per_bar, int sample_rate) {
    const double beat_frames = 60.0 / bpm * sample_rate;
    const auto frames = static_cast<std::size_t>(std::llround(bars * beats_per_bar * beat_frames));
    std::vector<double> mix(frames);
    std::mt19937 random(0);
    auto noise = [&] { return random() / 2147483648.0 - 1.0; };
    auto add = [&](double beat, double seconds, auto && sample) {
        const auto first = static_cast<std::size_t>(std::llround(beat * beat_frames));
        const auto count = static_cast<std::size_t>(seconds * sample_rate);
        for (std::size_t i = 0; i < count && first + i < frames; ++i) {
            mix[first + i] += sample(static_cast<double>(i) / sample_rate);
        }
    };
    constexpr double turn = 6.283185307179586;
    auto kick = [&](double beat) {
        add(beat, 0.25, [&](double t) {
            return 0.8 * std::sin(turn * (50 * t + 4 * (1 - std::exp(-30 * t)))) * std::exp(-14 * t);
        });
    };
    auto snare = [&](double beat) {
        add(beat, 0.25, [&](double t) { return (0.6 * noise() + 0.3 * std::sin(turn * 190 * t)) * std::exp(-22 * t); });
    };
    for (int bar = 0; bar < bars; ++bar) {
        const double start = bar * beats_per_bar;
        if (beats_per_bar == 4) {
            for (const double beat : {0.0, 1.5, 2.0}) kick(start + beat);
            for (const double beat : {1.0, 3.0}) snare(start + beat);
        } else {
            kick(start);
            for (int beat = 1; beat < beats_per_bar; ++beat) snare(start + beat);
        }
        for (int half = 0; half < 2 * beats_per_bar; ++half) {
            double before = 0;
            add(start + half * 0.5, 0.05, [&](double t) {
                const double now = noise(), high = now - before;
                before = now;
                return 0.2 * high * std::exp(-90 * t);
            });
        }
    }
    std::vector<float> result(frames);
    std::transform(mix.begin(), mix.end(), result.begin(),
                   [](double value) { return static_cast<float>(std::clamp(0.6 * value, -1.0, 1.0)); });
    return result;
}

}  // namespace mrt
