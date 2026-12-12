#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace mrt {

struct Priming {
    double bpm = 0;
    unsigned bars = 0;
    unsigned beats_per_bar = 4;
};

inline void validate_priming(const Priming & prime) {
    if (!std::isfinite(prime.bpm) || prime.bpm < 0 || prime.bpm > 10000 || (prime.bars && prime.bpm <= 0) ||
        prime.bars > 32 || prime.beats_per_bar < 1 || prime.beats_per_bar > 32) {
        throw std::invalid_argument("priming needs a positive BPM, up to 32 bars and 1 to 32 beats per bar");
    }
}

inline std::size_t prime_frames(std::size_t input_frames, unsigned sample_rate, const Priming & prime) {
    validate_priming(prime);
    if (!prime.bars) return 0;
    const long double samples_per_bar = sample_rate * 60.0L * prime.beats_per_bar / prime.bpm;
    // Measure complete bars from the source's start and round only the final boundary.
    for (auto bars = prime.bars; bars > 0; --bars) {
        const auto boundary = std::round(samples_per_bar * bars);
        if (boundary <= input_frames) return static_cast<std::size_t>(boundary);
    }
    return 0;
}

}  // namespace mrt
