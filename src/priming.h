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

inline long double rounded_bar_boundary(unsigned sample_rate, const Priming & prime, unsigned bars) {
    return std::round(sample_rate * 60.0L * prime.beats_per_bar / prime.bpm * bars);
}

inline unsigned complete_prime_bars(std::size_t input_frames, unsigned sample_rate, const Priming & prime) {
    validate_priming(prime);
    // Measure complete bars from the source's start and round only the final boundary.
    for (auto bars = prime.bars; bars > 0; --bars) {
        if (rounded_bar_boundary(sample_rate, prime, bars) <= input_frames) return bars;
    }
    return 0;
}

inline std::size_t prime_frames(std::size_t input_frames, unsigned sample_rate, const Priming & prime) {
    const auto bars = complete_prime_bars(input_frames, sample_rate, prime);
    if (!bars) return 0;
    return static_cast<std::size_t>(rounded_bar_boundary(sample_rate, prime, bars));
}

}  // namespace mrt
