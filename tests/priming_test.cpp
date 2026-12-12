#include "priming.h"

#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    mrt::Priming three_beats{120, 4, 3};
    CHECK(mrt::complete_prime_bars(143999, 96000, three_beats) == 0);
    CHECK(mrt::complete_prime_bars(144000, 96000, three_beats) == 1);
    // Both lengths round up to 72000 frames after resampling.
    three_beats.bars = mrt::complete_prime_bars(143999, 96000, three_beats);
    CHECK(mrt::prime_frames(72000, 48000, three_beats) == 0);
    three_beats.bars = mrt::complete_prime_bars(144000, 96000, {120, 4, 3});
    CHECK(mrt::prime_frames(72000, 48000, three_beats) == 72000);

    const mrt::Priming four_beats{84, 4, 4};
    CHECK(mrt::prime_frames(205714, 48000, four_beats) == 137143);
    CHECK(mrt::prime_frames(480000, 48000, four_beats) == 411429);
    CHECK(mrt::prime_frames(1097143, 48000, four_beats) == 548571);
    CHECK(mrt::prime_frames(9600, 48000, four_beats) == 0);
    CHECK(mrt::prime_frames(1097143, 48000, {}) == 0);
}
