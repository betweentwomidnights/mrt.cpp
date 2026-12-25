#include "count_in.h"
#include "score.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

bool near(double a, double b) { return std::abs(a - b) < 1e-9; }

template <typename Change>
bool rejects(mrt::ScoreRender score, Change && change) {
    change(score);
    try {
        mrt::validate_score(score);
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

int main() {
    using namespace mrt;
    ScoreRender score;
    score.bpm = 120;  // Half a second a beat.
    score.samples = 48000 * 8;
    score.notes = {{0, 4, 60}, {4, 1, 64}};
    validate_score(score);

    auto notes = score_notes(score);
    CHECK(notes.size() == 2);
    CHECK(near(notes[0].start, 0) && near(notes[0].duration, 2) && notes[0].pitch == 60);
    CHECK(near(notes[1].start, 2) && near(notes[1].duration, 0.5) && notes[1].pitch == 64);

    // The pulse strikes the held note on every beat, but not where it ends.
    score.pulse = 1;
    notes = score_notes(score);
    CHECK(notes.size() == 5);
    for (int i = 0; i < 4; ++i) CHECK(near(notes[i].start, 0.5 * i) && near(notes[i].duration, 0.5) && notes[i].pitch == 60);

    // A chord just ahead of the beat already is that beat, and the pulse stays on the grid.
    score.notes = {{0.9, 2.1, 60}};
    notes = score_notes(score);
    CHECK(notes.size() == 2 && near(notes[0].start, 0.45) && near(notes[1].start, 1) && near(notes[1].duration, 0.5));

    // A note that outlasts the render stops just after it, and one that starts later is left out.
    score.pulse = 0;
    score.notes = {{0, 1e9, 60}, {1e6, 1, 61}};
    notes = score_notes(score);
    CHECK(notes.size() == 1 && near(notes[0].duration, 9));

    score.notes = {{0, 1, 60}};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK(rejects(score, [](auto & s) { s.samples = 0; }));
    CHECK(rejects(score, [](auto & s) { s.bpm = 0; }));
    CHECK(rejects(score, [&](auto & s) { s.bpm = nan; }));
    CHECK(rejects(score, [](auto & s) { s.pulse = 0.1; }));
    CHECK(rejects(score, [&](auto & s) { s.pulse = nan; }));
    CHECK(rejects(score, [](auto & s) { s.notes[0].pitch = 128; }));
    CHECK(rejects(score, [](auto & s) { s.notes[0].beats = 0; }));
    CHECK(rejects(score, [](auto & s) { s.count_in_bars = 2; s.context.resize(96000); }));
    CHECK(rejects(score, [](auto & s) { s.controls.note_guidance = 8; }));
    CHECK(!rejects(score, [](auto & s) { s.notes.clear(); s.bpm = 0; }));

    const auto drums = count_in(90, 2, 3, 48000);
    CHECK(drums.size() == 192000);
    for (const auto sample : drums) CHECK(std::abs(sample) <= 1);
}
