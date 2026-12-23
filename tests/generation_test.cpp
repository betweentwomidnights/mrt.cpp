#include "generation.h"

#include <cstdio>
#include <stdexcept>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

template <typename F>
bool rejects(F && call) {
    try {
        call();
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

int main() {
    using namespace mrt;

    // Defaults mask every input and ask for upstream's guidance of 3, 1 and 1.
    const auto masked = generation_condition({});
    CHECK(masked.size() == 144);
    for (int i = 0; i < 141; ++i) CHECK(masked[i] == -1);
    CHECK(masked[141] == 20 && masked[142] == 10 && masked[143] == 2);

    GenerationControls controls;
    controls.style.fill(1023);
    controls.notes[60] = note_onset;
    controls.drums = 1;
    controls.style_guidance = 7;
    controls.note_guidance = -1;
    controls.drum_guidance = 7;
    const auto full = generation_condition(controls);
    CHECK(full[11] == 1023 && full[12 + 59] == -1 && full[12 + 60] == 2 && full[140] == 1);
    CHECK(full[141] == 40 && full[142] == 0 && full[143] == 8);
    controls.style_guidance = 7.2f;
    CHECK(rejects([&] { generation_condition(controls); }));
    controls.style_guidance = 3;
    controls.drums = 2;
    CHECK(rejects([&] { generation_condition(controls); }));

    // A held note stays on, and a tap between two frames is still heard once.
    NoteTracker tracker;
    tracker.on(60);
    tracker.on(64);
    tracker.off(64);
    auto notes = tracker.next_frame({});
    CHECK(notes[60] == note_held && notes[64] == note_held && notes[62] == note_free);
    notes = tracker.next_frame({true, true});
    CHECK(notes[60] == note_sustained && notes[64] == note_off && notes[62] == note_off);
    tracker.on(60);
    CHECK(tracker.next_frame({false, true})[60] == note_onset);
    tracker.all_off();
    CHECK(tracker.next_frame({}) == free_notes());
    CHECK(rejects([&] { tracker.on(128); }));

    // Half a second covers frames 0 to 12, the repeat strikes again, and a
    // very short note still gets a frame.
    const auto frames = note_frames({{0, 0.52, 60}, {0.52, 0.08, 60}, {0.2, 0.001, 127}, {9, 1, 5}}, 20, {true, true});
    CHECK(frames.size() == 20);
    CHECK(frames[0][60] == note_onset && frames[1][60] == note_sustained && frames[12][60] == note_sustained);
    CHECK(frames[13][60] == note_onset && frames[14][60] == note_sustained && frames[15][60] == note_off);
    CHECK(frames[4][127] == note_off && frames[5][127] == note_onset && frames[6][127] == note_off);
    CHECK(frames[19][5] == note_off);
    // Overlapping notes on one pitch end with the later one.
    const auto overlap = note_frames({{0, 0.4, 40}, {0.2, 0.4, 40}}, 20, {});
    CHECK(overlap[10][40] == note_held && overlap[14][40] == note_held && overlap[15][40] == note_free);
    CHECK(rejects([&] { note_frames({{0, 0, 60}}, 5, {}); }));
}
