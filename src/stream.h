#pragma once

#include "musiccoca.h"
#include "offline.h"
#include "spectrostream.h"

#include <chrono>
#include <deque>

namespace mrt {

using StreamTiming = std::array<uint32_t, 3>;
constexpr std::size_t max_stream_lead = accompaniment_advance_frames - 3;

class AccompanimentStream {
public:
    AccompanimentStream(const OfflineRender & settings, Conditioning conditioning,
                        std::function<StyleTokens()> style);
    bool push(const PCMFrame & input, PCMFrame & output, StreamTiming * timing = nullptr);
    bool flush_decoder(PCMFrame & output);

private:
    Sampling sampling_;
    Conditioning condition_;
    std::function<StyleTokens()> style_;
    std::mt19937 rng_;
    SpectroStream codec_;
    Model model_;
    OutputCodes last_{};
};

// A reply is popped before its corresponding input is advanced. This is how
// the live transport spends the model's anticipation on playout headroom.
class EarlyStream {
public:
    EarlyStream(AccompanimentStream & engine, std::size_t lead);
    void warm_up();
    PCMFrame reply();
    void advance(const PCMFrame & input, StreamTiming * timing = nullptr);

private:
    AccompanimentStream & engine_;
    const std::size_t lead_;
    std::deque<PCMFrame> queue_;
    std::size_t tick_ = 0;
};

}  // namespace mrt
