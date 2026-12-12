#include "stream.h"

#include "profile.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace mrt {
namespace {
using Clock = std::chrono::steady_clock;

uint32_t elapsed_us(Clock::time_point begin, Clock::time_point end = Clock::now()) {
    return static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count());
}
}

AccompanimentStream::AccompanimentStream(const OfflineRender & settings, Conditioning conditioning,
                                         std::function<StyleTokens()> style)
    : sampling_(settings.sampling), condition_(conditioning), style_(std::move(style)), rng_(sampling_.seed),
      codec_(settings.codec_path, settings.backend, settings.threads),
      model_(settings.model_path, settings.backend, settings.threads) {}

bool AccompanimentStream::push(const PCMFrame & input, PCMFrame & result, StreamTiming * timing) {
    const auto begin = timing ? Clock::now() : Clock::time_point{};
    InputCodes codes{};
    {
        ProfileRange profile("mrt.codec_encode");
        if (!codec_.encode_frame(input, codes)) {
            if (timing) *timing = {elapsed_us(begin), 0, 0};
            return false;
        }
    }
    const auto encoded = timing ? Clock::now() : Clock::time_point{};
    const auto style = style_();
    std::copy(style.begin(), style.end(), condition_.begin());
    std::copy(codes.begin(), codes.end(), condition_.begin() + style_levels);
    last_ = generate_frame(model_, condition_, sampling_, rng_);
    const auto generated = timing ? Clock::now() : Clock::time_point{};
    ProfileRange profile("mrt.codec_decode");
    const bool ready = codec_.decode_frame(last_, result);
    if (timing) *timing = {elapsed_us(begin, encoded), elapsed_us(encoded, generated), elapsed_us(generated)};
    return ready;
}

bool AccompanimentStream::flush_decoder(PCMFrame & result) {
    return codec_.decode_frame(last_, result);
}
EarlyStream::EarlyStream(AccompanimentStream & engine, std::size_t lead) : engine_(engine), lead_(lead) {
    if (lead > max_stream_lead) throw std::invalid_argument("invalid streaming lead");
}

void EarlyStream::warm_up() {
    for (int tick = 0; tick < 16; ++tick) {
        reply();
        advance({});
    }
}

PCMFrame EarlyStream::reply() {
    if (tick_ < accompaniment_advance_frames - lead_ || queue_.empty()) return {};
    const auto frame = queue_.front();
    queue_.pop_front();
    return frame;
}

void EarlyStream::advance(const PCMFrame & input, StreamTiming * timing) {
    PCMFrame output{};
    if (engine_.push(input, output, timing)) queue_.push_back(output);
    ++tick_;
}

}  // namespace mrt
