#include "mrt/c_api_v1.h"

#include "cli.h"
#include "generation.h"
#include "musiccoca.h"
#include "offline.h"
#include "spectrostream.h"
#include "stream.h"
#include "wav.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <utility>

struct mrt_context {
    mrt::OfflineRender settings;
    std::string musiccoca_directory;
#ifdef MRT_HAS_MUSICCOCA
    std::unique_ptr<mrt::MusicCoCa> musiccoca;
    // Changing a weight does not run the text encoder again.
    std::map<std::pair<uint32_t, std::string>, mrt::StyleEmbedding> embeddings;

    const mrt::StyleEmbedding & embed(const std::string & text, uint32_t seed) {
        const auto found = embeddings.find({seed, text});
        if (found != embeddings.end()) return found->second;
        if (!musiccoca) musiccoca = std::make_unique<mrt::MusicCoCa>(musiccoca_directory);
        if (embeddings.size() >= 32) embeddings.clear();
        return embeddings.emplace(std::make_pair(seed, text), musiccoca->embed_text(text, seed)).first->second;
    }
#endif
};

struct mrt_stream {
    mrt::StreamControls controls;
    mrt::AccompanimentStream engine;
    mrt::EarlyStream timeline;
    bool advance_pending = false;
    bool failed = false;

    mrt_stream(const mrt::OfflineRender & settings, int32_t role, mrt::StreamControls initial)
        : controls(initial), engine(settings, role, [this] { return controls; }), timeline(engine, mrt::max_stream_lead) {}
};

struct mrt_generator {
    mrt::GenerationControls controls;
    mrt::GenerationStream engine;
    bool started = false;
    bool failed = false;

    mrt_generator(const mrt::OfflineRender & settings, const mrt::GenerationControls & initial)
        : controls(initial), engine(settings) {}
};

namespace {

struct Cancelled {};
struct Unavailable : std::runtime_error { using std::runtime_error::runtime_error; };

template <typename T>
void initialize(T * value, size_t prefix, T defaults = {}) {
    if (!value || value->size < prefix) return;
    defaults.size = value->size;
    std::memcpy(value, &defaults, std::min<size_t>(value->size, sizeof(T)));
}

// Whether a caller's size-tagged struct reaches past an optional trailing field.
template <typename T, typename F>
bool has(const T & value, const F T::* field) {
    const auto end = reinterpret_cast<const char *>(&(value.*field)) - reinterpret_cast<const char *>(&value) + sizeof(F);
    return value.size >= end;
}

constexpr float default_style_guidance = 1.4f, default_audio_guidance = 0.6f, default_role_guidance = 3.6f;

void MRT_CALL error_init(mrt_error_v1 * error) {
    initialize(error, MRT_ERROR_V1_MIN_SIZE);
}

mrt_status_v1 set_error(mrt_error_v1 * error, mrt_status_v1 status, const char * detail) {
    if (error && error->size >= MRT_ERROR_V1_MIN_SIZE) {
        error->status = status;
        std::snprintf(error->message, sizeof(error->message), "%s", detail);
    }
    return status;
}

template <typename F>
mrt_status_v1 boundary(mrt_error_v1 * error, F && operation) noexcept {
    try {
        operation();
        return set_error(error, MRT_OK, "");
    } catch (const std::invalid_argument & exception) {
        return set_error(error, MRT_INVALID_ARGUMENT, exception.what());
    } catch (const Unavailable & exception) {
        return set_error(error, MRT_UNAVAILABLE, exception.what());
    } catch (const Cancelled &) {
        return set_error(error, MRT_CANCELLED, "render cancelled");
    } catch (const std::exception & exception) {
        return set_error(error, MRT_ERROR, exception.what());
    } catch (...) {
        return set_error(error, MRT_ERROR, "unexpected runtime error");
    }
}

const char * MRT_CALL version() { return MRT_RUNTIME_VERSION; }

void MRT_CALL config_init(mrt_context_config_v1 * config) {
    mrt_context_config_v1 defaults{};
    defaults.backend = "cpu";
    defaults.threads = 8;
    initialize(config, MRT_CONTEXT_CONFIG_V1_MIN_SIZE, defaults);
}

void MRT_CALL prompt_init(mrt_prompt_v1 * prompt) {
    mrt_prompt_v1 defaults{};
    defaults.weight = 1;
    initialize(prompt, MRT_PROMPT_V1_MIN_SIZE, defaults);
}

void MRT_CALL request_init(mrt_render_request_v1 * request) {
    mrt_render_request_v1 defaults{};
    defaults.input_channels = 2;
    defaults.input_sample_rate = mrt::codec_sample_rate;
    defaults.role = MRT_ROLE_ALL;
    defaults.temperature = 1;
    defaults.top_k = 30;
    defaults.beats_per_bar = 4;
    defaults.prompt_stride = sizeof(mrt_prompt_v1);
    defaults.style_guidance = default_style_guidance;
    defaults.audio_guidance = default_audio_guidance;
    defaults.role_guidance = default_role_guidance;
    initialize(request, MRT_RENDER_REQUEST_V1_MIN_SIZE, defaults);
}

void MRT_CALL result_init(mrt_render_result_v1 * result) {
    initialize(result, MRT_RENDER_RESULT_V1_MIN_SIZE);
}

void MRT_CALL result_free(mrt_render_result_v1 * result) {
    if (!result || result->size < MRT_RENDER_RESULT_V1_MIN_SIZE) return;
    delete[] result->audio;
    result_init(result);
}

mrt_status_v1 MRT_CALL context_create(const mrt_context_config_v1 * config, mrt_context ** out, mrt_error_v1 * error) {
    if (out) *out = nullptr;
    return boundary(error, [&] {
        if (!out || !config || config->size < MRT_CONTEXT_CONFIG_V1_MIN_SIZE ||
            !config->model_path || !*config->model_path || !config->codec_path || !*config->codec_path ||
            !config->backend || !config->threads || config->threads > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("invalid MRT context configuration");
        }
        auto context = std::make_unique<mrt_context>();
        context->settings.model_path = config->model_path;
        context->settings.codec_path = config->codec_path;
        context->settings.backend = config->backend;
        context->settings.threads = static_cast<int>(config->threads);
        if (mrt::backend_device_name(context->settings.backend).empty()) {
            throw std::invalid_argument("backend must be cpu, cuda, vulkan, metal, or an exact CUDA/Vulkan/MTL device name");
        }
        if (config->musiccoca_directory) context->musiccoca_directory = config->musiccoca_directory;
        *out = context.release();
    });
}

void MRT_CALL context_destroy(mrt_context * context) { delete context; }

std::vector<float> input_pcm(const float * audio, uint64_t frames, uint32_t channels, uint32_t sample_rate) {
    if (!audio || !frames || frames > std::vector<float>().max_size() / 2 ||
        frames > uint64_t(std::numeric_limits<int64_t>::max()) / mrt::codec_sample_rate ||
        (channels != 1 && channels != 2) || sample_rate < 1000 || sample_rate > 384000) {
        throw std::invalid_argument("expected finite interleaved mono or stereo PCM at a supported sample rate");
    }
    const auto count = static_cast<size_t>(frames);
    const auto end = audio + count * channels;
    if (!std::all_of(audio, end, [](float sample) { return std::isfinite(sample); })) {
        throw std::invalid_argument("input audio contains non-finite samples");
    }
    std::vector<float> stereo(count * 2);
    if (channels == 2) {
        std::copy(audio, end, stereo.begin());
    } else {
        for (size_t i = 0; i < count; ++i) stereo[2 * i] = stereo[2 * i + 1] = audio[i];
    }
    return mrt::resample_interleaved_stereo(std::move(stereo), static_cast<int>(sample_rate), mrt::codec_sample_rate);
}

mrt::StyleTokens checked_tokens(const int32_t *tokens, uint32_t count) {
    static_assert(mrt::style_levels == MRT_STYLE_LEVELS_V1);
    mrt::StyleTokens result;
    if (!tokens && !count) {
        result.fill(-1);
        return result;
    }
    if (!tokens || count != result.size()) throw std::invalid_argument("expected 12 style tokens");
    std::copy_n(tokens, result.size(), result.begin());
    if (!std::all_of(result.begin(), result.end(), [](int32_t code) { return code >= -1 && code < mrt::codebook_size; })) {
        throw std::invalid_argument("style token is out of range");
    }
    return result;
}

// Guidance from a caller's struct, or the recommended bins when it predates the fields.
template <typename T>
mrt::Guidance requested_guidance(const T & value) {
    if (!has(value, &T::role_guidance)) return {};
    return mrt::guidance_bins(value.style_guidance, value.audio_guidance, value.role_guidance);
}

bool valid_sampling(int32_t role, uint32_t top_k, float temperature) {
    return role >= MRT_ROLE_MASKED && role <= MRT_ROLE_ALL && top_k >= 1 && top_k <= mrt::codebook_size
        && std::isfinite(temperature) && temperature >= 0;
}

mrt::StyleTokens encode_prompts(mrt_context & context, const mrt_prompt_v1 * prompts,
                               uint32_t count, uint32_t stride, uint32_t seed) {
    mrt::StyleTokens result;
    result.fill(-1);
    if (!count) return result;
    if (!prompts || count > 4 || stride < MRT_PROMPT_V1_MIN_SIZE) {
        throw std::invalid_argument("expected up to four size-tagged text prompts");
    }
#ifdef MRT_HAS_MUSICCOCA
    if (context.musiccoca_directory.empty()) throw Unavailable("text prompts need a MusicCoCa resource directory");
    std::vector<mrt::StyleEmbedding> embeddings;
    std::vector<float> weights;
    for (uint32_t i = 0; i < count; ++i) {
        const auto *raw = reinterpret_cast<const unsigned char *>(prompts) + size_t(i) * stride;
        mrt_prompt_v1 prompt{};
        std::memcpy(&prompt, raw, MRT_PROMPT_V1_MIN_SIZE);
        if (prompt.size < MRT_PROMPT_V1_MIN_SIZE || prompt.size > stride ||
            !prompt.text || !*prompt.text || !std::isfinite(prompt.weight) || prompt.weight < 0) {
            throw std::invalid_argument("invalid style prompt");
        }
        if (prompt.weight == 0) continue;
        embeddings.push_back(context.embed(prompt.text, seed));
        weights.push_back(prompt.weight);
    }
    return embeddings.empty() ? result : context.musiccoca->blend(embeddings, weights);
#else
    (void) context;
    (void) seed;
    throw Unavailable("this MRT runtime was built without native MusicCoCa");
#endif
}

mrt::StyleTokens style_tokens(mrt_context & context, const mrt_render_request_v1 & request) {
    if (!request.style_token_count) {
        return encode_prompts(context, request.prompts, request.prompt_count, request.prompt_stride, request.seed);
    }
    if (request.prompt_count) throw std::invalid_argument("expected 12 style tokens without text prompts");
    return checked_tokens(request.style_tokens, request.style_token_count);
}

mrt_status_v1 MRT_CALL render(mrt_context * context, const mrt_render_request_v1 * request,
                              mrt_render_result_v1 * output, mrt_error_v1 * error) {
    return boundary(error, [&] {
        if (!context || !request || request->size < MRT_RENDER_REQUEST_V1_MIN_SIZE || !output ||
            output->size < MRT_RENDER_RESULT_V1_MIN_SIZE || output->audio ||
            !valid_sampling(request->role, request->top_k, request->temperature)) {
            throw std::invalid_argument("invalid offline render request or result buffer");
        }
        const auto guidance = requested_guidance(*request);
        auto settings = context->settings;
        settings.sampling = {request->temperature, static_cast<int>(request->top_k), request->seed};
        settings.priming = {request->bpm, request->prime_bars, request->beats_per_bar};
        mrt::validate_priming(settings.priming);
        const auto cancel = [&] {
            if (request->should_cancel && request->should_cancel(request->callback_user)) throw Cancelled{};
        };
        cancel();
        auto stereo = input_pcm(request->audio, request->input_frames, request->input_channels,
                                request->input_sample_rate);
        settings.priming.bars = mrt::complete_prime_bars(static_cast<size_t>(request->input_frames),
                                                        request->input_sample_rate, settings.priming);
        const auto tokens = style_tokens(*context, *request);
        const auto condition = mrt::accompaniment_condition(request->role, tokens, guidance);
        const auto rendered = mrt::render_offline(settings, std::move(stereo), condition,
            [&](mrt::RenderStage stage, size_t completed, size_t total) {
                if (request->progress) request->progress(request->callback_user, static_cast<uint32_t>(stage), completed, total);
                cancel();
            });
        auto copied = std::make_unique<float[]>(rendered.stereo.size());
        std::copy(rendered.stereo.begin(), rendered.stereo.end(), copied.get());
        output->audio = copied.release();
        output->frames = rendered.stereo.size() / 2;
        output->primed_frames = rendered.primed_samples_per_channel;
        output->sample_rate = mrt::codec_sample_rate;
        output->channels = 2;
    });
}

const mrt_api_v1 api{
    sizeof(mrt_api_v1), MRT_ABI_VERSION_1, version, error_init, config_init, prompt_init, request_init,
    result_init, context_create, context_destroy, render, result_free
};

static_assert(mrt::codec_sample_rate == MRT_STREAM_SAMPLE_RATE_V1);
static_assert(mrt::PCMFrame{}.size() == MRT_STREAM_CHANNELS_V1 * MRT_STREAM_BLOCK_FRAMES_V1);
static_assert(mrt::max_stream_lead == MRT_STREAM_LEAD_V1);

void MRT_CALL stream_config_init(mrt_stream_config_v1 * config) {
    mrt_stream_config_v1 defaults{};
    defaults.role = MRT_ROLE_ALL;
    defaults.temperature = 1;
    defaults.top_k = 30;
    std::fill_n(defaults.style_tokens, MRT_STYLE_LEVELS_V1, -1);
    defaults.style_guidance = default_style_guidance;
    defaults.audio_guidance = default_audio_guidance;
    defaults.role_guidance = default_role_guidance;
    initialize(config, MRT_STREAM_CONFIG_V1_MIN_SIZE, defaults);
}

void MRT_CALL stream_controls_init(mrt_stream_controls_v1 * controls) {
    mrt_stream_controls_v1 defaults{};
    defaults.temperature = 1;
    defaults.top_k = 30;
    defaults.style_guidance = default_style_guidance;
    defaults.audio_guidance = default_audio_guidance;
    defaults.role_guidance = default_role_guidance;
    initialize(controls, MRT_STREAM_CONTROLS_V1_MIN_SIZE, defaults);
}

mrt_status_v1 MRT_CALL stream_create(const mrt_context * context, const mrt_stream_config_v1 * config,
                                     mrt_stream ** out, mrt_error_v1 * error) {
    if (out) *out = nullptr;
    return boundary(error, [&] {
        if (!out || !context || !config || config->size < MRT_STREAM_CONFIG_V1_MIN_SIZE ||
            !valid_sampling(config->role, config->top_k, config->temperature)) {
            throw std::invalid_argument("invalid streaming configuration");
        }
        const auto tokens = checked_tokens(config->style_tokens, MRT_STYLE_LEVELS_V1);
        auto settings = context->settings;
        settings.sampling = {config->temperature, static_cast<int>(config->top_k), config->seed};
        mrt::default_codec_precision(settings.backend);
        const mrt::StreamControls initial{tokens, requested_guidance(*config), config->temperature,
                                          static_cast<int>(config->top_k)};
        auto stream = std::make_unique<mrt_stream>(settings, config->role, initial);
        stream->timeline.warm_up();
        *out = stream.release();
    });
}

void MRT_CALL stream_destroy(mrt_stream * stream) { delete stream; }

mrt_status_v1 MRT_CALL stream_encode_style(mrt_context * context, const mrt_prompt_v1 * prompts,
                                            uint32_t count, uint32_t stride, uint32_t seed,
                                            int32_t * tokens, uint32_t token_count, mrt_error_v1 * error) {
    return boundary(error, [&] {
        if (!context || !tokens || token_count != MRT_STYLE_LEVELS_V1) {
            throw std::invalid_argument("expected a context and 12 output style tokens");
        }
        const auto encoded = encode_prompts(*context, prompts, count, stride, seed);
        std::copy(encoded.begin(), encoded.end(), tokens);
    });
}

void check_stream(const mrt_stream * stream) {
    if (!stream) throw std::invalid_argument("missing streaming context");
    if (stream->failed) throw std::runtime_error("stream processing failed; start a new stream");
}

mrt_status_v1 MRT_CALL stream_set_style(mrt_stream * stream, const int32_t * tokens, uint32_t count, mrt_error_v1 * error) {
    return boundary(error, [&] {
        check_stream(stream);
        stream->controls.style = checked_tokens(tokens, count);
    });
}

mrt_status_v1 MRT_CALL stream_set_controls(mrt_stream * stream, const mrt_stream_controls_v1 * controls,
                                           mrt_error_v1 * error) {
    return boundary(error, [&] {
        check_stream(stream);
        if (!controls || controls->size < MRT_STREAM_CONTROLS_V1_MIN_SIZE ||
            !valid_sampling(MRT_ROLE_ALL, controls->top_k, controls->temperature)) {
            throw std::invalid_argument("invalid stream controls");
        }
        const auto guidance = mrt::guidance_bins(controls->style_guidance, controls->audio_guidance,
                                                 controls->role_guidance);
        stream->controls.guidance = guidance;
        stream->controls.temperature = controls->temperature;
        stream->controls.top_k = static_cast<int>(controls->top_k);
    });
}

mrt_status_v1 MRT_CALL stream_reply(mrt_stream * stream, float * audio, uint32_t frames, mrt_error_v1 * error) {
    return boundary(error, [&] {
        check_stream(stream);
        if (!audio || frames != MRT_STREAM_BLOCK_FRAMES_V1 || stream->advance_pending) {
            throw std::invalid_argument("expected a reply buffer in reply-then-advance order");
        }
        const auto block = stream->timeline.reply();
        std::copy(block.begin(), block.end(), audio);
        stream->advance_pending = true;
    });
}

mrt_status_v1 MRT_CALL stream_advance(mrt_stream * stream, const float * audio, uint32_t frames,
                                      mrt_stream_timing_v1 * timing, mrt_error_v1 * error) {
    return boundary(error, [&] {
        check_stream(stream);
        if (!audio || frames != MRT_STREAM_BLOCK_FRAMES_V1 || !stream->advance_pending ||
            (timing && timing->size < MRT_STREAM_TIMING_V1_MIN_SIZE)) {
            throw std::invalid_argument("expected an input buffer in reply-then-advance order");
        }
        mrt::PCMFrame block;
        if (!std::all_of(audio, audio + block.size(), [](float sample) { return std::isfinite(sample); })) {
            throw std::invalid_argument("streaming input contains non-finite samples");
        }
        std::copy_n(audio, block.size(), block.begin());
        mrt::StreamTiming measured{};
        // An engine error may leave a partially advanced stream. Only resume on success.
        stream->failed = true;
        stream->timeline.advance(block, timing ? &measured : nullptr);
        stream->failed = false;
        stream->advance_pending = false;
        if (timing) {
            timing->encode_us = measured[0];
            timing->generate_us = measured[1];
            timing->decode_us = measured[2];
        }
    });
}

const mrt_stream_api_v1 stream_api{
    sizeof(mrt_stream_api_v1), MRT_STREAM_ABI_VERSION_1, stream_config_init, stream_create, stream_destroy,
    stream_encode_style, stream_set_style, stream_reply, stream_advance, stream_controls_init, stream_set_controls
};

static_assert(mrt::note_count == MRT_NOTE_COUNT_V1);
static_assert(mrt::note_free == MRT_NOTE_FREE && mrt::note_off == MRT_NOTE_OFF && mrt::note_sustained == MRT_NOTE_SUSTAINED &&
              mrt::note_onset == MRT_NOTE_ONSET && mrt::note_held == MRT_NOTE_HELD);

void MRT_CALL generation_controls_init(mrt_generation_controls_v1 * controls) {
    const mrt::GenerationControls source;
    mrt_generation_controls_v1 defaults{};
    defaults.temperature = source.temperature;
    defaults.top_k = static_cast<uint32_t>(source.top_k);
    defaults.drums = source.drums;
    defaults.style_guidance = source.style_guidance;
    defaults.note_guidance = source.note_guidance;
    defaults.drum_guidance = source.drum_guidance;
    initialize(controls, MRT_GENERATION_CONTROLS_V1_MIN_SIZE, defaults);
}

void MRT_CALL generation_context_init(mrt_generation_context_v1 * context) {
    mrt_generation_context_v1 defaults{};
    defaults.channels = 2;
    defaults.sample_rate = mrt::codec_sample_rate;
    initialize(context, MRT_GENERATION_CONTEXT_V1_MIN_SIZE, defaults);
}

// The style and notes stay as they were.
void apply_controls(mrt::GenerationControls & target, const mrt_generation_controls_v1 & source) {
    if (source.size < MRT_GENERATION_CONTROLS_V1_MIN_SIZE || !valid_sampling(MRT_ROLE_ALL, source.top_k, source.temperature)) {
        throw std::invalid_argument("invalid generation controls");
    }
    auto next = target;
    next.temperature = source.temperature;
    next.top_k = static_cast<int>(source.top_k);
    next.drums = source.drums;
    next.style_guidance = source.style_guidance;
    next.note_guidance = source.note_guidance;
    next.drum_guidance = source.drum_guidance;
    mrt::generation_condition(next);  // Checks drums and the guidance ranges.
    target = next;
}

void apply_notes(mrt::GenerationControls & target, const int32_t * notes, uint32_t count) {
    if (!notes && !count) {
        target.notes = mrt::free_notes();
        return;
    }
    if (!notes || count != MRT_NOTE_COUNT_V1) throw std::invalid_argument("expected 128 note states");
    auto next = target;
    std::copy_n(notes, count, next.notes.begin());
    mrt::generation_condition(next);
    target = next;
}

void check_generator(const mrt_generator * generator) {
    if (!generator) throw std::invalid_argument("missing generator");
    if (generator->failed) throw std::runtime_error("generation failed; create a new generator");
}

mrt_status_v1 MRT_CALL generator_create(const mrt_context * context, const mrt_generation_controls_v1 * controls,
                                        uint32_t seed, mrt_generator ** out, mrt_error_v1 * error) {
    if (out) *out = nullptr;
    return boundary(error, [&] {
        if (!out || !context) throw std::invalid_argument("expected a context and somewhere to put the generator");
        mrt::GenerationControls initial;
        if (controls) apply_controls(initial, *controls);
        auto settings = context->settings;
        settings.sampling = {initial.temperature, initial.top_k, seed};
        mrt::default_codec_precision(settings.backend);
        auto generator = std::make_unique<mrt_generator>(settings, initial);
        // Fill the model's window once, so the steady graphs exist before playback.
        constexpr int warm_up_blocks = 48;
        mrt::PCMFrame discarded;
        generator->engine.start(initial);
        for (int i = 0; i < warm_up_blocks; ++i) generator->engine.next(initial, discarded);
        *out = generator.release();
    });
}

void MRT_CALL generator_destroy(mrt_generator * generator) { delete generator; }

mrt_status_v1 MRT_CALL generator_set_style(mrt_generator * generator, const int32_t * tokens, uint32_t count,
                                           mrt_error_v1 * error) {
    return boundary(error, [&] {
        check_generator(generator);
        generator->controls.style = checked_tokens(tokens, count);
    });
}

mrt_status_v1 MRT_CALL generator_set_controls(mrt_generator * generator, const mrt_generation_controls_v1 * controls,
                                              mrt_error_v1 * error) {
    return boundary(error, [&] {
        check_generator(generator);
        if (!controls) throw std::invalid_argument("invalid generation controls");
        apply_controls(generator->controls, *controls);
    });
}

mrt_status_v1 MRT_CALL generator_start(mrt_generator * generator, const mrt_generation_context_v1 * context,
                                       const int32_t * notes, uint32_t note_count, mrt_error_v1 * error) {
    return boundary(error, [&] {
        check_generator(generator);
        std::vector<float> stereo;
        if (context) {
            if (context->size < MRT_GENERATION_CONTEXT_V1_MIN_SIZE) throw std::invalid_argument("invalid generation context");
            stereo = input_pcm(context->audio, context->frames, context->channels, context->sample_rate);
        }
        apply_notes(generator->controls, notes, note_count);
        generator->failed = true;
        generator->engine.start(generator->controls, std::move(stereo));
        generator->failed = false;
        generator->started = true;
    });
}

mrt_status_v1 MRT_CALL generator_next(mrt_generator * generator, const int32_t * notes, uint32_t note_count,
                                      float * audio, uint32_t frames, mrt_stream_timing_v1 * timing, mrt_error_v1 * error) {
    return boundary(error, [&] {
        check_generator(generator);
        if (!generator->started) throw std::invalid_argument("start the generator first");
        if (!audio || frames != MRT_STREAM_BLOCK_FRAMES_V1 || (timing && timing->size < MRT_STREAM_TIMING_V1_MIN_SIZE)) {
            throw std::invalid_argument("expected a buffer for one block");
        }
        apply_notes(generator->controls, notes, note_count);
        mrt::PCMFrame block;
        mrt::StreamTiming measured{};
        generator->failed = true;
        generator->engine.next(generator->controls, block, timing ? &measured : nullptr);
        generator->failed = false;
        std::copy(block.begin(), block.end(), audio);
        if (timing) {
            timing->encode_us = measured[0];
            timing->generate_us = measured[1];
            timing->decode_us = measured[2];
        }
    });
}

const mrt_generation_api_v1 generation_api{
    sizeof(mrt_generation_api_v1), MRT_GENERATION_ABI_VERSION_1, generation_controls_init, generation_context_init,
    generator_create, generator_destroy, generator_set_style, generator_set_controls, generator_start, generator_next
};

}  // namespace

const mrt_api_v1 * MRT_CALL mrt_get_api(uint32_t abi_version) {
    return abi_version == MRT_ABI_VERSION_1 ? &api : nullptr;
}

const mrt_stream_api_v1 * MRT_CALL mrt_get_stream_api(uint32_t abi_version) {
    return abi_version == MRT_STREAM_ABI_VERSION_1 ? &stream_api : nullptr;
}

const mrt_generation_api_v1 * MRT_CALL mrt_get_generation_api(uint32_t abi_version) {
    return abi_version == MRT_GENERATION_ABI_VERSION_1 ? &generation_api : nullptr;
}
