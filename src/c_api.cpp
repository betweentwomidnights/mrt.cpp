#include "mrt/c_api_v1.h"

#include "musiccoca.h"
#include "offline.h"
#include "spectrostream.h"
#include "wav.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

struct mrt_context {
    mrt::OfflineRender settings;
    std::string musiccoca_directory;
#ifdef MRT_HAS_MUSICCOCA
    std::unique_ptr<mrt::MusicCoCa> musiccoca;
#endif
};

namespace {

struct Cancelled {};
struct Unavailable : std::runtime_error { using std::runtime_error::runtime_error; };

template <typename T>
void initialize(T * value, size_t prefix, T defaults = {}) {
    if (!value || value->size < prefix) return;
    defaults.size = value->size;
    std::memcpy(value, &defaults, prefix);
}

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
        return set_error(error, MRT_ERROR, "unexpected render error");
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
        if (context->settings.backend != "cpu" && context->settings.backend != "cuda" && context->settings.backend != "vulkan") {
            throw std::invalid_argument("backend must be cpu, cuda or vulkan");
        }
        if (config->musiccoca_directory) context->musiccoca_directory = config->musiccoca_directory;
        *out = context.release();
    });
}

void MRT_CALL context_destroy(mrt_context * context) { delete context; }

std::vector<float> input_pcm(const mrt_render_request_v1 & request) {
    const auto input_size = request.input_frames;
    if (!request.audio || !input_size || input_size > std::vector<float>().max_size() / 2 ||
        input_size > uint64_t(std::numeric_limits<int64_t>::max()) / mrt::codec_sample_rate ||
        (request.input_channels != 1 && request.input_channels != 2) ||
        request.input_sample_rate < 1000 || request.input_sample_rate > 384000) {
        throw std::invalid_argument("expected finite interleaved mono or stereo PCM at a supported sample rate");
    }
    const auto count = static_cast<size_t>(input_size);
    const auto end = request.audio + count * request.input_channels;
    if (!std::all_of(request.audio, end, [](float sample) { return std::isfinite(sample); })) {
        throw std::invalid_argument("input audio contains non-finite samples");
    }
    std::vector<float> stereo(count * 2);
    if (request.input_channels == 2) {
        std::copy(request.audio, end, stereo.begin());
    } else {
        for (size_t i = 0; i < count; ++i) stereo[2 * i] = stereo[2 * i + 1] = request.audio[i];
    }
    return mrt::resample_interleaved_stereo(std::move(stereo), static_cast<int>(request.input_sample_rate),
                                           mrt::codec_sample_rate);
}

mrt::StyleTokens style_tokens(mrt_context & context, const mrt_render_request_v1 & request) {
    static_assert(mrt::style_levels == MRT_STYLE_LEVELS_V1);
    mrt::StyleTokens result;
    result.fill(-1);
    if (request.style_token_count) {
        if (request.prompt_count || !request.style_tokens || request.style_token_count != MRT_STYLE_LEVELS_V1) {
            throw std::invalid_argument("expected 12 style tokens without text prompts");
        }
        std::copy_n(request.style_tokens, result.size(), result.begin());
        if (!std::all_of(result.begin(), result.end(), [](int code) { return code >= -1 && code < mrt::codebook_size; })) {
            throw std::invalid_argument("style token is out of range");
        }
        return result;
    }
    if (!request.prompt_count) return result;
    if (!request.prompts || request.prompt_count > 4 || request.prompt_stride < MRT_PROMPT_V1_MIN_SIZE) {
        throw std::invalid_argument("expected up to four size-tagged text prompts");
    }
#ifdef MRT_HAS_MUSICCOCA
    if (context.musiccoca_directory.empty()) throw Unavailable("text prompts need a MusicCoCa resource directory");
    std::vector<mrt::StyleEmbedding> embeddings;
    std::vector<float> weights;
    for (uint32_t i = 0; i < request.prompt_count; ++i) {
        const auto *raw = reinterpret_cast<const unsigned char *>(request.prompts) + size_t(i) * request.prompt_stride;
        mrt_prompt_v1 prompt{};
        std::memcpy(&prompt, raw, MRT_PROMPT_V1_MIN_SIZE);
        if (prompt.size < MRT_PROMPT_V1_MIN_SIZE || prompt.size > request.prompt_stride ||
            !prompt.text || !*prompt.text || !std::isfinite(prompt.weight) || prompt.weight < 0) {
            throw std::invalid_argument("invalid style prompt");
        }
        if (prompt.weight == 0) continue;
        if (!context.musiccoca) context.musiccoca = std::make_unique<mrt::MusicCoCa>(context.musiccoca_directory);
        embeddings.push_back(context.musiccoca->embed_text(prompt.text, request.seed));
        weights.push_back(prompt.weight);
    }
    return embeddings.empty() ? result : context.musiccoca->blend(embeddings, weights);
#else
    (void) context;
    throw Unavailable("this MRT runtime was built without native MusicCoCa");
#endif
}

mrt_status_v1 MRT_CALL render(mrt_context * context, const mrt_render_request_v1 * request,
                              mrt_render_result_v1 * output, mrt_error_v1 * error) {
    return boundary(error, [&] {
        if (!context || !request || request->size < MRT_RENDER_REQUEST_V1_MIN_SIZE || !output ||
            output->size < MRT_RENDER_RESULT_V1_MIN_SIZE || output->audio ||
            request->role < MRT_ROLE_MASKED || request->role > MRT_ROLE_ALL ||
            request->top_k < 1 || request->top_k > mrt::codebook_size ||
            !std::isfinite(request->temperature) || request->temperature < 0) {
            throw std::invalid_argument("invalid offline render request or result buffer");
        }
        auto settings = context->settings;
        settings.sampling = {request->temperature, static_cast<int>(request->top_k), request->seed};
        settings.priming = {request->bpm, request->prime_bars, request->beats_per_bar};
        mrt::validate_priming(settings.priming);
        const auto cancel = [&] {
            if (request->should_cancel && request->should_cancel(request->callback_user)) throw Cancelled{};
        };
        cancel();
        auto stereo = input_pcm(*request);
        const auto tokens = style_tokens(*context, *request);
        mrt::Conditioning condition{};
        std::copy(tokens.begin(), tokens.end(), condition.begin());
        constexpr auto role = mrt::style_levels + mrt::audio_levels;
        condition[role] = request->role;
        condition[role + 1] = 12;
        condition[role + 2] = 6;
        condition[role + 3] = 23;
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

}  // namespace

const mrt_api_v1 * MRT_CALL mrt_get_api(uint32_t abi_version) {
    return abi_version == MRT_ABI_VERSION_1 ? &api : nullptr;
}
