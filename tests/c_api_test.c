#include "mrt/c_api_v1.h"

#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

static int32_t MRT_CALL cancel(void *user) {
    return *(int *)user;
}

int main(void) {
    const mrt_api_v1 *api = mrt_get_api(MRT_ABI_VERSION_1);
    CHECK(api && api->size >= sizeof(*api) && api->abi_version == MRT_ABI_VERSION_1);
    CHECK(!mrt_get_api(0) && !mrt_get_api(2) && *api->runtime_version());

    const mrt_stream_api_v1 *stream_api = mrt_get_stream_api(MRT_STREAM_ABI_VERSION_1);
    CHECK(stream_api && stream_api->size >= sizeof(*stream_api) && stream_api->abi_version == MRT_STREAM_ABI_VERSION_1);
    CHECK(!mrt_get_stream_api(0) && !mrt_get_stream_api(2));
    struct { mrt_stream_config_v1 config; unsigned padding; } future_stream = {0};
    future_stream.config.size = sizeof(future_stream);
    future_stream.padding = 0x12345678;
    stream_api->config_init(&future_stream.config);
    CHECK(future_stream.config.size == sizeof(future_stream) && future_stream.padding == 0x12345678);
    CHECK(future_stream.config.role == MRT_ROLE_ALL && future_stream.config.seed == 0);
    CHECK(future_stream.config.top_k == 30 && future_stream.config.temperature == 1);
    for (unsigned i = 0; i < MRT_STYLE_LEVELS_V1; ++i) CHECK(future_stream.config.style_tokens[i] == -1);
    CHECK(future_stream.config.style_guidance == 1.4f && future_stream.config.audio_guidance == 0.6f &&
          future_stream.config.role_guidance == 3.6f);
    CHECK(stream_api->controls_init && stream_api->set_controls);
    struct { mrt_stream_controls_v1 controls; unsigned padding; } future_controls = {0};
    future_controls.controls.size = sizeof(future_controls);
    future_controls.padding = 0x12345678;
    stream_api->controls_init(&future_controls.controls);
    CHECK(future_controls.padding == 0x12345678 && future_controls.controls.top_k == 30 &&
          future_controls.controls.temperature == 1 && future_controls.controls.role_guidance == 3.6f);

    struct { mrt_render_request_v1 request; unsigned padding; } future = {0};
    future.request.size = sizeof(future);
    future.padding = 0x12345678;
    api->render_request_init(&future.request);
    CHECK(future.request.size == sizeof(future) && future.padding == 0x12345678);
    CHECK(future.request.prime_bars == 0 && future.request.beats_per_bar == 4 && future.request.role == MRT_ROLE_ALL);
    CHECK(future.request.style_guidance == 1.4f && future.request.audio_guidance == 0.6f &&
          future.request.role_guidance == 3.6f);

    /* A caller built before the guidance fields: init leaves the bytes past its size alone. */
    mrt_render_request_v1 earlier;
    memset(&earlier, 0x5a, sizeof(earlier));
    earlier.size = (uint32_t) MRT_RENDER_REQUEST_V1_MIN_SIZE;
    api->render_request_init(&earlier);
    CHECK(earlier.top_k == 30 && earlier.size == MRT_RENDER_REQUEST_V1_MIN_SIZE);
    {
        unsigned char tail[sizeof(earlier) - MRT_RENDER_REQUEST_V1_MIN_SIZE];
        memset(tail, 0x5a, sizeof(tail));
        CHECK(!memcmp((unsigned char *)&earlier + MRT_RENDER_REQUEST_V1_MIN_SIZE, tail, sizeof(tail)));
    }

    mrt_context_config_v1 config = { (uint32_t) MRT_CONTEXT_CONFIG_V1_MIN_SIZE };
    mrt_render_result_v1 result = { (uint32_t) MRT_RENDER_RESULT_V1_MIN_SIZE };
    mrt_error_v1 error = { (uint32_t) MRT_ERROR_V1_MIN_SIZE };
    mrt_context *context = NULL;
    api->context_config_init(&config);
    api->render_result_init(&result);
    api->error_init(&error);
    CHECK(api->context_create(&config, &context, &error) == MRT_INVALID_ARGUMENT && !context);
    config.model_path = "not-loaded.gguf";
    config.codec_path = "not-loaded-codec.gguf";
    config.backend = "CUDA-1";
    CHECK(api->context_create(&config, &context, &error) == MRT_INVALID_ARGUMENT && !context);
    config.backend = "Vulkan1";
    CHECK(api->context_create(&config, &context, &error) == MRT_OK && context);

    mrt_stream *stream = NULL;
    future_stream.config.style_tokens[0] = 1024;
    CHECK(stream_api->create(context, &future_stream.config, &stream, &error) == MRT_INVALID_ARGUMENT && !stream);
    CHECK(strstr(error.message, "style token"));
    int32_t tokens[MRT_STYLE_LEVELS_V1] = {17};
    CHECK(stream_api->encode_style(context, NULL, 0, 0, 0, tokens, 1, &error) == MRT_INVALID_ARGUMENT);
    CHECK(tokens[0] == 17);
    CHECK(stream_api->encode_style(context, NULL, 0, 0, 0, tokens, MRT_STYLE_LEVELS_V1, &error) == MRT_OK);
    for (unsigned i = 0; i < MRT_STYLE_LEVELS_V1; ++i) CHECK(tokens[i] == -1);
    stream_api->destroy(NULL);
    CHECK(stream_api->set_controls(NULL, &future_controls.controls, &error) == MRT_INVALID_ARGUMENT);
    future_stream.config.style_tokens[0] = -1;
    future_stream.config.style_guidance = 5;
    CHECK(stream_api->create(context, &future_stream.config, &stream, &error) == MRT_INVALID_ARGUMENT && !stream);
    CHECK(strstr(error.message, "style guidance"));

    const mrt_generation_api_v1 *generation = mrt_get_generation_api(MRT_GENERATION_ABI_VERSION_1);
    CHECK(generation && generation->size >= sizeof(*generation) && generation->abi_version == MRT_GENERATION_ABI_VERSION_1);
    CHECK(!mrt_get_generation_api(0) && !mrt_get_generation_api(2));
    struct { mrt_generation_controls_v1 controls; unsigned padding; } future_generation = {0};
    future_generation.controls.size = sizeof(future_generation);
    future_generation.padding = 0x12345678;
    generation->controls_init(&future_generation.controls);
    CHECK(future_generation.controls.size == sizeof(future_generation) && future_generation.padding == 0x12345678);
    CHECK(future_generation.controls.temperature == 1.3f && future_generation.controls.top_k == 40 &&
          future_generation.controls.drums == MRT_DRUMS_AUTO && future_generation.controls.style_guidance == 3 &&
          future_generation.controls.note_guidance == 1 && future_generation.controls.drum_guidance == 1);
    mrt_generation_context_v1 audio_context = {sizeof(audio_context)};
    generation->context_init(&audio_context);
    CHECK(!audio_context.audio && audio_context.channels == 2 && audio_context.sample_rate == 48000);
    /* Bad controls are refused before anything loads. */
    mrt_generator *generator = NULL;
    future_generation.controls.note_guidance = 8;
    CHECK(generation->create(context, &future_generation.controls, 0, &generator, &error) == MRT_INVALID_ARGUMENT && !generator);
    CHECK(strstr(error.message, "note guidance"));
    future_generation.controls.note_guidance = 5;
    future_generation.controls.drums = 2;
    CHECK(generation->create(context, &future_generation.controls, 0, &generator, &error) == MRT_INVALID_ARGUMENT && !generator);
    CHECK(strstr(error.message, "drums"));
    CHECK(generation->create(NULL, NULL, 0, &generator, &error) == MRT_INVALID_ARGUMENT && !generator);
    CHECK(generation->start(NULL, NULL, NULL, 0, &error) == MRT_INVALID_ARGUMENT);
    CHECK(generation->next(NULL, NULL, 0, NULL, 0, NULL, &error) == MRT_INVALID_ARGUMENT);
    CHECK(generation->set_style(NULL, NULL, 0, &error) == MRT_INVALID_ARGUMENT);
    CHECK(generation->set_controls(NULL, NULL, &error) == MRT_INVALID_ARGUMENT);
    generation->destroy(NULL);

    mrt_render_request_v1 *request = &future.request;
    request->audio_guidance = 2.5f;
    CHECK(api->render(context, request, &result, &error) == MRT_INVALID_ARGUMENT);
    CHECK(strstr(error.message, "audio guidance") && !result.audio);
    request->audio_guidance = 0.6f;
    request->prime_bars = 2;
    CHECK(api->render(context, request, &result, &error) == MRT_INVALID_ARGUMENT);
    CHECK(strstr(error.message, "priming") && !result.audio);
    request->bpm = 84;
    int done = 1;
    request->should_cancel = cancel;
    request->callback_user = &done;
    CHECK(api->render(context, request, &result, &error) == MRT_CANCELLED && !result.audio);
    api->render_result_free(&result);
    api->render_result_free(&result);
    api->context_destroy(context);
    return 0;
}
