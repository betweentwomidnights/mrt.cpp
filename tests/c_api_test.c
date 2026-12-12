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

    struct { mrt_render_request_v1 request; unsigned padding; } future = {0};
    future.request.size = sizeof(future);
    future.padding = 0x12345678;
    api->render_request_init(&future.request);
    CHECK(future.request.size == sizeof(future) && future.padding == 0x12345678);
    CHECK(future.request.prime_bars == 0 && future.request.beats_per_bar == 4 && future.request.role == MRT_ROLE_ALL);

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

    mrt_render_request_v1 *request = &future.request;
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
