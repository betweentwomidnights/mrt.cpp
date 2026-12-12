#ifndef MRT_C_API_V1_H
#define MRT_C_API_V1_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
# define MRT_CALL __cdecl
# if defined(MRT_RUNTIME_EXPORTS)
#  define MRT_API __declspec(dllexport)
# else
#  define MRT_API __declspec(dllimport)
# endif
#else
# define MRT_CALL
# define MRT_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MRT_ABI_VERSION_1 1u
#define MRT_STYLE_LEVELS_V1 12u

typedef struct mrt_context mrt_context;
typedef int32_t mrt_status_v1;
enum {
    MRT_OK = 0,
    MRT_INVALID_ARGUMENT = 1,
    MRT_UNAVAILABLE = 2,
    MRT_CANCELLED = 3,
    MRT_ERROR = 4
};
enum {
    MRT_ROLE_MASKED = -1, MRT_ROLE_BASS, MRT_ROLE_DRUMS, MRT_ROLE_OTHER, MRT_ROLE_BASS_DRUMS,
    MRT_ROLE_BASS_OTHER, MRT_ROLE_DRUMS_OTHER, MRT_ROLE_ALL
};
enum { MRT_RENDER_ENCODING = 0, MRT_RENDER_GENERATION = 1, MRT_RENDER_DECODING = 2 };

typedef void (MRT_CALL *mrt_progress_fn_v1)(void *, uint32_t stage, uint64_t completed, uint64_t total);
typedef int32_t (MRT_CALL *mrt_cancel_fn_v1)(void *);

typedef struct {
    uint32_t size;
    mrt_status_v1 status;
    char message[384];
} mrt_error_v1;

typedef struct {
    uint32_t size;
    const char *model_path;
    const char *codec_path;
    const char *musiccoca_directory;
    const char *backend;
    uint32_t threads;
} mrt_context_config_v1;

typedef struct {
    uint32_t size;
    const char *text;
    float weight;
} mrt_prompt_v1;

typedef struct {
    uint32_t size;
    const float *audio;
    uint64_t input_frames;
    uint32_t input_channels;
    uint32_t input_sample_rate;
    int32_t role;
    uint32_t seed;
    float temperature;
    uint32_t top_k;
    double bpm;
    uint32_t prime_bars;
    uint32_t beats_per_bar;
    const mrt_prompt_v1 *prompts;
    uint32_t prompt_count;
    uint32_t prompt_stride;
    const int32_t *style_tokens;
    uint32_t style_token_count;
    mrt_progress_fn_v1 progress;
    mrt_cancel_fn_v1 should_cancel;
    void *callback_user;
} mrt_render_request_v1;

typedef struct {
    uint32_t size;
    const float *audio;
    uint64_t frames;
    uint64_t primed_frames;
    uint32_t sample_rate;
    uint32_t channels;
} mrt_render_result_v1;

/* Frozen V1 prefixes, excluding trailing padding. Callers set size before init. */
#define MRT_ERROR_V1_MIN_SIZE (offsetof(mrt_error_v1, message) + sizeof(((mrt_error_v1 *)0)->message))
#define MRT_CONTEXT_CONFIG_V1_MIN_SIZE (offsetof(mrt_context_config_v1, threads) + sizeof(uint32_t))
#define MRT_PROMPT_V1_MIN_SIZE (offsetof(mrt_prompt_v1, weight) + sizeof(float))
#define MRT_RENDER_REQUEST_V1_MIN_SIZE (offsetof(mrt_render_request_v1, callback_user) + sizeof(void *))
#define MRT_RENDER_RESULT_V1_MIN_SIZE (offsetof(mrt_render_result_v1, channels) + sizeof(uint32_t))

typedef struct {
    uint32_t size;
    uint32_t abi_version;
    const char *(MRT_CALL *runtime_version)(void);
    void (MRT_CALL *error_init)(mrt_error_v1 *);
    void (MRT_CALL *context_config_init)(mrt_context_config_v1 *);
    void (MRT_CALL *prompt_init)(mrt_prompt_v1 *);
    void (MRT_CALL *render_request_init)(mrt_render_request_v1 *);
    void (MRT_CALL *render_result_init)(mrt_render_result_v1 *);
    mrt_status_v1 (MRT_CALL *context_create)(const mrt_context_config_v1 *, mrt_context **, mrt_error_v1 *);
    void (MRT_CALL *context_destroy)(mrt_context *);
    mrt_status_v1 (MRT_CALL *render)(mrt_context *, const mrt_render_request_v1 *, mrt_render_result_v1 *, mrt_error_v1 *);
    void (MRT_CALL *render_result_free)(mrt_render_result_v1 *);
} mrt_api_v1;

MRT_API const mrt_api_v1 *MRT_CALL mrt_get_api(uint32_t abi_version);

#ifdef __cplusplus
}
#endif
#endif
