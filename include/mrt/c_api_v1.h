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
    /* Added in runtime 0.2.0. Guidance strengths, rounded to the model's nearest
       step. render_request_init sets the recommended 1.4, 0.6 and 3.6. */
    float style_guidance; /* how firmly to follow the prompts: -1 to 4, steps of 0.2 */
    float audio_guidance; /* how closely to follow the input audio: 0 to 2, steps of 0.1 */
    float role_guidance;  /* how strictly to keep to the role: -1 to 4, steps of 0.2 */
} mrt_render_request_v1;

typedef struct {
    uint32_t size;
    const float *audio;
    uint64_t frames;
    uint64_t primed_frames;
    uint32_t sample_rate;
    uint32_t channels;
} mrt_render_result_v1;

/* Frozen V1 prefixes, excluding trailing padding. Callers set size before init.
   Fields after a prefix are optional: the runtime reads them only when size covers
   them, and init fills them only when size covers them. */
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

/* The streaming table is resolved independently of the offline table above. */
#define MRT_STREAM_ABI_VERSION_1 1u
#define MRT_STREAM_SAMPLE_RATE_V1 48000u
#define MRT_STREAM_CHANNELS_V1 2u
#define MRT_STREAM_BLOCK_FRAMES_V1 1920u
#define MRT_STREAM_LEAD_V1 5u

typedef struct mrt_stream mrt_stream;

typedef struct {
    uint32_t size;
    int32_t role;
    uint32_t seed;
    float temperature;
    uint32_t top_k;
    int32_t style_tokens[MRT_STYLE_LEVELS_V1];
    /* Added in runtime 0.2.0, with the ranges of mrt_render_request_v1. */
    float style_guidance;
    float audio_guidance;
    float role_guidance;
} mrt_stream_config_v1;

/* Added in runtime 0.2.0. What a running stream may change. */
typedef struct {
    uint32_t size;
    float temperature;
    uint32_t top_k;
    float style_guidance;
    float audio_guidance;
    float role_guidance;
} mrt_stream_controls_v1;

typedef struct {
    uint32_t size;
    uint32_t encode_us;
    uint32_t generate_us;
    uint32_t decode_us;
} mrt_stream_timing_v1;

#define MRT_STREAM_CONFIG_V1_MIN_SIZE (offsetof(mrt_stream_config_v1, style_tokens) + MRT_STYLE_LEVELS_V1 * sizeof(int32_t))
#define MRT_STREAM_TIMING_V1_MIN_SIZE (offsetof(mrt_stream_timing_v1, decode_us) + sizeof(uint32_t))
#define MRT_STREAM_CONTROLS_V1_MIN_SIZE (offsetof(mrt_stream_controls_v1, role_guidance) + sizeof(float))

typedef struct {
    uint32_t size;
    uint32_t abi_version;
    void (MRT_CALL *config_init)(mrt_stream_config_v1 *);
    /* Off the audio callback. The context can be destroyed after creation. */
    mrt_status_v1 (MRT_CALL *create)(const mrt_context *, const mrt_stream_config_v1 *, mrt_stream **, mrt_error_v1 *);
    void (MRT_CALL *destroy)(mrt_stream *);
    /* Call on a worker owning its context. Slots at zero weight are ignored. */
    mrt_status_v1 (MRT_CALL *encode_style)(mrt_context *, const mrt_prompt_v1 *, uint32_t prompt_count,
                                         uint32_t prompt_stride, uint32_t seed, int32_t *tokens,
                                         uint32_t token_count, mrt_error_v1 *);
    /* Serialize stream calls. Pass NULL and zero to clear the current style. */
    mrt_status_v1 (MRT_CALL *set_style)(mrt_stream *, const int32_t *tokens, uint32_t token_count, mrt_error_v1 *);
    /* Take one reply before advancing the input for that tick. Both buffers
       contain exactly MRT_STREAM_BLOCK_FRAMES_V1 interleaved stereo frames. */
    mrt_status_v1 (MRT_CALL *reply)(mrt_stream *, float *audio, uint32_t frames, mrt_error_v1 *);
    mrt_status_v1 (MRT_CALL *advance)(mrt_stream *, const float *audio, uint32_t frames,
                                    mrt_stream_timing_v1 *, mrt_error_v1 *);
    /* Added in runtime 0.2.0: check the table's size before calling these.
       Serialize set_controls with the other stream calls. The next advance uses
       the new controls. The seed and role stay as created. */
    void (MRT_CALL *controls_init)(mrt_stream_controls_v1 *);
    mrt_status_v1 (MRT_CALL *set_controls)(mrt_stream *, const mrt_stream_controls_v1 *, mrt_error_v1 *);
} mrt_stream_api_v1;

MRT_API const mrt_stream_api_v1 *MRT_CALL mrt_get_stream_api(uint32_t abi_version);

/* MRT2 generation, added after runtime 0.4.0. It makes music from a style, notes
   and drums, with no input to follow, so its context needs an MRT2 checkpoint.
   Styles are encoded with the streaming table's encode_style. Blocks have the
   streaming table's sample rate, channels and size. */
#define MRT_GENERATION_ABI_VERSION_1 1u
#define MRT_NOTE_COUNT_V1 128u

enum {
    MRT_NOTE_FREE = -1,     /* the model decides */
    MRT_NOTE_OFF = 0,
    MRT_NOTE_SUSTAINED = 1,
    MRT_NOTE_ONSET = 2,     /* struck in this block */
    MRT_NOTE_HELD = 3       /* sounding, and the model decides whether it is struck */
};
enum { MRT_DRUMS_AUTO = -1, MRT_DRUMS_OFF = 0, MRT_DRUMS_ON = 1 };

typedef struct mrt_generator mrt_generator;

typedef struct {
    uint32_t size;
    float temperature;    /* controls_init sets 1.3 */
    uint32_t top_k;       /* 40 */
    int32_t drums;        /* MRT_DRUMS_AUTO */
    float style_guidance; /* 3, from -1 to 7 in steps of 0.2 */
    float note_guidance;  /* 1, from -1 to 7 in steps of 0.2 */
    float drum_guidance;  /* 1, from -1 to 7 in steps of 1 */
} mrt_generation_controls_v1;

/* Audio to continue from: interleaved mono or stereo at any supported rate. The
   model remembers about the last 20 seconds. */
typedef struct {
    uint32_t size;
    const float *audio;
    uint64_t frames;
    uint32_t channels;
    uint32_t sample_rate;
} mrt_generation_context_v1;

#define MRT_GENERATION_CONTROLS_V1_MIN_SIZE (offsetof(mrt_generation_controls_v1, drum_guidance) + sizeof(float))
#define MRT_GENERATION_CONTEXT_V1_MIN_SIZE (offsetof(mrt_generation_context_v1, sample_rate) + sizeof(uint32_t))

typedef struct {
    uint32_t size;
    uint32_t abi_version;
    void (MRT_CALL *controls_init)(mrt_generation_controls_v1 *);
    void (MRT_CALL *context_init)(mrt_generation_context_v1 *);
    /* Off the audio callback: loads the weights and warms up the graphs. The
       mrt_context can be destroyed afterwards. NULL controls keep the defaults. */
    mrt_status_v1 (MRT_CALL *create)(const mrt_context *, const mrt_generation_controls_v1 *, uint32_t seed,
                                     mrt_generator **, mrt_error_v1 *);
    void (MRT_CALL *destroy)(mrt_generator *);
    /* Serialize the calls below. Pass NULL and zero to clear the current style. */
    mrt_status_v1 (MRT_CALL *set_style)(mrt_generator *, const int32_t *tokens, uint32_t token_count, mrt_error_v1 *);
    mrt_status_v1 (MRT_CALL *set_controls)(mrt_generator *, const mrt_generation_controls_v1 *, mrt_error_v1 *);
    /* Call before the first next, and again at any time to forget what came
       before. The context may be NULL. Notes are MRT_NOTE_COUNT_V1 states, or
       NULL and zero to leave every pitch to the model. */
    mrt_status_v1 (MRT_CALL *start)(mrt_generator *, const mrt_generation_context_v1 *,
                                    const int32_t *notes, uint32_t note_count, mrt_error_v1 *);
    /* Takes the next block's audio. The decoder is one block behind the model, so
       these notes, style and controls are heard in the block after. Audio leaves
       with headroom: a gain of 0.5 is already applied. */
    mrt_status_v1 (MRT_CALL *next)(mrt_generator *, const int32_t *notes, uint32_t note_count,
                                   float *audio, uint32_t frames, mrt_stream_timing_v1 *, mrt_error_v1 *);
} mrt_generation_api_v1;

MRT_API const mrt_generation_api_v1 *MRT_CALL mrt_get_generation_api(uint32_t abi_version);

#ifdef __cplusplus
}
#endif
#endif
