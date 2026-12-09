#include "model.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace mrt {
namespace {

constexpr int frame_width = 3072;
constexpr int depth_width = 1024;
constexpr int head_width = 128;
constexpr int frame_layers = 10;
constexpr int depth_layers = 6;
constexpr int frame_window = 51;  // Current frame plus 50 past frames.
constexpr float temporal_dropout_rate = 0.999f;
constexpr float temporal_dropout_alpha = 0.9f;
constexpr int reserved = 6;
constexpr int conditioning_offset = reserved + 1;
constexpr int output_vocab = reserved + output_levels * codebook_size;
constexpr float norm_epsilon = 1e-6f;

template <typename T, void (*Free)(T *)>
using Handle = std::unique_ptr<T, decltype(Free)>;
using Context = Handle<ggml_context, ggml_free>;
using Backend = Handle<ggml_backend, ggml_backend_free>;
using Buffer = Handle<ggml_backend_buffer, ggml_backend_buffer_free>;
using Allocator = Handle<ggml_gallocr, ggml_gallocr_free>;
using Tensor = ggml_tensor;

Backend open_backend(const std::string & name, int threads) {
    ggml_backend_load_all();
    const char * device_name = name == "cpu" ? "CPU" : "CUDA0";
    Backend backend(ggml_backend_init_by_name(device_name, nullptr), ggml_backend_free);
    if (!backend) {
        throw std::runtime_error("GGML backend unavailable: " + name);
    }
    if (name == "cpu") {
        auto * device = ggml_backend_get_device(backend.get());
        auto * registry = ggml_backend_dev_backend_reg(device);
        auto fn = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(registry, "ggml_backend_set_n_threads"));
        if (fn) {
            fn(backend.get(), threads);
        }
    }
    return backend;
}

struct Cache {
    Tensor * key;
    Tensor * value;
};

struct Graph {
    Context ctx;
    ggml_cgraph * graph;

    explicit Graph(std::vector<uint8_t> & arena)
        : ctx(ggml_init({arena.size(), arena.data(), true}), ggml_free),
          graph(ggml_new_graph_custom(ctx.get(), 4096, false)) {}

    Tensor * input(int count, ggml_type type = GGML_TYPE_I32) {
        auto * tensor = ggml_new_tensor_1d(ctx.get(), type, count);
        ggml_set_input(tensor);
        return tensor;
    }

    void append(Tensor * tensor) {
        ggml_build_forward_expand(graph, tensor);
    }
};

std::array<int32_t, style_levels> style_rows(const Conditioning & condition) {
    std::array<int32_t, style_levels> result{};
    for (int i = 0; i < style_levels; ++i) {
        result[i] = i * (codebook_size + conditioning_offset)
                  + conditioning_offset + condition[i];
    }
    return result;
}

std::array<int32_t, audio_levels + 4> input_rows(const Conditioning & condition) {
    constexpr int channels = audio_levels + 4;
    constexpr int widths[channels] = {
        1031, 1031, 1031, 1031, 1031, 1031, 1031, 1031, 14, 32, 27, 32,
    };
    std::array<int32_t, channels> result{};
    int offset = 0;
    for (int i = 0; i < channels; ++i) {
        const int reserved_rows = i <= audio_levels ? conditioning_offset : reserved;
        result[i] = offset + reserved_rows + condition[style_levels + i];
        offset += widths[i];
    }
    return result;
}

}  // namespace

struct Model::Impl {
    Backend backend;
    Context weights{nullptr, ggml_free};
    Buffer weight_buffer{nullptr, ggml_backend_buffer_free};
    Context state{nullptr, ggml_free};
    Buffer state_buffer{nullptr, ggml_backend_buffer_free};
    Allocator allocator;
    std::vector<uint8_t> graph_arena;
    std::array<Cache, frame_layers> encoder_cache{};
    std::array<Cache, frame_layers> temporal_cache{};
    std::array<Cache, frame_layers> cross_cache{};
    std::array<Cache, depth_layers> depth_cache{};
    Tensor * temporal_hidden;
    int32_t frame = 0;
    int level = output_levels;
    Tokens last{};
    int32_t depth_input = 0;
    bool logits_ready = false;

    Impl(const std::string & path, const std::string & device, int threads)
        : backend(open_backend(device, threads)),
          allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())),
                    ggml_gallocr_free),
          graph_arena(4096 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false)) {
        load(path);
        constexpr int tensors = (frame_layers * 3 + depth_layers) * 2 + 1;
        state.reset(ggml_init({tensors * ggml_tensor_overhead(), nullptr, true}));
        auto allocate_cache = [&](auto & caches, int width, int window) {
            for (auto & cache : caches) {
                cache.key = ggml_new_tensor_2d(state.get(), GGML_TYPE_F32, width, window);
                cache.value = ggml_new_tensor_2d(state.get(), GGML_TYPE_F32, width, window);
            }
        };
        allocate_cache(encoder_cache, frame_width, frame_window);
        allocate_cache(temporal_cache, frame_width, frame_window);
        allocate_cache(cross_cache, frame_width, frame_window);
        allocate_cache(depth_cache, depth_width, output_levels);
        temporal_hidden = ggml_new_tensor_1d(state.get(), GGML_TYPE_F32, frame_width);
        state_buffer.reset(ggml_backend_alloc_ctx_tensors(state.get(), backend.get()));
        if (!state_buffer) {
            throw std::runtime_error("could not allocate the KV caches");
        }
    }

    void load(const std::string & path) {
        ggml_context * tensor_context = nullptr;
        Handle<gguf_context, gguf_free> file(
            gguf_init_from_file(path.c_str(), {true, &tensor_context}), gguf_free);
        weights.reset(tensor_context);
        if (!file) {
            throw std::runtime_error("could not read GGUF: " + path);
        }
        const auto arch = gguf_find_key(file.get(), "general.architecture");
        const auto version = gguf_find_key(file.get(), "mrt3.layout_version");
        if (arch < 0 || gguf_get_kv_type(file.get(), arch) != GGUF_TYPE_STRING
            || std::string(gguf_get_val_str(file.get(), arch)) != "mrt3"
            || version < 0 || gguf_get_kv_type(file.get(), version) != GGUF_TYPE_UINT32
            || gguf_get_val_u32(file.get(), version) != 1
            || gguf_get_n_tensors(file.get()) != 413) {
            throw std::runtime_error("expected an MRT3 base GGUF with tensor layout version 1");
        }
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        if (!input) {
            throw std::runtime_error("could not open GGUF tensor data");
        }
        auto bound = input.tellg();
        if (bound < 0) {
            throw std::runtime_error("could not determine GGUF size");
        }
        auto length = static_cast<uint64_t>(bound);
        const auto data_offset = gguf_get_data_offset(file.get());
        for (int64_t i = 0; i < gguf_get_n_tensors(file.get()); ++i) {
            auto offset = gguf_get_tensor_offset(file.get(), i);
            auto size = gguf_get_tensor_size(file.get(), i);
            if (gguf_get_tensor_type(file.get(), i) != GGML_TYPE_F32
                || data_offset > length || offset > length - data_offset
                || size > length - data_offset - offset) {
                throw std::runtime_error("invalid or truncated F32 GGUF tensor data");
            }
        }

        weight_buffer.reset(ggml_backend_alloc_ctx_tensors(weights.get(), backend.get()));
        if (!weight_buffer) {
            throw std::runtime_error("could not allocate MRT3 weights");
        }
        ggml_backend_buffer_set_usage(weight_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<char> bytes(8 * 1024 * 1024);
        for (int64_t i = 0; i < gguf_get_n_tensors(file.get()); ++i) {
            auto * tensor = ggml_get_tensor(weights.get(), gguf_get_tensor_name(file.get(), i));
            input.seekg(static_cast<std::streamoff>(data_offset + gguf_get_tensor_offset(file.get(), i)));
            const auto size = ggml_nbytes(tensor);
            for (size_t offset = 0; offset < size;) {
                const size_t count = std::min(bytes.size(), size - offset);
                if (!input.read(bytes.data(), static_cast<std::streamsize>(count))) {
                    throw std::runtime_error("failed to read weight " + std::string(tensor->name));
                }
                ggml_backend_tensor_set(tensor, bytes.data(), offset, count);
                offset += count;
            }
        }
    }

    Tensor * weight(const std::string & name, int width, int rows = 1) {
        auto * tensor = ggml_get_tensor(weights.get(), name.c_str());
        if (!tensor || tensor->ne[0] != width || tensor->ne[1] != rows ||
            tensor->ne[2] != 1 || tensor->ne[3] != 1) {
            throw std::runtime_error("missing or incompatible tensor: " + name);
        }
        return tensor;
    }

    Tensor * affine(ggml_context * ctx, Tensor * x, const std::string & name,
                    int out_width, bool bias = false) {
        auto * y = ggml_mul_mat(ctx, weight(name + ".weight", x->ne[0], out_width), x);
        return bias ? ggml_add(ctx, y, weight(name + ".bias", out_width)) : y;
    }

    Tensor * rms(ggml_context * ctx, Tensor * x, const std::string & name) {
        return ggml_mul(ctx, ggml_rms_norm(ctx, x, norm_epsilon),
                        weight(name + ".weight", x->ne[0]));
    }

    Tensor * layer_norm(ggml_context * ctx, Tensor * x, const std::string & name) {
        const auto width = x->ne[0];
        auto * scaled = ggml_mul(ctx, ggml_norm(ctx, x, norm_epsilon),
                                 weight(name + ".weight", width));
        return ggml_add(ctx, scaled, weight(name + ".bias", width));
    }

    Tensor * sum_embeddings(ggml_context * ctx, Tensor * embeddings) {
        auto * transposed = ggml_cont(ctx, ggml_transpose(ctx, embeddings));
        return ggml_reshape_1d(ctx, ggml_sum_rows(ctx, transposed), embeddings->ne[0]);
    }

    Tensor * rope(ggml_context * ctx, Tensor * x, Tensor * position, int heads) {
        x = ggml_reshape_3d(ctx, x, head_width, heads, 1);
        x = ggml_rope_ext(ctx, x, position, nullptr, head_width, GGML_ROPE_TYPE_NEOX,
                         0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        return ggml_reshape_1d(ctx, x, head_width * heads);
    }

    Tensor * attention(Graph & g, Tensor * x, Tensor * source, Tensor * position,
                       Cache & cache, int step, const std::string & name, bool sinks,
                       Tensor * distance_weights = nullptr) {
        auto * ctx = g.ctx.get();
        const int width = x->ne[0];
        const int heads = width / head_width;
        auto * normalized = rms(ctx, x, name + ".pre_norm");
        auto * kv_input = source ? source : normalized;
        auto * q = rope(ctx, affine(ctx, normalized, name + ".q", width), position, heads);
        auto * k = rope(ctx, affine(ctx, kv_input, name + ".k", width), position, heads);
        auto * v = affine(ctx, kv_input, name + ".v", width);

        // Slot order after wrap does not affect attention. Each key already
        // carries its absolute position and retains the matching value slot.
        const int slot = step % cache.key->ne[1];
        const int count = std::min<int64_t>(static_cast<int64_t>(step) + 1, cache.key->ne[1]);
        auto store_and_read = [&](Tensor * entries, Tensor * row) {
            auto * dst = ggml_view_1d(ctx, entries, width, slot * entries->nb[1]);
            g.append(ggml_cpy(ctx, row, dst));
            auto * history = ggml_view_2d(ctx, entries, width, count, entries->nb[1], 0);
            return ggml_reshape_3d(ctx, history, head_width, heads, count);
        };
        k = ggml_permute(ctx, store_and_read(cache.key, k), 0, 2, 1, 3);
        v = ggml_cont(ctx, ggml_permute(ctx, store_and_read(cache.value, v), 1, 2, 0, 3));
        q = ggml_permute(ctx, ggml_reshape_3d(ctx, q, head_width, heads, 1), 0, 2, 1, 3);
        auto * scores = ggml_mul_mat(ctx, k, q);
        auto * probs = ggml_soft_max_ext(ctx, scores, nullptr, 1.0f / std::sqrt(head_width), 0.0f);
        if (sinks) {
            ggml_soft_max_add_sinks(probs, weight(name + ".sinks", heads));
        }
        if (distance_weights) {
            // The released eval path weights temporal self-attention after
            // softmax and leaves the resulting probabilities unnormalized.
            probs = ggml_mul(ctx, probs, distance_weights);
        }
        auto * mix = ggml_reshape_1d(ctx, ggml_mul_mat(ctx, v, probs), width);
        auto * projected = affine(ctx, mix, name + ".o", width);
        return ggml_add(ctx, x, rms(ctx, projected, name + ".post_norm"));
    }

    Tensor * feed_forward(ggml_context * ctx, Tensor * x, int hidden, const std::string & name) {
        auto * y = affine(ctx, rms(ctx, x, name + ".pre_norm"), name + ".up", hidden, true);
        // Match JAX's tanh GELU in F32, including on the GGML CPU backend.
        auto * cubic = ggml_mul(ctx, ggml_sqr(ctx, y), y);
        auto * argument = ggml_scale(ctx, ggml_add(ctx, y, ggml_scale(ctx, cubic, 0.044715f)),
                                     0.7978845608f);
        auto * gate = ggml_scale_bias(ctx, ggml_tanh(ctx, argument), 0.5f, 0.5f);
        y = affine(ctx, ggml_mul(ctx, y, gate), name + ".down", x->ne[0], true);
        return ggml_add(ctx, x, rms(ctx, y, name + ".post_norm"));
    }

    void allocate(Graph & g) {
        if (!ggml_gallocr_alloc_graph(allocator.get(), g.graph)) {
            throw std::runtime_error("could not allocate the GGML graph");
        }
    }

    void compute(Graph & g) {
        const auto status = ggml_backend_graph_compute(backend.get(), g.graph);
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error(std::string("GGML graph failed: ") + ggml_status_to_string(status));
        }
    }

    void begin_frame(const Conditioning & condition) {
        if (level != output_levels || frame == std::numeric_limits<int32_t>::max()) {
            throw std::logic_error("could not advance MRT3 frame");
        }
        Graph g(graph_arena);
        auto * ctx = g.ctx.get();
        auto * position = g.input(1);
        auto * style_ids = g.input(style_levels);
        auto * input_ids = g.input(audio_levels + 4);
        auto * previous = g.input(output_levels);
        const int history = std::min(frame + 1, frame_window);
        auto * distance_weights = g.input(history, GGML_TYPE_F32);

        auto * style = ggml_get_rows(ctx, weight("style_embd.weight", 768, 12372), style_ids);
        style = affine(ctx, sum_embeddings(ctx, style), "style_proj", frame_width);
        auto * input = ggml_get_rows(ctx, weight("input_embd.weight", frame_width, 8448), input_ids);
        input = ggml_scale(ctx, sum_embeddings(ctx, input), 1.0f / (audio_levels + 4));
        auto * encoded = ggml_scale(ctx, ggml_add(ctx, style, input), 0.5f);
        for (int i = 0; i < frame_layers; ++i) {
            const auto name = "encoder.blk." + std::to_string(i);
            encoded = attention(g, encoded, nullptr, position, encoder_cache[i], frame, name + ".self", true);
            encoded = feed_forward(ctx, encoded, 8192, name + ".ffn");
        }
        encoded = layer_norm(ctx, encoded, "encoder.norm");

        auto * embedded = ggml_get_rows(ctx, weight("output_embd.weight", frame_width, output_vocab), previous);
        auto * temporal = ggml_scale(ctx, sum_embeddings(ctx, embedded), std::sqrt(frame_width) / output_levels);
        for (int i = 0; i < frame_layers; ++i) {
            const auto name = "temporal.blk." + std::to_string(i);
            temporal = attention(g, temporal, nullptr, position, temporal_cache[i], frame,
                                 name + ".self", true, distance_weights);
            temporal = attention(g, temporal, encoded, position, cross_cache[i], frame, name + ".cross", true);
            temporal = feed_forward(ctx, temporal, 8192, name + ".ffn");
        }
        g.append(ggml_cpy(ctx, temporal, temporal_hidden));
        allocate(g);
        const auto style_indices = style_rows(condition);
        const auto input_indices = input_rows(condition);
        ggml_backend_tensor_set(position, &frame, 0, sizeof(frame));
        ggml_backend_tensor_set(style_ids, style_indices.data(), 0, sizeof(style_indices));
        ggml_backend_tensor_set(input_ids, input_indices.data(), 0, sizeof(input_indices));
        ggml_backend_tensor_set(previous, last.data(), 0, sizeof(last));
        std::array<float, frame_window> keep{};
        for (int slot = 0; slot < history; ++slot) {
            const int age = (frame % frame_window - slot + frame_window) % frame_window;
            const float decay = std::pow(temporal_dropout_alpha, static_cast<float>(age));
            keep[slot] = 1.0f - std::max(0.0f, temporal_dropout_rate - decay);
        }
        ggml_backend_tensor_set(distance_weights, keep.data(), 0, history * sizeof(float));
        compute(g);
        level = 0;
    }

    Logits depth_logits() {
        if (level == output_levels || logits_ready) {
            throw std::logic_error("depth_logits requires a frame and an unused level");
        }
        Graph g(graph_arena);
        auto * ctx = g.ctx.get();
        auto * position = g.input(1);
        Tensor * token = nullptr;
        auto * x = temporal_hidden;
        if (level > 0) {
            token = g.input(1);
            x = ggml_get_rows(ctx, weight("output_embd.weight", frame_width, output_vocab), token);
            x = ggml_scale(ctx, x, std::sqrt(frame_width));
        }
        x = affine(ctx, x, "depth.input_proj", depth_width);
        for (int i = 0; i < depth_layers; ++i) {
            const auto name = "depth.blk." + std::to_string(i);
            x = attention(g, x, nullptr, position, depth_cache[i], level, name + ".self", false);
            x = feed_forward(ctx, x, 4096, name + ".ffn");
        }
        x = layer_norm(ctx, x, "depth.norm");
        auto * matrix = weight("depth.logits.weight", depth_width, output_vocab);
        auto * bias = weight("depth.logits.bias", output_vocab);
        const size_t first_row = reserved + level * codebook_size;
        matrix = ggml_view_2d(ctx, matrix, depth_width, codebook_size, matrix->nb[1], first_row * matrix->nb[1]);
        bias = ggml_view_1d(ctx, bias, codebook_size, first_row * bias->nb[0]);
        auto * logits = ggml_add(ctx, ggml_mul_mat(ctx, matrix, x), bias);
        ggml_set_output(logits);
        g.append(logits);
        allocate(g);
        const int32_t position_value = level;
        ggml_backend_tensor_set(position, &position_value, 0, sizeof(position_value));
        if (token) {
            ggml_backend_tensor_set(token, &depth_input, 0, sizeof(depth_input));
        }
        compute(g);

        Logits result{};
        ggml_backend_tensor_get(logits, result.data(), 0, sizeof(result));
        for (auto & logit : result) {
            logit = 30.0f * std::tanh(logit / 30.0f);
        }
        logits_ready = true;
        return result;
    }

    void accept_token(int32_t token) {
        if (!logits_ready || token < 0 || token >= codebook_size) {
            throw std::logic_error("accept_token requires fresh logits and a valid codebook index");
        }
        depth_input = reserved + level * codebook_size + token;
        last[level++] = depth_input;
        if (level == output_levels) {
            ++frame;
        }
        logits_ready = false;
    }
};

Model::Model(const std::string & path, const std::string & backend, int threads)
    : impl_(std::make_unique<Impl>(path, backend, threads)) {}
Model::~Model() = default;
void Model::begin_frame(const Conditioning & condition) { impl_->begin_frame(condition); }
Logits Model::depth_logits() { return impl_->depth_logits(); }
void Model::accept_token(int32_t token) { impl_->accept_token(token); }

}  // namespace mrt
