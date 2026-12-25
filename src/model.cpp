#include "model.h"

#include "runtime.h"
#include "profile.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace mrt {
namespace {

using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

constexpr int head_width = 128;
constexpr float temporal_dropout_rate = 0.999f;
constexpr float temporal_dropout_alpha = 0.9f;
constexpr int reserved = 6;
constexpr int conditioning_offset = reserved + 1;
constexpr int output_vocab = reserved + output_levels * codebook_size;
constexpr float norm_epsilon = 1e-6f;

// One conditioning input after the style codes, as rows of the input embedding.
struct Channel {
    int rows;
    int offset;  // The row of value 0. The row before it masks the channel, if it can be masked.
};

struct Architecture {
    std::string name;
    int tensors;
    int condition_width;
    int encoder_layers;
    int width, hidden, temporal_layers;
    int depth_width, depth_hidden, depth_layers;
    int window;  // Frames attended, including the current one.
    // MRT3 rotates queries and keys, gives each head a sink logit, and fades
    // the temporal decoder's own past. MRT2 has no positions, and each head
    // attends one learned key and value beside the window.
    bool rotary;
    std::vector<Channel> channels;
    int input_rows;

    int sink_rows() const { return rotary ? 0 : 1; }
    size_t condition_size() const { return style_levels + channels.size(); }
};

Architecture read_architecture(const std::string & path) {
    const auto name = gguf_string(path, "general.architecture");
    if (name == "mrt3") {
        std::vector<Channel> channels(audio_levels, {codebook_size + conditioning_offset, conditioning_offset});
        channels.insert(channels.end(), {{14, conditioning_offset}, {32, reserved}, {27, reserved}, {32, reserved}});
        return {name, 413, 3072, 10, 3072, 8192, 10, 1024, 4096, 6, 51, true, std::move(channels), 8448};
    }
    if (name == "mrt2") {
        // 128 pitches, drums, then style, note and drum guidance.
        std::vector<Channel> channels(128, {11, conditioning_offset});
        channels.insert(channels.end(), {{9, conditioning_offset}, {47, reserved}, {47, reserved}, {15, reserved}});
        const auto size = gguf_string(path, "mrt2.size");
        if (size == "base") {
            return {name, 523, 1024, 0, 3072, 8192, 20, 1024, 4096, 6, 26, false, std::move(channels), 1536};
        }
        if (size == "small") {
            return {name, 299, 256, 0, 1024, 4096, 12, 768, 3072, 2, 42, false, std::move(channels), 1536};
        }
    }
    throw std::runtime_error("expected an MRT2 or MRT3 transformer GGUF: " + path);
}

struct Cache {
    Tensor * key;
    Tensor * value;
};

struct DepthGraph {
    static constexpr size_t nodes = 1024;
    std::vector<uint8_t> arena = graph_arena(nodes);
    Allocator allocator;
    Graph graph{arena, nodes};
    Tensor * position = nullptr;
    Tensor * token = nullptr;
    Tensor * logits = nullptr;

    explicit DepthGraph(ggml_backend_t backend) : allocator(graph_allocator(backend)) {}
};

std::array<int32_t, style_levels> style_rows(const int32_t * condition) {
    std::array<int32_t, style_levels> result{};
    for (int i = 0; i < style_levels; ++i) {
        result[i] = i * (codebook_size + conditioning_offset)
                  + conditioning_offset + condition[i];
    }
    return result;
}

std::vector<int32_t> input_rows(const Architecture & arch, const int32_t * condition) {
    std::vector<int32_t> result;
    result.reserve(arch.channels.size());
    int first = 0;
    for (const auto & channel : arch.channels) {
        result.push_back(first + channel.offset + condition[style_levels + result.size()]);
        first += channel.rows;
    }
    return result;
}

void check_condition(const Architecture & arch, const int32_t * condition, size_t count) {
    if (count != arch.condition_size()) {
        throw std::invalid_argument("this " + arch.name + " checkpoint takes " + std::to_string(arch.condition_size())
                                    + " conditioning values per frame, not " + std::to_string(count));
    }
    for (size_t i = 0; i < count; ++i) {
        const Channel channel = i < style_levels ? Channel{codebook_size + conditioning_offset, conditioning_offset}
                                                 : arch.channels[i - style_levels];
        const int min = channel.offset == conditioning_offset ? -1 : 0;
        if (condition[i] < min || condition[i] >= channel.rows - channel.offset) {
            throw std::invalid_argument("conditioning value " + std::to_string(i + 1) + " is out of range");
        }
    }
}

}  // namespace

struct FrameInputs {
    Tensor * position = nullptr;
    Tensor * slot = nullptr;
    Tensor * previous = nullptr;
    Tensor * distance_weights = nullptr;
    Tensor * style_ids = nullptr;
    Tensor * input_ids = nullptr;
};

// Once the window is full, the frame graph has the same shape every frame.
// Building it once keeps every node address stable, which lets CUDA replay a
// captured graph instead of launching each kernel and saves a rebuild per
// frame. It lives in the shared allocator's buffer, so nothing else may
// allocate there while it is cached.
struct FrameGraph {
    std::vector<uint8_t> arena = graph_arena();
    Graph graph{arena};
    FrameInputs inputs;
};

struct Model::Impl {
    Architecture arch;
    Backend backend;
    Weights weights;
    Context state{nullptr, ggml_free};
    Buffer state_buffer{nullptr, ggml_backend_buffer_free};
    Allocator allocator;
    std::vector<uint8_t> arena = graph_arena();
    std::vector<Cache> encoder_cache;
    std::vector<Cache> temporal_cache;
    std::vector<Cache> cross_cache;
    std::vector<Cache> depth_cache;
    std::array<std::unique_ptr<DepthGraph>, output_levels> depth_graphs;
    std::unique_ptr<FrameGraph> steady_frame;
    // The cache row each depth level writes. Separate tensors keep every index
    // aligned, which Vulkan needs to fuse the key rotation with its write.
    std::array<Tensor *, output_levels> depth_slots{};
    // Each depth level's position, stored once instead of uploaded per step.
    std::array<Tensor *, output_levels> depth_positions{};
    Tensor * temporal_hidden;
    Tensor * encoder_hidden;
    int32_t frame = 0;
    int level = output_levels;
    Tokens last{};
    int32_t depth_input = 0;
    bool logits_ready = false;
    bool cpu = false;

    Impl(const std::string & path, const std::string & device, int threads)
        : arch(read_architecture(path)),
          backend(open_backend(device, threads)),
          weights(backend.get(), path, arch.name, arch.tensors, true),
          allocator(graph_allocator(backend.get())) {
        cpu = ggml_backend_dev_type(ggml_backend_get_device(backend.get())) == GGML_BACKEND_DEVICE_TYPE_CPU;
        const int tensors = (arch.encoder_layers + arch.temporal_layers * 2 + arch.depth_layers) * 2
                          + 2 + 2 * output_levels;
        state.reset(ggml_init({tensors * ggml_tensor_overhead(), nullptr, true}));
        auto allocate_cache = [&](auto & caches, int layers, int width, int rows) {
            caches.resize(layers);
            for (auto & cache : caches) {
                cache.key = ggml_new_tensor_2d(state.get(), GGML_TYPE_F32, width, rows);
                cache.value = ggml_new_tensor_2d(state.get(), GGML_TYPE_F32, width, rows);
            }
        };
        const int rows = arch.sink_rows() + arch.window;
        allocate_cache(encoder_cache, arch.encoder_layers, arch.condition_width, rows);
        allocate_cache(temporal_cache, arch.temporal_layers, arch.width, rows);
        allocate_cache(cross_cache, arch.temporal_layers, arch.width, rows);
        allocate_cache(depth_cache, arch.depth_layers, arch.depth_width, output_levels);
        temporal_hidden = ggml_new_tensor_1d(state.get(), GGML_TYPE_F32, arch.width);
        encoder_hidden = ggml_new_tensor_1d(state.get(), GGML_TYPE_F32, arch.condition_width);
        for (auto & slot : depth_slots) slot = ggml_new_tensor_1d(state.get(), GGML_TYPE_I64, 1);
        for (auto & position : depth_positions) position = ggml_new_tensor_1d(state.get(), GGML_TYPE_I32, 1);
        state_buffer.reset(ggml_backend_alloc_ctx_tensors(state.get(), backend.get()));
        if (!state_buffer) {
            throw std::runtime_error("could not allocate the KV caches");
        }
        for (int32_t i = 0; i < output_levels; ++i) {
            const int64_t slot = i;
            ggml_backend_tensor_set(depth_slots[i], &slot, 0, sizeof(slot));
            ggml_backend_tensor_set(depth_positions[i], &i, 0, sizeof(i));
        }
        if (arch.sink_rows()) {
            for (int i = 0; i < arch.temporal_layers; ++i) {
                const auto name = "temporal.blk." + std::to_string(i);
                store_sink(temporal_cache[i], name + ".self");
                store_sink(cross_cache[i], name + ".cross");
            }
        }
    }

    // A learned sink is one more key and value that never leaves the window,
    // so it keeps the first cache row and attention needs no extra step.
    void store_sink(Cache & cache, const std::string & name) {
        std::vector<float> row(arch.width);
        const size_t size = row.size() * sizeof(float);
        ggml_backend_tensor_get(weight(name + ".sink_k", arch.width), row.data(), 0, size);
        ggml_backend_tensor_set(cache.key, row.data(), 0, size);
        ggml_backend_tensor_get(weight(name + ".sink_v", arch.width), row.data(), 0, size);
        ggml_backend_tensor_set(cache.value, row.data(), 0, size);
    }

    Tensor * weight(const std::string & name, int width, int rows = 1, bool reduced_precision = false) {
        auto * tensor = weights.find(name);
        if (!tensor || tensor->ne[0] != width || tensor->ne[1] != rows ||
            tensor->ne[2] != 1 || tensor->ne[3] != 1 ||
            (!reduced_precision && tensor->type != GGML_TYPE_F32)) {
            throw std::runtime_error("missing or incompatible tensor: " + name);
        }
        return tensor;
    }

    Tensor * affine(ggml_context * ctx, Tensor * x, const std::string & name,
                    int out_width, bool bias = false) {
        auto * y = ggml_mul_mat(ctx, weight(name + ".weight", x->ne[0], out_width, true), x);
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
        if (!arch.rotary) return x;
        return ggml_rope_ext(ctx, x, position, nullptr, head_width, GGML_ROPE_TYPE_NEOX,
                             0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    }

    // slot: I64 [1], the cache row this step writes. count: rows attended,
    // from the first.
    Tensor * attention(Graph & g, Tensor * x, Tensor * source, Tensor * position,
                       Cache & cache, Tensor * slot, int count, const std::string & name, bool sinks,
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
        // carries its absolute position, if the model has positions, and
        // retains the matching value slot.
        // A flat view between ROPE and SET_ROWS lets CUDA fuse the key write.
        auto store_and_read = [&](Tensor * entries, Tensor * row) {
            row = ggml_view_2d(ctx, row, width, 1, width * ggml_element_size(row), 0);
            auto * stored = ggml_set_rows(ctx, entries, row, slot);
            g.append(stored);
            auto * history = ggml_view_2d(ctx, stored, width, count, entries->nb[1], 0);
            return ggml_reshape_3d(ctx, history, head_width, heads, count);
        };
        k = ggml_permute(ctx, store_and_read(cache.key, k), 0, 2, 1, 3);
        v = ggml_cont(ctx, ggml_permute(ctx, store_and_read(cache.value, v), 1, 2, 0, 3));
        q = ggml_permute(ctx, q, 0, 2, 1, 3);
        auto * scores = ggml_mul_mat(ctx, k, q);
        auto * probs = ggml_soft_max_ext(ctx, scores, nullptr, 1.0f / std::sqrt(head_width), 0.0f);
        if (sinks && !arch.sink_rows()) {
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
        if (cpu) {
            // GGML's CPU GELU uses an FP16 table. Match JAX's tanh GELU in F32.
            auto * cubic = ggml_mul(ctx, ggml_sqr(ctx, y), y);
            auto * argument = ggml_scale(ctx, ggml_add(ctx, y, ggml_scale(ctx, cubic, 0.044715f)),
                                         0.7978845608f);
            y = ggml_mul(ctx, y, ggml_scale_bias(ctx, ggml_tanh(ctx, argument), 0.5f, 0.5f));
        } else {
            // GPU backends evaluate the same tanh GELU in F32 as one kernel.
            y = ggml_gelu(ctx, y);
        }
        y = affine(ctx, y, name + ".down", x->ne[0], true);
        return ggml_add(ctx, x, rms(ctx, y, name + ".post_norm"));
    }

    Tensor * encode_conditioning(Graph & g, Tensor * position, Tensor * slot, int count,
                                 Tensor * style_ids, Tensor * input_ids) {
        auto * ctx = g.ctx.get();
        auto * style = ggml_get_rows(ctx, weight("style_embd.weight", 768, 12372), style_ids);
        style = affine(ctx, sum_embeddings(ctx, style), "style_proj", arch.condition_width);
        auto * input = ggml_get_rows(ctx, weight("input_embd.weight", arch.condition_width, arch.input_rows), input_ids);
        input = ggml_scale(ctx, sum_embeddings(ctx, input), 1.0f / arch.channels.size());
        auto * encoded = ggml_scale(ctx, ggml_add(ctx, style, input), 0.5f);
        for (int i = 0; i < arch.encoder_layers; ++i) {
            const auto name = "encoder.blk." + std::to_string(i);
            encoded = attention(g, encoded, nullptr, position, encoder_cache[i], slot, count, name + ".self", true);
            encoded = feed_forward(ctx, encoded, arch.hidden, name + ".ffn");
        }
        return layer_norm(ctx, encoded, "encoder.norm");
    }

    void decode_temporal(Graph & g, Tensor * encoded, Tensor * position, Tensor * slot, int count,
                         Tensor * previous, Tensor * distance_weights) {
        auto * ctx = g.ctx.get();
        auto * embedded = ggml_get_rows(ctx, weight("output_embd.weight", arch.width, output_vocab), previous);
        auto * temporal = ggml_scale(ctx, sum_embeddings(ctx, embedded), std::sqrt(arch.width) / output_levels);
        for (int i = 0; i < arch.temporal_layers; ++i) {
            const auto name = "temporal.blk." + std::to_string(i);
            temporal = attention(g, temporal, nullptr, position, temporal_cache[i], slot, count,
                                 name + ".self", true, distance_weights);
            temporal = attention(g, temporal, encoded, position, cross_cache[i], slot, count,
                                 name + ".cross", true);
            temporal = feed_forward(ctx, temporal, arch.hidden, name + ".ffn");
        }
        g.append(ggml_cpy(ctx, temporal, temporal_hidden));
    }

    void set_conditioning(Tensor * style_ids, Tensor * input_ids, const int32_t * condition) {
        const auto style_indices = style_rows(condition);
        const auto input_indices = input_rows(arch, condition);
        ggml_backend_tensor_set(style_ids, style_indices.data(), 0, sizeof(style_indices));
        ggml_backend_tensor_set(input_ids, input_indices.data(), 0, ggml_nbytes(input_ids));
    }

    FrameInputs build_frame(Graph & g, bool split, int history) {
        FrameInputs in;
        const int rows = arch.sink_rows() + history;
        in.position = g.input(1);
        in.slot = g.input(1, GGML_TYPE_I64);
        in.previous = g.input(output_levels);
        if (arch.rotary) in.distance_weights = g.input(history, GGML_TYPE_F32);
        auto * encoded = encoder_hidden;
        if (!split) {
            in.style_ids = g.input(style_levels);
            in.input_ids = g.input(arch.channels.size());
            encoded = encode_conditioning(g, in.position, in.slot, rows, in.style_ids, in.input_ids);
        }
        decode_temporal(g, encoded, in.position, in.slot, rows, in.previous, in.distance_weights);
        return in;
    }

    void begin_frame(const int32_t * condition, size_t count, FrameTiming * timing, bool split) {
        if (level != output_levels || frame == std::numeric_limits<int32_t>::max()) {
            throw std::logic_error("could not advance the transformer's frame");
        }
        check_condition(arch, condition, count);
        auto start = Clock::now();
        const int64_t slot = arch.sink_rows() + frame % arch.window;
        const int history = std::min(frame + 1, arch.window);
        if (split) {
            // The split path reuses the shared allocator, which moves the
            // cached frame graph's tensors.
            steady_frame.reset();
            ProfileRange profile("mrt.encoder");
            Graph encoder_graph(arena);
            auto * position = encoder_graph.input(1);
            auto * slot_input = encoder_graph.input(1, GGML_TYPE_I64);
            auto * style_ids = encoder_graph.input(style_levels);
            auto * input_ids = encoder_graph.input(arch.channels.size());
            auto * encoded = encode_conditioning(encoder_graph, position, slot_input,
                                                 arch.sink_rows() + history, style_ids, input_ids);
            encoder_graph.append(ggml_cpy(encoder_graph.ctx.get(), encoded, encoder_hidden));
            encoder_graph.allocate(allocator.get());
            if (arch.encoder_layers) {
                ggml_backend_tensor_set(position, &frame, 0, sizeof(frame));
                ggml_backend_tensor_set(slot_input, &slot, 0, sizeof(slot));
            }
            set_conditioning(style_ids, input_ids, condition);
            encoder_graph.compute(backend.get());
            if (timing) timing->encoder_ms = milliseconds(start);
            start = Clock::now();
        }

        ProfileRange profile(split ? "mrt.temporal" : "mrt.encoder_temporal");
        Graph * graph = nullptr;
        FrameInputs in;
        std::optional<Graph> transient;
        if (!split && history == arch.window) {
            if (!steady_frame) {
                steady_frame = std::make_unique<FrameGraph>();
                steady_frame->inputs = build_frame(steady_frame->graph, false, history);
                steady_frame->graph.allocate(allocator.get());
            }
            graph = &steady_frame->graph;
            in = steady_frame->inputs;
        } else {
            transient.emplace(arena);
            in = build_frame(*transient, split, history);
            transient->allocate(allocator.get());
            graph = &*transient;
        }
        if (arch.rotary) ggml_backend_tensor_set(in.position, &frame, 0, sizeof(frame));
        ggml_backend_tensor_set(in.slot, &slot, 0, sizeof(slot));
        if (!split) set_conditioning(in.style_ids, in.input_ids, condition);
        ggml_backend_tensor_set(in.previous, last.data(), 0, sizeof(last));
        if (in.distance_weights) {
            std::vector<float> keep(history);
            for (int row = 0; row < history; ++row) {
                const int age = (frame % arch.window - row + arch.window) % arch.window;
                const float decay = std::pow(temporal_dropout_alpha, static_cast<float>(age));
                keep[row] = 1.0f - std::max(0.0f, temporal_dropout_rate - decay);
            }
            ggml_backend_tensor_set(in.distance_weights, keep.data(), 0, history * sizeof(float));
        }
        graph->compute(backend.get());
        if (timing) {
            (split ? timing->temporal_ms : timing->encoder_temporal_ms) = milliseconds(start);
        }
        level = 0;
    }

    std::unique_ptr<DepthGraph> build_depth_graph(int step) {
        // At a given RVQ level, the cache view and logits slice are identical
        // for every frame. Keep tensor metadata and device addresses stable.
        auto depth = std::make_unique<DepthGraph>(backend.get());
        auto & g = depth->graph;
        auto * ctx = g.ctx.get();
        depth->position = depth_positions[step];
        auto * x = temporal_hidden;
        if (step > 0) {
            depth->token = g.input(1);
            x = ggml_get_rows(ctx, weight("output_embd.weight", arch.width, output_vocab), depth->token);
            x = ggml_scale(ctx, x, std::sqrt(arch.width));
        }
        x = affine(ctx, x, "depth.input_proj", arch.depth_width);
        for (int i = 0; i < arch.depth_layers; ++i) {
            const auto name = "depth.blk." + std::to_string(i);
            x = attention(g, x, nullptr, depth->position, depth_cache[i], depth_slots[step], step + 1,
                          name + ".self", false);
            x = feed_forward(ctx, x, arch.depth_hidden, name + ".ffn");
        }
        x = layer_norm(ctx, x, "depth.norm");
        auto * matrix = weight("depth.logits.weight", arch.depth_width, output_vocab, true);
        auto * bias = weight("depth.logits.bias", output_vocab);
        const size_t first_row = reserved + step * codebook_size;
        matrix = ggml_view_2d(ctx, matrix, arch.depth_width, codebook_size, matrix->nb[1], first_row * matrix->nb[1]);
        bias = ggml_view_1d(ctx, bias, codebook_size, first_row * bias->nb[0]);
        depth->logits = ggml_add(ctx, ggml_mul_mat(ctx, matrix, x), bias);
        ggml_set_output(depth->logits);
        g.append(depth->logits);
        g.allocate(depth->allocator.get());
        return depth;
    }

    Logits depth_logits(FrameTiming * timing) {
        const auto start = Clock::now();
        ProfileRange profile("mrt.depth");
        if (level == output_levels || logits_ready) {
            throw std::logic_error("depth_logits requires a frame and an unused level");
        }
        auto & depth = depth_graphs[level];
        if (!depth) depth = build_depth_graph(level);
        if (depth->token) {
            ggml_backend_tensor_set(depth->token, &depth_input, 0, sizeof(depth_input));
        }
        depth->graph.compute(backend.get());

        const auto readback_start = Clock::now();
        if (timing) timing->depth_ms += milliseconds(start);
        Logits result{};
        {
            ProfileRange readback("mrt.logits_readback");
            ggml_backend_tensor_get(depth->logits, result.data(), 0, sizeof(result));
        }
        if (timing) timing->readback_ms += milliseconds(readback_start);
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

    void accept_frame(const Tokens & codes) {
        if (level != 0 || logits_ready) {
            throw std::logic_error("accept_frame requires a frame with no codes yet");
        }
        for (int i = 0; i < output_levels; ++i) {
            if (codes[i] < 0 || codes[i] >= codebook_size) {
                throw std::invalid_argument("accept_frame requires valid codebook indices");
            }
            last[i] = reserved + i * codebook_size + codes[i];
        }
        level = output_levels;
        ++frame;
    }

    // Attention reads only the rows that frame has reached, so old cache rows
    // can stay. The window fills again through the shared allocator, which
    // moves the cached frame graph's tensors.
    void reset() {
        steady_frame.reset();
        frame = 0;
        level = output_levels;
        last = {};
        depth_input = 0;
        logits_ready = false;
    }
};

Model::Model(const std::string & path, const std::string & backend, int threads)
    : impl_(std::make_unique<Impl>(path, backend, threads)) {}
Model::~Model() = default;
size_t Model::condition_size() const { return impl_->arch.condition_size(); }
void Model::begin_frame(const int32_t * condition, size_t count, FrameTiming * timing, bool split) {
    impl_->begin_frame(condition, count, timing, split);
}
Logits Model::depth_logits(FrameTiming * timing) { return impl_->depth_logits(timing); }
void Model::reset() { impl_->reset(); }
ModelMemory Model::memory() const {
    size_t scratch = ggml_gallocr_get_buffer_size(impl_->allocator.get(), 0);
    for (const auto & depth : impl_->depth_graphs) {
        if (depth) scratch += ggml_gallocr_get_buffer_size(depth->allocator.get(), 0);
    }
    return {impl_->weights.size(), ggml_backend_buffer_get_size(impl_->state_buffer.get()), scratch};
}
void Model::accept_token(int32_t token) { impl_->accept_token(token); }
void Model::accept_frame(const Tokens & codes) { impl_->accept_frame(codes); }

}  // namespace mrt
