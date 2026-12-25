#include "spectrostream.h"

#include "runtime.h"
#include "signalsmith-linear/fft.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace mrt {
namespace {

constexpr int hop = 480;
constexpr int fft_size = 2 * hop;
constexpr int bins = fft_size / 2;
constexpr int frame_hops = codec_frame_samples / hop;
constexpr int latent_width = 256;
constexpr int chunk_frames = 64;
// Both convolution stacks use less than 24 frames of past context. Drop
// that warm-up region, including the inverse STFT overlap, at each seam.
constexpr int context_frames = 24;
constexpr int lookahead_frames = 1;
constexpr double pi = 3.14159265358979323846;

struct Stride {
    int freq;
    int time;
};

constexpr std::array<Stride, 7> strides{{
    {2, 1}, {2, 1}, {3, 1}, {2, 1}, {2, 1}, {2, 2}, {1, 2},
}};
constexpr Stride unit{1, 1};

struct STFT {
    signalsmith::linear::RealFFT<float> fft{fft_size};
    std::array<float, fft_size> window{};
    std::array<float, fft_size> synthesis{};

    STFT() {
        for (int i = 0; i < fft_size; ++i) {
            window[i] = 0.5f - 0.5f * std::cos(static_cast<float>(2 * pi * i / fft_size));
        }
        for (int i = 0; i < fft_size; ++i) {
            float a = window[i];
            float b = window[(i + hop) % fft_size];
            synthesis[i] = a / (a * a + b * b) / fft_size;
        }
    }

    // SpectroStream's reverse-causal framing starts each window at its
    // hop position. The final hop sees zero padding after the end of audio.
    std::vector<float> analyze(const std::vector<float> & audio, size_t first_hop, int hops) {
        std::vector<float> features(size_t(bins) * hops * 4);
        std::array<float, fft_size> samples{};
        std::array<std::complex<float>, bins> spectrum{};
        const size_t count = audio.size() / 2;
        const size_t plane = size_t(bins) * hops;
        for (int t = 0; t < hops; ++t) {
            const size_t start = (first_hop + t) * hop;
            for (int ch = 0; ch < 2; ++ch) {
                for (int i = 0; i < fft_size; ++i) {
                    const size_t at = start + i;
                    samples[i] = at < count ? audio[2 * at + ch] * window[i] : 0.0f;
                }
                fft.fft(samples.data(), spectrum.data());
                // Signalsmith packs Nyquist into the imaginary part of DC.
                // This codec drops Nyquist and retains a purely real DC bin.
                spectrum[0].imag(0);
                for (int f = 0; f < bins; ++f) {
                    const size_t index = 2 * ch * plane + size_t(t) * bins + f;
                    features[index] = spectrum[f].real();
                    features[index + plane] = spectrum[f].imag();
                }
            }
        }
        return features;
    }

    // The decoder's lookahead crops features before overlap-add. The OLA
    // itself starts with a zero overlap and discards its final hop of tail.
    std::vector<float> synthesize(const std::vector<float> & features, int hops, int crop,
                                  std::array<float, hop * 2> * tail = nullptr) {
        std::vector<float> audio(size_t(hops - crop) * hop * 2);
        std::array<float, fft_size> samples{};
        std::array<std::complex<float>, bins> spectrum{};
        const size_t plane = size_t(bins) * hops;
        const size_t count = audio.size() / 2;
        if (tail) {
            std::copy(tail->begin(), tail->end(), audio.begin());
            tail->fill(0);
        }
        for (int t = crop; t < hops; ++t) {
            const size_t start = size_t(t - crop) * hop;
            for (int ch = 0; ch < 2; ++ch) {
                for (int f = 0; f < bins; ++f) {
                    const size_t index = 2 * ch * plane + size_t(t) * bins + f;
                    spectrum[f] = {features[index], features[index + plane]};
                }
                spectrum[0].imag(0);
                fft.ifft(spectrum.data(), samples.data());
                for (int i = 0; i < fft_size; ++i) {
                    const auto sample = samples[i] * synthesis[i];
                    const auto at = start + i;
                    if (at < count) {
                        audio[2 * at + ch] += sample;
                    } else if (tail) {
                        (*tail)[2 * (at - count) + ch] += sample;
                    }
                }
            }
        }
        return audio;
    }
};

Tensor * split_channels(ggml_context * ctx, Tensor * x, int half) {
    const int64_t width = x->ne[2] / 2;
    return ggml_view_3d(ctx, x, x->ne[0], x->ne[1], width,
                        x->nb[1], x->nb[2], half * width * x->nb[2]);
}

Tensor * to_channels_first(ggml_context * ctx, Tensor * x) {
    return ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
}

Tensor * to_spatial_first(ggml_context * ctx, Tensor * x) {
    return ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
}

std::string resample_name(const std::string & prefix, Stride stride, bool up) {
    return prefix + (up ? ".conv2dtranspose_" : ".conv2d_")
        + std::to_string(std::max(3, 2 * stride.time))
        + "x" + std::to_string(std::max(3, 2 * stride.freq)) + (up ? "" : "_a");
}

struct History {
    Context ctx{nullptr, ggml_free};
    Buffer buffer{nullptr, ggml_backend_buffer_free};
    Tensor * tensor = nullptr;
};

using Histories = std::unordered_map<std::string, History>;

struct CodecGraph {
    Graph & graph;
    Histories * histories = nullptr;
    int side = 2;

    ggml_context * ctx() const { return graph.ctx.get(); }
};

}  // namespace

struct SpectroStream::Impl {
    Backend backend;
    Weights weights;
    Allocator allocator;
    std::vector<uint8_t> arena = graph_arena();
    STFT stft;
    const bool cuda;
    Histories encoder_history;
    Histories decoder_history;

    // A transposed convolution as one regular convolution per output phase.
    // Zero insertion would spend most of the layer multiplying zeros, and its
    // padding runs with an innermost axis of one or two values.
    struct Polyphase {
        Context ctx{nullptr, ggml_free};
        Buffer buffer{nullptr, ggml_backend_buffer_free};
        Tensor * weight = nullptr;  // [taps_freq, taps_time, in, phases * out], phase fastest
        Tensor * bias = nullptr;    // [phases * out]
        int left_freq = 0, right_freq = 0, left_time = 0;
        Stride stride = unit;
    };
    std::unordered_map<std::string, Polyphase> polyphases;
    // A streaming frame has the same graph every tick: fixed shapes, with the
    // convolution histories in their own buffers. Building it once skips a
    // rebuild per tick and keeps node addresses stable, so CUDA can replay it.
    struct StreamGraph {
        std::vector<uint8_t> arena = graph_arena();
        Allocator allocator;
        Graph graph{arena};
        Tensor * input = nullptr;
        Tensor * output = nullptr;

        explicit StreamGraph(ggml_backend_t backend) : allocator(graph_allocator(backend)) {}
    };
    std::unique_ptr<StreamGraph> encode_graph;
    std::unique_ptr<StreamGraph> decode_graph;
    PCMFrame pending_pcm{};
    std::array<float, hop * 2> synthesis_tail{};
    bool encoder_primed = false;
    bool decoder_primed = false;

    Impl(const std::string & path, const std::string & device, int threads)
        : backend(open_backend(device, threads)),
          weights(backend.get(), path, "spectrostream", 97),
          allocator(graph_allocator(backend.get())),
          cuda(device == "cuda") {}

    Tensor * weight(const std::string & name) {
        auto * w = weights.find(name);
        if (!w) {
            throw std::runtime_error("missing codec tensor: " + name);
        }
        return w;
    }

    Tensor * matmul(ggml_context * ctx, Tensor * w, Tensor * x) {
        const auto columns = x->ne[1];
        // Thin F32 matrices can take GGML's custom CUDA tile path, which
        // uses TF32 independently of the cuBLAS precision setting.
        constexpr int cublas_columns = 17;
        if (cuda && columns < cublas_columns) {
            x = ggml_pad(ctx, x, 0, cublas_columns - columns, 0, 0);
        }
        auto * y = ggml_mul_mat(ctx, w, x);
        ggml_prec_set_acc(y, GGML_PREC_F32);
        if (columns != x->ne[1]) {
            y = ggml_view_2d(ctx, y, y->ne[0], columns, y->nb[1], 0);
        }
        return y;
    }

    Tensor * prepend_history(CodecGraph & build, Tensor * x, int count, const std::string & name) {
        auto * ctx = build.ctx();
        auto & history = (*build.histories)[name + "." + std::to_string(build.side)];
        if (!history.tensor) {
            history.ctx.reset(ggml_init({ggml_tensor_overhead(), nullptr, true}));
            auto * tensor = ggml_new_tensor_3d(history.ctx.get(), GGML_TYPE_F32, x->ne[0], count, x->ne[2]);
            history.buffer.reset(ggml_backend_alloc_ctx_tensors(history.ctx.get(), backend.get()));
            if (!history.buffer) {
                throw std::runtime_error("could not allocate SpectroStream convolution history");
            }
            ggml_backend_buffer_clear(history.buffer.get(), 0);
            history.tensor = tensor;
        }
        auto * padded = ggml_concat(ctx, history.tensor, x, 1);
        auto * tail = ggml_view_3d(ctx, padded, x->ne[0], count, x->ne[2],
                                   padded->nb[1], padded->nb[2], x->ne[1] * padded->nb[1]);
        build.graph.append(ggml_cpy(ctx, tail, history.tensor));
        return padded;
    }

    Polyphase & polyphase(const std::string & name, Stride stride) {
        auto found = polyphases.find(name);
        if (found != polyphases.end()) return found->second;
        auto * w = weight(name + ".weight");
        auto * b = weight(name + ".bias");
        if (w->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
            throw std::runtime_error("transposed codec filters must be F32: " + name);
        }
        const int kf = w->ne[0], kt = w->ne[1];
        const int64_t in = w->ne[2], out = w->ne[3];
        const int sf = stride.freq, st = stride.time, phases = sf * st;
        // As a cross-correlation over the zero-inserted input, the layer pads
        // frequency by left_f on the left (the inserted trailing zeros cover
        // stride - 1 of the right side) and time by kt - 1 causal steps.
        // Output phase p reads input offset d through tap s * d + left - p,
        // when that tap exists.
        const int left_f = std::min(kf - 1, (kf + sf - 1) / 2);
        const int left_t = kt - 1;
        auto offsets = [](int s, int k, int left) {
            std::pair<int, int> range{std::numeric_limits<int>::max(), std::numeric_limits<int>::min()};
            for (int p = 0; p < s; ++p) {
                for (int a = 0; a < k; ++a) {
                    const int shifted = p + a - left;
                    if (((shifted % s) + s) % s) continue;
                    range.first = std::min(range.first, shifted / s);
                    range.second = std::max(range.second, shifted / s);
                }
            }
            return range;
        };
        const auto [low_f, high_f] = offsets(sf, kf, left_f);
        const auto [low_t, high_t] = offsets(st, kt, left_t);
        const int taps_f = high_f - low_f + 1, taps_t = high_t - low_t + 1;

        std::vector<float> source(size_t(ggml_nelements(w)));
        std::vector<float> source_bias(static_cast<size_t>(out));
        ggml_backend_tensor_get(w, source.data(), 0, ggml_nbytes(w));
        ggml_backend_tensor_get(b, source_bias.data(), 0, ggml_nbytes(b));
        std::vector<float> filters(size_t(taps_f) * taps_t * in * phases * out, 0.0f);
        std::vector<float> biases(size_t(phases) * out);
        for (int64_t c = 0; c < out; ++c) {
            for (int pt = 0; pt < st; ++pt) {
                for (int pf = 0; pf < sf; ++pf) {
                    const int64_t column = pf + sf * pt + int64_t(phases) * c;
                    biases[column] = source_bias[c];
                    for (int64_t i = 0; i < in; ++i) {
                        for (int dt = 0; dt < taps_t; ++dt) {
                            const int bt = st * (low_t + dt) + left_t - pt;
                            if (bt < 0 || bt >= kt) continue;
                            for (int df = 0; df < taps_f; ++df) {
                                const int af = sf * (low_f + df) + left_f - pf;
                                if (af < 0 || af >= kf) continue;
                                filters[df + taps_f * (dt + taps_t * (i + in * column))] =
                                    source[af + kf * (bt + kt * (i + in * c))];
                            }
                        }
                    }
                }
            }
        }

        Polyphase result;
        result.ctx.reset(ggml_init({2 * ggml_tensor_overhead(), nullptr, true}));
        result.weight = ggml_new_tensor_4d(result.ctx.get(), GGML_TYPE_F32, taps_f, taps_t, in, phases * out);
        result.bias = ggml_new_tensor_1d(result.ctx.get(), GGML_TYPE_F32, phases * out);
        result.buffer.reset(ggml_backend_alloc_ctx_tensors(result.ctx.get(), backend.get()));
        if (!result.buffer) throw std::runtime_error("could not allocate codec filters: " + name);
        ggml_backend_tensor_set(result.weight, filters.data(), 0, filters.size() * sizeof(float));
        ggml_backend_tensor_set(result.bias, biases.data(), 0, biases.size() * sizeof(float));
        result.left_freq = -low_f;
        result.right_freq = high_f;
        result.left_time = -low_t;
        if (high_t != 0) throw std::runtime_error("transposed codec filter is not causal: " + name);
        result.stride = stride;
        return polyphases.emplace(name, std::move(result)).first->second;
    }

    // [freq, time, phases * out] with the phase fastest, to [freq * sf, time * st, out].
    static Tensor * interleave_phases(ggml_context * ctx, Tensor * y, Stride stride) {
        const int64_t freq = y->ne[0], time = y->ne[1];
        const int64_t out = y->ne[2] / (stride.freq * stride.time);
        if (stride.freq > 1) {
            y = ggml_reshape_4d(ctx, y, freq, time, stride.freq, stride.time * out);
            y = ggml_cont(ctx, ggml_permute(ctx, y, 1, 2, 0, 3));
        }
        const int64_t wide = freq * stride.freq;
        if (stride.time > 1) {
            y = ggml_reshape_4d(ctx, y, wide, time, stride.time, out);
            y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));
        }
        return ggml_reshape_3d(ctx, y, wide, time * stride.time, out);
    }

    // Activations are [frequency, time, channel] in GGML axis order.
    Tensor * conv(CodecGraph & build, Tensor * x, const std::string & name,
                  Stride stride = unit, bool transpose = false) {
        auto * ctx = build.ctx();
        const Polyphase * phased = transpose ? &polyphase(name, stride) : nullptr;
        auto * w = phased ? phased->weight : weight(name + ".weight");
        auto * bias = phased ? phased->bias : weight(name + ".bias");
        const int kf = w->ne[0], kt = w->ne[1];
        const int64_t in = w->ne[2], out = w->ne[3];
        if (in != x->ne[2] || bias->ne[0] != out || ggml_nelements(bias) != out) {
            throw std::runtime_error("incompatible codec filter: " + name);
        }

        int fl, fr, tl, tr;
        if (phased) {
            fl = phased->left_freq;
            fr = phased->right_freq;
            tl = phased->left_time;
            tr = 0;
            stride = unit;
        } else {
            const int pad_freq = std::max(kf - stride.freq, 0);
            fl = pad_freq / 2;
            fr = pad_freq - fl;
            tl = std::max(kt - stride.time, 0);
            tr = kt - 1 - tl;
        }
        if (build.histories && tl) {
            x = prepend_history(build, x, tl, name);
            tl = 0;
        }
        // Frequency padding is often symmetric. Let im2col implement that
        // part and materialize only the remainder (including causal time).
        const int symmetric_freq = std::min(fl, fr);
        if (fl != fr || tl || tr) {
            x = ggml_pad_ext(ctx, x, fl - symmetric_freq, fr - symmetric_freq,
                             tl, tr, 0, 0, 0, 0);
        }

        // A few positions keep the filters first, so GPU backends use their
        // matrix-vector kernels. Otherwise the positions lead: the result is
        // already spatial-first, and layers with few filters or long spans
        // (such as the two-channel output) still fill the GPU with tiles.
        auto product = [&](Tensor * cols, Tensor * filters, int64_t freq, int64_t time) {
            if (cols->ne[1] <= 8) {
                auto * y = ggml_add(ctx, matmul(ctx, filters, cols), bias);
                return to_spatial_first(ctx, ggml_reshape_3d(ctx, y, out, freq, time));
            }
            auto * y = ggml_add(ctx, matmul(ctx, cols, filters), ggml_reshape_2d(ctx, bias, 1, out));
            return ggml_reshape_3d(ctx, y, freq, time, out);
        };
        const int64_t span = kf * kt * in;
        Tensor * y = nullptr;
        if (kf == 1 && kt == 1 && stride.freq == 1 && stride.time == 1) {
            auto * cols = ggml_reshape_2d(ctx, to_channels_first(ctx, x), in, x->ne[0] * x->ne[1]);
            y = product(cols, ggml_reshape_2d(ctx, w, in, out), x->ne[0], x->ne[1]);
        } else {
            auto * cols = ggml_im2col(ctx, w, x, stride.freq, stride.time,
                                     symmetric_freq, 0, 1, 1, true, GGML_TYPE_F32);
            const int64_t freq = cols->ne[1], time = cols->ne[2];
            y = product(ggml_reshape_2d(ctx, cols, span, freq * time), ggml_reshape_2d(ctx, w, span, out), freq, time);
        }
        return phased ? interleave_phases(ctx, y, phased->stride) : y;
    }

    Tensor * encoder_block(CodecGraph & build, Tensor * x, int block) {
        auto * ctx = build.ctx();
        const auto stride = strides[block];
        const auto name = "encoder.encoder_" + std::to_string(block);
        auto * y = conv(build, ggml_elu(ctx, x), name + ".conv2d_3x3");
        y = conv(build, ggml_elu(ctx, y), resample_name(name, stride, false), stride);
        auto * skip = ggml_pool_2d(ctx, x, GGML_OP_POOL_AVG, stride.freq, stride.time,
                                   stride.freq, stride.time, 0, 0);
        if (skip->ne[2] != y->ne[2]) {
            skip = conv(build, skip, name + ".skip.conv1x1");
        }
        return ggml_add(ctx, y, skip);
    }

    Tensor * decoder_block(CodecGraph & build, Tensor * x, int block) {
        auto * ctx = build.ctx();
        const auto stride = strides[strides.size() - 1 - block];
        const auto name = "decoder.decoder_" + std::to_string(block);
        auto * y = conv(build, ggml_elu(ctx, x), resample_name(name, stride, true), stride, true);
        auto * skip = x;
        if (skip->ne[2] != y->ne[2]) {
            skip = conv(build, skip, name + ".skip.conv1x1");
        }
        skip = ggml_interpolate(ctx, skip, y->ne[0], y->ne[1], skip->ne[2], 1, GGML_SCALE_MODE_NEAREST);
        y = conv(build, ggml_elu(ctx, y), name + ".conv2d_3x3");
        return ggml_add(ctx, y, skip);
    }

    Tensor * residual(CodecGraph & build, Tensor * x, const std::string & first,
                      const std::string & second) {
        auto * ctx = build.ctx();
        auto * y = conv(build, ggml_elu(ctx, x), first);
        return ggml_add(ctx, x, conv(build, ggml_elu(ctx, y), second));
    }

    Tensor * encode_features(CodecGraph & build, Tensor * x) {
        auto * ctx = build.ctx();
        std::array<Tensor *, 2> sides{};
        for (int side = 0; side < 2; ++side) {
            build.side = side;
            auto * y = conv(build, split_channels(ctx, x, side), "encoder.base_conv_first");
            for (int i = 0; i < 6; ++i) {
                y = encoder_block(build, y, i);
            }
            sides[side] = y;
        }
        build.side = 2;
        x = encoder_block(build, ggml_concat(ctx, sides[0], sides[1], 2), 6);
        x = residual(build, x, "encoder.bottleneck.conv2d_3x3", "encoder.bottleneck.conv2d_3x3_a");
        const int64_t time = x->ne[1];
        // Flatten in frequency-major order with contiguous channels.
        const int64_t width = x->ne[0] * x->ne[2];
        x = ggml_reshape_2d(ctx, to_channels_first(ctx, x), width, time);
        x = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_transpose(ctx, x)), 1, time, width);
        auto * y = conv(build, x, "encoder.output_convs.conv1x1_last");
        x = conv(build, ggml_elu(ctx, x), "encoder.output_convs.skip.conv1x1_b1");
        x = conv(build, ggml_elu(ctx, x), "encoder.output_convs.skip.conv1x1_b2");
        return ggml_reshape_2d(ctx, to_channels_first(ctx, ggml_add(ctx, x, y)), latent_width, time);
    }

    Tensor * decode_features(CodecGraph & build, Tensor * embeddings) {
        auto * ctx = build.ctx();
        const int64_t time = embeddings->ne[1];
        auto * x = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_transpose(ctx, embeddings)),
                                  1, time, latent_width);
        auto * y = conv(build, x, "decoder.input_layer.conv1x1_first");
        x = conv(build, x, "decoder.input_layer.skip.conv1x1_b1");
        x = conv(build, ggml_elu(ctx, x), "decoder.input_layer.skip.conv1x1_b2");
        x = ggml_reshape_3d(ctx, to_channels_first(ctx, ggml_add(ctx, x, y)), 512, 5, time);
        x = to_spatial_first(ctx, x);
        x = residual(build, x, "decoder.input_residual.conv2d_3x3_a", "decoder.input_residual.conv2d_3x3");
        x = decoder_block(build, x, 0);
        std::array<Tensor *, 2> sides{};
        for (int side = 0; side < 2; ++side) {
            build.side = side;
            auto * z = split_channels(ctx, x, side);
            for (int i = 1; i < 7; ++i) {
                z = decoder_block(build, z, i);
            }
            sides[side] = conv(build, ggml_elu(ctx, z), "decoder.output_layer.base_conv_last");
        }
        return ggml_concat(ctx, sides[0], sides[1], 2);
    }

    Tensor * book(ggml_context * ctx, int level) {
        auto * w = weight("quantizer.embedding");
        if (w->ne[0] != latent_width || w->ne[1] != codec_book_size ||
            w->ne[2] != codec_max_levels || w->ne[3] != 1) {
            throw std::runtime_error("incompatible SpectroStream codebooks");
        }
        return ggml_view_2d(ctx, w, latent_width, codec_book_size, w->nb[1], level * w->nb[2]);
    }

    Tensor * quantize(ggml_context * ctx, Tensor * x, int levels) {
        const int64_t frames = x->ne[1];
        Tensor * tokens = nullptr;
        for (int level = 0; level < levels; ++level) {
            auto * centroids = book(ctx, level);
            auto * norm = ggml_sum_rows(ctx, ggml_sqr(ctx, centroids));
            norm = ggml_reshape_1d(ctx, norm, codec_book_size);
            auto * dot = matmul(ctx, centroids, x);
            auto * scores = ggml_add(ctx, ggml_scale(ctx, dot, 2.0f), ggml_neg(ctx, norm));
            auto * ids = ggml_argmax(ctx, scores);
            auto * row = ggml_reshape_2d(ctx, ids, frames, 1);
            tokens = tokens ? ggml_concat(ctx, tokens, row, 1) : row;
            if (level + 1 < levels) {
                x = ggml_sub(ctx, x, ggml_get_rows(ctx, centroids, ids));
            }
        }
        return ggml_cont(ctx, ggml_transpose(ctx, tokens));
    }

    Tensor * dequantize(ggml_context * ctx, Tensor * input, int frames, int levels) {
        Tensor * x = nullptr;
        for (int level = 0; level < levels; ++level) {
            auto * ids = ggml_view_1d(ctx, input, frames, size_t(level) * frames * sizeof(int32_t));
            auto * z = ggml_get_rows(ctx, book(ctx, level), ids);
            x = x ? ggml_add(ctx, x, z) : z;
        }
        return x;
    }

    std::vector<int32_t> encode(const std::vector<float> & audio, int levels) {
        if (audio.empty() || audio.size() % 2 || levels < 1 || levels > codec_max_levels ||
            !std::all_of(audio.begin(), audio.end(), [](float sample) { return std::isfinite(sample); })) {
            throw std::runtime_error("invalid SpectroStream audio or RVQ level count");
        }
        const size_t frames = (audio.size() / 2 - 1) / codec_frame_samples + 1;
        std::vector<int32_t> codes(frames * levels);
        for (size_t start = 0; start < frames; start += chunk_frames) {
            const size_t begin = start - std::min<size_t>(start, context_frames);
            const size_t end = std::min(frames, start + chunk_frames);
            const int hops = (end - begin) * frame_hops;
            auto features = stft.analyze(audio, begin * frame_hops, hops);

            Graph g(arena);
            auto * ctx = g.ctx.get();
            auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, bins, hops, 4);
            ggml_set_input(input);
            CodecGraph build{g};
            auto * output = quantize(ctx, encode_features(build, input), levels);
            ggml_set_output(output);
            g.append(output);
            g.allocate(allocator.get());
            ggml_backend_tensor_set(input, features.data(), 0, features.size() * sizeof(float));
            g.compute(backend.get());
            const size_t offset = (start - begin) * levels * sizeof(int32_t);
            const size_t length = (end - start) * levels * sizeof(int32_t);
            ggml_backend_tensor_get(output, codes.data() + start * levels, offset, length);
        }
        return codes;
    }

    std::vector<float> decode(const std::vector<int32_t> & codes, int levels) {
        if (levels < 1 || levels > codec_max_levels || codes.empty() || codes.size() % levels ||
            !std::all_of(codes.begin(), codes.end(), [](int32_t code) {
                return code >= 0 && code < codec_book_size;
            })) {
            throw std::runtime_error("invalid SpectroStream code sequence");
        }
        const size_t frames = codes.size() / levels;
        std::vector<float> audio(frames * codec_frame_samples * 2);
        for (size_t start = 0; start < frames; start += chunk_frames) {
            const size_t begin = start - std::min<size_t>(start, context_frames);
            const size_t end = std::min(frames, start + chunk_frames);
            const int block = end - begin + lookahead_frames;
            std::vector<int32_t> rows(size_t(block) * levels);
            for (int level = 0; level < levels; ++level) {
                for (int i = 0; i < block; ++i) {
                    rows[level * block + i] = codes[std::min(begin + i, frames - 1) * levels + level];
                }
            }

            Graph g(arena);
            auto * ctx = g.ctx.get();
            auto * input = g.input(rows.size());
            CodecGraph build{g};
            auto * output = decode_features(build, dequantize(ctx, input, block, levels));
            ggml_set_output(output);
            g.append(output);
            g.allocate(allocator.get());
            ggml_backend_tensor_set(input, rows.data(), 0, rows.size() * sizeof(int32_t));
            g.compute(backend.get());
            const int hops = block * frame_hops;
            std::vector<float> features(size_t(hops) * bins * 4);
            ggml_backend_tensor_get(output, features.data(), 0, features.size() * sizeof(float));

            auto samples = stft.synthesize(features, hops, frame_hops * lookahead_frames);
            constexpr int frame_values = codec_frame_samples * 2;
            std::copy_n(samples.data() + (start - begin) * frame_values,
                        (end - start) * frame_values, audio.data() + start * frame_values);
        }
        return audio;
    }

    bool encode_frame(const PCMFrame & input, InputCodes & codes) {
        if (!encoder_primed) {
            pending_pcm = input;
            encoder_primed = true;
            return false;
        }
        std::vector<float> samples(pending_pcm.begin(), pending_pcm.end());
        samples.insert(samples.end(), input.begin(), input.begin() + hop * 2);
        pending_pcm = input;
        auto features = stft.analyze(samples, 0, frame_hops);
        if (!encode_graph) {
            encode_graph = std::make_unique<StreamGraph>(backend.get());
            auto & g = encode_graph->graph;
            auto * ctx = g.ctx.get();
            auto * src = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, bins, frame_hops, 4);
            ggml_set_input(src);
            CodecGraph build{g, &encoder_history};
            auto * output = quantize(ctx, encode_features(build, src), codes.size());
            ggml_set_output(output);
            g.append(output);
            g.allocate(encode_graph->allocator.get());
            encode_graph->input = src;
            encode_graph->output = output;
        }
        ggml_backend_tensor_set(encode_graph->input, features.data(), 0, features.size() * sizeof(float));
        encode_graph->graph.compute(backend.get());
        ggml_backend_tensor_get(encode_graph->output, codes.data(), 0, sizeof(codes));
        return true;
    }

    bool decode_frame(const OutputCodes & codes, PCMFrame & pcm) {
        if (!std::all_of(codes.begin(), codes.end(), [](int32_t code) {
                return code >= 0 && code < codec_book_size;
            })) {
            throw std::runtime_error("invalid SpectroStream output code");
        }
        if (!decode_graph) {
            decode_graph = std::make_unique<StreamGraph>(backend.get());
            auto & g = decode_graph->graph;
            auto * ctx = g.ctx.get();
            auto * input = g.input(codes.size());
            CodecGraph build{g, &decoder_history};
            auto * output = decode_features(build, dequantize(ctx, input, 1, codes.size()));
            ggml_set_output(output);
            g.append(output);
            g.allocate(decode_graph->allocator.get());
            decode_graph->input = input;
            decode_graph->output = output;
        }
        ggml_backend_tensor_set(decode_graph->input, codes.data(), 0, sizeof(codes));
        decode_graph->graph.compute(backend.get());
        if (!decoder_primed) {
            decoder_primed = true;
            return false;
        }
        std::vector<float> features(frame_hops * bins * 4);
        ggml_backend_tensor_get(decode_graph->output, features.data(), 0, features.size() * sizeof(float));
        const auto samples = stft.synthesize(features, frame_hops, 0, &synthesis_tail);
        std::copy(samples.begin(), samples.end(), pcm.begin());
        return true;
    }

    void reset() {
        for (auto * histories : {&encoder_history, &decoder_history}) {
            for (auto & entry : *histories) ggml_backend_buffer_clear(entry.second.buffer.get(), 0);
        }
        synthesis_tail = {};
        encoder_primed = decoder_primed = false;
    }
};

SpectroStream::SpectroStream(const std::string & path, const std::string & backend, int threads)
    : impl_(std::make_unique<Impl>(path, backend, threads)) {}
SpectroStream::~SpectroStream() = default;
std::vector<int32_t> SpectroStream::encode(const std::vector<float> & audio, int levels) {
    return impl_->encode(audio, levels);
}
std::vector<float> SpectroStream::decode(const std::vector<int32_t> & codes, int levels) {
    return impl_->decode(codes, levels);
}

bool SpectroStream::encode_frame(const PCMFrame & input, InputCodes & codes) {
    return impl_->encode_frame(input, codes);
}
bool SpectroStream::decode_frame(const OutputCodes & codes, PCMFrame & output) {
    return impl_->decode_frame(codes, output);
}
void SpectroStream::reset() { impl_->reset(); }

}  // namespace mrt
