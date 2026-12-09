#include "musiccoca.h"

#include "wav.h"

#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "sentencepiece_processor.h"
#include "unicode/ucasemap.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace mrt {
namespace {

constexpr size_t embedding_size = 768;
constexpr int text_length = 128;
constexpr size_t clip_samples = 160000;
constexpr int music_sample_rate = 16000;
using Embedding = std::array<float, embedding_size>;

template <auto Release>
struct Deleter {
    template <typename T>
    void operator()(T * value) const { Release(value); }
};

template <typename T, auto Release>
using Owned = std::unique_ptr<std::remove_pointer_t<T>, Deleter<Release>>;

using Environment = Owned<LiteRtEnvironment, LiteRtDestroyEnvironment>;
using ModelFile = Owned<LiteRtModel, LiteRtDestroyModel>;
using CompileOptions = Owned<LiteRtOptions, LiteRtDestroyOptions>;
using Compiled = Owned<LiteRtCompiledModel, LiteRtDestroyCompiledModel>;
using TensorBuffer = Owned<LiteRtTensorBuffer, LiteRtDestroyTensorBuffer>;

void check(LiteRtStatus status, const std::string & operation) {
    if (status != kLiteRtStatusOk) {
        throw std::runtime_error(operation + " (LiteRT error " + std::to_string(status) + ")");
    }
}

Environment cpu_environment() {
    LiteRtEnvOption option{};
    option.tag = kLiteRtEnvOptionTagAutoRegisterAccelerators;
    option.value.type = kLiteRtAnyTypeInt;
    option.value.int_value = kLiteRtHwAcceleratorCpu;
    LiteRtEnvironment env = nullptr;
    check(LiteRtCreateEnvironment(1, &option, &env), "could not initialize CPU LiteRT");
    return Environment(env);
}

template <typename T>
constexpr LiteRtElementType element_type() {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, int32_t>);
    return std::is_same_v<T, float> ? kLiteRtElementTypeFloat32 : kLiteRtElementTypeInt32;
}

struct IOBuffer {
    std::string name;
    LiteRtElementType type;
    size_t bytes;
    TensorBuffer buffer;

    template <typename T>
    void write(const T * data, size_t count) {
        check_shape<T>(count);
        void * mapped = nullptr;
        check(LiteRtLockTensorBuffer(buffer.get(), &mapped, kLiteRtTensorBufferLockModeWrite),
              "could not map MusicCoCa input " + name);
        std::memcpy(mapped, data, bytes);
        check(LiteRtUnlockTensorBuffer(buffer.get()), "could not release MusicCoCa input " + name);
    }

    template <typename T>
    void read(T * data, size_t count) const {
        check_shape<T>(count);
        void * mapped = nullptr;
        check(LiteRtLockTensorBuffer(buffer.get(), &mapped, kLiteRtTensorBufferLockModeRead),
              "could not map MusicCoCa output " + name);
        std::memcpy(data, mapped, bytes);
        check(LiteRtUnlockTensorBuffer(buffer.get()), "could not release MusicCoCa output " + name);
    }

private:
    template <typename T>
    void check_shape(size_t count) const {
        if (type != element_type<T>() || count != bytes / sizeof(T) || bytes % sizeof(T)) {
            throw std::runtime_error("unexpected MusicCoCa tensor format: " + name);
        }
    }
};

class Tower {
public:
    Tower(LiteRtEnvironment env, const std::filesystem::path & path, int inputs) {
        const auto filename = path.u8string();
        LiteRtModel file = nullptr;
        check(LiteRtCreateModelFromFile(env, filename.c_str(), &file), "could not open " + filename);
        file_.reset(file);
        LiteRtOptions options = nullptr;
        check(LiteRtCreateOptions(&options), "could not create LiteRT options");
        CompileOptions owned_options(options);
        check(LiteRtSetOptionsHardwareAccelerators(options, kLiteRtHwAcceleratorCpu),
              "could not select CPU LiteRT");
        LiteRtCompiledModel compiled = nullptr;
        check(LiteRtCreateCompiledModel(env, file_.get(), options, &compiled), "could not compile " + filename);
        compiled_.reset(compiled);

        LiteRtSignature signature = nullptr;
        check(LiteRtGetModelSignature(file_.get(), 0, &signature), "missing signature in " + filename);
        LiteRtParamIndex num_in = 0, num_out = 0;
        check(LiteRtGetNumSignatureInputs(signature, &num_in), "could not count inputs in " + filename);
        check(LiteRtGetNumSignatureOutputs(signature, &num_out), "could not count outputs in " + filename);
        if (num_in != static_cast<LiteRtParamIndex>(inputs) || num_out != 1) {
            throw std::runtime_error("unexpected MusicCoCa signature in " + filename);
        }
        for (LiteRtParamIndex i = 0; i < num_in; ++i) {
            inputs_.push_back(make_buffer(env, signature, i, true));
        }
        output_ = make_buffer(env, signature, 0, false);
        for (const auto & input : inputs_) {
            input_handles_.push_back(input.buffer.get());
        }
    }

    IOBuffer & input(size_t index) { return inputs_.at(index); }

    IOBuffer & input(const std::string & name) {
        auto found = std::find_if(inputs_.begin(), inputs_.end(), [&](const IOBuffer & input) {
            return input.name == name;
        });
        if (found == inputs_.end()) {
            throw std::runtime_error("missing MusicCoCa input: " + name);
        }
        return *found;
    }

    const IOBuffer & run() {
        LiteRtTensorBuffer output = output_.buffer.get();
        check(LiteRtRunCompiledModel(compiled_.get(), 0, input_handles_.size(),
                                    input_handles_.data(), 1, &output),
              "MusicCoCa inference failed for output " + output_.name);
        return output_;
    }

private:
    IOBuffer make_buffer(LiteRtEnvironment env, LiteRtSignature signature, LiteRtParamIndex index,
                         bool input) {
        const char * name = nullptr;
        LiteRtTensor tensor = nullptr;
        if (input) {
            check(LiteRtGetSignatureInputName(signature, index, &name), "could not read input name");
            check(LiteRtGetSignatureInputTensorByIndex(signature, index, &tensor), "could not read input tensor");
        } else {
            check(LiteRtGetSignatureOutputName(signature, index, &name), "could not read output name");
            check(LiteRtGetSignatureOutputTensorByIndex(signature, index, &tensor), "could not read output tensor");
        }
        LiteRtRankedTensorType type{};
        check(LiteRtGetRankedTensorType(tensor, &type), "unranked MusicCoCa tensor");
        LiteRtTensorBufferRequirements requirements = nullptr;
        const auto status = input
            ? LiteRtGetCompiledModelInputBufferRequirements(compiled_.get(), 0, index, &requirements)
            : LiteRtGetCompiledModelOutputBufferRequirements(compiled_.get(), 0, index, &requirements);
        check(status, "could not determine MusicCoCa buffer requirements");
        LiteRtTensorBuffer buffer = nullptr;
        check(LiteRtCreateManagedTensorBufferFromRequirements(env, &type, requirements, &buffer),
              "could not allocate MusicCoCa buffer");
        TensorBuffer handle(buffer);
        size_t bytes = 0;
        check(LiteRtGetTensorBufferPackedSize(buffer, &bytes), "could not determine MusicCoCa buffer size");
        return {name, type.element_type, bytes, std::move(handle)};
    }

    ModelFile file_;
    Compiled compiled_;
    std::vector<IOBuffer> inputs_;
    IOBuffer output_{};
    std::vector<LiteRtTensorBuffer> input_handles_;
};

std::string lowercase(const std::string & text) {
    if (text.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max() - 1)) {
        throw std::runtime_error("MusicCoCa prompt is too large");
    }
    UErrorCode status = U_ZERO_ERROR;
    Owned<UCaseMap *, ucasemap_close> map(ucasemap_open("", 0, &status));
    if (U_FAILURE(status)) {
        throw std::runtime_error("could not initialize Unicode lowercase");
    }
    const auto size = ucasemap_utf8ToLower(map.get(), nullptr, 0, text.data(), text.size(), &status);
    if (U_FAILURE(status) && status != U_BUFFER_OVERFLOW_ERROR) {
        throw std::runtime_error("could not lowercase MusicCoCa prompt");
    }
    std::string lowered(static_cast<size_t>(size), '\0');
    status = U_ZERO_ERROR;
    ucasemap_utf8ToLower(map.get(), lowered.data(), size, text.data(), text.size(), &status);
    if (U_FAILURE(status)) {
        throw std::runtime_error("could not lowercase MusicCoCa prompt");
    }
    return lowered;
}

void normalize(Embedding & embedding) {
    const float norm = std::sqrt(std::inner_product(embedding.begin(), embedding.end(), embedding.begin(), 0.0f));
    if (!std::isfinite(norm)) {
        throw std::runtime_error("non-finite MusicCoCa embedding");
    }
    if (norm > 0.0f) {
        for (auto & value : embedding) {
            value /= norm;
        }
    }
}

// NumPy RandomState uses MT19937 and emits the second polar Box-Muller
// variate first. Keep its scalar seeding, uniform conversion and pair order.
Embedding mapper_noise(uint32_t seed) {
    std::mt19937 rng(seed);
    auto uniform = [&]() {
        const auto high = rng() >> 5;
        const auto low = rng() >> 6;
        return (high * 67108864.0 + low) / 9007199254740992.0;
    };
    Embedding noise{};
    for (size_t i = 0; i < noise.size(); i += 2) {
        double x, y, radius;
        do {
            x = 2.0 * uniform() - 1.0;
            y = 2.0 * uniform() - 1.0;
            radius = x * x + y * y;
        } while (radius >= 1.0 || radius == 0.0);
        const double scale = std::sqrt(-2.0 * std::log(radius) / radius);
        noise[i] = static_cast<float>(y * scale);
        noise[i + 1] = static_cast<float>(x * scale);
    }
    return noise;
}

}  // namespace

struct MusicCoCa::Impl {
    const std::filesystem::path resources;
    Environment environment = cpu_environment();
    std::unique_ptr<sentencepiece::SentencePieceProcessor> tokenizer;
    std::unique_ptr<Tower> text, mapper, prep, music, quantizer;

    explicit Impl(const std::filesystem::path & path) : resources(path) {}

    Tower & load(std::unique_ptr<Tower> & tower, const char * file, int inputs) {
        if (!tower) {
            tower = std::make_unique<Tower>(environment.get(), resources / file, inputs);
        }
        return *tower;
    }

    StyleTokens quantize(Embedding embedding) {
        normalize(embedding);
        auto & tower = load(quantizer, "pretrained_vector_quantizer.tflite", 1);
        tower.input(size_t(0)).write(embedding.data(), embedding.size());
        StyleTokens tokens{};
        tower.run().read(tokens.data(), tokens.size());
        if (!std::all_of(tokens.begin(), tokens.end(), [](int32_t token) {
                return token >= 0 && token < codebook_size;
            })) {
            throw std::runtime_error("invalid MusicCoCa style code");
        }
        return tokens;
    }

    StyleTokens from_text(const std::string & prompt, uint32_t seed, bool map_to_audio) {
        if (!tokenizer) {
            auto next = std::make_unique<sentencepiece::SentencePieceProcessor>();
            const auto status = next->Load((resources / "spm.model").u8string());
            if (!status.ok()) {
                throw std::runtime_error("could not load MusicCoCa SentencePiece model: " + status.ToString());
            }
            tokenizer = std::move(next);
        }
        std::vector<int> labels;
        const auto status = tokenizer->Encode(lowercase(prompt), &labels);
        if (!status.ok()) {
            throw std::runtime_error("MusicCoCa prompt tokenization failed: " + status.ToString());
        }

        std::array<int32_t, text_length> ids{};
        std::array<float, text_length> padding{};
        const auto count = std::min(labels.size(), size_t(text_length - 1));
        ids[0] = 1;
        std::copy_n(labels.begin(), count, ids.begin() + 1);
        std::fill(padding.begin() + count + 1, padding.end(), 1.0f);
        auto & tower = load(text, "text_encoder.tflite", 2);
        tower.input("ids").write(ids.data(), ids.size());
        tower.input("paddings").write(padding.data(), padding.size());
        Embedding embedding{};
        tower.run().read(embedding.data(), embedding.size());

        if (map_to_audio) {
            // The mapper receives the raw text embedding.
            auto & refinement = load(mapper, "mapper.tflite", 2);
            const auto noise = mapper_noise(seed);
            refinement.input("args_0").write(embedding.data(), embedding.size());
            refinement.input("args_1").write(noise.data(), noise.size());
            refinement.run().read(embedding.data(), embedding.size());
        }
        normalize(embedding);
        return quantize(embedding);
    }

    StyleTokens from_audio(const std::filesystem::path & path) {
        const auto stereo = read_wav_stereo(path, music_sample_rate);
        const size_t samples = stereo.size() / 2;
        auto & frontend = load(prep, "audio_preprocessor.tflite", 1);
        auto & tower = load(music, "music_encoder.tflite", 1);
        Embedding pooled{};
        std::vector<float> clip(clip_samples);
        std::vector<float> features(992 * 128);
        size_t count = 0;
        for (size_t begin = 0; begin < samples; begin += clip_samples) {
            const auto span = std::min(samples - begin, clip_samples);
            for (size_t i = 0; i < span; ++i) {
                const auto j = 2 * (begin + i);
                clip[i] = 0.5f * (stereo[j] + stereo[j + 1]);
            }
            std::fill(clip.begin() + span, clip.end(), 0.0f);
            frontend.input(size_t(0)).write(clip.data(), clip.size());
            frontend.run().read(features.data(), features.size());
            tower.input(size_t(0)).write(features.data(), features.size());
            Embedding embedding{};
            tower.run().read(embedding.data(), embedding.size());
            std::transform(pooled.begin(), pooled.end(), embedding.begin(), pooled.begin(),
                           [](float a, float b) { return a + b; });
            ++count;
        }
        for (auto & value : pooled) {
            value /= static_cast<float>(count);
        }
        normalize(pooled);
        return quantize(pooled);
    }
};

MusicCoCa::MusicCoCa(const std::filesystem::path & resources)
    : impl_(std::make_unique<Impl>(resources)) {}
MusicCoCa::~MusicCoCa() = default;
StyleTokens MusicCoCa::from_text(const std::string & text, uint32_t seed, bool map_to_audio) {
    return impl_->from_text(text, seed, map_to_audio);
}
StyleTokens MusicCoCa::from_audio(const std::filesystem::path & path) {
    return impl_->from_audio(path);
}

}  // namespace mrt
