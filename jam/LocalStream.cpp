#include "LocalStream.h"
#include "LocalRuntime.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mrtjam {
namespace {

static_assert(sampleRate == MRT_STREAM_SAMPLE_RATE_V1);
static_assert(framesPerPacket == MRT_STREAM_BLOCK_FRAMES_V1);
static_assert(samplesPerPacket == MRT_STREAM_CHANNELS_V1 * MRT_STREAM_BLOCK_FRAMES_V1);
static_assert(MRT_STREAM_LEAD_V1 < slots);

std::filesystem::path environmentPath(const char* name, const std::filesystem::path& fallback) {
  auto value = mrtjam::environmentPath(name);
  return value.empty() ? fallback : value;
}

}

std::filesystem::path localRuntimeDirectory() { return mrtjam::environmentPath("MRT_JAM_LOCAL_RUNTIME"); }

struct LocalStream::Impl {
  std::unique_ptr<LocalRuntime> runtime;
  const mrt_stream_api_v1* api = nullptr;
  std::unique_ptr<mrt_stream, decltype(mrt_stream_api_v1::destroy)> stream{nullptr, nullptr};
  std::unique_ptr<StyleWorker> styles;
  std::array<float, samplesPerPacket> pcm{};

  Impl(const StartOptions& options, const LivePrompts& prompts) {
    if (options.model != 0) throw std::invalid_argument("Local Jam uses the MRT3 base checkpoint");
    const auto directory = std::filesystem::absolute(options.localRuntime);
    const auto requested = options.backend.empty() ? environmentText("MRT_BACKEND") : options.backend;
    const auto models = std::filesystem::absolute(environmentPath("MRT_MODELS_DIR", directory / "models"));
    const auto q4 = models / "magenta-realtime-3-base-Q4_K_M.gguf";
    const auto fallback = std::filesystem::is_regular_file(q4) ? q4 : models / "magenta-realtime-3-base-Q8_0.gguf";
    const auto model = std::filesystem::absolute(
        !options.modelFile.empty() ? options.modelFile : environmentPath("MRT_MODEL", fallback));
    const auto codec = std::filesystem::absolute(
        !options.codecFile.empty() ? options.codecFile : environmentPath("MRT_CODEC", models / "spectrostream-mrt3-F32.gguf"));
    const auto musiccoca = std::filesystem::absolute(
        !options.musiccocaDirectory.empty() ? options.musiccocaDirectory
                                            : environmentPath("MRT_MUSICCOCA", models / "resources/musiccoca"));
    if (!std::filesystem::is_regular_file(model) || !std::filesystem::is_regular_file(codec))
      throw std::runtime_error(options.modelFile.empty() ? "Point MRT_MODELS_DIR at the local MRT3 model and codec GGUFs"
                                                         : "Download the models before starting");

    runtime = std::make_unique<LocalRuntime>(directory, RuntimeModels{model, codec, musiccoca}, requested);
    api = runtime->api<mrt_stream_api_v1>("mrt_get_stream_api", MRT_STREAM_ABI_VERSION_1);
    styles = std::make_unique<StyleWorker>(*api, runtime->context());

    mrt_stream_config_v1 initial{sizeof(initial)};
    api->config_init(&initial);
    initial.role = options.role;
    initial.temperature = options.controls.temperature;
    initial.top_k = static_cast<uint32_t>(options.controls.topK);
    initial.style_guidance = options.controls.styleGuidance;
    initial.audio_guidance = options.controls.audioGuidance;
    initial.role_guidance = options.controls.roleGuidance;
    const auto tokens = styles->encode(prompts);
    std::copy(tokens.begin(), tokens.end(), initial.style_tokens);
    mrt_error_v1 error{sizeof(error)};
    mrt_stream* createdStream = nullptr;
    check(api->create(&runtime->context(), &initial, &createdStream, &error), error);
    stream = {createdStream, api->destroy};
    styles->start();
  }
};

LocalStream::LocalStream(const StartOptions& options, const LivePrompts& prompts)
    : impl_(std::make_unique<Impl>(options, prompts)) {}
LocalStream::~LocalStream() = default;

std::string LocalStream::device() const { return impl_->runtime->device(); }

void LocalStream::setStyles(LivePrompts prompts) { impl_->styles->submit(std::move(prompts)); }

std::optional<std::string> LocalStream::applyStyles() {
  auto next = impl_->styles->take();
  if (!next) return std::nullopt;
  if (!next->error.empty()) return "Could not apply style. " + next->error;
  mrt_error_v1 error{sizeof(error)};
  check(impl_->api->set_style(impl_->stream.get(), next->tokens.data(), next->tokens.size(), &error), error);
  return std::string{};
}

void LocalStream::setControls(const SoundControls& controls) {
  mrt_stream_controls_v1 next{sizeof(next)};
  impl_->api->controls_init(&next);
  next.temperature = controls.temperature;
  next.top_k = static_cast<uint32_t>(controls.topK);
  next.style_guidance = controls.styleGuidance;
  next.audio_guidance = controls.audioGuidance;
  next.role_guidance = controls.roleGuidance;
  mrt_error_v1 error{sizeof(error)};
  check(impl_->api->set_controls(impl_->stream.get(), &next, &error), error);
}

StereoPacket LocalStream::reply() {
  mrt_error_v1 error{sizeof(error)};
  check(impl_->api->reply(impl_->stream.get(), impl_->pcm.data(), framesPerPacket, &error), error);
  StereoPacket out;
  std::transform(impl_->pcm.begin(), impl_->pcm.end(), out.begin(), [](float value) {
    const auto clamped = std::clamp(value * .5f, -1.f, 1.f);
    return static_cast<int16_t>(std::min(std::lround(clamped * 32768.f), 32767L));
  });
  return out;
}

void LocalStream::advance(const StereoPacket& input, mrt_stream_timing_v1* timing) {
  std::transform(input.begin(), input.end(), impl_->pcm.begin(), [](int16_t sample) { return sample / 32768.f; });
  mrt_error_v1 error{sizeof(error)};
  check(impl_->api->advance(impl_->stream.get(), impl_->pcm.data(), framesPerPacket, timing, &error), error);
}

}
