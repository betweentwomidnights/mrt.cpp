// RIFF parsing and Kaiser polyphase resampling adapted from sa3.cpp.
// See vendor/sa3.LICENSE for the original MIT license.
#include "wav.h"

#include "spectrostream.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace mrt {
namespace {

uint16_t u16(const uint8_t * p) {
    return uint16_t(p[0]) | uint16_t(p[1]) << 8;
}

uint32_t u32(const uint8_t * p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

float decode_sample(const uint8_t * p, int bits, bool floating_point) {
    if (floating_point) {
        if (bits == 32) {
            float value;
            const uint32_t code = u32(p);
            std::memcpy(&value, &code, sizeof(value));
            return value;
        }
        double value;
        const uint64_t code = uint64_t(u32(p)) | uint64_t(u32(p + 4)) << 32;
        std::memcpy(&value, &code, sizeof(value));
        return static_cast<float>(value);
    }
    if (bits == 8) return (int(p[0]) - 128) / 128.0f;
    if (bits == 16) return int16_t(u16(p)) / 32768.0f;
    if (bits == 24) {
        const int32_t low = u16(p);
        return (low + int32_t(int8_t(p[2])) * 65536) / 8388608.0f;
    }
    return int32_t(u32(p)) / 2147483648.0f;
}

double bessel_i0(double x) {
    double sum = 1.0, term = 1.0;
    for (int k = 1; k < 50; ++k) {
        term *= x * x / (4.0 * k * k);
        sum += term;
        if (term < sum * 1e-16) break;
    }
    return sum;
}

std::vector<float> resample(const std::vector<float> & stereo, int rate, int target_rate) {
    const int gcd = std::gcd(rate, target_rate);
    const int up = target_rate / gcd, down = rate / gcd;
    const int scale = std::max(up, down), half = 10 * scale;
    constexpr double pi = 3.14159265358979323846;
    const double beta_norm = bessel_i0(5.0);
    std::vector<float> taps(2 * half + 1);
    double sum = 0.0;
    for (int i = -half; i <= half; ++i) {
        const double x = double(i) / scale;
        const double position = double(i) / half;
        const double sinc = i == 0 ? 1.0 : std::sin(pi * x) / (pi * x);
        const double window = bessel_i0(5.0 * std::sqrt(std::max(0.0, 1.0 - position * position))) / beta_norm;
        const double tap = sinc * window / scale;
        taps[i + half] = static_cast<float>(tap);
        sum += tap;
    }
    for (auto & tap : taps) {
        tap *= static_cast<float>(up / sum);
    }

    const int64_t count = stereo.size() / 2;
    const int64_t new_count = (count * up + down - 1) / down;
    if (uint64_t(new_count) > std::vector<float>().max_size() / 2) {
        throw std::runtime_error("resampled WAV is too large");
    }
    std::vector<float> result(size_t(new_count) * 2);
    for (int64_t i = 0; i < new_count; ++i) {
        const int64_t center = i * down;
        const int64_t first = std::max<int64_t>(0, (center - half + up - 1) / up);
        const int64_t last = std::min(count - 1, (center + half) / up);
        for (int64_t j = first; j <= last; ++j) {
            const float tap = taps[half + center - j * up];
            result[2 * i] += stereo[2 * j] * tap;
            result[2 * i + 1] += stereo[2 * j + 1] * tap;
        }
    }
    return result;
}

}  // namespace

std::vector<float> read_wav_stereo(const std::filesystem::path & path, int sample_rate) {
    if (sample_rate < 1000 || sample_rate > 384000) {
        throw std::runtime_error("invalid output sample rate");
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size < 12 || uint64_t(size) > uint64_t(std::numeric_limits<uint32_t>::max()) + 8) {
        throw std::runtime_error("cannot read RIFF/WAVE: " + path.string());
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char *>(bytes.data()), size)
        || std::memcmp(bytes.data(), "RIFF", 4) || std::memcmp(bytes.data() + 8, "WAVE", 4)) {
        throw std::runtime_error("invalid RIFF/WAVE: " + path.string());
    }

    int format = 0, channels = 0, bits = 0, frame_bytes = 0;
    uint32_t rate = 0;
    const uint8_t * samples = nullptr;
    size_t data_size = 0;
    for (size_t pos = 12; bytes.size() - pos >= 8;) {
        const uint8_t * chunk = bytes.data() + pos;
        const size_t length = u32(chunk + 4);
        pos += 8;
        if (length > bytes.size() - pos) {
            throw std::runtime_error("truncated WAV chunk: " + path.string());
        }
        const uint8_t * data = bytes.data() + pos;
        if (!std::memcmp(chunk, "fmt ", 4)) {
            if (length < 16) {
                throw std::runtime_error("short WAV format chunk");
            }
            format = u16(data);
            channels = u16(data + 2);
            rate = u32(data + 4);
            frame_bytes = u16(data + 12);
            bits = u16(data + 14);
            if (format == 0xfffe && length >= 40) {
                format = u16(data + 24);
            }
        } else if (!std::memcmp(chunk, "data", 4)) {
            samples = data;
            data_size = length;
        }
        pos += length;
        if ((length & 1) && pos < bytes.size()) ++pos;
    }
    const bool pcm = format == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32);
    const bool floating_point = format == 3 && (bits == 32 || bits == 64);
    if ((!pcm && !floating_point) || channels < 1 || channels > 2 || rate < 1000 || rate > 384000
        || frame_bytes != channels * (bits / 8) || !samples || data_size == 0 || data_size % frame_bytes) {
        throw std::runtime_error("expected nonempty mono or stereo PCM/float WAV: " + path.string());
    }
    const size_t count = data_size / frame_bytes;
    std::vector<float> stereo(count * 2);
    for (size_t i = 0; i < count; ++i) {
        const auto * sample = samples + i * frame_bytes;
        stereo[2 * i] = decode_sample(sample, bits, floating_point);
        stereo[2 * i + 1] = channels == 1 ? stereo[2 * i]
            : decode_sample(sample + bits / 8, bits, floating_point);
    }
    if (!std::all_of(stereo.begin(), stereo.end(), [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("non-finite PCM in WAV: " + path.string());
    }
    if (rate != static_cast<uint32_t>(sample_rate)) {
        stereo = resample(stereo, rate, sample_rate);
        if (!std::all_of(stereo.begin(), stereo.end(), [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("non-finite PCM after resampling: " + path.string());
        }
    }
    for (auto & value : stereo) {
        value = std::clamp(value, -1.0f, 1.0f);
    }
    return stereo;
}

std::vector<float> read_wav_48k(const std::filesystem::path & path) {
    return read_wav_stereo(path, codec_sample_rate);
}

void write_wav_48k(const std::filesystem::path & path, const std::vector<float> & stereo,
                   bool floating_point) {
    const uint32_t sample_bytes = floating_point ? 4 : 2;
    const uint32_t header_size = floating_point ? 48 : 36;
    if (stereo.empty() || stereo.size() % 2 ||
        stereo.size() > (std::numeric_limits<uint32_t>::max() - header_size) / sample_bytes ||
        !std::all_of(stereo.begin(), stereo.end(), [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("invalid or oversized stereo WAV output");
    }
    if (std::filesystem::exists(path)) {
        throw std::runtime_error("WAV output already exists: " + path.string());
    }

    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot open WAV output: " + path.string());
    }
    auto little_endian = [&](uint32_t value, unsigned n) {
        for (unsigned i = 0; i < n; ++i) {
            file.put(static_cast<char>((value >> (8 * i)) & 255));
        }
    };
    const uint32_t data_bytes = stereo.size() * sample_bytes;
    file.write("RIFF", 4);
    little_endian(header_size + data_bytes, 4);
    file.write("WAVEfmt ", 8);
    little_endian(16, 4);
    little_endian(floating_point ? 3 : 1, 2);
    little_endian(2, 2);
    little_endian(codec_sample_rate, 4);
    little_endian(codec_sample_rate * 2 * sample_bytes, 4);
    little_endian(2 * sample_bytes, 2);
    little_endian(sample_bytes * 8, 2);
    if (floating_point) {
        file.write("fact", 4);
        little_endian(4, 4);
        little_endian(stereo.size() / 2, 4);
    }
    file.write("data", 4);
    little_endian(data_bytes, 4);

    for (float value : stereo) {
        if (floating_point) {
            uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            little_endian(bits, 4);
        } else {
            const auto sample = std::lround(32768.0f * std::clamp(value, -1.0f, 1.0f));
            little_endian(static_cast<uint16_t>(std::min(sample, 32767L)), 2);
        }
    }
    file.close();
    if (!file) {
        throw std::runtime_error("WAV output write failed: " + path.string());
    }
}

}  // namespace mrt
