#pragma once

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace mrt {

std::string_view backend_device_name(std::string_view name);

inline void default_codec_precision(const std::string & backend) {
    if ((backend != "cuda" && backend.compare(0, 4, "CUDA") != 0) || std::getenv("GGML_CUDA_TF32")) {
        return;
    }
    // The pinned GGML fork reads this when it creates its cuBLAS handles.
#ifdef _WIN32
    const int result = _putenv_s("GGML_CUDA_TF32", "0");
#else
    const int result = setenv("GGML_CUDA_TF32", "0", 0);
#endif
    if (result != 0) {
        throw std::runtime_error("could not configure CUDA codec precision");
    }
}

template <typename T>
T number(const std::string & value) {
    T result{};
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        throw std::runtime_error("invalid number: " + value);
    }
    return result;
}

template <size_t N>
std::array<int32_t, N> parse_row(const std::string & line, const std::string & location) {
    std::array<int32_t, N> values{};
    std::istringstream input(line);
    for (auto & value : values) {
        if (!(input >> value)) {
            throw std::runtime_error(location + ": expected " + std::to_string(N) + " integers");
        }
    }
    std::string extra;
    if (input >> extra) {
        throw std::runtime_error(location + ": expected exactly " + std::to_string(N) + " integers");
    }
    return values;
}

}  // namespace mrt
