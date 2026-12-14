#pragma once

#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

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

#ifdef _LIBCPP_VERSION
// Apple's libc++ has no floating-point from_chars for the deployment targets
// we ship. strtod is the fallback, held to from_chars's rules: no leading
// whitespace or '+', and the whole string must be the number. These tools
// never call setlocale, so the decimal point is '.'.
template <typename T>
bool parse_floating(const std::string & value, T & result) {
    if (value.empty() || std::isspace(static_cast<unsigned char>(value.front())) || value.front() == '+') {
        return false;
    }
    char * end = nullptr;
    errno = 0;
    const double parsed = std::strtod(value.c_str(), &end);
    if (errno == ERANGE || end != value.c_str() + value.size()
        || (std::isfinite(parsed) && std::abs(parsed) > std::numeric_limits<T>::max())) {
        return false;
    }
    result = static_cast<T>(parsed);
    return true;
}
#endif

template <typename T>
T number(const std::string & value) {
    T result{};
#ifdef _LIBCPP_VERSION
    if constexpr (std::is_floating_point_v<T>) {
        if (!parse_floating(value, result)) {
            throw std::runtime_error("invalid number: " + value);
        }
        return result;
    } else
#endif
    {
        const auto end = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), end, result);
        if (parsed.ec != std::errc{} || parsed.ptr != end) {
            throw std::runtime_error("invalid number: " + value);
        }
        return result;
    }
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
