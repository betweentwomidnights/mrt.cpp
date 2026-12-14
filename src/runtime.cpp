#include "runtime.h"
#include "cli.h"
#include "gguf.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string_view>

#ifdef MRT_COLOCATED_BACKENDS
#include <filesystem>
#include <windows.h>
#endif

namespace mrt {

std::string_view backend_device_name(std::string_view name) {
    if (name == "cpu") return "CPU";
    if (name == "cuda") return "CUDA0";
    if (name == "vulkan") return "Vulkan0";
    // gary4local passes ggml's Metal registry name for every native service.
    if (name == "metal" || name == "MTL") return "MTL0";
    const auto length = name.find_first_of("0123456789");
    if (length == std::string_view::npos) return {};
    const auto prefix = name.substr(0, length);
    if ((prefix == "CUDA" || prefix == "Vulkan" || prefix == "MTL") && name.find_first_not_of("0123456789", length) == std::string_view::npos) {
        return name;
    }
    return {};
}

namespace {

// GGML v1.2.0 sends 5-8 column matmuls on coopmat2 Vulkan devices to narrow
// tiles (llama.cpp#31990). That roughly doubled SpectroStream's per-block
// encode time on an RTX 5070 and slowed decode by about 40%. The previous
// matrix-vector path is also slightly faster for the transformer. GGML only
// checks whether the variable exists, so MRT_VULKAN_NARROW_MUL_MAT=1 opts back
// in. GGML reads this when it creates a device.
void default_vulkan_matmul_tiles() {
    if (std::getenv("GGML_VK_DISABLE_NARROW_MUL_MAT")) return;
    if (const char * narrow = std::getenv("MRT_VULKAN_NARROW_MUL_MAT"); narrow && std::string_view(narrow) == "1") return;
#ifdef _WIN32
    const int result = _putenv_s("GGML_VK_DISABLE_NARROW_MUL_MAT", "1");
#else
    const int result = setenv("GGML_VK_DISABLE_NARROW_MUL_MAT", "1", 0);
#endif
    if (result != 0) {
        throw std::runtime_error("could not configure Vulkan matmul tiles");
    }
}

}  // namespace

void load_backends() {
    static std::once_flag backends;
    std::call_once(backends, [] {
        default_vulkan_matmul_tiles();
#ifdef MRT_COLOCATED_BACKENDS
        // A host can load mrt-runtime.dll from outside the executable directory.
        static const wchar_t module_anchor = 0;
        HMODULE module = nullptr;
        if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               &module_anchor, &module)) {
            std::wstring path(32768, L'\0');
            const DWORD size = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
            if (size && size < path.size()) {
                path.resize(size);
                ggml_backend_load_all_from_path(std::filesystem::path(path).parent_path().u8string().c_str());
                return;
            }
        }
#endif
        ggml_backend_load_all();
    });
}

Backend open_backend(const std::string & name, int threads) {
    const auto device_name = std::string(backend_device_name(name));
    if (device_name.empty()) throw std::invalid_argument("invalid GGML backend: " + name);
    load_backends();
    Backend backend(ggml_backend_init_by_name(device_name.c_str(), nullptr), ggml_backend_free);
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


Allocator graph_allocator(ggml_backend_t backend) {
    return Allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)),
                     ggml_gallocr_free);
}

std::vector<uint8_t> graph_arena(size_t nodes) {
    return std::vector<uint8_t>(nodes * ggml_tensor_overhead()
                                + ggml_graph_overhead_custom(nodes, false));
}

Graph::Graph(std::vector<uint8_t> & arena, size_t nodes)
    : ctx(ggml_init({arena.size(), arena.data(), true}), ggml_free),
      graph(ggml_new_graph_custom(ctx.get(), nodes, false)) {}

Tensor * Graph::input(int count, ggml_type type) {
    auto * tensor = ggml_new_tensor_1d(ctx.get(), type, count);
    ggml_set_input(tensor);
    return tensor;
}

void Graph::append(Tensor * tensor) {
    ggml_build_forward_expand(graph, tensor);
}

void Graph::allocate(ggml_gallocr_t allocator) {
    if (!ggml_gallocr_alloc_graph(allocator, graph)) {
        throw std::runtime_error("could not allocate the GGML graph");
    }
}

void Graph::compute(ggml_backend_t backend) {
    const auto status = ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("GGML graph failed: ") + ggml_status_to_string(status));
    }
}

Weights::Weights(ggml_backend_t backend, const std::string & path,
                 const std::string & architecture, int count, bool reduced_precision) {
    ggml_context * tensor_context = nullptr;
    Handle<gguf_context, gguf_free> file(
        gguf_init_from_file(path.c_str(), {true, &tensor_context}), gguf_free);
    context_.reset(tensor_context);
    if (!file) {
        throw std::runtime_error("could not read GGUF: " + path);
    }
    const auto arch = gguf_find_key(file.get(), "general.architecture");
    const auto version = gguf_find_key(file.get(), (architecture + ".layout_version").c_str());
    if (arch < 0 || gguf_get_kv_type(file.get(), arch) != GGUF_TYPE_STRING
        || std::string(gguf_get_val_str(file.get(), arch)) != architecture
        || version < 0 || gguf_get_kv_type(file.get(), version) != GGUF_TYPE_UINT32
        || gguf_get_val_u32(file.get(), version) != 1
        || gguf_get_n_tensors(file.get()) != count) {
        throw std::runtime_error("expected a " + architecture + " GGUF with tensor layout version 1");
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
        const auto type = gguf_get_tensor_type(file.get(), i);
        const bool supported = type == GGML_TYPE_F32 ||
            (reduced_precision && (type == GGML_TYPE_F16 || type == GGML_TYPE_Q8_0 ||
                                   type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K));
        if (!supported
            || data_offset > length || offset > length - data_offset
            || size > length - data_offset - offset) {
            throw std::runtime_error("unsupported or truncated GGUF tensor data");
        }
    }

    buffer_.reset(ggml_backend_alloc_ctx_tensors(context_.get(), backend));
    if (!buffer_) {
        throw std::runtime_error("could not allocate " + architecture + " weights");
    }
    ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<char> bytes(8 * 1024 * 1024);
    for (int64_t i = 0; i < gguf_get_n_tensors(file.get()); ++i) {
        auto * tensor = ggml_get_tensor(context_.get(), gguf_get_tensor_name(file.get(), i));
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


Tensor * Weights::find(const std::string & name) const {
    return ggml_get_tensor(context_.get(), name.c_str());
}

size_t Weights::size() const {
    return ggml_backend_buffer_get_size(buffer_.get());
}

}  // namespace mrt
