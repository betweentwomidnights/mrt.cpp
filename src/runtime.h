#pragma once

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <memory>
#include <string>
#include <vector>

namespace mrt {

template <typename T, void (*Free)(T *)>
using Handle = std::unique_ptr<T, decltype(Free)>;
using Context = Handle<ggml_context, ggml_free>;
using Backend = Handle<ggml_backend, ggml_backend_free>;
using Buffer = Handle<ggml_backend_buffer, ggml_backend_buffer_free>;
using Allocator = Handle<ggml_gallocr, ggml_gallocr_free>;
using Tensor = ggml_tensor;

void load_backends();
Backend open_backend(const std::string & name, int threads);
Allocator graph_allocator(ggml_backend_t backend);
constexpr size_t default_graph_nodes = 4096;
std::vector<uint8_t> graph_arena(size_t nodes = default_graph_nodes);

struct Graph {
    Context ctx;
    ggml_cgraph * graph;

    explicit Graph(std::vector<uint8_t> & arena, size_t nodes = default_graph_nodes);
    Tensor * input(int count, ggml_type type = GGML_TYPE_I32);
    void append(Tensor * tensor);
    void allocate(ggml_gallocr_t allocator);
    void compute(ggml_backend_t backend);
};

// A string from a GGUF's metadata, or an empty string if it has no such key.
std::string gguf_string(const std::string & path, const std::string & key);

class Weights {
public:
    Weights(ggml_backend_t backend, const std::string & path, const std::string & architecture,
            int count, bool reduced_precision = false);
    Tensor * find(const std::string & name) const;
    size_t size() const;

private:
    Context context_{nullptr, ggml_free};
    Buffer buffer_{nullptr, ggml_backend_buffer_free};
};

}  // namespace mrt
