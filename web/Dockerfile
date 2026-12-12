FROM nvidia/cuda:13.0.1-devel-ubuntu24.04 AS build

ARG BUILD_JOBS=8
ARG CUDA_ARCHITECTURES=121
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake git libicu-dev libsentencepiece-dev ninja-build python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/litert \
    && /opt/litert/bin/pip install --no-deps --no-cache-dir ai-edge-litert==2.4.1 \
    && git clone --depth 1 --filter=blob:none --sparse --branch v2.4.1 \
       https://github.com/google-ai-edge/LiteRT.git /litert-sdk \
    && git -C /litert-sdk sparse-checkout set litert/c litert/build_common \
    && mkdir -p /opt/mrt/lib \
    && install -m 644 /opt/litert/lib/python*/site-packages/ai_edge_litert/libLiteRt.so /opt/mrt/lib/

WORKDIR /src
COPY CMakeLists.txt ./
COPY src src
COPY include include
COPY vendor vendor
COPY ggml ggml
RUN --mount=type=cache,target=/build,sharing=locked \
    stub="$(find /usr/local/cuda/targets -path '*/stubs/libcuda.so' -print -quit)" \
    && test -n "$stub" && mkdir -p /cuda-link \
    && ln -s "$stub" /cuda-link/libcuda.so.1 \
    && cmake -S . -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DMRT_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" -DGGML_CUDA_GRAPHS=ON \
      -DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/cuda-link \
      -DMRT_MUSICCOCA=ON -DMRT_LITERT_INCLUDE_DIR=/litert-sdk \
      -DMRT_LITERT_LIBRARY=/opt/mrt/lib/libLiteRt.so \
    && cmake --build /build --target mrt-generate -j "${BUILD_JOBS}" \
    && cp /build/bin/mrt-generate /opt/mrt/ \
    && cp -P /build/ggml/src/libggml*.so* /build/ggml/src/ggml-cuda/libggml-cuda.so* /opt/mrt/lib/

FROM nvidia/cuda:13.0.1-runtime-ubuntu24.04 AS runtime-base
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 libicu74 libsentencepiece0 python3-aiohttp \
    && rm -rf /var/lib/apt/lists/*
ENV LD_LIBRARY_PATH=/opt/mrt/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    PYTHONUNBUFFERED=1
WORKDIR /app

FROM runtime-base AS runtime
COPY --from=build /opt/mrt /opt/mrt
COPY web/server.py .
COPY --chown=65532:65532 web/static static
USER 65532:65532
EXPOSE 8765
CMD ["python3", "server.py"]
