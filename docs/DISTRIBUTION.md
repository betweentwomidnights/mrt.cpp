# Darius runtime packaging

The initial Windows workflow builds the same portable GGML layout as the sibling gary4local runtimes. It produces a core archive, separate CUDA and Vulkan backend archives, a standalone archive, and `SHA256SUMS`. Core-only staging checks that `darius-server --props` can discover a CPU backend without a GPU DLL. Windows uses the official LiteRT CPU runtime and app-local Visual C++ DLLs. The workflow retains archives as CI artifacts until the release and installer pin have been verified.

For the first installer integration, use the native Darius server's `/health` and `/props` probes, Q4_K_M generation weights, the SpectroStream codec, and the MusicCoCa resources. The installer manifest needs explicit model asset URLs and checksums. Point both the native Jam client and the future gary4juce offline adapter at that service. Keep the development Spark bridge available while validating live styling, recovery, and timing parity. The current V1 DLL covers offline embedding, with local streaming ABI work still separate.

Release archives also require a project `LICENSE` under the existing gary4local runtime contract. Dependency notices and upstream asset terms are separate from the license chosen for the project's own code. Development archives carry an explicit `dev` name and a dirty build marker so they cannot be mistaken for a release pin.
