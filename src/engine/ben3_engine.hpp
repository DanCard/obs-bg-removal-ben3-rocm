#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ben3 {

enum class BackendMode {
    Auto,    // Prefer native ROCm 10.2 HIP+MIOpen, then Vulkan, then CPU
    Rocm,    // Require native ROCm 10.2 HIP+MIOpen backend
    Vulkan,  // Require ggml Vulkan GPU/iGPU
    Hip,     // Alias for Rocm
    Cpu,     // Force ggml CPU only
};

enum class ConvMode {
    Direct,  // ggml_conv_2d_direct (low VRAM)
    Im2Col,  // ggml_conv_2d (im2col + FP16 GEMM / KHR_coopmat / rocBLAS)
    Hybrid,  // Im2Col for small/medium spatial maps, Direct for full-res 384x512
};

struct RopeTables {
    int width = 0;
    int height = 0;
    int num_tokens = 0;  // 5 prefix + (width/16)*(height/16)
    int head_dim = 64;
    std::vector<float> cos_data;  // [num_tokens * head_dim]
    std::vector<float> sin_data;  // [num_tokens * head_dim]
};

RopeTables compute_rope_tables(int width, int height, int patch_size = 16,
                               int head_dim = 64, int num_prefix = 5,
                               float rope_theta = 100.0f);

void preprocess_rgb_u8(const uint8_t* rgb_hwc, int width, int height,
                       float* out_chw);

struct InferResult {
    int best_mask_idx = 0;
    float scores[3] = {0.0f, 0.0f, 0.0f};
    double infer_ms = 0.0;
};

struct EngineStats {
    std::string backend_name;
    int width = 0;
    int height = 0;
    int n_splits = 0;
    int n_copies = 0;
    size_t weight_bytes = 0;
    size_t compute_bytes = 0;
};

class Ben3Engine {
public:
    Ben3Engine();
    ~Ben3Engine();

    Ben3Engine(const Ben3Engine&) = delete;
    Ben3Engine& operator=(const Ben3Engine&) = delete;

    bool init(const std::string& gguf_path, int width, int height,
              BackendMode mode = BackendMode::Auto,
              ConvMode conv_mode = ConvMode::Direct,
              std::string* err_out = nullptr);

    bool set_resolution(int width, int height, std::string* err_out = nullptr);

    bool infer_rgb_u8(const uint8_t* rgb_hwc, float* out_alpha,
                      InferResult* res_out = nullptr);

    bool infer_chw_f32(const float* chw_normalized, float* out_alpha,
                       InferResult* res_out = nullptr);

    EngineStats stats() const;
    int width() const;
    int height() const;

    void profile_one_frame(const uint8_t* rgb_hwc);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ben3
