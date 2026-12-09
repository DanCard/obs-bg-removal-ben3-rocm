#pragma once

#include "ben3_engine.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace ben3 {

class Ben3RocmBackend {
public:
    Ben3RocmBackend();
    ~Ben3RocmBackend();

    Ben3RocmBackend(const Ben3RocmBackend&) = delete;
    Ben3RocmBackend& operator=(const Ben3RocmBackend&) = delete;

    bool init(const std::string& gguf_path, int width, int height,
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
