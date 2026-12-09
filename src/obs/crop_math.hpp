#pragma once

#include <algorithm>
#include <cstdint>

namespace ben3 {

struct CropConfig {
    uint32_t src_w = 1280;
    uint32_t src_h = 720;
    uint32_t model_w = 384;
    uint32_t model_h = 512;
    int32_t offset_x = 0;
    int32_t offset_y = 0;
    bool crop_output = true;  // true: output 1:1 cropped box; false: full frame with outside alpha=0
};

struct CropGeometry {
    // Pixel rectangle sampled from the source frame
    uint32_t crop_x = 0;
    uint32_t crop_y = 0;
    uint32_t crop_w = 0;
    uint32_t crop_h = 0;

    // Filter output dimensions reported to OBS
    uint32_t out_w = 0;
    uint32_t out_h = 0;

    // UV transform for blitting source -> model staging surface (size model_w x model_h)
    float stage_mul_x = 1.0f;
    float stage_mul_y = 1.0f;
    float stage_add_x = 0.0f;
    float stage_add_y = 0.0f;

    // UV transform for sampling source texture during final composite
    float src_mul_x = 1.0f;
    float src_mul_y = 1.0f;
    float src_add_x = 0.0f;
    float src_add_y = 0.0f;

    // UV transform for sampling mask texture during final composite
    // (AddressU/V = Border 00000000 zeroes alpha outside [0, 1])
    float mask_mul_x = 1.0f;
    float mask_mul_y = 1.0f;
    float mask_add_x = 0.0f;
    float mask_add_y = 0.0f;
};

inline CropGeometry compute_crop_geometry(const CropConfig& cfg) {
    CropGeometry g;
    if (cfg.src_w == 0 || cfg.src_h == 0 || cfg.model_w == 0 || cfg.model_h == 0) {
        return g;
    }

    // Direct 1:1 crop when source is at least as large as the model input;
    // clamp cleanly if source is smaller.
    g.crop_w = std::min(cfg.src_w, cfg.model_w);
    g.crop_h = std::min(cfg.src_h, cfg.model_h);

    const int32_t max_x = static_cast<int32_t>(cfg.src_w - g.crop_w);
    const int32_t max_y = static_cast<int32_t>(cfg.src_h - g.crop_h);
    const int32_t cx = (max_x / 2) + cfg.offset_x;
    const int32_t cy = (max_y / 2) + cfg.offset_y;

    g.crop_x = static_cast<uint32_t>(std::clamp(cx, 0, max_x));
    g.crop_y = static_cast<uint32_t>(std::clamp(cy, 0, max_y));

    const float inv_sw = 1.0f / static_cast<float>(cfg.src_w);
    const float inv_sh = 1.0f / static_cast<float>(cfg.src_h);

    g.stage_mul_x = static_cast<float>(g.crop_w) * inv_sw;
    g.stage_mul_y = static_cast<float>(g.crop_h) * inv_sh;
    g.stage_add_x = static_cast<float>(g.crop_x) * inv_sw;
    g.stage_add_y = static_cast<float>(g.crop_y) * inv_sh;

    if (cfg.crop_output) {
        g.out_w = g.crop_w;
        g.out_h = g.crop_h;

        g.src_mul_x = g.stage_mul_x;
        g.src_mul_y = g.stage_mul_y;
        g.src_add_x = g.stage_add_x;
        g.src_add_y = g.stage_add_y;

        g.mask_mul_x = 1.0f;
        g.mask_mul_y = 1.0f;
        g.mask_add_x = 0.0f;
        g.mask_add_y = 0.0f;
    } else {
        g.out_w = cfg.src_w;
        g.out_h = cfg.src_h;

        g.src_mul_x = 1.0f;
        g.src_mul_y = 1.0f;
        g.src_add_x = 0.0f;
        g.src_add_y = 0.0f;

        // Map full-frame UV in [crop_x/src_w .. (crop_x+crop_w)/src_w] -> [0 .. 1]
        g.mask_mul_x = static_cast<float>(cfg.src_w) / static_cast<float>(g.crop_w);
        g.mask_mul_y = static_cast<float>(cfg.src_h) / static_cast<float>(g.crop_h);
        g.mask_add_x = -static_cast<float>(g.crop_x) / static_cast<float>(g.crop_w);
        g.mask_add_y = -static_cast<float>(g.crop_y) / static_cast<float>(g.crop_h);
    }

    return g;
}

}  // namespace ben3
