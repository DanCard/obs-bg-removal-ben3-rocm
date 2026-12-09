#include "crop_math.hpp"

#include <cmath>
#include <cstdio>

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg); \
            return 1;                                                            \
        }                                                                        \
    } while (0)

#define CHECK_NEAR(a, b, eps, msg) CHECK(std::fabs((a) - (b)) < (eps), msg)

int main() {
    // 1. Default 1280x720 webcam -> direct 1:1 384x512 center crop (crop_output=true)
    {
        ben3::CropConfig cfg;
        cfg.src_w = 1280;
        cfg.src_h = 720;
        cfg.model_w = 384;
        cfg.model_h = 512;
        cfg.offset_x = 0;
        cfg.offset_y = 0;
        cfg.crop_output = true;

        auto g = ben3::compute_crop_geometry(cfg);
        CHECK(g.crop_w == 384 && g.crop_h == 512, "1:1 crop size == 384x512");
        CHECK(g.crop_x == (1280 - 384) / 2, "centered X == 448");
        CHECK(g.crop_y == (720 - 512) / 2, "centered Y == 104");
        CHECK(g.out_w == 384 && g.out_h == 512, "cropped output == 384x512");
        CHECK_NEAR(g.src_add_x, 448.0f / 1280.0f, 1e-6f, "src_add_x");
        CHECK_NEAR(g.src_mul_x, 384.0f / 1280.0f, 1e-6f, "src_mul_x");
        CHECK_NEAR(g.mask_mul_x, 1.0f, 1e-6f, "mask_mul_x == 1");
        CHECK_NEAR(g.mask_add_x, 0.0f, 1e-6f, "mask_add_x == 0");
    }

    // 2. Extreme X/Y offsets clamp cleanly within source bounds
    {
        ben3::CropConfig cfg;
        cfg.src_w = 1280;
        cfg.src_h = 720;
        cfg.model_w = 384;
        cfg.model_h = 512;
        cfg.offset_x = -9999;
        cfg.offset_y = 9999;
        cfg.crop_output = true;

        auto g = ben3::compute_crop_geometry(cfg);
        CHECK(g.crop_x == 0, "negative offset clamps to 0");
        CHECK(g.crop_y == 720 - 512, "positive offset clamps to 208");
    }

    // 3. Full-frame mode (crop_output=false): mask UV maps crop region to [0, 1]
    {
        ben3::CropConfig cfg;
        cfg.src_w = 1280;
        cfg.src_h = 720;
        cfg.model_w = 384;
        cfg.model_h = 512;
        cfg.offset_x = 100;
        cfg.offset_y = -40;
        cfg.crop_output = false;

        auto g = ben3::compute_crop_geometry(cfg);
        CHECK(g.out_w == 1280 && g.out_h == 720, "full frame output == 1280x720");
        CHECK(g.crop_x == 548 && g.crop_y == 64, "shifted crop origin");

        // Left edge of crop box in full-frame UV must map to mask_u == 0
        float u_left = static_cast<float>(g.crop_x) / 1280.0f;
        float u_right = static_cast<float>(g.crop_x + g.crop_w) / 1280.0f;
        CHECK_NEAR(u_left * g.mask_mul_x + g.mask_add_x, 0.0f, 1e-5f, "mask left == 0");
        CHECK_NEAR(u_right * g.mask_mul_x + g.mask_add_x, 1.0f, 1e-5f, "mask right == 1");

        // Top & bottom edges of crop box must map to mask_v == 0 and 1
        float v_top = static_cast<float>(g.crop_y) / 720.0f;
        float v_bot = static_cast<float>(g.crop_y + g.crop_h) / 720.0f;
        CHECK_NEAR(v_top * g.mask_mul_y + g.mask_add_y, 0.0f, 1e-5f, "mask top == 0");
        CHECK_NEAR(v_bot * g.mask_mul_y + g.mask_add_y, 1.0f, 1e-5f, "mask bot == 1");
    }

    // 4. Source smaller than model clamps gracefully
    {
        ben3::CropConfig cfg;
        cfg.src_w = 320;
        cfg.src_h = 240;
        cfg.model_w = 384;
        cfg.model_h = 512;
        cfg.crop_output = true;

        auto g = ben3::compute_crop_geometry(cfg);
        CHECK(g.crop_w == 320 && g.crop_h == 240, "small source clamps crop");
        CHECK(g.crop_x == 0 && g.crop_y == 0, "small source origin 0,0");
        CHECK(g.out_w == 320 && g.out_h == 240, "small source output == 320x240");
    }

    std::printf("[PASS] test_crop_math\n");
    return 0;
}
