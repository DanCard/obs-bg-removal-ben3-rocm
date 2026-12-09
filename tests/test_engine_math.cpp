#include "ben3_engine.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg); \
            return 1;                                                         \
        }                                                                     \
    } while (0)

int main() {
    // 1. RoPE shape & prefix identity check for 384x512
    {
        auto t = ben3::compute_rope_tables(384, 512);
        CHECK(t.num_tokens == 5 + 24 * 32, "384x512 num_tokens == 773");
        CHECK(t.head_dim == 64, "head_dim == 64");
        CHECK(t.cos_data.size() == static_cast<size_t>(773 * 64), "cos_data size");
        CHECK(t.sin_data.size() == static_cast<size_t>(773 * 64), "sin_data size");

        // Prefix tokens 0..4 must be identity (cos=1, sin=0)
        for (int tok = 0; tok < 5; ++tok) {
            for (int d = 0; d < 64; ++d) {
                CHECK(t.cos_data[tok * 64 + d] == 1.0f, "prefix cos == 1");
                CHECK(t.sin_data[tok * 64 + d] == 0.0f, "prefix sin == 0");
            }
        }

        // Patch tokens: cos^2 + sin^2 == 1 and second half == first half (tiled)
        for (int tok = 5; tok < t.num_tokens; ++tok) {
            for (int d = 0; d < 32; ++d) {
                float c0 = t.cos_data[tok * 64 + d];
                float s0 = t.sin_data[tok * 64 + d];
                float c1 = t.cos_data[tok * 64 + 32 + d];
                float s1 = t.sin_data[tok * 64 + 32 + d];
                CHECK(std::fabs(c0 - c1) < 1e-6f, "cos tiled halves match");
                CHECK(std::fabs(s0 - s1) < 1e-6f, "sin tiled halves match");
                CHECK(std::fabs(c0 * c0 + s0 * s0 - 1.0f) < 1e-5f, "unit circle");
            }
        }
    }

    // 2. ImageNet preprocessing check
    {
        const uint8_t rgb[6] = {255, 0, 128, 0, 255, 0};
        std::vector<float> chw(6);
        ben3::preprocess_rgb_u8(rgb, 2, 1, chw.data());
        const float exp_r0 = (1.0f - 0.485f) / 0.229f;
        const float exp_g1 = (1.0f - 0.456f) / 0.224f;
        const float exp_b0 = (128.0f / 255.0f - 0.406f) / 0.225f;
        CHECK(std::fabs(chw[0] - exp_r0) < 1e-5f, "R pixel 0");
        CHECK(std::fabs(chw[3] - exp_g1) < 1e-5f, "G pixel 1");
        CHECK(std::fabs(chw[4] - exp_b0) < 1e-5f, "B pixel 0");
    }

    std::printf("[PASS] test_engine_math\n");
    return 0;
}
