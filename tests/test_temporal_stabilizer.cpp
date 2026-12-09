#include "temporal_stabilizer.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg); \
            return 1;                                                            \
        }                                                                        \
    } while (0)

int main() {
    // 1. Bypass at ema = 0.0
    {
        ben3::TemporalStabilizer stab;
        const uint8_t rgb[6] = {240, 220, 40, 10, 20, 30};
        const float alpha[2] = {0.0f, 1.0f};
        uint8_t out[2] = {0, 0};
        stab.update(rgb, alpha, 2, 0.0f, out);
        CHECK(out[0] == 0 && out[1] == 255, "ema=0 passes raw alpha directly");
    }

    // 2. Static RGB (with minor sensor noise <= 8) + 1-frame alpha spike (1.0 -> 0.0 -> 1.0)
    //    3-tap median + RGB-gated EMA should completely suppress the 1-frame spike.
    {
        ben3::TemporalStabilizer stab;
        const uint8_t rgb0[3] = {245, 230, 50};  // bright yellow hoodie pixel
        const uint8_t rgb1[3] = {240, 233, 55};  // minor webcam noise (dmax = 5)
        const uint8_t rgb2[3] = {246, 228, 49};  // minor webcam noise (dmax = 6)

        uint8_t out = 0;
        float a = 1.0f;
        stab.update(rgb0, &a, 1, 0.40f, &out);
        CHECK(out == 255, "initial frame == 255");

        a = 0.0f;  // 1-frame dropout
        stab.update(rgb1, &a, 1, 0.40f, &out);
        CHECK(out >= 250, "1-frame alpha dropout on static RGB is rejected by 3-tap median");

        a = 1.0f;  // recovers
        stab.update(rgb2, &a, 1, 0.40f, &out);
        CHECK(out >= 250, "recovery frame stays >= 250");
    }

    // 3. Static RGB + alternating edge oscillation (0.1 <-> 0.9) is heavily damped
    {
        ben3::TemporalStabilizer stab;
        const uint8_t rgb[3] = {245, 230, 50};
        uint8_t out = 0;
        float a = 0.5f;
        stab.update(rgb, &a, 1, 0.40f, &out);

        for (int step = 0; step < 6; ++step) {
            a = (step % 2 == 0) ? 0.9f : 0.1f;
            stab.update(rgb, &a, 1, 0.40f, &out);
        }
        // Without stabilization, alternating 0.1/0.9 hits 26 and 230.
        // With 3-tap median + keep_still, it stays tightly around the middle.
        CHECK(out >= 90 && out <= 165, "alternating flicker on static RGB is damped");
    }

    // 4. Real RGB motion (bright yellow hoodie moves off white wall) snaps immediately
    {
        ben3::TemporalStabilizer stab;
        const uint8_t hoodie_rgb[3] = {245, 230, 50};
        const uint8_t wall_rgb[3] = {240, 240, 240};  // dmax in B channel = 190
        uint8_t out = 0;
        float a = 1.0f;
        stab.update(hoodie_rgb, &a, 1, 0.40f, &out);
        CHECK(out == 255, "initial hoodie pixel == 255");

        a = 0.0f;
        stab.update(wall_rgb, &a, 1, 0.40f, &out);
        CHECK(out <= 20, "real RGB motion snaps quickly with minimal ghosting");
    }

    // 5. Non-finite alpha pixel does not poison output
    {
        ben3::TemporalStabilizer stab;
        const uint8_t rgb[3] = {200, 200, 200};
        uint8_t out = 0;
        float a = 0.8f;
        stab.update(rgb, &a, 1, 0.40f, &out);
        a = std::numeric_limits<float>::quiet_NaN();
        stab.update(rgb, &a, 1, 0.40f, &out);
        CHECK(out >= 195 && out <= 210, "NaN alpha preserves previous EMA value");
    }

    std::printf("PASS: test_temporal_stabilizer (all checks passed)\n");
    return 0;
}
