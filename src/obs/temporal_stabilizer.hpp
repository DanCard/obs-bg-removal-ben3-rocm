#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ben3 {

// RGB-motion-gated temporal mask stabilizer with 3-tap spike rejection.
//
// Why RGB-gated instead of alpha-delta-gated:
// When a bright edge (e.g. a lit yellow hoodie) flickers in the segmentation
// output while the scene is actually still, the raw alpha jumps sharply even
// though the webcam RGB pixels barely changed. Using the webcam RGB delta as
// the motion signal keeps smoothing strong on static flickering edges while
// snapping immediately when the subject actually moves.
class TemporalStabilizer {
public:
    void reset() {
        has_prev_ = false;
        prev_rgb_.clear();
        prev1_alpha_.clear();
        prev2_alpha_.clear();
        ema_alpha_.clear();
    }

    void update(const uint8_t* rgb,
                const float* alpha,
                size_t n_pix,
                float ema_strength,
                uint8_t* out_mask_u8) {
        if (!rgb || !alpha || !out_mask_u8 || n_pix == 0) return;

        const float keep = std::clamp(ema_strength, 0.0f, 0.90f);
        if (keep <= 0.001f) {
            for (size_t i = 0; i < n_pix; ++i) {
                const float cur_a = std::isfinite(alpha[i]) ? std::clamp(alpha[i], 0.0f, 1.0f) : 0.0f;
                out_mask_u8[i] = static_cast<uint8_t>(std::lround(cur_a * 255.0f));
            }
            reset();
            return;
        }

        const size_t rgb_bytes = n_pix * 3;
        if (!has_prev_ || ema_alpha_.size() != n_pix || prev_rgb_.size() != rgb_bytes) {
            prev_rgb_.resize(rgb_bytes);
            prev1_alpha_.resize(n_pix);
            prev2_alpha_.resize(n_pix);
            ema_alpha_.resize(n_pix);
            std::memcpy(prev_rgb_.data(), rgb, rgb_bytes);
            for (size_t i = 0; i < n_pix; ++i) {
                const float cur_a = std::isfinite(alpha[i]) ? std::clamp(alpha[i], 0.0f, 1.0f) : 0.0f;
                prev1_alpha_[i] = cur_a;
                prev2_alpha_[i] = cur_a;
                ema_alpha_[i] = cur_a;
                out_mask_u8[i] = static_cast<uint8_t>(std::lround(cur_a * 255.0f));
            }
            has_prev_ = true;
            return;
        }

        // Static-pixel smoothing scales smoothly from 0 -> ~0.85 at default ema=0.40 -> 0.93 at max.
        const float ramp = std::min(1.0f, keep / 0.25f);
        const float keep_still = std::min(0.93f, keep + 0.75f * (1.0f - keep) * ramp);
        const float keep_move = keep * 0.15f;

        constexpr int kRgbDeadzone = 10;
        constexpr float kInvMotionSpan = 1.0f / 38.0f;

        for (size_t i = 0; i < n_pix; ++i) {
            const size_t rgb_idx = i * 3;
            const uint8_t r = rgb[rgb_idx + 0];
            const uint8_t g = rgb[rgb_idx + 1];
            const uint8_t b = rgb[rgb_idx + 2];

            const int dr = std::abs(static_cast<int>(r) - static_cast<int>(prev_rgb_[rgb_idx + 0]));
            const int dg = std::abs(static_cast<int>(g) - static_cast<int>(prev_rgb_[rgb_idx + 1]));
            const int db = std::abs(static_cast<int>(b) - static_cast<int>(prev_rgb_[rgb_idx + 2]));
            const int dmax = std::max(dr, std::max(dg, db));

            prev_rgb_[rgb_idx + 0] = r;
            prev_rgb_[rgb_idx + 1] = g;
            prev_rgb_[rgb_idx + 2] = b;

            const float raw_a = alpha[i];
            const float prev_ema = std::isfinite(ema_alpha_[i]) ? std::clamp(ema_alpha_[i], 0.0f, 1.0f) : 0.0f;
            const float cur_a = std::isfinite(raw_a) ? std::clamp(raw_a, 0.0f, 1.0f) : prev_ema;

            const float rgb_motion = std::clamp(static_cast<float>(dmax - kRgbDeadzone) * kInvMotionSpan, 0.0f, 1.0f);

            // 3-tap temporal median on static/low-motion pixels to eliminate 1-frame spikes.
            const float a1 = prev1_alpha_[i];
            const float a2 = prev2_alpha_[i];
            const float med = std::max(std::min(a2, a1), std::min(std::max(a2, a1), cur_a));
            const float w_med = 1.0f - std::clamp(rgb_motion * 4.0f, 0.0f, 1.0f);
            const float target_a = cur_a + w_med * (med - cur_a);

            const float keep_eff = keep_still + rgb_motion * (keep_move - keep_still);
            const float v = std::clamp((1.0f - keep_eff) * target_a + keep_eff * prev_ema, 0.0f, 1.0f);

            prev2_alpha_[i] = a1;
            prev1_alpha_[i] = cur_a;
            ema_alpha_[i] = v;
            out_mask_u8[i] = static_cast<uint8_t>(std::lround(v * 255.0f));
        }
    }

private:
    bool has_prev_ = false;
    std::vector<uint8_t> prev_rgb_;
    std::vector<float> prev1_alpha_;
    std::vector<float> prev2_alpha_;
    std::vector<float> ema_alpha_;
};

}  // namespace ben3
