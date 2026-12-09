#include "ben3_rocm.hpp"

#include <ggml.h>
#include <gguf.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <miopen/miopen.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace ben3 {

namespace {

void set_err(std::string* err_out, const std::string& msg) {
    if (err_out) *err_out = msg;
}

#define HIP_CHECK(call, err_out)                                              \
    do {                                                                      \
        hipError_t _e = (call);                                               \
        if (_e != hipSuccess) {                                               \
            set_err((err_out), std::string("HIP error in ") + #call + ": " +  \
                                   hipGetErrorString(_e));                    \
            return false;                                                     \
        }                                                                     \
    } while (0)

#define HIPBLAS_CHECK(call, err_out)                                          \
    do {                                                                      \
        hipblasStatus_t _s = (call);                                          \
        if (_s != HIPBLAS_STATUS_SUCCESS) {                                   \
            set_err((err_out), std::string("hipBLAS error in ") + #call +     \
                                   ": status=" + std::to_string((int)_s));    \
            return false;                                                     \
        }                                                                     \
    } while (0)

#define MIOPEN_CHECK(call, err_out)                                           \
    do {                                                                      \
        miopenStatus_t _s = (call);                                           \
        if (_s != miopenStatusSuccess) {                                      \
            set_err((err_out), std::string("MIOpen error in ") + #call +      \
                                   ": " + miopenGetErrorString(_s));          \
            return false;                                                     \
        }                                                                     \
    } while (0)

// ============================================================================
// Fused HIP Kernels (gfx1151 FP16 activations, FP32 accumulators)
// ============================================================================

__global__ void k_rgb_u8_to_f16_chw(const uint8_t* __restrict__ rgb,
                                    __half* __restrict__ chw,
                                    int n_pixels) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pixels) return;
    constexpr float kInv255 = 1.0f / 255.0f;
    const float r = (static_cast<float>(rgb[3 * i + 0]) * kInv255 - 0.485f) * (1.0f / 0.229f);
    const float g = (static_cast<float>(rgb[3 * i + 1]) * kInv255 - 0.456f) * (1.0f / 0.224f);
    const float b = (static_cast<float>(rgb[3 * i + 2]) * kInv255 - 0.406f) * (1.0f / 0.225f);
    chw[i] = __float2half(r);
    chw[n_pixels + i] = __float2half(g);
    chw[2 * n_pixels + i] = __float2half(b);
}

__device__ __forceinline__ __half f2h_safe(float v) {
    return __float2half(fminf(fmaxf(v, -65000.0f), 65000.0f));
}

__global__ void k_f32_to_f16(const float* __restrict__ src,
                             __half* __restrict__ dst,
                             int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f2h_safe(src[i]);
}

// Convert patch_embed output [C=768, N_patch] (NCHW FP16) + bias[C] (F32) +
// prefix_tokens[5, 768] (F32) -> tokens[N_tok, 768] (F32 residual stream)
__global__ void k_patch_and_prefix(const __half* __restrict__ patch_nchw,
                                   const float* __restrict__ patch_b,
                                   const float* __restrict__ prefix_tok,
                                   float* __restrict__ out_tok,
                                   int n_prefix, int n_patches, int C) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = (n_prefix + n_patches) * C;
    if (idx >= total) return;
    const int tok = idx / C;
    const int c = idx % C;
    if (tok < n_prefix) {
        out_tok[idx] = prefix_tok[idx];
    } else {
        const int p = tok - n_prefix;
        out_tok[idx] = __half2float(patch_nchw[c * n_patches + p]) + patch_b[c];
    }
}

// LayerNorm over C=768 (1 block of 256 threads per token, 3 elements/thread)
// Reads FP32 residual stream x, writes FP16 normalized y
__global__ void k_layernorm_768(const float* __restrict__ x,
                                const float* __restrict__ w,
                                const float* __restrict__ b,
                                __half* __restrict__ y,
                                int n_tokens, float eps) {
    const int tok = blockIdx.x;
    if (tok >= n_tokens) return;
    const int tid = threadIdx.x;  // 0..255
    const float* xr = x + tok * 768;
    __half* yr = y + tok * 768;

    const float v0 = xr[tid];
    const float v1 = xr[tid + 256];
    const float v2 = xr[tid + 512];

    __shared__ float smem[256];
    float s = v0 + v1 + v2;
    smem[tid] = s;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    const float mean = smem[0] * (1.0f / 768.0f);
    __syncthreads();

    const float d0 = v0 - mean;
    const float d1 = v1 - mean;
    const float d2 = v2 - mean;
    smem[tid] = d0 * d0 + d1 * d1 + d2 * d2;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    const float inv_std = rsqrtf(smem[0] * (1.0f / 768.0f) + eps);

    yr[tid]       = f2h_safe(d0 * inv_std * w[tid]       + b[tid]);
    yr[tid + 256] = f2h_safe(d1 * inv_std * w[tid + 256] + b[tid + 256]);
    yr[tid + 512] = f2h_safe(d2 * inv_std * w[tid + 512] + b[tid + 512]);
}

// Fused QKV bias + 2D RoPE + transpose to [n_heads=12, N_tok, head_dim=64]
// Each thread processes one pair (d, d+32) for one (tok, head) across Q, K, V
__global__ void k_qkv_bias_rope_split(const __half* __restrict__ qkv,   // [N_tok, 2304]
                                      const float* __restrict__ qkv_b,  // [2304]
                                      const float* __restrict__ cos_t,  // [N_tok, 64]
                                      const float* __restrict__ sin_t,  // [N_tok, 64]
                                      __half* __restrict__ Q,           // [12, N_tok, 64]
                                      __half* __restrict__ K,           // [12, N_tok, 64]
                                      __half* __restrict__ V,           // [12, N_tok, 64]
                                      int n_tokens) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tokens * 12 * 32;
    if (idx >= total) return;

    const int d = idx & 31;            // 0..31 (pair with d + 32)
    const int tmp = idx >> 5;
    const int h = tmp % 12;            // 0..11
    const int tok = tmp / 12;          // 0..n_tokens-1

    const int base_in = tok * 2304 + h * 64;
    const int b_off = h * 64;
    const int dst_off = (h * n_tokens + tok) * 64;

    const float c0 = cos_t[tok * 64 + d];
    const float s0 = sin_t[tok * 64 + d];
    const float c1 = cos_t[tok * 64 + d + 32];
    const float s1 = sin_t[tok * 64 + d + 32];

    // Q + RoPE: rotate_half([x1, x2]) = [-x2, x1]
    const float q0 = __half2float(qkv[base_in + d]) + qkv_b[b_off + d];
    const float q1 = __half2float(qkv[base_in + d + 32]) + qkv_b[b_off + d + 32];
    Q[dst_off + d]      = f2h_safe(q0 * c0 - q1 * s0);
    Q[dst_off + d + 32] = f2h_safe(q1 * c1 + q0 * s1);

    // K + RoPE
    const float k0 = __half2float(qkv[base_in + 768 + d]) + qkv_b[768 + b_off + d];
    const float k1 = __half2float(qkv[base_in + 768 + d + 32]) + qkv_b[768 + b_off + d + 32];
    K[dst_off + d]      = f2h_safe(k0 * c0 - k1 * s0);
    K[dst_off + d + 32] = f2h_safe(k1 * c1 + k0 * s1);

    // V (no RoPE)
    const float v0 = __half2float(qkv[base_in + 1536 + d]) + qkv_b[1536 + b_off + d];
    const float v1 = __half2float(qkv[base_in + 1536 + d + 32]) + qkv_b[1536 + b_off + d + 32];
    V[dst_off + d]      = f2h_safe(v0);
    V[dst_off + d + 32] = f2h_safe(v1);
}

// Fast row-wise softmax on attention scores [12 * N, N] (F32) -> probs [12 * N, N] (FP16)
// 1 block of 256 threads per row; caches up to 8 elements/thread in registers (supports N <= 2048).
__global__ void k_softmax_f32_to_f16(const float* __restrict__ scores,
                                     __half* __restrict__ probs,
                                     int n_rows, int N) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x;
    const float* srow = scores + static_cast<size_t>(row) * N;
    __half* prow = probs + static_cast<size_t>(row) * N;

    __shared__ float smem[256];
    float local_max = -1e30f;
    float vals[8];
    int cnt = 0;
    for (int i = tid; i < N; i += 256) {
        const float v = srow[i];
        if (cnt < 8) vals[cnt] = v;
        ++cnt;
        if (v > local_max) local_max = v;
    }
    smem[tid] = local_max;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) smem[tid] = fmaxf(smem[tid], smem[tid + off]);
        __syncthreads();
    }
    const float max_v = smem[0];
    __syncthreads();

    float local_sum = 0.0f;
    if (cnt <= 8) {
        for (int j = 0; j < cnt; ++j) {
            vals[j] = __expf(vals[j] - max_v);
            local_sum += vals[j];
        }
    } else {
        for (int i = tid; i < N; i += 256) {
            local_sum += __expf(srow[i] - max_v);
        }
    }
    smem[tid] = local_sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    const float inv_sum = 1.0f / smem[0];

    if (cnt <= 8) {
        int j = 0;
        for (int i = tid; i < N; i += 256, ++j) {
            prow[i] = __float2half(vals[j] * inv_sum);
        }
    } else {
        for (int i = tid; i < N; i += 256) {
            prow[i] = __float2half(__expf(srow[i] - max_v) * inv_sum);
        }
    }
}

// Transpose [12, N_tok, 64] -> [N_tok, 768]
__global__ void k_merge_heads_12x64(const __half* __restrict__ src,
                                    __half* __restrict__ dst,
                                    int n_tokens) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tokens * 768;
    if (idx >= total) return;
    const int tok = idx / 768;
    const int rem = idx % 768;
    const int h = rem >> 6;
    const int d = rem & 63;
    dst[idx] = src[(h * n_tokens + tok) * 64 + d];
}

// Fused: cur[tok, c] += (x[tok, c] + bias[c]) * ls[c]  (pure FP32 residual stream)
__global__ void k_bias_ls_residual(float* __restrict__ cur,
                                   const float* __restrict__ x,
                                   const float* __restrict__ bias,
                                   const float* __restrict__ ls,
                                   int n_tokens, int C) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tokens * C) return;
    const int c = idx % C;
    cur[idx] += (x[idx] + bias[c]) * ls[c];
}

// Fused: dst[tok, c] = gelu_erf(src_f32[tok, c] + bias[c]) -> FP16 clamped
__global__ void k_bias_gelu_erf(const float* __restrict__ src,
                                __half* __restrict__ dst,
                                const float* __restrict__ bias,
                                int n_tokens, int C) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tokens * C) return;
    const int c = idx % C;
    const float v = src[idx] + bias[c];
    const float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
    dst[idx] = f2h_safe(g);
}

// Fused PixelShuffle from token Linear output [ph*pw, OC*s*s] + bias[OC*s*s] -> [OC, ph*s, pw*s]
__global__ void k_proj_up_pixelshuffle(const __half* __restrict__ src,
                                       const float* __restrict__ bias,
                                       __half* __restrict__ dst,
                                       int pw, int ph, int oc, int s) {
    const int out_w = pw * s;
    const int out_h = ph * s;
    const int total = oc * out_h * out_w;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int ox = idx % out_w;
    const int tmp = idx / out_w;
    const int oy = tmp % out_h;
    const int c = tmp / out_h;

    const int px = ox / s;
    const int kx = ox % s;
    const int py = oy / s;
    const int ky = oy % s;

    const int tok = py * pw + px;
    const int ch = (c * s + ky) * s + kx;
    const float v = __half2float(src[tok * (oc * s * s) + ch]) + bias[ch];
    dst[idx] = f2h_safe(v);
}

// Fused tokens [n_patches, OC] + bias[OC] -> NCHW [OC, ph, pw]
__global__ void k_tokens_bias_to_nchw(const __half* __restrict__ src,
                                      const float* __restrict__ bias,
                                      __half* __restrict__ dst,
                                      int n_patches, int oc) {
    const int total = oc * n_patches;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int p = idx % n_patches;
    const int c = idx / n_patches;
    const float v = __half2float(src[p * oc + c]) + bias[c];
    dst[idx] = f2h_safe(v);
}

// Fused spatial NCHW ops:
//   mode 0: dst = src + bias (optional)
//   mode 1: dst = relu(src + bias)
//   mode 2: dst = src + bias + skip
//   mode 3: dst = relu(src)
__global__ void k_spatial_epilogue(const __half* __restrict__ src,
                                   const float* __restrict__ bias,
                                   const __half* __restrict__ skip,
                                   __half* __restrict__ dst,
                                   int C, int HW, int mode) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * HW) return;
    const int c = idx / HW;
    float v = __half2float(src[idx]);
    if (bias) v += bias[c];
    if (mode == 1 || mode == 3) {
        if (v < 0.0f) v = 0.0f;
    } else if (mode == 2 && skip) {
        v += __half2float(skip[idx]);
    }
    dst[idx] = f2h_safe(v);
}

// Exact PyTorch F.interpolate(..., mode='bilinear', align_corners=False) on NCHW FP16
__global__ void k_bilinear_upsample(const __half* __restrict__ src,
                                    __half* __restrict__ dst,
                                    int C, int sh, int sw, int dh, int dw) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int d_hw = dh * dw;
    if (idx >= C * d_hw) return;

    const int rem = idx % d_hw;
    const int c = idx / d_hw;
    const int dy = rem / dw;
    const int dx = rem % dw;

    const float fy = (static_cast<float>(dy) + 0.5f) * (static_cast<float>(sh) / static_cast<float>(dh)) - 0.5f;
    const float fx = (static_cast<float>(dx) + 0.5f) * (static_cast<float>(sw) / static_cast<float>(dw)) - 0.5f;

    const float cy = fminf(fmaxf(fy, 0.0f), static_cast<float>(sh - 1));
    const float cx = fminf(fmaxf(fx, 0.0f), static_cast<float>(sw - 1));

    const int y0 = static_cast<int>(floorf(cy));
    const int x0 = static_cast<int>(floorf(cx));
    const int y1 = min(y0 + 1, sh - 1);
    const int x1 = min(x0 + 1, sw - 1);

    const float wy = cy - static_cast<float>(y0);
    const float wx = cx - static_cast<float>(x0);

    const __half* sc = src + c * sh * sw;
    const float v00 = __half2float(sc[y0 * sw + x0]);
    const float v01 = __half2float(sc[y0 * sw + x1]);
    const float v10 = __half2float(sc[y1 * sw + x0]);
    const float v11 = __half2float(sc[y1 * sw + x1]);

    const float top = v00 + wx * (v01 - v00);
    const float bot = v10 + wx * (v11 - v10);
    dst[idx] = f2h_safe(top + wy * (bot - top));
}

// 2x PixelShuffle + bias + ReLU: src [4*OC, H, W] -> dst [OC, 2*H, 2*W]
__global__ void k_pixelshuffle_2x_bias_relu(const __half* __restrict__ src,
                                            const float* __restrict__ bias,
                                            __half* __restrict__ dst,
                                            int oc, int h, int w) {
    const int oh = 2 * h;
    const int ow = 2 * w;
    const int total = oc * oh * ow;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int ox = idx % ow;
    const int tmp = idx / ow;
    const int oy = tmp % oh;
    const int c = tmp / oh;

    const int ix = ox >> 1;
    const int px = ox & 1;
    const int iy = oy >> 1;
    const int py = oy & 1;

    const int sc = (c * 2 + py) * 2 + px;
    float v = __half2float(src[(sc * h + iy) * w + ix]) + bias[sc];
    if (v < 0.0f) v = 0.0f;
    dst[idx] = f2h_safe(v);
}

// Global average pool on NCHW [C, HW] -> [C] FP16 (1 block of 256 threads per channel)
__global__ void k_global_avg_pool(const __half* __restrict__ src,
                                  __half* __restrict__ dst,
                                  int C, int HW) {
    const int c = blockIdx.x;
    if (c >= C) return;
    const int tid = threadIdx.x;
    const __half* row = src + c * HW;
    float s = 0.0f;
    for (int i = tid; i < HW; i += blockDim.x) {
        s += __half2float(row[i]);
    }
    __shared__ float smem[256];
    smem[tid] = s;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    if (tid == 0) dst[c] = f2h_safe(smem[0] / static_cast<float>(HW));
}

// Classifier head tiny MLP on GPU (C=256 -> 64 -> 3), writes 3 floats
__global__ void k_classifier_mlp(const __half* __restrict__ pooled,  // [256]
                                 const __half* __restrict__ fc1_w,   // [64, 256]
                                 const float* __restrict__ fc1_b,    // [64]
                                 const __half* __restrict__ fc2_w,   // [3, 64]
                                 const float* __restrict__ fc2_b,    // [3]
                                 float* __restrict__ out3) {
    __shared__ float h[64];
    const int tid = threadIdx.x;  // 0..63
    float s = fc1_b[tid];
    const __half* row = fc1_w + tid * 256;
    for (int i = 0; i < 256; ++i) {
        s += __half2float(row[i]) * __half2float(pooled[i]);
    }
    h[tid] = s > 0.0f ? s : 0.0f;
    __syncthreads();
    if (tid < 3) {
        float o = fc2_b[tid];
        const __half* r2 = fc2_w + tid * 64;
        for (int i = 0; i < 64; ++i) {
            o += __half2float(r2[i]) * h[i];
        }
        out3[tid] = o;
    }
}

// Final mask: sigmoid(x + bias[0]) FP16 -> F32
__global__ void k_bias_sigmoid_to_f32(const __half* __restrict__ src,
                                      const float* __restrict__ bias,
                                      float* __restrict__ dst,
                                      int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = fminf(fmaxf(__half2float(src[i]) + bias[0], -40.0f), 40.0f);
    dst[i] = 1.0f / (1.0f + __expf(-v));
}

// ============================================================================
// MIOpen Conv2d Descriptor Wrapper
// ============================================================================

struct ConvOp {
    miopenTensorDescriptor_t x_desc = nullptr;
    miopenTensorDescriptor_t w_desc = nullptr;
    miopenTensorDescriptor_t y_desc = nullptr;
    miopenConvolutionDescriptor_t c_desc = nullptr;
    miopenConvFwdAlgorithm_t algo = miopenConvolutionFwdAlgoImplicitGEMM;
    size_t ws_bytes = 0;
    int ic = 0, oc = 0, ih = 0, iw = 0, oh = 0, ow = 0;

    void destroy() {
        if (x_desc) { miopenDestroyTensorDescriptor(x_desc); x_desc = nullptr; }
        if (w_desc) { miopenDestroyTensorDescriptor(w_desc); w_desc = nullptr; }
        if (y_desc) { miopenDestroyTensorDescriptor(y_desc); y_desc = nullptr; }
        if (c_desc) { miopenDestroyConvolutionDescriptor(c_desc); c_desc = nullptr; }
    }

    bool setup(miopenHandle_t handle, int in_c, int out_c, int in_h, int in_w,
               int kh, int kw, int stride, int pad,
               const void* sample_x, const void* sample_w, void* sample_y,
               void* ws_ptr, size_t ws_cap, std::string* err_out) {
        destroy();
        ic = in_c; oc = out_c; ih = in_h; iw = in_w;
        MIOPEN_CHECK(miopenCreateTensorDescriptor(&x_desc), err_out);
        MIOPEN_CHECK(miopenCreateTensorDescriptor(&w_desc), err_out);
        MIOPEN_CHECK(miopenCreateTensorDescriptor(&y_desc), err_out);
        MIOPEN_CHECK(miopenCreateConvolutionDescriptor(&c_desc), err_out);

        MIOPEN_CHECK(miopenSet4dTensorDescriptor(x_desc, miopenHalf, 1, in_c, in_h, in_w), err_out);
        MIOPEN_CHECK(miopenSet4dTensorDescriptor(w_desc, miopenHalf, out_c, in_c, kh, kw), err_out);
        MIOPEN_CHECK(miopenInitConvolutionDescriptor(c_desc, miopenConvolution,
                                                     pad, pad, stride, stride, 1, 1), err_out);
        MIOPEN_CHECK(miopenSetConvolutionFindMode(c_desc, miopenConvolutionFindModeFast), err_out);

        int on = 0, o_c = 0;
        MIOPEN_CHECK(miopenGetConvolutionForwardOutputDim(c_desc, x_desc, w_desc,
                                                          &on, &o_c, &oh, &ow), err_out);
        MIOPEN_CHECK(miopenSet4dTensorDescriptor(y_desc, miopenHalf, on, o_c, oh, ow), err_out);

        MIOPEN_CHECK(miopenConvolutionForwardGetWorkSpaceSize(
            handle, w_desc, x_desc, c_desc, y_desc, &ws_bytes), err_out);

        const size_t use_ws = std::min(ws_bytes, ws_cap);
        miopenConvAlgoPerf_t perf = {};
        int returned = 0;
        MIOPEN_CHECK(miopenFindConvolutionForwardAlgorithm(
            handle, x_desc, sample_x, w_desc, sample_w, c_desc, y_desc, sample_y,
            1, &returned, &perf, ws_ptr, use_ws, /*exhaustiveSearch=*/false), err_out);
        if (returned <= 0) {
            set_err(err_out, "MIOpen returned 0 forward algorithms");
            return false;
        }
        algo = perf.fwd_algo;
        ws_bytes = perf.memory;
        return true;
    }

    bool run(miopenHandle_t handle, const void* x, const void* w, void* y,
             void* ws, std::string* err_out) const {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        MIOPEN_CHECK(miopenConvolutionForward(
            handle, &alpha, x_desc, x, w_desc, w, c_desc, algo,
            &beta, y_desc, y, ws, ws_bytes), err_out);
        return true;
    }
};

struct DevTensor {
    void* ptr = nullptr;
    size_t nbytes = 0;
    ggml_type dtype = GGML_TYPE_F32;
    int64_t ne[4] = {1, 1, 1, 1};
};

}  // namespace

struct Ben3RocmBackend::Impl {
    hipStream_t stream = nullptr;
    hipblasHandle_t blas = nullptr;
    miopenHandle_t miopen = nullptr;

    std::string backend_name;
    int patch_size = 16;
    int hidden_size = 768;
    int num_layers = 11;
    int num_heads = 12;
    int num_prefix = 5;
    float rope_theta = 100.0f;
    float ln_eps = 1e-5f;

    // Weights on GPU
    std::unordered_map<std::string, DevTensor> weights;
    size_t weight_bytes = 0;

    // Resolution-dependent device buffers
    int width = 0;
    int height = 0;
    uint8_t* d_rgb_u8 = nullptr;
    float* d_in_f32 = nullptr;
    __half* d_pixels = nullptr;     // [3, H, W]
    __half* d_patch_out = nullptr;  // [768, ph, pw]
    float* d_cur = nullptr;         // [N_tok, 768] F32 residual stream (prevents FP16 register-token overflow)
    __half* d_norm = nullptr;       // [N_tok, 768]
    __half* d_qkv = nullptr;        // [N_tok, 2304]
    __half* d_q = nullptr;          // [12, N_tok, 64]
    __half* d_k = nullptr;          // [12, N_tok, 64]
    __half* d_v = nullptr;          // [12, N_tok, 64]
    float* d_attn_scores = nullptr; // [12, N_tok, N_tok] F32
    __half* d_attn_probs = nullptr; // [12, N_tok, N_tok] F16
    __half* d_attn = nullptr;       // [N_tok, 768]
    float* d_proj = nullptr;        // [N_tok, 768] F32
    float* d_mlp_f32 = nullptr;     // [N_tok, 3072] F32
    __half* d_mlp = nullptr;        // [N_tok, 3072] F16
    __half* d_tapped[4] = {nullptr, nullptr, nullptr, nullptr};  // [N_patch, 768]

    float* d_rope_cos = nullptr;    // [N_tok, 64]
    float* d_rope_sin = nullptr;    // [N_tok, 64]

    // DPT & Mask Head scratch buffers
    __half* d_dpt_tok = nullptr;    // max([N_patch, 4096], [N_patch, 2048])
    __half* d_sp_a = nullptr;       // max spatial buffer A
    __half* d_sp_b = nullptr;       // max spatial buffer B
    __half* d_sp_c = nullptr;       // max spatial buffer C
    __half* d_rn[4] = {nullptr, nullptr, nullptr, nullptr};
    __half* d_path = nullptr;       // [256, H/2, W/2]
    __half* d_feat = nullptr;       // [64, H, W]
    __half* d_pooled = nullptr;     // [256]
    float* d_aux = nullptr;         // [3]
    float* d_alpha = nullptr;       // [H, W]

    void* d_miopen_ws = nullptr;
    size_t miopen_ws_cap = 128 * 1024 * 1024;  // 128 MiB max workspace
    size_t compute_bytes = 0;

    // Cached MIOpen ConvOps
    ConvOp conv_patch;
    ConvOp conv_resize3;
    ConvOp conv_rn[4];
    ConvOp conv_refine_rcu1_c1[4];  // indices 1..3 used
    ConvOp conv_refine_rcu1_c2[4];
    ConvOp conv_refine_rcu2_c1[4];  // indices 0..3 (r=1..4 -> idx r-1)
    ConvOp conv_refine_rcu2_c2[4];
    ConvOp conv_mask_c1;
    ConvOp conv_mask_up3x3;
    ConvOp conv_mask_upconv;
    ConvOp conv_mask_head_c1[3];

    EngineStats stats;

    ~Impl() {
        free_res_buffers();
        for (auto& [k, dt] : weights) {
            if (dt.ptr) (void)hipFree(dt.ptr);
        }
        weights.clear();
        if (miopen) miopenDestroy(miopen);
        if (blas) hipblasDestroy(blas);
        if (stream) (void)hipStreamDestroy(stream);
    }

    template <typename T>
    bool alloc_dev(T*& ptr, size_t count, std::string* err_out) {
        const size_t bytes = count * sizeof(T);
        HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&ptr), bytes), err_out);
        HIP_CHECK(hipMemsetAsync(ptr, 0, bytes, stream), err_out);
        compute_bytes += bytes;
        return true;
    }

    template <typename T>
    void free_dev(T*& ptr) {
        if (ptr) {
            (void)hipFree(ptr);
            ptr = nullptr;
        }
    }

    void free_res_buffers() {
        conv_patch.destroy();
        conv_resize3.destroy();
        for (int i = 0; i < 4; ++i) {
            conv_rn[i].destroy();
            conv_refine_rcu1_c1[i].destroy();
            conv_refine_rcu1_c2[i].destroy();
            conv_refine_rcu2_c1[i].destroy();
            conv_refine_rcu2_c2[i].destroy();
            free_dev(d_tapped[i]);
            free_dev(d_rn[i]);
        }
        conv_mask_c1.destroy();
        conv_mask_up3x3.destroy();
        conv_mask_upconv.destroy();
        for (int m = 0; m < 3; ++m) conv_mask_head_c1[m].destroy();

        free_dev(d_rgb_u8);
        free_dev(d_in_f32);
        free_dev(d_pixels);
        free_dev(d_patch_out);
        free_dev(d_cur);
        free_dev(d_norm);
        free_dev(d_qkv);
        free_dev(d_q);
        free_dev(d_k);
        free_dev(d_v);
        free_dev(d_attn_scores);
        free_dev(d_attn_probs);
        free_dev(d_attn);
        free_dev(d_proj);
        free_dev(d_mlp_f32);
        free_dev(d_mlp);
        free_dev(d_rope_cos);
        free_dev(d_rope_sin);
        free_dev(d_dpt_tok);
        free_dev(d_sp_a);
        free_dev(d_sp_b);
        free_dev(d_sp_c);
        free_dev(d_path);
        free_dev(d_feat);
        free_dev(d_pooled);
        free_dev(d_aux);
        free_dev(d_alpha);
        if (d_miopen_ws) {
            (void)hipFree(d_miopen_ws);
            d_miopen_ws = nullptr;
        }
        compute_bytes = 0;
    }

    const __half* w16(const std::string& name) const {
        return static_cast<const __half*>(weights.at(name).ptr);
    }
    const float* w32(const std::string& name) const {
        return static_cast<const float*>(weights.at(name).ptr);
    }

    bool init_device(std::string* err_out) {
        setenv("MIOPEN_FIND_MODE", "FAST", 0);
        int count = 0;
        HIP_CHECK(hipGetDeviceCount(&count), err_out);
        if (count <= 0) {
            set_err(err_out, "No ROCm HIP devices found");
            return false;
        }
        HIP_CHECK(hipSetDevice(0), err_out);
        hipDeviceProp_t prop = {};
        HIP_CHECK(hipGetDeviceProperties(&prop, 0), err_out);
        backend_name = std::string("ROCm10.2-HIP (") + prop.name + ", " + prop.gcnArchName + ")";

        HIP_CHECK(hipStreamCreate(&stream), err_out);
        HIPBLAS_CHECK(hipblasCreate(&blas), err_out);
        HIPBLAS_CHECK(hipblasSetStream(blas, stream), err_out);
        MIOPEN_CHECK(miopenCreate(&miopen), err_out);
        MIOPEN_CHECK(miopenSetStream(miopen, stream), err_out);
        stats.backend_name = backend_name;
        return true;
    }

    bool load_weights(const std::string& gguf_path, std::string* err_out) {
        ggml_context* meta_ctx = nullptr;
        gguf_init_params params = {true, &meta_ctx};
        gguf_context* gctx = gguf_init_from_file(gguf_path.c_str(), params);
        if (!gctx) {
            set_err(err_out, "Failed to open GGUF: " + gguf_path);
            return false;
        }

        auto get_u32 = [&](const char* key, int fallback) {
            const int64_t kid = gguf_find_key(gctx, key);
            return kid >= 0 ? static_cast<int>(gguf_get_val_u32(gctx, kid)) : fallback;
        };
        auto get_f32 = [&](const char* key, float fallback) {
            const int64_t kid = gguf_find_key(gctx, key);
            return kid >= 0 ? gguf_get_val_f32(gctx, kid) : fallback;
        };

        if (get_u32("ben3.format_version", 1) < 2) {
            gguf_free(gctx);
            ggml_free(meta_ctx);
            set_err(err_out, "GGUF format_version < 2; re-run convert_ben3_to_gguf.py");
            return false;
        }
        patch_size = get_u32("ben3.patch_size", 16);
        hidden_size = get_u32("ben3.hidden_size", 768);
        num_layers = get_u32("ben3.num_layers", 11);
        num_heads = get_u32("ben3.num_heads", 12);
        num_prefix = 1 + get_u32("ben3.num_register_tokens", 4);
        rope_theta = get_f32("ben3.rope_theta", 100.0f);
        ln_eps = get_f32("ben3.layer_norm_eps", 1e-5f);

        std::ifstream fin(gguf_path, std::ios::binary);
        if (!fin) {
            gguf_free(gctx);
            ggml_free(meta_ctx);
            set_err(err_out, "Failed to open GGUF for reading: " + gguf_path);
            return false;
        }

        const size_t data_offset = gguf_get_data_offset(gctx);
        const int64_t n_tensors = gguf_get_n_tensors(gctx);
        std::vector<uint8_t> staging;
        weight_bytes = 0;

        for (int64_t i = 0; i < n_tensors; ++i) {
            const char* name = gguf_get_tensor_name(gctx, i);
            ggml_tensor* t = ggml_get_tensor(meta_ctx, name);
            if (!t) {
                gguf_free(gctx);
                ggml_free(meta_ctx);
                set_err(err_out, std::string("Missing tensor metadata: ") + name);
                return false;
            }
            const size_t nbytes = ggml_nbytes(t);
            staging.resize(nbytes);
            fin.seekg(static_cast<std::streamoff>(data_offset + gguf_get_tensor_offset(gctx, i)),
                      std::ios::beg);
            fin.read(reinterpret_cast<char*>(staging.data()), static_cast<std::streamsize>(nbytes));
            if (!fin) {
                gguf_free(gctx);
                ggml_free(meta_ctx);
                set_err(err_out, std::string("Short read for tensor: ") + name);
                return false;
            }

            DevTensor dt;
            dt.nbytes = nbytes;
            dt.dtype = t->type;
            for (int d = 0; d < 4; ++d) dt.ne[d] = t->ne[d];
            HIP_CHECK(hipMalloc(&dt.ptr, nbytes), err_out);
            HIP_CHECK(hipMemcpy(dt.ptr, staging.data(), nbytes, hipMemcpyHostToDevice), err_out);
            weights[name] = dt;
            weight_bytes += nbytes;
        }

        gguf_free(gctx);
        ggml_free(meta_ctx);
        stats.weight_bytes = weight_bytes;
        return true;
    }

    // Token Linear: Y[N, OC] = X[N, IC] @ W[OC, IC]^T  (FP16 I/O, FP32 acc)
    bool gemm_token(const __half* X, const __half* W, __half* Y,
                    int N, int IC, int OC, std::string* err_out = nullptr) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        HIPBLAS_CHECK(hipblasGemmEx(
            blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
            OC, N, IC, &alpha,
            W, HIP_R_16F, IC,
            X, HIP_R_16F, IC,
            &beta, Y, HIP_R_16F, OC,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), err_out);
        return true;
    }

    // Token Linear with FP32 output (same FP16 WMMA inputs/math, zero FP16 overflow before LayerScale/GELU)
    bool gemm_token_f32_out(const __half* X, const __half* W, float* Y,
                            int N, int IC, int OC, std::string* err_out = nullptr) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        HIPBLAS_CHECK(hipblasGemmEx(
            blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
            OC, N, IC, &alpha,
            W, HIP_R_16F, IC,
            X, HIP_R_16F, IC,
            &beta, Y, HIP_R_32F, OC,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), err_out);
        return true;
    }

    // Spatial 1x1 Conv: Y[OC, HW] = W[OC, IC] @ X[IC, HW]  (zero transpose!)
    bool gemm_conv1x1(const __half* X, const __half* W, __half* Y,
                      int HW, int IC, int OC, std::string* err_out = nullptr) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        HIPBLAS_CHECK(hipblasGemmEx(
            blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
            HW, OC, IC, &alpha,
            X, HIP_R_16F, HW,
            W, HIP_R_16F, IC,
            &beta, Y, HIP_R_16F, HW,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), err_out);
        return true;
    }

    bool setup_resolution(int w, int h, std::string* err_out) {
        if (w <= 0 || h <= 0 || (w % 32) != 0 || (h % 32) != 0) {
            set_err(err_out, "width and height must be positive multiples of 32");
            return false;
        }
        free_res_buffers();
        width = w;
        height = h;

        const int pw = w / patch_size;
        const int ph = h / patch_size;
        const int n_patches = pw * ph;
        const int n_tokens = num_prefix + n_patches;
        const int head_dim = hidden_size / num_heads;

        // Allocate device buffers
        if (!alloc_dev(d_rgb_u8, static_cast<size_t>(w) * h * 3, err_out)) return false;
        if (!alloc_dev(d_in_f32, static_cast<size_t>(w) * h * 3, err_out)) return false;
        if (!alloc_dev(d_pixels, static_cast<size_t>(w) * h * 3, err_out)) return false;
        if (!alloc_dev(d_patch_out, static_cast<size_t>(hidden_size) * n_patches, err_out)) return false;
        if (!alloc_dev(d_cur, static_cast<size_t>(n_tokens) * hidden_size, err_out)) return false;
        if (!alloc_dev(d_norm, static_cast<size_t>(n_tokens) * hidden_size, err_out)) return false;
        if (!alloc_dev(d_qkv, static_cast<size_t>(n_tokens) * 3 * hidden_size, err_out)) return false;
        if (!alloc_dev(d_q, static_cast<size_t>(n_tokens) * hidden_size, err_out)) return false;
        if (!alloc_dev(d_k, static_cast<size_t>(n_tokens) * hidden_size, err_out)) return false;
        if (!alloc_dev(d_v, static_cast<size_t>(n_tokens) * hidden_size, err_out)) return false;
        if (!alloc_dev(d_attn_scores, static_cast<size_t>(num_heads) * n_tokens * n_tokens, err_out)) return false;
        if (!alloc_dev(d_attn_probs, static_cast<size_t>(num_heads) * n_tokens * n_tokens, err_out)) return false;
        if (!alloc_dev(d_attn, static_cast<size_t>(n_tokens) * hidden_size, err_out)) return false;
        if (!alloc_dev(d_proj, static_cast<size_t>(n_tokens) * hidden_size, err_out)) return false;
        if (!alloc_dev(d_mlp_f32, static_cast<size_t>(n_tokens) * 3072, err_out)) return false;
        if (!alloc_dev(d_mlp, static_cast<size_t>(n_tokens) * 3072, err_out)) return false;
        for (int i = 0; i < 4; ++i) {
            if (!alloc_dev(d_tapped[i], static_cast<size_t>(n_patches) * hidden_size, err_out)) return false;
        }

        if (!alloc_dev(d_rope_cos, static_cast<size_t>(n_tokens) * head_dim, err_out)) return false;
        if (!alloc_dev(d_rope_sin, static_cast<size_t>(n_tokens) * head_dim, err_out)) return false;

        // Upload static RoPE tables once
        RopeTables rope = compute_rope_tables(w, h, patch_size, head_dim, num_prefix, rope_theta);
        HIP_CHECK(hipMemcpy(d_rope_cos, rope.cos_data.data(),
                            rope.cos_data.size() * sizeof(float), hipMemcpyHostToDevice), err_out);
        HIP_CHECK(hipMemcpy(d_rope_sin, rope.sin_data.data(),
                            rope.sin_data.size() * sizeof(float), hipMemcpyHostToDevice), err_out);

        // DPT & Mask Head buffers
        // Largest spatial buffer needed: [256, H/2, W/2] = 64 * H * W elements
        // (also covers [64, H, W], [256, 4*ph, 4*pw], [512, 2*ph, 2*pw], [1024, ph, pw])
        const size_t max_sp = static_cast<size_t>(256) * (h / 2) * (w / 2);
        if (!alloc_dev(d_dpt_tok, static_cast<size_t>(n_patches) * 4096, err_out)) return false;
        if (!alloc_dev(d_sp_a, max_sp, err_out)) return false;
        if (!alloc_dev(d_sp_b, max_sp, err_out)) return false;
        if (!alloc_dev(d_sp_c, max_sp, err_out)) return false;
        if (!alloc_dev(d_rn[0], static_cast<size_t>(256) * (4 * ph) * (4 * pw), err_out)) return false;
        if (!alloc_dev(d_rn[1], static_cast<size_t>(256) * (2 * ph) * (2 * pw), err_out)) return false;
        if (!alloc_dev(d_rn[2], static_cast<size_t>(256) * ph * pw, err_out)) return false;
        if (!alloc_dev(d_rn[3], static_cast<size_t>(256) * (ph / 2) * (pw / 2), err_out)) return false;
        if (!alloc_dev(d_path, max_sp, err_out)) return false;
        if (!alloc_dev(d_feat, static_cast<size_t>(64) * h * w, err_out)) return false;
        if (!alloc_dev(d_pooled, 256, err_out)) return false;
        if (!alloc_dev(d_aux, 3, err_out)) return false;
        if (!alloc_dev(d_alpha, static_cast<size_t>(w) * h, err_out)) return false;

        // Allocate temporary MIOpen workspace for algorithm search, then shrink to exact max needed
        HIP_CHECK(hipMalloc(&d_miopen_ws, miopen_ws_cap), err_out);
        HIP_CHECK(hipMemsetAsync(d_miopen_ws, 0, miopen_ws_cap, stream), err_out);
        HIP_CHECK(hipStreamSynchronize(stream), err_out);

        // Setup all MIOpen ConvOps (fast find mode)
        size_t max_ws = 0;
        auto track = [&](const ConvOp& op) { max_ws = std::max(max_ws, op.ws_bytes); };

        if (!conv_patch.setup(miopen, 3, 768, h, w, 16, 16, 16, 0,
                              d_pixels, w16("enc.patch_embed.w"), d_patch_out,
                              d_miopen_ws, miopen_ws_cap, err_out)) return false;
        track(conv_patch);

        if (!conv_resize3.setup(miopen, 1024, 1024, ph, pw, 3, 3, 2, 1,
                                d_sp_a, w16("dpt.resize.3.w"), d_sp_b,
                                d_miopen_ws, miopen_ws_cap, err_out)) return false;
        track(conv_resize3);

        const int rn_ic[4] = {256, 512, 1024, 1024};
        const int rn_h[4] = {4 * ph, 2 * ph, ph, ph / 2};
        const int rn_w[4] = {4 * pw, 2 * pw, pw, pw / 2};
        for (int i = 0; i < 4; ++i) {
            if (!conv_rn[i].setup(miopen, rn_ic[i], 256, rn_h[i], rn_w[i], 3, 3, 1, 1,
                                  d_sp_a, w16("dpt.rn." + std::to_string(i + 1) + ".w"), d_rn[i],
                                  d_miopen_ws, miopen_ws_cap, err_out)) return false;
            track(conv_rn[i]);
        }

        // RefineNets r=1..4 -> index idx = r-1, spatial size = (rn_h[idx], rn_w[idx])
        for (int r = 1; r <= 4; ++r) {
            const int idx = r - 1;
            const std::string rp = "dpt.refine." + std::to_string(r);
            if (r < 4) {
                if (!conv_refine_rcu1_c1[idx].setup(miopen, 256, 256, rn_h[idx], rn_w[idx], 3, 3, 1, 1,
                                                    d_sp_a, w16(rp + ".rcu1.conv1.w"), d_sp_b,
                                                    d_miopen_ws, miopen_ws_cap, err_out)) return false;
                track(conv_refine_rcu1_c1[idx]);
                if (!conv_refine_rcu1_c2[idx].setup(miopen, 256, 256, rn_h[idx], rn_w[idx], 3, 3, 1, 1,
                                                    d_sp_b, w16(rp + ".rcu1.conv2.w"), d_sp_a,
                                                    d_miopen_ws, miopen_ws_cap, err_out)) return false;
                track(conv_refine_rcu1_c2[idx]);
            }
            if (!conv_refine_rcu2_c1[idx].setup(miopen, 256, 256, rn_h[idx], rn_w[idx], 3, 3, 1, 1,
                                                d_sp_a, w16(rp + ".rcu2.conv1.w"), d_sp_b,
                                                d_miopen_ws, miopen_ws_cap, err_out)) return false;
            track(conv_refine_rcu2_c1[idx]);
            if (!conv_refine_rcu2_c2[idx].setup(miopen, 256, 256, rn_h[idx], rn_w[idx], 3, 3, 1, 1,
                                                d_sp_b, w16(rp + ".rcu2.conv2.w"), d_sp_a,
                                                d_miopen_ws, miopen_ws_cap, err_out)) return false;
            track(conv_refine_rcu2_c2[idx]);
        }

        // Mask head shared convs
        if (!conv_mask_c1.setup(miopen, 256, 128, h / 2, w / 2, 3, 3, 1, 1,
                                d_path, w16("mask.conv1.w"), d_sp_a,
                                d_miopen_ws, miopen_ws_cap, err_out)) return false;
        track(conv_mask_c1);

        if (!conv_mask_up3x3.setup(miopen, 128, 256, h / 2, w / 2, 3, 3, 1, 1,
                                   d_sp_a, w16("mask.up_conv3x3.w"), d_sp_b,
                                   d_miopen_ws, miopen_ws_cap, err_out)) return false;
        track(conv_mask_up3x3);

        if (!conv_mask_upconv.setup(miopen, 64, 64, h, w, 3, 3, 1, 1,
                                    d_sp_a, w16("mask.up_conv.w"), d_feat,
                                    d_miopen_ws, miopen_ws_cap, err_out)) return false;
        track(conv_mask_upconv);

        for (int m = 0; m < 3; ++m) {
            if (!conv_mask_head_c1[m].setup(miopen, 64, 32, h, w, 3, 3, 1, 1,
                                            d_feat, w16("mask.head." + std::to_string(m) + ".c1.w"), d_sp_a,
                                            d_miopen_ws, miopen_ws_cap, err_out)) return false;
            track(conv_mask_head_c1[m]);
        }

        // Shrink MIOpen workspace to exact max_ws needed
        (void)hipFree(d_miopen_ws);
        d_miopen_ws = nullptr;
        if (max_ws > 0) {
            HIP_CHECK(hipMalloc(&d_miopen_ws, max_ws), err_out);
            HIP_CHECK(hipMemsetAsync(d_miopen_ws, 0, max_ws, stream), err_out);
            compute_bytes += max_ws;
        }

        // Zero output/scratch tensors after MIOpen algorithm benchmarking so Frame #1
        // never sees stale benchmark artifacts or NaNs in beta=0 paths.
        HIP_CHECK(hipMemsetAsync(d_patch_out, 0, static_cast<size_t>(hidden_size) * n_patches * sizeof(__half), stream), err_out);
        HIP_CHECK(hipMemsetAsync(d_sp_a, 0, max_sp * sizeof(__half), stream), err_out);
        HIP_CHECK(hipMemsetAsync(d_sp_b, 0, max_sp * sizeof(__half), stream), err_out);
        HIP_CHECK(hipMemsetAsync(d_sp_c, 0, max_sp * sizeof(__half), stream), err_out);
        HIP_CHECK(hipMemsetAsync(d_path, 0, max_sp * sizeof(__half), stream), err_out);
        HIP_CHECK(hipMemsetAsync(d_feat, 0, static_cast<size_t>(64) * h * w * sizeof(__half), stream), err_out);
        HIP_CHECK(hipMemsetAsync(d_rn[0], 0, static_cast<size_t>(256) * (4 * ph) * (4 * pw) * sizeof(__half), stream), err_out);
        HIP_CHECK(hipMemsetAsync(d_rn[1], 0, static_cast<size_t>(256) * (2 * ph) * (2 * pw) * sizeof(__half), stream), err_out);
        HIP_CHECK(hipMemsetAsync(d_rn[2], 0, static_cast<size_t>(256) * ph * pw * sizeof(__half), stream), err_out);
        HIP_CHECK(hipMemsetAsync(d_rn[3], 0, static_cast<size_t>(256) * (ph / 2) * (pw / 2) * sizeof(__half), stream), err_out);
        HIP_CHECK(hipMemsetAsync(d_alpha, 0, static_cast<size_t>(w) * h * sizeof(float), stream), err_out);

        HIP_CHECK(hipStreamSynchronize(stream), err_out);

        stats.width = w;
        stats.height = h;
        stats.n_splits = 1;
        stats.n_copies = 0;
        stats.compute_bytes = compute_bytes;
        return true;
    }

    bool run_forward_on_pixels(float* out_alpha, InferResult* res_out,
                               std::chrono::steady_clock::time_point t0) {
        const int w = width;
        const int h = height;
        const int pw = w / patch_size;
        const int ph = h / patch_size;
        const int n_patches = pw * ph;
        const int n_tokens = num_prefix + n_patches;
        const int head_dim = hidden_size / num_heads;
        constexpr int kBlk = 256;
        auto grid = [](int n) { return (n + kBlk - 1) / kBlk; };

        // 1. Patch embed + prepend 5 prefix tokens -> d_cur [N_tok, 768]
        if (!conv_patch.run(miopen, d_pixels, w16("enc.patch_embed.w"), d_patch_out, d_miopen_ws, nullptr)) {
            return false;
        }
        hipLaunchKernelGGL(k_patch_and_prefix, dim3(grid(n_tokens * hidden_size)), dim3(kBlk), 0, stream,
                           d_patch_out, w32("enc.patch_embed.b"), w32("enc.prefix_tokens"),
                           d_cur, num_prefix, n_patches, hidden_size);

        // 2. 11 DINOv3 Transformer blocks
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const float one = 1.0f;
        const float zero = 0.0f;

        for (int i = 0; i < num_layers; ++i) {
            const std::string p = "enc.blk." + std::to_string(i);

            // norm1 -> fused QKV -> bias+RoPE+split -> WMMA Batched Attn -> o_proj -> ls1+res
            hipLaunchKernelGGL(k_layernorm_768, dim3(n_tokens), dim3(256), 0, stream,
                               d_cur, w32(p + ".norm1.w"), w32(p + ".norm1.b"), d_norm, n_tokens, ln_eps);
            if (!gemm_token(d_norm, w16(p + ".attn.qkv.w"), d_qkv, n_tokens, 768, 2304)) return false;
            hipLaunchKernelGGL(k_qkv_bias_rope_split, dim3(grid(n_tokens * 12 * 32)), dim3(kBlk), 0, stream,
                               d_qkv, w32(p + ".attn.qkv.b"), d_rope_cos, d_rope_sin,
                               d_q, d_k, d_v, n_tokens);
            // S[12, N, N] (F32) = scale * Q[12, N, 64] @ K[12, N, 64]^T
            if (hipblasGemmStridedBatchedEx(
                    blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                    n_tokens, n_tokens, head_dim, &attn_scale,
                    d_k, HIP_R_16F, head_dim, static_cast<long long>(n_tokens) * head_dim,
                    d_q, HIP_R_16F, head_dim, static_cast<long long>(n_tokens) * head_dim,
                    &zero,
                    d_attn_scores, HIP_R_32F, n_tokens, static_cast<long long>(n_tokens) * n_tokens,
                    num_heads, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) {
                return false;
            }
            hipLaunchKernelGGL(k_softmax_f32_to_f16, dim3(num_heads * n_tokens), dim3(256), 0, stream,
                               d_attn_scores, d_attn_probs, num_heads * n_tokens, n_tokens);
            // O_h[12, N, 64] = P[12, N, N] @ V[12, N, 64] (reuse d_q as O_h)
            if (hipblasGemmStridedBatchedEx(
                    blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                    head_dim, n_tokens, n_tokens, &one,
                    d_v, HIP_R_16F, head_dim, static_cast<long long>(n_tokens) * head_dim,
                    d_attn_probs, HIP_R_16F, n_tokens, static_cast<long long>(n_tokens) * n_tokens,
                    &zero,
                    d_q, HIP_R_16F, head_dim, static_cast<long long>(n_tokens) * head_dim,
                    num_heads, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) {
                return false;
            }
            hipLaunchKernelGGL(k_merge_heads_12x64, dim3(grid(n_tokens * 768)), dim3(kBlk), 0, stream,
                               d_q, d_attn, n_tokens);
            if (!gemm_token_f32_out(d_attn, w16(p + ".attn.o.w"), d_proj, n_tokens, 768, 768)) return false;
            hipLaunchKernelGGL(k_bias_ls_residual, dim3(grid(n_tokens * 768)), dim3(kBlk), 0, stream,
                               d_cur, d_proj, w32(p + ".attn.o.b"), w32(p + ".ls1"), n_tokens, 768);

            // norm2 -> up_proj(F32 out) -> bias+GELU(->F16) -> down_proj(F32 out) -> ls2+res(F32)
            hipLaunchKernelGGL(k_layernorm_768, dim3(n_tokens), dim3(256), 0, stream,
                               d_cur, w32(p + ".norm2.w"), w32(p + ".norm2.b"), d_norm, n_tokens, ln_eps);
            if (!gemm_token_f32_out(d_norm, w16(p + ".mlp.up.w"), d_mlp_f32, n_tokens, 768, 3072)) return false;
            hipLaunchKernelGGL(k_bias_gelu_erf, dim3(grid(n_tokens * 3072)), dim3(kBlk), 0, stream,
                               d_mlp_f32, d_mlp, w32(p + ".mlp.up.b"), n_tokens, 3072);
            if (!gemm_token_f32_out(d_mlp, w16(p + ".mlp.down.w"), d_proj, n_tokens, 3072, 768)) return false;
            hipLaunchKernelGGL(k_bias_ls_residual, dim3(grid(n_tokens * 768)), dim3(kBlk), 0, stream,
                               d_cur, d_proj, w32(p + ".mlp.down.b"), w32(p + ".ls2"), n_tokens, 768);

            // Tap patch tokens (skipping 5 prefix tokens) after blocks 1, 4, 7, 10
            int tap_idx = -1;
            if (i == 1) tap_idx = 0;
            else if (i == 4) tap_idx = 1;
            else if (i == 7) tap_idx = 2;
            else if (i == 10) tap_idx = 3;
            if (tap_idx >= 0) {
                hipLaunchKernelGGL(k_f32_to_f16, dim3(grid(n_patches * 768)), dim3(kBlk), 0, stream,
                                   d_cur + num_prefix * 768, d_tapped[tap_idx], n_patches * 768);
            }
        }

        // 3. DPT projections + resize + scratch.layer_rn
        // t=0: fused proj_up.0 (768->4096) + PS4 -> d_sp_a [256, 4ph, 4pw] -> rn.1 -> d_rn[0]
        if (!gemm_token(d_tapped[0], w16("dpt.proj_up.0.w"), d_dpt_tok, n_patches, 768, 4096)) return false;
        hipLaunchKernelGGL(k_proj_up_pixelshuffle, dim3(grid(256 * 4 * ph * 4 * pw)), dim3(kBlk), 0, stream,
                           d_dpt_tok, w32("dpt.proj_up.0.b"), d_sp_a, pw, ph, 256, 4);
        if (!conv_rn[0].run(miopen, d_sp_a, w16("dpt.rn.1.w"), d_rn[0], d_miopen_ws, nullptr)) return false;

        // t=1: fused proj_up.1 (768->2048) + PS2 -> d_sp_a [512, 2ph, 2pw] -> rn.2 -> d_rn[1]
        if (!gemm_token(d_tapped[1], w16("dpt.proj_up.1.w"), d_dpt_tok, n_patches, 768, 2048)) return false;
        hipLaunchKernelGGL(k_proj_up_pixelshuffle, dim3(grid(512 * 2 * ph * 2 * pw)), dim3(kBlk), 0, stream,
                           d_dpt_tok, w32("dpt.proj_up.1.b"), d_sp_a, pw, ph, 512, 2);
        if (!conv_rn[1].run(miopen, d_sp_a, w16("dpt.rn.2.w"), d_rn[1], d_miopen_ws, nullptr)) return false;

        // t=2: proj.2 (768->1024) -> NCHW d_sp_a [1024, ph, pw] -> rn.3 -> d_rn[2]
        if (!gemm_token(d_tapped[2], w16("dpt.proj.2.w"), d_dpt_tok, n_patches, 768, 1024)) return false;
        hipLaunchKernelGGL(k_tokens_bias_to_nchw, dim3(grid(1024 * n_patches)), dim3(kBlk), 0, stream,
                           d_dpt_tok, w32("dpt.proj.2.b"), d_sp_a, n_patches, 1024);
        if (!conv_rn[2].run(miopen, d_sp_a, w16("dpt.rn.3.w"), d_rn[2], d_miopen_ws, nullptr)) return false;

        // t=3: proj.3 (768->1024) -> NCHW d_sp_a -> resize.3 (s=2) -> d_sp_b -> bias -> rn.4 -> d_rn[3]
        if (!gemm_token(d_tapped[3], w16("dpt.proj.3.w"), d_dpt_tok, n_patches, 768, 1024)) return false;
        hipLaunchKernelGGL(k_tokens_bias_to_nchw, dim3(grid(1024 * n_patches)), dim3(kBlk), 0, stream,
                           d_dpt_tok, w32("dpt.proj.3.b"), d_sp_a, n_patches, 1024);
        if (!conv_resize3.run(miopen, d_sp_a, w16("dpt.resize.3.w"), d_sp_b, d_miopen_ws, nullptr)) return false;
        hipLaunchKernelGGL(k_spatial_epilogue, dim3(grid(1024 * (ph / 2) * (pw / 2))), dim3(kBlk), 0, stream,
                           d_sp_b, w32("dpt.resize.3.b"), nullptr, d_sp_a, 1024, (ph / 2) * (pw / 2), 0);
        if (!conv_rn[3].run(miopen, d_sp_a, w16("dpt.rn.4.w"), d_rn[3], d_miopen_ws, nullptr)) return false;

        // 4. RefineNets 4 -> 3 -> 2 -> 1
        auto run_rcu = [&](const ConvOp& c1, const std::string& p1,
                           const ConvOp& c2, const std::string& p2,
                           const __half* in_x, __half* out_y, int sh, int sw) -> bool {
            const int hw = sh * sw;
            hipLaunchKernelGGL(k_spatial_epilogue, dim3(grid(256 * hw)), dim3(kBlk), 0, stream,
                               in_x, nullptr, nullptr, d_sp_a, 256, hw, 3);  // relu(in_x) -> d_sp_a
            if (!c1.run(miopen, d_sp_a, w16(p1 + ".w"), d_sp_b, d_miopen_ws, nullptr)) return false;
            hipLaunchKernelGGL(k_spatial_epilogue, dim3(grid(256 * hw)), dim3(kBlk), 0, stream,
                               d_sp_b, w32(p1 + ".b"), nullptr, d_sp_a, 256, hw, 1);  // relu(conv1+b1) -> d_sp_a
            if (!c2.run(miopen, d_sp_a, w16(p2 + ".w"), d_sp_b, d_miopen_ws, nullptr)) return false;
            hipLaunchKernelGGL(k_spatial_epilogue, dim3(grid(256 * hw)), dim3(kBlk), 0, stream,
                               d_sp_b, w32(p2 + ".b"), in_x, out_y, 256, hw, 2);  // conv2+b2+in_x -> out_y
            return true;
        };

        auto run_refinenet = [&](int r, const __half* x0, const __half* x1,
                                 __half* out_dst, int sh, int sw, int dh, int dw) -> bool {
            const int idx = r - 1;
            const std::string rp = "dpt.refine." + std::to_string(r);
            const __half* rcu2_in = x0;
            if (x1 != nullptr) {
                // d_sp_c = rcu1(x1), then d_sp_c = x0 + d_sp_c
                if (!run_rcu(conv_refine_rcu1_c1[idx], rp + ".rcu1.conv1",
                             conv_refine_rcu1_c2[idx], rp + ".rcu1.conv2",
                             x1, d_sp_c, sh, sw)) return false;
                hipLaunchKernelGGL(k_spatial_epilogue, dim3(grid(256 * sh * sw)), dim3(kBlk), 0, stream,
                                   d_sp_c, nullptr, x0, d_sp_c, 256, sh * sw, 2);
                rcu2_in = d_sp_c;
            }
            // d_sp_c = rcu2(rcu2_in)
            if (!run_rcu(conv_refine_rcu2_c1[idx], rp + ".rcu2.conv1",
                         conv_refine_rcu2_c2[idx], rp + ".rcu2.conv2",
                         rcu2_in, d_sp_c, sh, sw)) return false;
            // Bilinear upsample d_sp_c -> d_sp_a [256, dh, dw]
            hipLaunchKernelGGL(k_bilinear_upsample, dim3(grid(256 * dh * dw)), dim3(kBlk), 0, stream,
                               d_sp_c, d_sp_a, 256, sh, sw, dh, dw);
            // 1x1 out_conv (zero transpose hipBLAS GEMM!) -> d_sp_b -> bias -> out_dst
            if (!gemm_conv1x1(d_sp_a, w16(rp + ".out.w"), d_sp_b, dh * dw, 256, 256)) return false;
            hipLaunchKernelGGL(k_spatial_epilogue, dim3(grid(256 * dh * dw)), dim3(kBlk), 0, stream,
                               d_sp_b, w32(rp + ".out.b"), nullptr, out_dst, 256, dh * dw, 0);
            return true;
        };

        // path4 -> d_path [256, ph, pw]
        if (!run_refinenet(4, d_rn[3], nullptr, d_path, ph / 2, pw / 2, ph, pw)) return false;
        // path3 -> d_path [256, 2ph, 2pw]
        if (!run_refinenet(3, d_path, d_rn[2], d_path, ph, pw, 2 * ph, 2 * pw)) return false;
        // path2 -> d_path [256, 4ph, 4pw]
        if (!run_refinenet(2, d_path, d_rn[1], d_path, 2 * ph, 2 * pw, 4 * ph, 4 * pw)) return false;
        // path1 -> d_path [256, 8ph=H/2, 8pw=W/2]
        if (!run_refinenet(1, d_path, d_rn[0], d_path, 4 * ph, 4 * pw, 8 * ph, 8 * pw)) return false;

        // 5. Classifier head on path1 (tiny! runs on same stream before shared mask head finishes)
        hipLaunchKernelGGL(k_global_avg_pool, dim3(256), dim3(256), 0, stream,
                           d_path, d_pooled, 256, (h / 2) * (w / 2));
        hipLaunchKernelGGL(k_classifier_mlp, dim3(1), dim3(64), 0, stream,
                           d_pooled, w16("cls.fc1.w"), w32("cls.fc1.b"),
                           w16("cls.fc2.w"), w32("cls.fc2.b"), d_aux);

        // 6. Shared Mask Head upsample -> d_feat [64, H, W]
        if (!conv_mask_c1.run(miopen, d_path, w16("mask.conv1.w"), d_sp_a, d_miopen_ws, nullptr)) return false;
        hipLaunchKernelGGL(k_spatial_epilogue, dim3(grid(128 * (h / 2) * (w / 2))), dim3(kBlk), 0, stream,
                           d_sp_a, w32("mask.conv1.b"), nullptr, d_sp_a, 128, (h / 2) * (w / 2), 0);

        if (!conv_mask_up3x3.run(miopen, d_sp_a, w16("mask.up_conv3x3.w"), d_sp_b, d_miopen_ws, nullptr)) return false;
        hipLaunchKernelGGL(k_pixelshuffle_2x_bias_relu, dim3(grid(64 * h * w)), dim3(kBlk), 0, stream,
                           d_sp_b, w32("mask.up_conv3x3.b"), d_sp_a, 64, h / 2, w / 2);

        if (!conv_mask_upconv.run(miopen, d_sp_a, w16("mask.up_conv.w"), d_feat, d_miopen_ws, nullptr)) return false;
        hipLaunchKernelGGL(k_spatial_epilogue, dim3(grid(64 * h * w)), dim3(kBlk), 0, stream,
                           d_feat, w32("mask.up_conv.b"), nullptr, d_feat, 64, h * w, 1);

        // Read 3 classifier scores (12 bytes) to run ONLY the winning mask head!
        float scores[3] = {0.0f, 0.0f, 0.0f};
        if (hipMemcpyAsync(scores, d_aux, sizeof(scores), hipMemcpyDeviceToHost, stream) != hipSuccess) return false;
        if (hipStreamSynchronize(stream) != hipSuccess) return false;

        int best_idx = 0;
        if (scores[1] > scores[best_idx]) best_idx = 1;
        if (scores[2] > scores[best_idx]) best_idx = 2;

        // 7. Winning mask head only
        const std::string mp = "mask.head." + std::to_string(best_idx);
        if (!conv_mask_head_c1[best_idx].run(miopen, d_feat, w16(mp + ".c1.w"), d_sp_a, d_miopen_ws, nullptr)) {
            return false;
        }
        hipLaunchKernelGGL(k_spatial_epilogue, dim3(grid(32 * h * w)), dim3(kBlk), 0, stream,
                           d_sp_a, w32(mp + ".c1.b"), nullptr, d_sp_a, 32, h * w, 1);
        if (!gemm_conv1x1(d_sp_a, w16(mp + ".c2.w"), d_sp_b, h * w, 32, 1)) return false;
        hipLaunchKernelGGL(k_bias_sigmoid_to_f32, dim3(grid(h * w)), dim3(kBlk), 0, stream,
                           d_sp_b, w32(mp + ".c2.b"), d_alpha, h * w);

        if (hipMemcpyAsync(out_alpha, d_alpha, static_cast<size_t>(w) * h * sizeof(float),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
            return false;
        }
        if (hipStreamSynchronize(stream) != hipSuccess) return false;

        const auto t1 = std::chrono::steady_clock::now();
        if (res_out) {
            res_out->best_mask_idx = best_idx;
            res_out->scores[0] = scores[0];
            res_out->scores[1] = scores[1];
            res_out->scores[2] = scores[2];
            res_out->infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        return true;
    }
};

Ben3RocmBackend::Ben3RocmBackend() : impl_(std::make_unique<Impl>()) {}
Ben3RocmBackend::~Ben3RocmBackend() = default;

bool Ben3RocmBackend::init(const std::string& gguf_path, int width, int height,
                           std::string* err_out) {
    if (!impl_->init_device(err_out)) return false;
    if (!impl_->load_weights(gguf_path, err_out)) return false;
    if (!impl_->setup_resolution(width, height, err_out)) return false;
    return true;
}

bool Ben3RocmBackend::set_resolution(int width, int height, std::string* err_out) {
    if (width == impl_->width && height == impl_->height) return true;
    return impl_->setup_resolution(width, height, err_out);
}

bool Ben3RocmBackend::infer_rgb_u8(const uint8_t* rgb_hwc, float* out_alpha,
                                   InferResult* res_out) {
    const auto t0 = std::chrono::steady_clock::now();
    const int n_pix = impl_->width * impl_->height;
    if (hipMemcpyAsync(impl_->d_rgb_u8, rgb_hwc, static_cast<size_t>(n_pix) * 3,
                       hipMemcpyHostToDevice, impl_->stream) != hipSuccess) {
        return false;
    }
    hipLaunchKernelGGL(k_rgb_u8_to_f16_chw, dim3((n_pix + 255) / 256), dim3(256), 0, impl_->stream,
                       impl_->d_rgb_u8, impl_->d_pixels, n_pix);
    return impl_->run_forward_on_pixels(out_alpha, res_out, t0);
}

bool Ben3RocmBackend::infer_chw_f32(const float* chw_normalized, float* out_alpha,
                                    InferResult* res_out) {
    const auto t0 = std::chrono::steady_clock::now();
    const int n = impl_->width * impl_->height * 3;
    if (hipMemcpyAsync(impl_->d_in_f32, chw_normalized, static_cast<size_t>(n) * sizeof(float),
                       hipMemcpyHostToDevice, impl_->stream) != hipSuccess) {
        return false;
    }
    hipLaunchKernelGGL(k_f32_to_f16, dim3((n + 255) / 256), dim3(256), 0, impl_->stream,
                       impl_->d_in_f32, impl_->d_pixels, n);
    return impl_->run_forward_on_pixels(out_alpha, res_out, t0);
}

EngineStats Ben3RocmBackend::stats() const { return impl_->stats; }
int Ben3RocmBackend::width() const { return impl_->width; }
int Ben3RocmBackend::height() const { return impl_->height; }

void Ben3RocmBackend::profile_one_frame(const uint8_t* rgb_hwc) {
    std::vector<float> tmp(static_cast<size_t>(impl_->width) * impl_->height);
    InferResult r;
    infer_rgb_u8(rgb_hwc, tmp.data(), &r);
    std::printf("ROCm10.2 single-frame wall time: %.2f ms (%.1f fps)\n",
                r.infer_ms, 1000.0 / r.infer_ms);
}

}  // namespace ben3
