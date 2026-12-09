#include "ben3_engine.hpp"
#ifdef BEN3_ENABLE_ROCM
#include "ben3_rocm.hpp"
#endif

#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <thread>
#include <tuple>
#include <unordered_map>

namespace ben3 {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kImageNetMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kImageNetInvStd[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};

void set_err(std::string* err_out, const std::string& msg) {
    if (err_out) *err_out = msg;
}

ggml_tensor* req_tensor(const std::unordered_map<std::string, ggml_tensor*>& map,
                        const std::string& name, std::string* err_out) {
    auto it = map.find(name);
    if (it == map.end()) {
        set_err(err_out, "Missing required GGUF tensor: " + name);
        return nullptr;
    }
    return it->second;
}

ggml_tensor* conv2d_bias(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w,
                         ggml_tensor* b, int stride, int pad,
                         ConvMode conv_mode) {
    const int64_t spatial = x->ne[0] * x->ne[1];
    const bool use_direct =
        (conv_mode == ConvMode::Direct) ||
        (conv_mode == ConvMode::Hybrid && spatial >= 100000);
    ggml_tensor* y = use_direct
        ? ggml_conv_2d_direct(ctx, w, x, stride, stride, pad, pad, 1, 1)
        : ggml_conv_2d(ctx, w, x, stride, stride, pad, pad, 1, 1);
    if (b) {
        ggml_tensor* b4 = ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1);
        y = ggml_add_inplace(ctx, y, b4);
    }
    return y;
}

ggml_tensor* conv1x1_spatial(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w,
                             ggml_tensor* b, ConvMode conv_mode) {
    if (conv_mode == ConvMode::Im2Col) {
        // Fast GEMM path on small/medium spatial maps
        const int64_t W = x->ne[0];
        const int64_t H = x->ne[1];
        const int64_t IC = x->ne[2];
        const int64_t OC = w->ne[1];
        const int64_t HW = W * H;
        ggml_tensor* xt = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, x, HW, IC)));
        ggml_tensor* y = ggml_mul_mat(ctx, w, xt);
        if (b) y = ggml_add_inplace(ctx, y, b);
        ggml_tensor* yt = ggml_cont(ctx, ggml_transpose(ctx, y));
        return ggml_reshape_4d(ctx, yt, W, H, OC, 1);
    }
    ggml_tensor* w4 = ggml_reshape_4d(ctx, w, 1, 1, w->ne[0], w->ne[1]);
    ggml_tensor* y = ggml_conv_2d_direct(ctx, w4, x, 1, 1, 0, 0, 1, 1);
    if (b) {
        ggml_tensor* b4 = ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1);
        y = ggml_add_inplace(ctx, y, b4);
    }
    return y;
}

ggml_tensor* layer_norm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w,
                        ggml_tensor* b, float eps) {
    ggml_tensor* y = ggml_norm(ctx, x, eps);
    y = ggml_mul_inplace(ctx, y, w);
    y = ggml_add_inplace(ctx, y, b);
    return y;
}

ggml_tensor* apply_rope(ggml_context* ctx, ggml_tensor* x, ggml_tensor* cos_t,
                        ggml_tensor* sin_t) {
    const int64_t hd = x->ne[0];
    const int64_t half = hd / 2;
    const int64_t n_tok = x->ne[1];
    const int64_t n_head = x->ne[2];

    ggml_tensor* x1 = ggml_view_3d(ctx, x, half, n_tok, n_head,
                                   x->nb[1], x->nb[2], 0);
    ggml_tensor* x2 = ggml_view_3d(ctx, x, half, n_tok, n_head,
                                   x->nb[1], x->nb[2], half * x->nb[0]);
    ggml_tensor* neg_x2 = ggml_scale_inplace(ctx, ggml_cont(ctx, x2), -1.0f);
    ggml_tensor* rot = ggml_concat(ctx, neg_x2, ggml_cont(ctx, x1), 0);

    ggml_tensor* t1 = ggml_mul(ctx, x, cos_t);
    ggml_tensor* t2 = ggml_mul_inplace(ctx, rot, sin_t);
    return ggml_add_inplace(ctx, t1, t2);
}

ggml_tensor* residual_conv_unit(ggml_context* ctx, ggml_tensor* x,
                                ggml_tensor* c1_w, ggml_tensor* c1_b,
                                ggml_tensor* c2_w, ggml_tensor* c2_b,
                                ConvMode conv_mode) {
    ggml_tensor* out = ggml_relu(ctx, x);
    out = conv2d_bias(ctx, out, c1_w, c1_b, 1, 1, conv_mode);
    out = ggml_relu_inplace(ctx, out);
    out = conv2d_bias(ctx, out, c2_w, c2_b, 1, 1, conv_mode);
    return ggml_add_inplace(ctx, out, x);
}

// PixelShuffle from token linear output [OC * s * s, pw * ph] -> [s * pw, s * ph, OC, 1]
// Weight channel order: (OC, ky=s, kx=s) with kx fastest in ggml.
ggml_tensor* pixel_shuffle_tokens(ggml_context* ctx, ggml_tensor* y,
                                  int64_t pw, int64_t ph, int64_t oc, int64_t s) {
    // [s*s, OC, pw, ph] -> permute(0,3,1,2) -> [s*s, pw, ph, OC]
    y = ggml_reshape_4d(ctx, y, s * s, oc, pw, ph);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 3, 1, 2));
    // [s, s, pw, ph*OC] -> permute(0,2,1,3) -> [s, pw, s, ph*OC]
    y = ggml_reshape_4d(ctx, y, s, s, pw, ph * oc);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));
    return ggml_reshape_4d(ctx, y, s * pw, s * ph, oc, 1);
}

// 2x PixelShuffle from spatial conv output [W_in, H_in, 4 * OC, 1] -> [2*W_in, 2*H_in, OC, 1]
// Channel order: (OC, py=2, px=2) with px fastest in ggml.
ggml_tensor* pixel_shuffle_2x_spatial(ggml_context* ctx, ggml_tensor* y, int64_t oc) {
    const int64_t wi = y->ne[0];
    const int64_t hi = y->ne[1];
    // [wi, hi, px=2, py + 2*oc] -> permute(1,2,0,3) -> [px=2, wi, hi, py + 2*oc]
    y = ggml_reshape_4d(ctx, y, wi, hi, 2, 2 * oc);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 1, 2, 0, 3));
    // [2*wi, hi, py=2, oc] -> permute(0,2,1,3) -> [2*wi, py=2, hi, oc]
    y = ggml_reshape_4d(ctx, y, 2 * wi, hi, 2, oc);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));
    return ggml_reshape_4d(ctx, y, 2 * wi, 2 * hi, oc, 1);
}

}  // namespace

RopeTables compute_rope_tables(int width, int height, int patch_size,
                               int head_dim, int num_prefix,
                               float rope_theta) {
    const int pw = width / patch_size;
    const int ph = height / patch_size;
    const int n_patches = pw * ph;
    const int n_tokens = num_prefix + n_patches;
    const int quarter = head_dim / 4;

    RopeTables t;
    t.width = width;
    t.height = height;
    t.num_tokens = n_tokens;
    t.head_dim = head_dim;
    t.cos_data.assign(static_cast<size_t>(n_tokens) * head_dim, 1.0f);
    t.sin_data.assign(static_cast<size_t>(n_tokens) * head_dim, 0.0f);

    std::vector<double> inv_freq(quarter);
    for (int k = 0; k < quarter; ++k) {
        const double exponent = static_cast<double>(4 * k) / static_cast<double>(head_dim);
        inv_freq[k] = 1.0 / std::pow(static_cast<double>(rope_theta), exponent);
    }

    for (int py = 0; py < ph; ++py) {
        const double cy = 2.0 * ((static_cast<double>(py) + 0.5) / static_cast<double>(ph)) - 1.0;
        for (int px = 0; px < pw; ++px) {
            const double cx = 2.0 * ((static_cast<double>(px) + 0.5) / static_cast<double>(pw)) - 1.0;
            const int tok = num_prefix + py * pw + px;
            float* cos_row = t.cos_data.data() + static_cast<size_t>(tok) * head_dim;
            float* sin_row = t.sin_data.data() + static_cast<size_t>(tok) * head_dim;

            for (int k = 0; k < quarter; ++k) {
                const double ay = 2.0 * static_cast<double>(kPi) * cy * inv_freq[k];
                const double ax = 2.0 * static_cast<double>(kPi) * cx * inv_freq[k];
                const float cosy = static_cast<float>(std::cos(ay));
                const float siny = static_cast<float>(std::sin(ay));
                const float cosx = static_cast<float>(std::cos(ax));
                const float sinx = static_cast<float>(std::sin(ax));

                cos_row[k] = cosy;
                sin_row[k] = siny;
                cos_row[quarter + k] = cosx;
                sin_row[quarter + k] = sinx;
                cos_row[2 * quarter + k] = cosy;
                sin_row[2 * quarter + k] = siny;
                cos_row[3 * quarter + k] = cosx;
                sin_row[3 * quarter + k] = sinx;
            }
        }
    }
    return t;
}

void preprocess_rgb_u8(const uint8_t* rgb_hwc, int width, int height,
                       float* out_chw) {
    const size_t plane = static_cast<size_t>(width) * static_cast<size_t>(height);
    float* r_dst = out_chw;
    float* g_dst = out_chw + plane;
    float* b_dst = out_chw + 2 * plane;

    constexpr float kInv255 = 1.0f / 255.0f;
    for (size_t i = 0; i < plane; ++i) {
        const float r = static_cast<float>(rgb_hwc[3 * i + 0]) * kInv255;
        const float g = static_cast<float>(rgb_hwc[3 * i + 1]) * kInv255;
        const float b = static_cast<float>(rgb_hwc[3 * i + 2]) * kInv255;
        r_dst[i] = (r - kImageNetMean[0]) * kImageNetInvStd[0];
        g_dst[i] = (g - kImageNetMean[1]) * kImageNetInvStd[1];
        b_dst[i] = (b - kImageNetMean[2]) * kImageNetInvStd[2];
    }
}

struct Ben3Engine::Impl {
#ifdef BEN3_ENABLE_ROCM
    std::unique_ptr<Ben3RocmBackend> rocm;
#endif
    // Backends
    ggml_backend_t gpu_backend = nullptr;
    ggml_backend_t cpu_backend = nullptr;
    ggml_backend_sched_t main_sched = nullptr;
    ggml_backend_sched_t head_sched[3] = {nullptr, nullptr, nullptr};
    std::string backend_name;
    ConvMode conv_mode = ConvMode::Hybrid;

    // Weights
    ggml_context* weight_ctx = nullptr;
    ggml_backend_buffer_t weight_buf = nullptr;
    std::unordered_map<std::string, ggml_tensor*> weights;

    // Persistent GPU handoff tensor between main_graph and head_graph[best_idx]
    ggml_context* handoff_ctx = nullptr;
    ggml_backend_buffer_t handoff_buf = nullptr;
    ggml_tensor* shared_feat = nullptr;

    // Model hyperparams
    int patch_size = 16;
    int hidden_size = 768;
    int num_layers = 11;
    int num_heads = 12;
    int num_prefix = 5;
    float rope_theta = 100.0f;
    float ln_eps = 1e-5f;

    // Main graph state
    int width = 0;
    int height = 0;
    ggml_context* main_ctx = nullptr;
    ggml_cgraph* main_graph = nullptr;
    ggml_tensor* in_pixels = nullptr;
    ggml_tensor* in_rope_cos = nullptr;
    ggml_tensor* in_rope_sin = nullptr;
    ggml_tensor* out_aux = nullptr;
    ggml_tensor* out_feat_cpy = nullptr;

    // Per-head graphs (only the winning head runs!)
    ggml_context* head_ctx[3] = {nullptr, nullptr, nullptr};
    ggml_cgraph* head_graph[3] = {nullptr, nullptr, nullptr};
    ggml_tensor* out_mask[3] = {nullptr, nullptr, nullptr};

    std::vector<float> tmp_chw;
    EngineStats stats;

    ~Impl() {
        free_graphs();
        if (main_sched) ggml_backend_sched_free(main_sched);
        for (int m = 0; m < 3; ++m) {
            if (head_sched[m]) ggml_backend_sched_free(head_sched[m]);
        }
        if (weight_buf) ggml_backend_buffer_free(weight_buf);
        if (weight_ctx) ggml_free(weight_ctx);
        if (gpu_backend) ggml_backend_free(gpu_backend);
        if (cpu_backend) ggml_backend_free(cpu_backend);
    }

    void free_graphs() {
        if (main_sched) ggml_backend_sched_reset(main_sched);
        for (int m = 0; m < 3; ++m) {
            if (head_sched[m]) ggml_backend_sched_reset(head_sched[m]);
            if (head_ctx[m]) {
                ggml_free(head_ctx[m]);
                head_ctx[m] = nullptr;
            }
            head_graph[m] = nullptr;
            out_mask[m] = nullptr;
        }
        if (main_ctx) {
            ggml_free(main_ctx);
            main_ctx = nullptr;
        }
        if (handoff_buf) {
            ggml_backend_buffer_free(handoff_buf);
            handoff_buf = nullptr;
        }
        if (handoff_ctx) {
            ggml_free(handoff_ctx);
            handoff_ctx = nullptr;
        }
        shared_feat = nullptr;
        main_graph = nullptr;
        in_pixels = nullptr;
        in_rope_cos = nullptr;
        in_rope_sin = nullptr;
        out_aux = nullptr;
        out_feat_cpy = nullptr;
    }

    ggml_backend_sched_t make_sched(size_t graph_size) {
        if (gpu_backend) {
            ggml_backend_t backends[2] = {gpu_backend, cpu_backend};
            return ggml_backend_sched_new(backends, nullptr, 2, graph_size, false, true);
        }
        ggml_backend_t backends[1] = {cpu_backend};
        return ggml_backend_sched_new(backends, nullptr, 1, graph_size, false, true);
    }

    bool init_backends(BackendMode mode, std::string* err_out) {
        static bool loaded = false;
        if (!loaded) {
            ggml_backend_load_all();
            if (ggml_backend_dev_count() <= 1) {
                ggml_backend_load_all_from_path("/usr/lib/x86_64-linux-gnu/ggml/backends1");
            }
            loaded = true;
        }

        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_dev) {
            set_err(err_out, "No GGML CPU backend found");
            return false;
        }
        cpu_backend = ggml_backend_dev_init(cpu_dev, nullptr);
        if (!cpu_backend) {
            set_err(err_out, "Failed to initialize GGML CPU backend");
            return false;
        }
        const int n_threads = std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency()) / 2));
        auto set_n_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu_dev),
                                              "ggml_backend_set_n_threads"));
        if (set_n_threads) set_n_threads(cpu_backend, n_threads);

        auto find_dev_by_prefix = [&](const char* prefix) -> ggml_backend_dev_t {
            const size_t n_dev = ggml_backend_dev_count();
            const size_t plen = std::strlen(prefix);
            for (size_t i = 0; i < n_dev; ++i) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                const char* name = ggml_backend_dev_name(dev);
                const auto dtype = ggml_backend_dev_type(dev);
                if ((dtype == GGML_BACKEND_DEVICE_TYPE_GPU ||
                     dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) &&
                    name && std::strncmp(name, prefix, plen) == 0) {
                    return dev;
                }
            }
            return nullptr;
        };

        if (mode != BackendMode::Cpu) {
            ggml_backend_dev_t gpu_dev = nullptr;
            if (mode == BackendMode::Vulkan) {
                gpu_dev = find_dev_by_prefix("Vulkan");
            } else if (mode == BackendMode::Hip) {
                gpu_dev = find_dev_by_prefix("ROCm");
                if (!gpu_dev) gpu_dev = find_dev_by_prefix("HIP");
            } else {
                // Auto: prefer Vulkan, then ROCm/HIP, then any GPU/IGPU
                gpu_dev = find_dev_by_prefix("Vulkan");
                if (!gpu_dev) gpu_dev = find_dev_by_prefix("ROCm");
                if (!gpu_dev) gpu_dev = find_dev_by_prefix("HIP");
                if (!gpu_dev) gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
                if (!gpu_dev) gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
            }

            if (gpu_dev) {
                gpu_backend = ggml_backend_dev_init(gpu_dev, nullptr);
                if (gpu_backend) {
                    const char* dname = ggml_backend_dev_name(gpu_dev);
                    const char* desc = ggml_backend_dev_description(gpu_dev);
                    backend_name = std::string(dname ? dname : "GPU") +
                                   " (" + (desc ? desc : "GPU") + ")";
                }
            }

            if (!gpu_backend && (mode == BackendMode::Vulkan || mode == BackendMode::Hip)) {
                set_err(err_out, std::string("Requested ") +
                        (mode == BackendMode::Vulkan ? "Vulkan" : "HIP") +
                        " backend could not be initialized");
                return false;
            }
        }

        if (!gpu_backend) backend_name = "CPU";

        main_sched = make_sched(8192);
        if (!main_sched) {
            set_err(err_out, "Failed to create main ggml_backend_sched");
            return false;
        }
        for (int m = 0; m < 3; ++m) {
            head_sched[m] = make_sched(256);
            if (!head_sched[m]) {
                set_err(err_out, "Failed to create head ggml_backend_sched");
                return false;
            }
        }
        stats.backend_name = backend_name;
        return true;
    }

    bool load_weights(const std::string& gguf_path, std::string* err_out) {
        gguf_init_params params = {};
        params.no_alloc = true;
        params.ctx = &weight_ctx;

        gguf_context* gctx = gguf_init_from_file(gguf_path.c_str(), params);
        if (!gctx) {
            set_err(err_out, "Failed to open GGUF file: " + gguf_path);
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

        const int fmt_ver = get_u32("ben3.format_version", 1);
        if (fmt_ver < 2) {
            gguf_free(gctx);
            set_err(err_out, "GGUF format_version < 2; please re-run tools/convert_ben3_to_gguf.py");
            return false;
        }

        patch_size = get_u32("ben3.patch_size", 16);
        hidden_size = get_u32("ben3.hidden_size", 768);
        num_layers = get_u32("ben3.num_layers", 11);
        num_heads = get_u32("ben3.num_heads", 12);
        num_prefix = 1 + get_u32("ben3.num_register_tokens", 4);
        rope_theta = get_f32("ben3.rope_theta", 100.0f);
        ln_eps = get_f32("ben3.layer_norm_eps", 1e-5f);

        ggml_backend_t primary = gpu_backend ? gpu_backend : cpu_backend;
        weight_buf = ggml_backend_alloc_ctx_tensors(weight_ctx, primary);
        if (!weight_buf) {
            gguf_free(gctx);
            set_err(err_out, "Failed to allocate backend buffer for model weights");
            return false;
        }
        stats.weight_bytes = ggml_backend_buffer_get_size(weight_buf);

        std::ifstream fin(gguf_path, std::ios::binary);
        if (!fin) {
            gguf_free(gctx);
            set_err(err_out, "Failed to open GGUF file for reading tensor data: " + gguf_path);
            return false;
        }

        const size_t data_offset = gguf_get_data_offset(gctx);
        const int64_t n_tensors = gguf_get_n_tensors(gctx);
        std::vector<uint8_t> staging;

        for (int64_t i = 0; i < n_tensors; ++i) {
            const char* name = gguf_get_tensor_name(gctx, i);
            ggml_tensor* t = ggml_get_tensor(weight_ctx, name);
            if (!t) {
                gguf_free(gctx);
                set_err(err_out, std::string("Tensor missing from ggml_context: ") + name);
                return false;
            }
            const size_t nbytes = ggml_nbytes(t);
            const size_t file_pos = data_offset + gguf_get_tensor_offset(gctx, i);
            staging.resize(nbytes);
            fin.seekg(static_cast<std::streamoff>(file_pos), std::ios::beg);
            fin.read(reinterpret_cast<char*>(staging.data()), static_cast<std::streamsize>(nbytes));
            if (!fin) {
                gguf_free(gctx);
                set_err(err_out, std::string("Short read for tensor: ") + name);
                return false;
            }
            ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
            weights[name] = t;
        }

        gguf_free(gctx);
        return true;
    }

    bool build_and_alloc_graphs(int w, int h, std::string* err_out) {
        if (w <= 0 || h <= 0 || (w % 32) != 0 || (h % 32) != 0) {
            set_err(err_out, "width and height must be positive multiples of 32");
            return false;
        }

        free_graphs();
        width = w;
        height = h;
        tmp_chw.resize(static_cast<size_t>(w) * h * 3);

        const int pw = w / patch_size;
        const int ph = h / patch_size;
        const int n_patches = pw * ph;
        const int n_tokens = num_prefix + n_patches;
        const int head_dim = hidden_size / num_heads;

        auto W = [&](const std::string& name) -> ggml_tensor* {
            return req_tensor(weights, name, err_out);
        };

        // Persistent GPU handoff tensor [W, H, 64, 1] shared between main_graph and head_graphs
        {
            ggml_init_params hp = {ggml_tensor_overhead() * 4, nullptr, true};
            handoff_ctx = ggml_init(hp);
            if (!handoff_ctx) {
                set_err(err_out, "Failed to init handoff context");
                return false;
            }
            shared_feat = ggml_new_tensor_4d(handoff_ctx, GGML_TYPE_F32, w, h, 64, 1);
            ggml_set_name(shared_feat, "shared_feat");
            ggml_backend_t primary = gpu_backend ? gpu_backend : cpu_backend;
            handoff_buf = ggml_backend_alloc_ctx_tensors(handoff_ctx, primary);
            if (!handoff_buf) {
                set_err(err_out, "Failed to allocate shared_feat buffer");
                return false;
            }
        }

        // --- Build Main Graph (Encoder + DPT + Classifier + Shared Mask Upsample) ---
        {
            const size_t buf_size = ggml_tensor_overhead() * 4096 +
                                    ggml_graph_overhead_custom(8192, false);
            ggml_init_params gp = {buf_size, nullptr, true};
            main_ctx = ggml_init(gp);
            if (!main_ctx) {
                set_err(err_out, "Failed to create main ggml graph context");
                return false;
            }

            in_pixels = ggml_new_tensor_4d(main_ctx, GGML_TYPE_F32, w, h, 3, 1);
            ggml_set_name(in_pixels, "in_pixels");
            ggml_set_input(in_pixels);

            in_rope_cos = ggml_new_tensor_3d(main_ctx, GGML_TYPE_F32, head_dim, n_tokens, 1);
            ggml_set_name(in_rope_cos, "in_rope_cos");
            ggml_set_input(in_rope_cos);

            in_rope_sin = ggml_new_tensor_3d(main_ctx, GGML_TYPE_F32, head_dim, n_tokens, 1);
            ggml_set_name(in_rope_sin, "in_rope_sin");
            ggml_set_input(in_rope_sin);

            // Patch embeddings
            ggml_tensor* patch_w = W("enc.patch_embed.w");
            ggml_tensor* patch_b = W("enc.patch_embed.b");
            ggml_tensor* prefix_tok = W("enc.prefix_tokens");
            if (!patch_w || !patch_b || !prefix_tok) return false;

            ggml_tensor* x = conv2d_bias(main_ctx, in_pixels, patch_w, patch_b, patch_size, 0, conv_mode);
            x = ggml_reshape_2d(main_ctx, x, n_patches, hidden_size);
            x = ggml_cont(main_ctx, ggml_transpose(main_ctx, x));
            ggml_tensor* cur = ggml_concat(main_ctx, prefix_tok, x, 1);

            // 11 DINOv3 Transformer blocks (fused QKV)
            ggml_tensor* tapped[4] = {nullptr, nullptr, nullptr, nullptr};
            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

            for (int i = 0; i < num_layers; ++i) {
                const std::string p = "enc.blk." + std::to_string(i);
                ggml_tensor* n1_w = W(p + ".norm1.w");
                ggml_tensor* n1_b = W(p + ".norm1.b");
                ggml_tensor* qkv_w = W(p + ".attn.qkv.w");
                ggml_tensor* qkv_b = W(p + ".attn.qkv.b");
                ggml_tensor* o_w = W(p + ".attn.o.w");
                ggml_tensor* o_b = W(p + ".attn.o.b");
                ggml_tensor* ls1 = W(p + ".ls1");
                ggml_tensor* n2_w = W(p + ".norm2.w");
                ggml_tensor* n2_b = W(p + ".norm2.b");
                ggml_tensor* up_w = W(p + ".mlp.up.w");
                ggml_tensor* up_b = W(p + ".mlp.up.b");
                ggml_tensor* dn_w = W(p + ".mlp.down.w");
                ggml_tensor* dn_b = W(p + ".mlp.down.b");
                ggml_tensor* ls2 = W(p + ".ls2");
                if (!n1_w || !n1_b || !qkv_w || !qkv_b || !o_w || !o_b ||
                    !ls1 || !n2_w || !n2_b || !up_w || !up_b || !dn_w || !dn_b || !ls2) {
                    return false;
                }

                ggml_tensor* u = layer_norm(main_ctx, cur, n1_w, n1_b, ln_eps);
                ggml_tensor* qkv = ggml_add_inplace(main_ctx, ggml_mul_mat(main_ctx, qkv_w, u), qkv_b);

                const size_t nb0 = qkv->nb[0];
                const size_t nb1 = qkv->nb[1];
                ggml_tensor* q = ggml_view_3d(main_ctx, qkv, head_dim, num_heads, n_tokens,
                                              head_dim * nb0, nb1, 0);
                ggml_tensor* k = ggml_view_3d(main_ctx, qkv, head_dim, num_heads, n_tokens,
                                              head_dim * nb0, nb1, hidden_size * nb0);
                ggml_tensor* v = ggml_view_3d(main_ctx, qkv, head_dim, num_heads, n_tokens,
                                              head_dim * nb0, nb1, 2 * hidden_size * nb0);

                q = ggml_cont(main_ctx, ggml_permute(main_ctx, q, 0, 2, 1, 3));
                k = ggml_cont(main_ctx, ggml_permute(main_ctx, k, 0, 2, 1, 3));
                v = ggml_cont(main_ctx, ggml_permute(main_ctx, v, 0, 2, 1, 3));

                q = apply_rope(main_ctx, q, in_rope_cos, in_rope_sin);
                k = apply_rope(main_ctx, k, in_rope_cos, in_rope_sin);

                ggml_tensor* k16 = ggml_cast(main_ctx, k, GGML_TYPE_F16);
                ggml_tensor* v16 = ggml_cast(main_ctx, v, GGML_TYPE_F16);
                ggml_tensor* attn = ggml_flash_attn_ext(
                    main_ctx, q, k16, v16, nullptr, attn_scale, 0.0f, 0.0f);
                ggml_prec_set_acc(attn, GGML_PREC_F32);
                attn = ggml_reshape_2d(main_ctx, attn, hidden_size, n_tokens);

                ggml_tensor* a = ggml_add_inplace(main_ctx, ggml_mul_mat(main_ctx, o_w, attn), o_b);
                cur = ggml_add(main_ctx, cur, ggml_mul_inplace(main_ctx, a, ls1));

                ggml_tensor* u2 = layer_norm(main_ctx, cur, n2_w, n2_b, ln_eps);
                ggml_tensor* m = ggml_add_inplace(main_ctx, ggml_mul_mat(main_ctx, up_w, u2), up_b);
                m = ggml_gelu_erf_inplace(main_ctx, m);
                m = ggml_add_inplace(main_ctx, ggml_mul_mat(main_ctx, dn_w, m), dn_b);
                cur = ggml_add(main_ctx, cur, ggml_mul_inplace(main_ctx, m, ls2));

                if (i == 1) tapped[0] = cur;
                if (i == 4) tapped[1] = cur;
                if (i == 7) tapped[2] = cur;
                if (i == 10) tapped[3] = cur;
            }

            // DPT projections + fused PixelShuffle upsampling + layer_rn
            ggml_tensor* layer_rn[4] = {nullptr, nullptr, nullptr, nullptr};
            for (int t = 0; t < 4; ++t) {
                ggml_tensor* rn_w = W("dpt.rn." + std::to_string(t + 1) + ".w");
                if (!rn_w) return false;

                ggml_tensor* p = ggml_view_2d(main_ctx, tapped[t], hidden_size, n_patches,
                                              tapped[t]->nb[1], num_prefix * tapped[t]->nb[1]);

                if (t == 0 || t == 1) {
                    const std::string ti = std::to_string(t);
                    ggml_tensor* pu_w = W("dpt.proj_up." + ti + ".w");
                    ggml_tensor* pu_b = W("dpt.proj_up." + ti + ".b");
                    if (!pu_w || !pu_b) return false;
                    const int64_t s = (t == 0) ? 4 : 2;
                    const int64_t oc = (t == 0) ? 256 : 512;
                    ggml_tensor* y = ggml_add_inplace(main_ctx, ggml_mul_mat(main_ctx, pu_w, p), pu_b);
                    p = pixel_shuffle_tokens(main_ctx, y, pw, ph, oc, s);
                } else {
                    const std::string ti = std::to_string(t);
                    ggml_tensor* proj_w = W("dpt.proj." + ti + ".w");
                    ggml_tensor* proj_b = W("dpt.proj." + ti + ".b");
                    if (!proj_w || !proj_b) return false;
                    p = ggml_add_inplace(main_ctx, ggml_mul_mat(main_ctx, proj_w, p), proj_b);
                    const int64_t oc = proj_w->ne[1];
                    p = ggml_cont(main_ctx, ggml_transpose(main_ctx, p));
                    p = ggml_reshape_4d(main_ctx, p, pw, ph, oc, 1);

                    if (t == 3) {
                        ggml_tensor* rw = W("dpt.resize.3.w");
                        ggml_tensor* rb = W("dpt.resize.3.b");
                        if (!rw || !rb) return false;
                        p = conv2d_bias(main_ctx, p, rw, rb, 2, 1, conv_mode);
                    }
                }

                layer_rn[t] = conv2d_bias(main_ctx, p, rn_w, nullptr, 1, 1, conv_mode);
            }

            // RefineNets 4 -> 3 -> 2 -> 1
            auto run_refinenet = [&](int r, ggml_tensor* x0, ggml_tensor* x1,
                                     int64_t dst_w, int64_t dst_h) -> ggml_tensor* {
                const std::string rp = "dpt.refine." + std::to_string(r);
                ggml_tensor* out = x0;
                if (x1 != nullptr) {
                    ggml_tensor* c1w = W(rp + ".rcu1.conv1.w");
                    ggml_tensor* c1b = W(rp + ".rcu1.conv1.b");
                    ggml_tensor* c2w = W(rp + ".rcu1.conv2.w");
                    ggml_tensor* c2b = W(rp + ".rcu1.conv2.b");
                    if (!c1w || !c1b || !c2w || !c2b) return nullptr;
                    ggml_tensor* res = residual_conv_unit(main_ctx, x1, c1w, c1b, c2w, c2b, conv_mode);
                    out = ggml_add_inplace(main_ctx, out, res);
                }
                {
                    ggml_tensor* c1w = W(rp + ".rcu2.conv1.w");
                    ggml_tensor* c1b = W(rp + ".rcu2.conv1.b");
                    ggml_tensor* c2w = W(rp + ".rcu2.conv2.w");
                    ggml_tensor* c2b = W(rp + ".rcu2.conv2.b");
                    if (!c1w || !c1b || !c2w || !c2b) return nullptr;
                    out = residual_conv_unit(main_ctx, out, c1w, c1b, c2w, c2b, conv_mode);
                }
                out = ggml_interpolate(main_ctx, out, dst_w, dst_h, out->ne[2], out->ne[3],
                                       GGML_SCALE_MODE_BILINEAR);
                ggml_tensor* ow = W(rp + ".out.w");
                ggml_tensor* ob = W(rp + ".out.b");
                if (!ow || !ob) return nullptr;
                return conv1x1_spatial(main_ctx, out, ow, ob, conv_mode);
            };

            ggml_tensor* path4 = run_refinenet(4, layer_rn[3], nullptr,
                                               layer_rn[2]->ne[0], layer_rn[2]->ne[1]);
            if (!path4) return false;
            ggml_tensor* path3 = run_refinenet(3, path4, layer_rn[2],
                                               layer_rn[1]->ne[0], layer_rn[1]->ne[1]);
            if (!path3) return false;
            ggml_tensor* path2 = run_refinenet(2, path3, layer_rn[1],
                                               layer_rn[0]->ne[0], layer_rn[0]->ne[1]);
            if (!path2) return false;
            ggml_tensor* path1 = run_refinenet(1, path2, layer_rn[0],
                                               layer_rn[0]->ne[0] * 2, layer_rn[0]->ne[1] * 2);
            if (!path1) return false;

            // Classifier head
            {
                ggml_tensor* fc1_w = W("cls.fc1.w");
                ggml_tensor* fc1_b = W("cls.fc1.b");
                ggml_tensor* fc2_w = W("cls.fc2.w");
                ggml_tensor* fc2_b = W("cls.fc2.b");
                if (!fc1_w || !fc1_b || !fc2_w || !fc2_b) return false;

                const int64_t p1_hw = path1->ne[0] * path1->ne[1];
                const int64_t p1_c = path1->ne[2];
                ggml_tensor* pooled = ggml_mean(main_ctx, ggml_reshape_2d(main_ctx, path1, p1_hw, p1_c));
                pooled = ggml_reshape_2d(main_ctx, pooled, p1_c, 1);
                ggml_tensor* c = ggml_relu_inplace(main_ctx, ggml_add_inplace(main_ctx, ggml_mul_mat(main_ctx, fc1_w, pooled), fc1_b));
                out_aux = ggml_add_inplace(main_ctx, ggml_mul_mat(main_ctx, fc2_w, c), fc2_b);
                ggml_set_name(out_aux, "out_aux");
                ggml_set_output(out_aux);
            }

            // Shared Mask Head upsample (ConvTranspose2d replaced by Conv2d 3x3 + 2x PixelShuffle)
            {
                ggml_tensor* mc1_w = W("mask.conv1.w");
                ggml_tensor* mc1_b = W("mask.conv1.b");
                ggml_tensor* up3_w = W("mask.up_conv3x3.w");
                ggml_tensor* up3_b = W("mask.up_conv3x3.b");
                ggml_tensor* upc_w = W("mask.up_conv.w");
                ggml_tensor* upc_b = W("mask.up_conv.b");
                if (!mc1_w || !mc1_b || !up3_w || !up3_b || !upc_w || !upc_b) return false;

                ggml_tensor* feat = conv2d_bias(main_ctx, path1, mc1_w, mc1_b, 1, 1, conv_mode);
                feat = conv2d_bias(main_ctx, feat, up3_w, up3_b, 1, 1, conv_mode);
                feat = pixel_shuffle_2x_spatial(main_ctx, feat, 64);
                feat = ggml_relu_inplace(main_ctx, feat);
                feat = conv2d_bias(main_ctx, feat, upc_w, upc_b, 1, 1, conv_mode);
                feat = ggml_relu_inplace(main_ctx, feat);

                if (feat->ne[0] != w || feat->ne[1] != h) {
                    feat = ggml_interpolate(main_ctx, feat, w, h, feat->ne[2], feat->ne[3],
                                            GGML_SCALE_MODE_BILINEAR);
                }
                out_feat_cpy = ggml_cpy(main_ctx, feat, shared_feat);
                ggml_set_output(out_feat_cpy);
            }

            main_graph = ggml_new_graph_custom(main_ctx, 8192, false);
            ggml_build_forward_expand(main_graph, out_aux);
            ggml_build_forward_expand(main_graph, out_feat_cpy);

            if (!ggml_backend_sched_alloc_graph(main_sched, main_graph)) {
                set_err(err_out, "ggml_backend_sched_alloc_graph failed for main_graph");
                return false;
            }

            RopeTables rope = compute_rope_tables(w, h, patch_size, head_dim, num_prefix, rope_theta);
            ggml_backend_tensor_set(in_rope_cos, rope.cos_data.data(), 0,
                                    rope.cos_data.size() * sizeof(float));
            ggml_backend_tensor_set(in_rope_sin, rope.sin_data.data(), 0,
                                    rope.sin_data.size() * sizeof(float));
        }

        // --- Build 3 lightweight mask-head graphs (only best_idx runs per frame!) ---
        for (int m = 0; m < 3; ++m) {
            const std::string mp = "mask.head." + std::to_string(m);
            ggml_tensor* c1w = W(mp + ".c1.w");
            ggml_tensor* c1b = W(mp + ".c1.b");
            ggml_tensor* c2w = W(mp + ".c2.w");
            ggml_tensor* c2b = W(mp + ".c2.b");
            if (!c1w || !c1b || !c2w || !c2b) return false;

            const size_t hbuf = ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(256, false);
            ggml_init_params hp = {hbuf, nullptr, true};
            head_ctx[m] = ggml_init(hp);
            if (!head_ctx[m]) {
                set_err(err_out, "Failed to init mask head context");
                return false;
            }
            ggml_tensor* hm = ggml_relu_inplace(
                head_ctx[m], conv2d_bias(head_ctx[m], shared_feat, c1w, c1b, 1, 1, conv_mode));
            ggml_tensor* lm = conv1x1_spatial(head_ctx[m], hm, c2w, c2b, conv_mode);
            out_mask[m] = ggml_sigmoid_inplace(head_ctx[m], lm);
            ggml_set_output(out_mask[m]);

            head_graph[m] = ggml_new_graph_custom(head_ctx[m], 256, false);
            ggml_build_forward_expand(head_graph[m], out_mask[m]);
            if (!ggml_backend_sched_alloc_graph(head_sched[m], head_graph[m])) {
                set_err(err_out, "ggml_backend_sched_alloc_graph failed for head_graph");
                return false;
            }
        }

        stats.width = w;
        stats.height = h;
        stats.n_splits = ggml_backend_sched_get_n_splits(main_sched);
        stats.n_copies = ggml_backend_sched_get_n_copies(main_sched);
        stats.compute_bytes = ggml_backend_buffer_get_size(handoff_buf);
        const int n_b = ggml_backend_sched_get_n_backends(main_sched);
        for (int i = 0; i < n_b; ++i) {
            stats.compute_bytes += ggml_backend_sched_get_buffer_size(
                main_sched, ggml_backend_sched_get_backend(main_sched, i));
        }
        // Only count 1 active head's compute buffer (+3 small graphs)
        for (int m = 0; m < 3; ++m) {
            const int hb = ggml_backend_sched_get_n_backends(head_sched[m]);
            for (int i = 0; i < hb; ++i) {
                stats.compute_bytes += ggml_backend_sched_get_buffer_size(
                    head_sched[m], ggml_backend_sched_get_backend(head_sched[m], i));
            }
        }
        return true;
    }
};

Ben3Engine::Ben3Engine() : impl_(std::make_unique<Impl>()) {}
Ben3Engine::~Ben3Engine() = default;

bool Ben3Engine::init(const std::string& gguf_path, int width, int height,
                      BackendMode mode, ConvMode conv_mode, std::string* err_out) {
#ifdef BEN3_ENABLE_ROCM
    if (mode == BackendMode::Rocm || mode == BackendMode::Hip || mode == BackendMode::Auto) {
        auto r = std::make_unique<Ben3RocmBackend>();
        std::string rocm_err;
        if (r->init(gguf_path, width, height, &rocm_err)) {
            impl_->rocm = std::move(r);
            return true;
        }
        if (mode == BackendMode::Rocm || mode == BackendMode::Hip) {
            set_err(err_out, rocm_err);
            return false;
        }
        // Auto mode: fall through to Vulkan / CPU
    }
#else
    if (mode == BackendMode::Rocm || mode == BackendMode::Hip) {
        set_err(err_out, "Native ROCm backend not compiled into this build");
        return false;
    }
#endif
    impl_->conv_mode = conv_mode;
    if (!impl_->init_backends(mode, err_out)) return false;
    if (!impl_->load_weights(gguf_path, err_out)) return false;
    if (!impl_->build_and_alloc_graphs(width, height, err_out)) return false;
    return true;
}

bool Ben3Engine::set_resolution(int width, int height, std::string* err_out) {
#ifdef BEN3_ENABLE_ROCM
    if (impl_->rocm) return impl_->rocm->set_resolution(width, height, err_out);
#endif
    if (width == impl_->width && height == impl_->height && impl_->main_graph) {
        return true;
    }
    return impl_->build_and_alloc_graphs(width, height, err_out);
}

bool Ben3Engine::infer_rgb_u8(const uint8_t* rgb_hwc, float* out_alpha,
                              InferResult* res_out) {
#ifdef BEN3_ENABLE_ROCM
    if (impl_->rocm) return impl_->rocm->infer_rgb_u8(rgb_hwc, out_alpha, res_out);
#endif
    preprocess_rgb_u8(rgb_hwc, impl_->width, impl_->height, impl_->tmp_chw.data());
    return infer_chw_f32(impl_->tmp_chw.data(), out_alpha, res_out);
}

bool Ben3Engine::infer_chw_f32(const float* chw_normalized, float* out_alpha,
                               InferResult* res_out) {
#ifdef BEN3_ENABLE_ROCM
    if (impl_->rocm) return impl_->rocm->infer_chw_f32(chw_normalized, out_alpha, res_out);
#endif
    if (!impl_->main_graph) return false;

    const auto t0 = std::chrono::steady_clock::now();
    const size_t plane = static_cast<size_t>(impl_->width) * impl_->height;
    ggml_backend_tensor_set(impl_->in_pixels, chw_normalized, 0,
                            plane * 3 * sizeof(float));

    if (ggml_backend_sched_graph_compute(impl_->main_sched, impl_->main_graph) != GGML_STATUS_SUCCESS) {
        return false;
    }

    float scores[3] = {0.0f, 0.0f, 0.0f};
    ggml_backend_tensor_get(impl_->out_aux, scores, 0, sizeof(scores));

    int best_idx = 0;
    if (scores[1] > scores[best_idx]) best_idx = 1;
    if (scores[2] > scores[best_idx]) best_idx = 2;

    if (ggml_backend_sched_graph_compute(impl_->head_sched[best_idx], impl_->head_graph[best_idx]) != GGML_STATUS_SUCCESS) {
        return false;
    }

    ggml_backend_tensor_get(impl_->out_mask[best_idx], out_alpha, 0, plane * sizeof(float));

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

EngineStats Ben3Engine::stats() const {
#ifdef BEN3_ENABLE_ROCM
    if (impl_->rocm) return impl_->rocm->stats();
#endif
    return impl_->stats;
}
int Ben3Engine::width() const {
#ifdef BEN3_ENABLE_ROCM
    if (impl_->rocm) return impl_->rocm->width();
#endif
    return impl_->width;
}
int Ben3Engine::height() const {
#ifdef BEN3_ENABLE_ROCM
    if (impl_->rocm) return impl_->rocm->height();
#endif
    return impl_->height;
}

void Ben3Engine::profile_one_frame(const uint8_t* rgb_hwc) {
#ifdef BEN3_ENABLE_ROCM
    if (impl_->rocm) {
        impl_->rocm->profile_one_frame(rgb_hwc);
        return;
    }
#endif
    if (!impl_->main_graph) return;
    preprocess_rgb_u8(rgb_hwc, impl_->width, impl_->height, impl_->tmp_chw.data());
    const size_t plane = static_cast<size_t>(impl_->width) * impl_->height;
    ggml_backend_tensor_set(impl_->in_pixels, impl_->tmp_chw.data(), 0,
                            plane * 3 * sizeof(float));

    struct ProfState {
        std::chrono::steady_clock::time_point t_start;
        std::unordered_map<std::string, std::pair<int, double>> by_op;
        std::vector<std::tuple<double, std::string, std::string>> slowest;
    } prof;

    auto cb = [](ggml_tensor* t, bool ask, void* user_data) -> bool {
        auto* p = static_cast<ProfState*>(user_data);
        if (ask) {
            p->t_start = std::chrono::steady_clock::now();
            return true;
        }
        const auto t_end = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t_end - p->t_start).count();
        const char* op = ggml_op_name(t->op);
        auto& e = p->by_op[op];
        e.first += 1;
        e.second += ms;
        char shape[64];
        std::snprintf(shape, sizeof(shape), "[%lld,%lld,%lld,%lld]",
                      (long long)t->ne[0], (long long)t->ne[1],
                      (long long)t->ne[2], (long long)t->ne[3]);
        p->slowest.emplace_back(ms, std::string(op), std::string(shape));
        return true;
    };

    ggml_backend_sched_set_eval_callback(impl_->main_sched, cb, &prof);
    ggml_backend_sched_graph_compute(impl_->main_sched, impl_->main_graph);
    ggml_backend_sched_set_eval_callback(impl_->main_sched, nullptr, nullptr);

    float scores[3] = {0.0f, 0.0f, 0.0f};
    ggml_backend_tensor_get(impl_->out_aux, scores, 0, sizeof(scores));
    int best_idx = 0;
    if (scores[1] > scores[best_idx]) best_idx = 1;
    if (scores[2] > scores[best_idx]) best_idx = 2;

    ggml_backend_sched_set_eval_callback(impl_->head_sched[best_idx], cb, &prof);
    ggml_backend_sched_graph_compute(impl_->head_sched[best_idx], impl_->head_graph[best_idx]);
    ggml_backend_sched_set_eval_callback(impl_->head_sched[best_idx], nullptr, nullptr);

    std::vector<std::tuple<double, std::string, int>> sorted;
    double total = 0.0;
    for (auto& [op, pair] : prof.by_op) {
        sorted.emplace_back(pair.second, op, pair.first);
        total += pair.second;
    }
    std::sort(sorted.begin(), sorted.end(),
              [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
    std::printf("=== Per-op-type profile (sync-per-op total=%.2f ms) ===\n", total);
    for (auto& [ms, op, cnt] : sorted) {
        if (ms >= 0.3) {
            std::printf("  %-22s count=%3d  total=%7.2f ms (%5.1f%%)\n",
                        op.c_str(), cnt, ms, 100.0 * ms / total);
        }
    }
    std::sort(prof.slowest.begin(), prof.slowest.end(),
              [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
    std::printf("=== Top 12 slowest individual ops ===\n");
    for (size_t i = 0; i < std::min<size_t>(12, prof.slowest.size()); ++i) {
        auto& [ms, op, sh] = prof.slowest[i];
        std::printf("  %6.2f ms  %-20s %s\n", ms, op.c_str(), sh.c_str());
    }
}

}  // namespace ben3
