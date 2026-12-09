#include "ben3_engine.hpp"
#include "crop_math.hpp"

#include <obs-module.h>
#include <graphics/graphics.h>
#include <graphics/vec2.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

OBS_DECLARE_MODULE()

namespace {

constexpr const char* kPropModelPath = "model_path";
constexpr const char* kPropBackend = "backend";
constexpr const char* kPropResolution = "resolution";
constexpr const char* kPropOffsetX = "offset_x";
constexpr const char* kPropOffsetY = "offset_y";
constexpr const char* kPropCropOutput = "crop_output";
constexpr const char* kPropSoftMin = "soft_min";
constexpr const char* kPropSoftMax = "soft_max";
constexpr const char* kPropTemporalEma = "temporal_ema";
constexpr const char* kPropDebugMask = "debug_mask";

struct ResPreset {
    const char* id;
    const char* label;
    uint32_t w;
    uint32_t h;
};

constexpr ResPreset kResPresets[] = {
    {"384x512", "384x512 (Portrait 3:4, 43 fps — Recommended)", 384, 512},
    {"288x384", "288x384 (Fast Portrait 3:4, 84 fps)", 288, 384},
    {"384x384", "384x384 (Square 1:1)", 384, 384},
    {"512x512", "512x512 (Large Square 1:1)", 512, 512},
};

void parse_resolution(const char* id, uint32_t& w, uint32_t& h) {
    if (id) {
        for (const auto& p : kResPresets) {
            if (std::strcmp(id, p.id) == 0) {
                w = p.w;
                h = p.h;
                return;
            }
        }
    }
    w = 384;
    h = 512;
}

ben3::BackendMode parse_backend(const char* id) {
    if (!id) return ben3::BackendMode::Auto;
    if (std::strcmp(id, "rocm") == 0) return ben3::BackendMode::Rocm;
    if (std::strcmp(id, "vulkan") == 0) return ben3::BackendMode::Vulkan;
    if (std::strcmp(id, "cpu") == 0) return ben3::BackendMode::Cpu;
    return ben3::BackendMode::Auto;
}

std::string default_model_path() {
    char* mod_path = obs_module_file("ben3-fp16.gguf");
    if (mod_path) {
        std::string s(mod_path);
        bfree(mod_path);
        return s;
    }
#ifdef BEN3_DEFAULT_MODEL_PATH
    return BEN3_DEFAULT_MODEL_PATH;
#else
    return "ben3-fp16.gguf";
#endif
}

struct Ben3FilterData {
    obs_source_t* context = nullptr;

    // Settings (read on OBS graphics thread, synced to worker on change)
    std::string model_path;
    ben3::BackendMode backend_mode = ben3::BackendMode::Auto;
    uint32_t model_w = 384;
    uint32_t model_h = 512;
    int32_t offset_x = 0;
    int32_t offset_y = 0;
    bool crop_output = true;
    float soft_min = 0.02f;
    float soft_max = 0.98f;
    float temporal_ema = 0.40f;
    bool debug_mask = false;

    // Cached source/output dimensions
    uint32_t src_w = 0;
    uint32_t src_h = 0;
    ben3::CropGeometry geom;

    // OBS GPU resources (touched ONLY inside obs_enter_graphics / video_render)
    gs_effect_t* effect = nullptr;
    gs_eparam_t* param_image = nullptr;
    gs_eparam_t* param_mask_tex = nullptr;
    gs_eparam_t* param_src_mul = nullptr;
    gs_eparam_t* param_src_add = nullptr;
    gs_eparam_t* param_mask_mul = nullptr;
    gs_eparam_t* param_mask_add = nullptr;
    gs_eparam_t* param_soft_min = nullptr;
    gs_eparam_t* param_soft_max = nullptr;

    gs_texrender_t* texrender_src = nullptr;
    gs_texrender_t* texrender_crop = nullptr;
    gs_stagesurf_t* stagesurf = nullptr;
    uint32_t stage_w = 0;
    uint32_t stage_h = 0;

    gs_texture_t* mask_tex = nullptr;
    uint32_t mask_tex_w = 0;
    uint32_t mask_tex_h = 0;

    // Async worker thread state
    std::mutex mtx;
    std::condition_variable cv;
    std::thread worker;
    bool stop_requested = false;

    // Engine config pending reload
    uint64_t config_gen = 0;
    std::string req_model_path;
    ben3::BackendMode req_backend = ben3::BackendMode::Auto;
    uint32_t req_w = 384;
    uint32_t req_h = 512;
    float req_ema = 0.40f;

    // Input slot (render thread -> worker)
    bool has_input_frame = false;
    bool worker_busy = false;
    uint32_t input_w = 0;
    uint32_t input_h = 0;
    std::vector<uint8_t> input_rgb;

    // Output slot (worker -> render thread)
    bool has_new_mask = false;
    uint32_t ready_w = 0;
    uint32_t ready_h = 0;
    std::vector<uint8_t> ready_mask_u8;

    // Diagnostics
    std::atomic<bool> engine_ready{false};
    uint64_t infer_count = 0;
    uint64_t render_log_count = 0;
};

void worker_loop(Ben3FilterData* f) {
    ben3::Ben3Engine engine;
    uint64_t loaded_gen = 0;
    std::string cur_model;
    ben3::BackendMode cur_backend = ben3::BackendMode::Auto;
    uint32_t cur_w = 0;
    uint32_t cur_h = 0;
    bool initialized = false;

    std::vector<uint8_t> local_rgb;
    std::vector<float> alpha_f32;
    std::vector<float> ema_f32;
    std::vector<uint8_t> local_mask_u8;
    bool has_ema_prev = false;
    int last_head_idx = -1;

    while (true) {
        uint64_t target_gen = 0;
        std::string target_model;
        ben3::BackendMode target_backend = ben3::BackendMode::Auto;
        uint32_t target_w = 0;
        uint32_t target_h = 0;
        float ema = 0.0f;
        bool do_infer = false;
        uint32_t frame_w = 0;
        uint32_t frame_h = 0;

        {
            std::unique_lock<std::mutex> lock(f->mtx);
            f->worker_busy = false;
            f->cv.wait(lock, [&]() {
                return f->stop_requested ||
                       f->config_gen != loaded_gen ||
                       f->has_input_frame;
            });
            if (f->stop_requested) break;

            target_gen = f->config_gen;
            target_model = f->req_model_path;
            target_backend = f->req_backend;
            target_w = f->req_w;
            target_h = f->req_h;
            ema = f->req_ema;

            if (f->has_input_frame) {
                local_rgb.swap(f->input_rgb);
                frame_w = f->input_w;
                frame_h = f->input_h;
                f->has_input_frame = false;
                f->worker_busy = true;
                do_infer = true;
            }
        }

        // Handle model/backend/resolution reload if config changed
        if (target_gen != loaded_gen) {
            loaded_gen = target_gen;
            const bool need_full_init = !initialized ||
                                        target_model != cur_model ||
                                        target_backend != cur_backend;
            std::string err;
            bool ok = false;
            if (need_full_init) {
                blog(LOG_INFO, "[obs-bg-removal-ben3-rocm] Loading model '%s' (%ux%u, backend=%d)...",
                     target_model.c_str(), target_w, target_h, static_cast<int>(target_backend));
                ok = engine.init(target_model, static_cast<int>(target_w),
                                 static_cast<int>(target_h), target_backend,
                                 ben3::ConvMode::Direct, &err);
            } else if (target_w != cur_w || target_h != cur_h) {
                blog(LOG_INFO, "[obs-bg-removal-ben3-rocm] Reconfiguring resolution to %ux%u...",
                     target_w, target_h);
                ok = engine.set_resolution(static_cast<int>(target_w),
                                           static_cast<int>(target_h), &err);
            } else {
                ok = true;
            }

            if (ok) {
                initialized = true;
                cur_model = target_model;
                cur_backend = target_backend;
                cur_w = target_w;
                cur_h = target_h;
                has_ema_prev = false;
                f->engine_ready.store(true, std::memory_order_release);
                const auto st = engine.stats();
                blog(LOG_INFO, "[obs-bg-removal-ben3-rocm] Ready: %s | %dx%d | weights=%.1f MiB compute=%.1f MiB",
                     st.backend_name.c_str(), st.width, st.height,
                     st.weight_bytes / (1024.0 * 1024.0),
                     st.compute_bytes / (1024.0 * 1024.0));
            } else {
                initialized = false;
                f->engine_ready.store(false, std::memory_order_release);
                blog(LOG_ERROR, "[obs-bg-removal-ben3-rocm] Engine init failed: %s", err.c_str());
            }
        }

        if (!do_infer || !initialized) continue;
        if (frame_w != cur_w || frame_h != cur_h) continue;

        const size_t n_pix = static_cast<size_t>(cur_w) * cur_h;
        alpha_f32.resize(n_pix);
        local_mask_u8.resize(n_pix);

        ben3::InferResult infer_res;
        if (!engine.infer_rgb_u8(local_rgb.data(), alpha_f32.data(), &infer_res)) {
            continue;
        }

        f->infer_count++;
        if (f->infer_count == 1 || f->infer_count == 15) {
            double rgb_sum = 0.0;
            uint8_t rgb_max = 0;
            for (uint8_t v : local_rgb) {
                rgb_sum += v;
                if (v > rgb_max) rgb_max = v;
            }
            double a_sum = 0.0;
            float a_max = 0.0f;
            for (float a : alpha_f32) {
                a_sum += a;
                if (a > a_max) a_max = a;
            }
            blog(LOG_INFO,
                 "[obs-bg-removal-ben3-rocm] Frame #%llu (%ux%u): rgb_mean=%.1f rgb_max=%u | alpha_mean=%.3f alpha_max=%.3f | head=%d (%.2f,%.2f,%.2f) %.1fms",
                 static_cast<unsigned long long>(f->infer_count), cur_w, cur_h,
                 local_rgb.empty() ? 0.0 : (rgb_sum / local_rgb.size()),
                 static_cast<unsigned>(rgb_max),
                 alpha_f32.empty() ? 0.0 : (a_sum / alpha_f32.size()),
                 a_max,
                 infer_res.best_mask_idx, infer_res.scores[0], infer_res.scores[1], infer_res.scores[2],
                 infer_res.infer_ms);
        }
        if (last_head_idx >= 0 && infer_res.best_mask_idx != last_head_idx) {
            blog(LOG_INFO,
                 "[obs-bg-removal-ben3-rocm] Mask head switched %d -> %d at frame #%llu (scores=%.2f,%.2f,%.2f)",
                 last_head_idx, infer_res.best_mask_idx,
                 static_cast<unsigned long long>(f->infer_count),
                 infer_res.scores[0], infer_res.scores[1], infer_res.scores[2]);
        }
        last_head_idx = infer_res.best_mask_idx;

        size_t nan_count = 0;
        for (float a : alpha_f32) {
            if (!std::isfinite(a)) ++nan_count;
        }
        if (nan_count > 0) {
            blog(LOG_WARNING, "[obs-bg-removal-ben3-rocm] Frame #%llu had %zu non-finite alpha pixels; skipping EMA update",
                 static_cast<unsigned long long>(f->infer_count), nan_count);
            continue;
        }

        // Motion-adaptive temporal smoothing:
        // Small outline jitter -> strong stabilization; large motion -> snappy tracking.
        const float keep = std::clamp(ema, 0.0f, 0.90f);
        if (keep > 0.001f && has_ema_prev && ema_f32.size() == n_pix) {
            const float keep_still = std::min(0.88f, keep + 0.35f * (1.0f - keep));
            const float keep_move = keep * 0.25f;
            for (size_t i = 0; i < n_pix; ++i) {
                const float cur_a = std::clamp(alpha_f32[i], 0.0f, 1.0f);
                const float prev_a = std::isfinite(ema_f32[i]) ? std::clamp(ema_f32[i], 0.0f, 1.0f) : cur_a;
                const float diff = std::fabs(cur_a - prev_a);
                const float motion = std::clamp(diff / 0.45f, 0.0f, 1.0f);
                const float keep_eff = keep_still + motion * (keep_move - keep_still);
                const float v = (1.0f - keep_eff) * cur_a + keep_eff * prev_a;
                ema_f32[i] = v;
                local_mask_u8[i] = static_cast<uint8_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
            }
        } else {
            ema_f32.resize(n_pix);
            has_ema_prev = true;
            for (size_t i = 0; i < n_pix; ++i) {
                const float cur_a = std::clamp(alpha_f32[i], 0.0f, 1.0f);
                ema_f32[i] = cur_a;
                local_mask_u8[i] = static_cast<uint8_t>(std::lround(cur_a * 255.0f));
            }
        }

        {
            std::lock_guard<std::mutex> lock(f->mtx);
            f->ready_mask_u8.swap(local_mask_u8);
            f->ready_w = cur_w;
            f->ready_h = cur_h;
            f->has_new_mask = true;
        }
    }
}

void ensure_gpu_buffers(Ben3FilterData* f, uint32_t mw, uint32_t mh) {
    if (!f->texrender_src) {
        f->texrender_src = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
    }
    if (!f->texrender_crop) {
        f->texrender_crop = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
    }
    if (!f->stagesurf || f->stage_w != mw || f->stage_h != mh) {
        if (f->stagesurf) gs_stagesurface_destroy(f->stagesurf);
        f->stagesurf = gs_stagesurface_create(mw, mh, GS_RGBA);
        f->stage_w = mw;
        f->stage_h = mh;
    }
    if (!f->mask_tex || f->mask_tex_w != mw || f->mask_tex_h != mh) {
        if (f->mask_tex) gs_texture_destroy(f->mask_tex);
        std::vector<uint8_t> init_white(static_cast<size_t>(mw) * mh, 255);
        const uint8_t* planes[1] = {init_white.data()};
        f->mask_tex = gs_texture_create(mw, mh, GS_R8, 1, planes, GS_DYNAMIC);
        f->mask_tex_w = mw;
        f->mask_tex_h = mh;
    }
}

const char* filter_get_name(void*) {
    return "BEN3 Background Removal (ROCm)";
}

void filter_get_defaults(obs_data_t* s) {
    obs_data_set_default_string(s, kPropModelPath, default_model_path().c_str());
    obs_data_set_default_string(s, kPropBackend, "auto");
    obs_data_set_default_string(s, kPropResolution, "384x512");
    obs_data_set_default_int(s, kPropOffsetX, 0);
    obs_data_set_default_int(s, kPropOffsetY, 0);
    obs_data_set_default_bool(s, kPropCropOutput, true);
    obs_data_set_default_double(s, kPropSoftMin, 0.02);
    obs_data_set_default_double(s, kPropSoftMax, 0.98);
    obs_data_set_default_double(s, kPropTemporalEma, 0.40);
    obs_data_set_default_bool(s, kPropDebugMask, false);
}

obs_properties_t* filter_get_properties(void*) {
    obs_properties_t* props = obs_properties_create();

    obs_properties_add_path(props, kPropModelPath, "BEN3 GGUF Model",
                            OBS_PATH_FILE, "GGUF Model (*.gguf);;All Files (*.*)",
                            nullptr);

    obs_property_t* p_backend = obs_properties_add_list(
        props, kPropBackend, "Compute Backend",
        OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
    obs_property_list_add_string(p_backend, "Auto (ROCm 10.2 -> Vulkan -> CPU)", "auto");
    obs_property_list_add_string(p_backend, "ROCm 10.2 HIP+MIOpen (Fastest)", "rocm");
    obs_property_list_add_string(p_backend, "Vulkan (ggml)", "vulkan");
    obs_property_list_add_string(p_backend, "CPU (Fallback)", "cpu");

    obs_property_t* p_res = obs_properties_add_list(
        props, kPropResolution, "1:1 Crop / Model Size",
        OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
    for (const auto& r : kResPresets) {
        obs_property_list_add_string(p_res, r.label, r.id);
    }

    obs_properties_add_int_slider(props, kPropOffsetX, "Center Offset X (px)", -640, 640, 2);
    obs_properties_add_int_slider(props, kPropOffsetY, "Center Offset Y (px)", -360, 360, 2);
    obs_properties_add_bool(props, kPropCropOutput,
                            "Crop output to talking head (1:1, no resize)");

    obs_properties_add_float_slider(props, kPropSoftMin, "Alpha Low Cutoff", 0.0, 0.90, 0.01);
    obs_properties_add_float_slider(props, kPropSoftMax, "Alpha High Cutoff", 0.10, 1.0, 0.01);
    obs_properties_add_float_slider(props, kPropTemporalEma, "Temporal Smoothing (EMA)", 0.0, 0.80, 0.05);
    obs_properties_add_bool(props, kPropDebugMask, "Debug: Show Alpha Mask");

    return props;
}

void filter_update(void* data, obs_data_t* s) {
    auto* f = static_cast<Ben3FilterData*>(data);
    f->model_path = obs_data_get_string(s, kPropModelPath);
    f->backend_mode = parse_backend(obs_data_get_string(s, kPropBackend));
    parse_resolution(obs_data_get_string(s, kPropResolution), f->model_w, f->model_h);
    f->offset_x = static_cast<int32_t>(obs_data_get_int(s, kPropOffsetX));
    f->offset_y = static_cast<int32_t>(obs_data_get_int(s, kPropOffsetY));
    f->crop_output = obs_data_get_bool(s, kPropCropOutput);
    f->soft_min = static_cast<float>(obs_data_get_double(s, kPropSoftMin));
    f->soft_max = static_cast<float>(obs_data_get_double(s, kPropSoftMax));
    f->temporal_ema = static_cast<float>(obs_data_get_double(s, kPropTemporalEma));
    f->debug_mask = obs_data_get_bool(s, kPropDebugMask);

    {
        std::lock_guard<std::mutex> lock(f->mtx);
        const bool engine_changed = (f->req_model_path != f->model_path) ||
                                    (f->req_backend != f->backend_mode) ||
                                    (f->req_w != f->model_w) ||
                                    (f->req_h != f->model_h) ||
                                    (f->config_gen == 0);
        f->req_model_path = f->model_path;
        f->req_backend = f->backend_mode;
        f->req_w = f->model_w;
        f->req_h = f->model_h;
        f->req_ema = f->temporal_ema;
        if (engine_changed) {
            f->config_gen++;
            f->cv.notify_one();
        }
    }
}

void* filter_create(obs_data_t* settings, obs_source_t* source) {
    auto* f = new Ben3FilterData();
    f->context = source;

    obs_enter_graphics();
    char* effect_path = obs_module_file("ben3_mask.effect");
    if (effect_path) {
        char* err = nullptr;
        f->effect = gs_effect_create_from_file(effect_path, &err);
        if (!f->effect) {
            blog(LOG_ERROR, "[obs-bg-removal-ben3-rocm] Failed to compile effect '%s': %s",
                 effect_path, err ? err : "unknown error");
            bfree(err);
        } else {
            f->param_image = gs_effect_get_param_by_name(f->effect, "image");
            f->param_mask_tex = gs_effect_get_param_by_name(f->effect, "mask_tex");
            f->param_src_mul = gs_effect_get_param_by_name(f->effect, "src_mul");
            f->param_src_add = gs_effect_get_param_by_name(f->effect, "src_add");
            f->param_mask_mul = gs_effect_get_param_by_name(f->effect, "mask_mul");
            f->param_mask_add = gs_effect_get_param_by_name(f->effect, "mask_add");
            f->param_soft_min = gs_effect_get_param_by_name(f->effect, "soft_min");
            f->param_soft_max = gs_effect_get_param_by_name(f->effect, "soft_max");
        }
        bfree(effect_path);
    } else {
        blog(LOG_ERROR, "[obs-bg-removal-ben3-rocm] Could not find ben3_mask.effect in plugin data/");
    }
    obs_leave_graphics();

    filter_update(f, settings);
    f->worker = std::thread(worker_loop, f);
    return f;
}

void filter_destroy(void* data) {
    auto* f = static_cast<Ben3FilterData*>(data);
    if (!f) return;

    {
        std::lock_guard<std::mutex> lock(f->mtx);
        f->stop_requested = true;
    }
    f->cv.notify_all();
    if (f->worker.joinable()) f->worker.join();

    obs_enter_graphics();
    if (f->effect) gs_effect_destroy(f->effect);
    if (f->texrender_src) gs_texrender_destroy(f->texrender_src);
    if (f->texrender_crop) gs_texrender_destroy(f->texrender_crop);
    if (f->stagesurf) gs_stagesurface_destroy(f->stagesurf);
    if (f->mask_tex) gs_texture_destroy(f->mask_tex);
    obs_leave_graphics();

    delete f;
}

void update_geometry(Ben3FilterData* f) {
    obs_source_t* target = obs_filter_get_target(f->context);
    if (!target) {
        f->src_w = 0;
        f->src_h = 0;
        f->geom = {};
        return;
    }
    f->src_w = obs_source_get_base_width(target);
    f->src_h = obs_source_get_base_height(target);

    ben3::CropConfig cfg;
    cfg.src_w = f->src_w;
    cfg.src_h = f->src_h;
    cfg.model_w = f->model_w;
    cfg.model_h = f->model_h;
    cfg.offset_x = f->offset_x;
    cfg.offset_y = f->offset_y;
    cfg.crop_output = f->crop_output;
    f->geom = ben3::compute_crop_geometry(cfg);
}

uint32_t filter_get_width(void* data) {
    auto* f = static_cast<Ben3FilterData*>(data);
    update_geometry(f);
    return f->geom.out_w;
}

uint32_t filter_get_height(void* data) {
    auto* f = static_cast<Ben3FilterData*>(data);
    update_geometry(f);
    return f->geom.out_h;
}

void filter_video_render(void* data, gs_effect_t*) {
    auto* f = static_cast<Ben3FilterData*>(data);
    obs_source_t* target = obs_filter_get_target(f->context);
    obs_source_t* parent = obs_filter_get_parent(f->context);
    if (!target || !parent || !f->effect) {
        obs_source_skip_video_filter(f->context);
        return;
    }

    update_geometry(f);
    if (f->src_w == 0 || f->src_h == 0 || f->geom.out_w == 0 || f->geom.out_h == 0) {
        obs_source_skip_video_filter(f->context);
        return;
    }

    if (f->render_log_count == 0) {
        f->render_log_count = 1;
        blog(LOG_INFO,
             "[obs-bg-removal-ben3-rocm] First render: target='%s' src=%ux%u crop=(%u,%u %ux%u) out=%ux%u",
             obs_source_get_name(target), f->src_w, f->src_h,
             f->geom.crop_x, f->geom.crop_y, f->geom.crop_w, f->geom.crop_h,
             f->geom.out_w, f->geom.out_h);
    }

    ensure_gpu_buffers(f, f->model_w, f->model_h);

    // 1. Render upstream webcam/source into texrender_src (full src_w x src_h)
    gs_texrender_reset(f->texrender_src);
    if (!gs_texrender_begin(f->texrender_src, f->src_w, f->src_h)) {
        obs_source_skip_video_filter(f->context);
        return;
    }
    vec4 clear_color = {};
    vec4_zero(&clear_color);
    gs_clear(GS_CLEAR_COLOR, &clear_color, 0.0f, 0);
    gs_ortho(0.0f, static_cast<float>(f->src_w), 0.0f, static_cast<float>(f->src_h),
             -100.0f, 100.0f);

    gs_blend_state_push();
    gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
    const uint32_t parent_flags = obs_source_get_output_flags(target);
    const bool custom_draw = (parent_flags & OBS_SOURCE_CUSTOM_DRAW) != 0;
    const bool async_src = (parent_flags & OBS_SOURCE_ASYNC) != 0;
    if (target == parent && !custom_draw && !async_src) {
        obs_source_default_render(target);
    } else {
        obs_source_video_render(target);
    }
    gs_blend_state_pop();
    gs_texrender_end(f->texrender_src);

    gs_texture_t* src_tex = gs_texrender_get_texture(f->texrender_src);
    if (!src_tex) {
        obs_source_skip_video_filter(f->context);
        return;
    }

    // 2. If worker is idle & engine is ready, copy ONLY the 1:1 cropped box (e.g. 384x512)
    //    and hand off packed RGB to the background inference thread.
    bool should_submit = false;
    {
        std::lock_guard<std::mutex> lock(f->mtx);
        should_submit = !f->worker_busy && !f->has_input_frame;
    }

    if (should_submit && f->engine_ready.load(std::memory_order_acquire)) {
        gs_texrender_reset(f->texrender_crop);
        if (gs_texrender_begin(f->texrender_crop, f->model_w, f->model_h)) {
            gs_ortho(0.0f, static_cast<float>(f->model_w), 0.0f, static_cast<float>(f->model_h),
                     -100.0f, 100.0f);
            gs_blend_state_push();
            gs_enable_blending(false);

            vec2 sm = {f->geom.stage_mul_x, f->geom.stage_mul_y};
            vec2 sa = {f->geom.stage_add_x, f->geom.stage_add_y};
            vec2 mm = {1.0f, 1.0f};
            vec2 ma = {0.0f, 0.0f};
            gs_effect_set_texture(f->param_image, src_tex);
            gs_effect_set_vec2(f->param_src_mul, &sm);
            gs_effect_set_vec2(f->param_src_add, &sa);
            gs_effect_set_vec2(f->param_mask_mul, &mm);
            gs_effect_set_vec2(f->param_mask_add, &ma);

            while (gs_effect_loop(f->effect, "CopyCrop")) {
                gs_draw_sprite(src_tex, 0, f->model_w, f->model_h);
            }
            gs_blend_state_pop();
            gs_texrender_end(f->texrender_crop);

            gs_texture_t* crop_tex = gs_texrender_get_texture(f->texrender_crop);
            if (crop_tex) {
                gs_stage_texture(f->stagesurf, crop_tex);
                uint8_t* ptr = nullptr;
                uint32_t linesize = 0;
                if (gs_stagesurface_map(f->stagesurf, &ptr, &linesize)) {
                    std::lock_guard<std::mutex> lock(f->mtx);
                    f->input_rgb.resize(static_cast<size_t>(f->model_w) * f->model_h * 3);
                    uint8_t* dst = f->input_rgb.data();
                    for (uint32_t y = 0; y < f->model_h; ++y) {
                        const uint8_t* row = ptr + static_cast<size_t>(y) * linesize;
                        for (uint32_t x = 0; x < f->model_w; ++x) {
                            dst[0] = row[4 * x + 0];
                            dst[1] = row[4 * x + 1];
                            dst[2] = row[4 * x + 2];
                            dst += 3;
                        }
                    }
                    f->input_w = f->model_w;
                    f->input_h = f->model_h;
                    f->has_input_frame = true;
                    gs_stagesurface_unmap(f->stagesurf);
                    f->cv.notify_one();
                }
            }
        }
    }

    // 3. Upload newest mask from worker if available (only 196 KB for 384x512!)
    {
        std::lock_guard<std::mutex> lock(f->mtx);
        if (f->has_new_mask &&
            f->ready_w == f->mask_tex_w && f->ready_h == f->mask_tex_h &&
            f->ready_mask_u8.size() == static_cast<size_t>(f->mask_tex_w) * f->mask_tex_h) {
            gs_texture_set_image(f->mask_tex, f->ready_mask_u8.data(), f->mask_tex_w, false);
            f->has_new_mask = false;
        }
    }

    // 4. Composite final RGBA output (cropped 1:1 or full frame with outside alpha=0)
    vec2 sm = {f->geom.src_mul_x, f->geom.src_mul_y};
    vec2 sa = {f->geom.src_add_x, f->geom.src_add_y};
    vec2 mm = {f->geom.mask_mul_x, f->geom.mask_mul_y};
    vec2 ma = {f->geom.mask_add_x, f->geom.mask_add_y};

    gs_effect_set_texture(f->param_image, src_tex);
    gs_effect_set_texture(f->param_mask_tex, f->mask_tex);
    gs_effect_set_vec2(f->param_src_mul, &sm);
    gs_effect_set_vec2(f->param_src_add, &sa);
    gs_effect_set_vec2(f->param_mask_mul, &mm);
    gs_effect_set_vec2(f->param_mask_add, &ma);
    gs_effect_set_float(f->param_soft_min, f->soft_min);
    gs_effect_set_float(f->param_soft_max, f->soft_max);

    const char* tech = f->debug_mask ? "DrawDebugMask" : "Draw";
    while (gs_effect_loop(f->effect, tech)) {
        gs_draw_sprite(src_tex, 0, f->geom.out_w, f->geom.out_h);
    }
}

obs_source_info g_ben3_filter = {};

}  // namespace

extern "C" bool obs_module_load(void) {
    g_ben3_filter.id = "obs_bg_removal_ben3_rocm";
    g_ben3_filter.type = OBS_SOURCE_TYPE_FILTER;
    g_ben3_filter.output_flags = OBS_SOURCE_VIDEO;
    g_ben3_filter.get_name = filter_get_name;
    g_ben3_filter.create = filter_create;
    g_ben3_filter.destroy = filter_destroy;
    g_ben3_filter.get_defaults = filter_get_defaults;
    g_ben3_filter.get_properties = filter_get_properties;
    g_ben3_filter.update = filter_update;
    g_ben3_filter.get_width = filter_get_width;
    g_ben3_filter.get_height = filter_get_height;
    g_ben3_filter.video_render = filter_video_render;

    obs_register_source(&g_ben3_filter);
    blog(LOG_INFO, "[obs-bg-removal-ben3-rocm] Plugin loaded successfully");
    return true;
}

extern "C" void obs_module_unload(void) {
    blog(LOG_INFO, "[obs-bg-removal-ben3-rocm] Plugin unloaded");
}
