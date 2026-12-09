#include <obs/obs.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg); \
            return 1;                                                            \
        }                                                                        \
    } while (0)

int main(int argc, char** argv) {
    const std::string home = std::getenv("HOME") ? std::getenv("HOME") : "";
    const std::string bin_path = (argc > 1)
        ? argv[1]
        : (home + "/.config/obs-studio/plugins/obs-bg-removal-ben3-rocm/bin/64bit/obs-bg-removal-ben3-rocm.so");
    const std::string data_path = (argc > 2)
        ? argv[2]
        : (home + "/.config/obs-studio/plugins/obs-bg-removal-ben3-rocm/data");

    CHECK(obs_startup("en-US", nullptr, nullptr), "obs_startup");

    obs_module_t* mod = nullptr;
    const int rc = obs_open_module(&mod, bin_path.c_str(), data_path.c_str());
    CHECK(rc == MODULE_SUCCESS && mod != nullptr, "obs_open_module succeeded");
    CHECK(obs_init_module(mod), "obs_init_module returned true");

    const char* name = obs_source_get_display_name("obs_bg_removal_ben3_rocm");
    CHECK(name != nullptr && std::strcmp(name, "BEN3 Background Removal (ROCm)") == 0,
          "filter display name matches");

    obs_data_t* defs = obs_get_source_defaults("obs_bg_removal_ben3_rocm");
    CHECK(defs != nullptr, "obs_get_source_defaults");
    const char* res = obs_data_get_string(defs, "resolution");
    const char* backend = obs_data_get_string(defs, "backend");
    const char* model_path = obs_data_get_string(defs, "model_path");
    const bool crop_out = obs_data_get_bool(defs, "crop_output");
    CHECK(res && std::strcmp(res, "384x512") == 0, "default resolution is 384x512");
    CHECK(backend && std::strcmp(backend, "auto") == 0, "default backend is auto");
    CHECK(crop_out == true, "default crop_output is true");
    CHECK(model_path && std::ifstream(model_path).good(), "default model_path exists");
    obs_data_release(defs);

    obs_properties_t* props = obs_get_source_properties("obs_bg_removal_ben3_rocm");
    CHECK(props != nullptr, "obs_get_source_properties");
    const char* expected[] = {
        "model_path", "backend", "resolution", "offset_x", "offset_y",
        "crop_output", "soft_min", "soft_max", "temporal_ema", "debug_mask",
    };
    for (const char* k : expected) {
        CHECK(obs_properties_get(props, k) != nullptr, k);
    }
    obs_properties_destroy(props);

    obs_shutdown();
    std::printf("[PASS] test_obs_load (%s)\n", bin_path.c_str());
    return 0;
}
