#include "ben3_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

bool read_ppm(const std::string& path, int& w, int& h, std::vector<uint8_t>& rgb) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string magic;
    f >> magic;
    if (magic != "P6") return false;
    auto skip_ws_comments = [&]() {
        while (true) {
            int c = f.peek();
            if (c == '#') {
                std::string dummy;
                std::getline(f, dummy);
            } else if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                f.get();
            } else {
                break;
            }
        }
    };
    int maxv = 0;
    skip_ws_comments(); f >> w;
    skip_ws_comments(); f >> h;
    skip_ws_comments(); f >> maxv;
    f.get();  // single whitespace byte
    if (maxv != 255 || w <= 0 || h <= 0) return false;
    rgb.resize(static_cast<size_t>(w) * h * 3);
    f.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    return static_cast<bool>(f);
}

bool write_pgm(const std::string& path, int w, int h, const std::vector<float>& alpha) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << "P5\n" << w << " " << h << "\n255\n";
    std::vector<uint8_t> buf(alpha.size());
    for (size_t i = 0; i < alpha.size(); ++i) {
        const float v = std::clamp(alpha[i], 0.0f, 1.0f);
        buf[i] = static_cast<uint8_t>(std::lround(v * 255.0f));
    }
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return static_cast<bool>(f);
}

bool write_raw_f32(const std::string& path, const std::vector<float>& data) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size() * sizeof(float)));
    return static_cast<bool>(f);
}

void usage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " --model <ben3.gguf> [--backend auto|rocm|vulkan|cpu]"
              << " [--conv direct|hybrid|im2col]"
              << " [--width 384] [--height 512]"
              << " [--input <frame.ppm>] [--output <mask.pgm>] [--output-f32 <mask.f32>]"
              << " [--warmup 3] [--iters 10] [--profile]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string backend_str = "auto";
    std::string conv_str = "direct";
    std::string input_ppm;
    std::string output_pgm;
    std::string output_f32;
    int width = 384;
    int height = 512;
    int warmup = 2;
    int iters = 1;
    bool profile = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                usage(argv[0]);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model_path = next();
        else if (a == "--backend") backend_str = next();
        else if (a == "--conv") conv_str = next();
        else if (a == "--width") width = std::atoi(next());
        else if (a == "--height") height = std::atoi(next());
        else if (a == "--input") input_ppm = next();
        else if (a == "--output") output_pgm = next();
        else if (a == "--output-f32") output_f32 = next();
        else if (a == "--warmup") warmup = std::atoi(next());
        else if (a == "--iters") iters = std::atoi(next());
        else if (a == "--profile") profile = true;
        else {
            usage(argv[0]);
            return 2;
        }
    }

    if (model_path.empty()) {
        usage(argv[0]);
        return 2;
    }

    ben3::BackendMode mode = ben3::BackendMode::Auto;
    if (backend_str == "rocm" || backend_str == "hip") mode = ben3::BackendMode::Rocm;
    else if (backend_str == "vulkan") mode = ben3::BackendMode::Vulkan;
    else if (backend_str == "cpu") mode = ben3::BackendMode::Cpu;

    ben3::ConvMode conv_mode = ben3::ConvMode::Hybrid;
    if (conv_str == "direct") conv_mode = ben3::ConvMode::Direct;
    else if (conv_str == "im2col") conv_mode = ben3::ConvMode::Im2Col;

    std::vector<uint8_t> rgb;
    if (!input_ppm.empty()) {
        int iw = 0, ih = 0;
        if (!read_ppm(input_ppm, iw, ih, rgb)) {
            std::cerr << "Failed to read PPM: " << input_ppm << "\n";
            return 1;
        }
        width = iw;
        height = ih;
    } else {
        rgb.assign(static_cast<size_t>(width) * height * 3, 128);
    }

    ben3::Ben3Engine engine;
    std::string err;
    if (!engine.init(model_path, width, height, mode, conv_mode, &err)) {
        std::cerr << "Engine init failed: " << err << "\n";
        return 1;
    }

    const auto st = engine.stats();
    std::printf("Backend: %s | Res: %dx%d | Splits: %d | Copies: %d | Weights: %.1f MiB | Compute: %.1f MiB\n",
                st.backend_name.c_str(), st.width, st.height, st.n_splits, st.n_copies,
                st.weight_bytes / (1024.0 * 1024.0), st.compute_bytes / (1024.0 * 1024.0));

    std::vector<float> alpha(static_cast<size_t>(width) * height);
    ben3::InferResult res;

    for (int i = 0; i < warmup; ++i) {
        if (!engine.infer_rgb_u8(rgb.data(), alpha.data(), &res)) {
            std::cerr << "Warmup inference failed\n";
            return 1;
        }
    }

    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        if (!engine.infer_rgb_u8(rgb.data(), alpha.data(), &res)) {
            std::cerr << "Inference failed at iter " << i << "\n";
            return 1;
        }
        times.push_back(res.infer_ms);
    }

    double sum = std::accumulate(times.begin(), times.end(), 0.0);
    double mean_ms = sum / times.size();
    std::sort(times.begin(), times.end());
    double med_ms = times[times.size() / 2];

    std::printf("Result: best_idx=%d scores=[%.4f, %.4f, %.4f] | mean=%.2f ms (%.1f fps) | median=%.2f ms (%.1f fps)\n",
                res.best_mask_idx, res.scores[0], res.scores[1], res.scores[2],
                mean_ms, 1000.0 / mean_ms, med_ms, 1000.0 / med_ms);

    if (profile) {
        engine.profile_one_frame(rgb.data());
    }

    if (!output_pgm.empty()) {
        if (!write_pgm(output_pgm, width, height, alpha)) {
            std::cerr << "Failed to write PGM: " << output_pgm << "\n";
            return 1;
        }
    }
    if (!output_f32.empty()) {
        if (!write_raw_f32(output_f32, alpha)) {
            std::cerr << "Failed to write raw f32: " << output_f32 << "\n";
            return 1;
        }
    }
    return 0;
}
