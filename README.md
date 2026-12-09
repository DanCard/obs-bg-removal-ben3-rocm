# neon-obs-ben3

Native C++ OBS Studio video filter plugin for real-time talking-head background removal powered by [PramaLLC/BEN3](https://huggingface.co/PramaLLC/BEN3).

## Performance (AMD Radeon 8060S / `gfx1151`, zero Python / zero LibTorch)
| Resolution | Native ROCm 10.2 (`hipBLAS` + `MIOpen`) | `ggml-vulkan` | PyTorch Parity (`IoU@0.5`) |
| :--- | :---: | :---: | :---: |
| **`384×512`** *(default 1:1 talking-head crop)* | **`23.0 ms` (`43.6 fps`)** | `54.9 ms` (`18.2 fps`) | `0.99999` (`MAE = 0.00001`) |
| **`288×384`** *(fast 3:4 portrait)* | **`11.9 ms` (`84.4 fps`)** | `32.6 ms` (`30.7 fps`) | — |
| **`512×512`** *(square)* | **`37.9 ms` (`26.4 fps`)** | — | — |

## Project Layout
- `plans/obs-ben3-plan.md` — Architecture, milestones, and verification plan
- `tools/` — Offline `ben3.pth` → `ben3-fp16.gguf` weight converter (folds BatchNorm, fuses QKV + PixelShuffle) and verifier
- `src/engine/` — Native C++ inference engine (`ben3_rocm.hip` ROCm 10.2 HIP+hipBLAS+MIOpen backend + `ben3_engine.cpp` `ggml` Vulkan/CPU backend)
- `src/cli/` — Standalone CLI benchmark & parity verification tool (`ben3_cli`)
- `src/obs/` — OBS Studio video filter plugin (`neon-obs-ben3.so`), 1:1 center-crop math (`crop_math.hpp`), and GPU shader (`ben3_mask.effect`)
- `tests/` — Unit tests (`test_engine_math`, `test_crop_math`) and integration tests (`test_obs_load`, `test_parity.py`)
- `models/` — Local converted `ben3-fp16.gguf` (gitignored)

## Build & Install into OBS Studio
```bash
sudo apt install cmake libobs-dev libggml-dev libggml1-backend-vulkan

# 1. Convert weights once (using the existing BEN3 Python venv)
~/projects/talking-head-physic-presentation/.venv/bin/python tools/convert_ben3_to_gguf.py

# 2. Build engine, CLI, OBS plugin, and tests
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# 3. Install OBS plugin to ~/.config/obs-studio/plugins/neon-obs-ben3/
cmake --build build --target install-obs
```

## Using in OBS Studio
1. Open OBS Studio.
2. Right-click your **`Webcam`** source (`1280×720`) → **Filters** → **`+`** under *Effect Filters* → **`BEN3 Background Removal (Neon)`**.
3. By default, it takes a **direct 1:1 `384×512` center crop** (no resize) on the ROCm 10.2 backend (`~43 fps`) and crops the source output directly to the talking head.
4. Use **Center Offset X / Y** (and toggle **Debug: Show Alpha Mask** while framing) to center your head and shoulders.
5. In your `Slides + Webcam` scene, drag/resize the cutout corner box as desired.
