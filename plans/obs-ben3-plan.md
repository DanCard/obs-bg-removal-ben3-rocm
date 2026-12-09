# Implementation Plan: `obs-ben3` (Native C++/Vulkan BEN3 OBS Plugin)

## Goal
Build a native C++ OBS Studio video filter plugin (`obs-ben3.so`) that runs **PramaLLC/BEN3** background removal in real time (**30 fps**) on Vulkan (`libggml1-backend-vulkan` on AMD `gfx1151`), featuring a configurable **talking-head center crop** (`1280×720` webcam → default `540×720` 3:4 crop → `384×512` BEN3 input) with zero Python runtime dependencies in OBS.

---

## Architecture Overview

### 1. Weight Format (`tools/convert_ben3_to_gguf.py`)
- Reads the locally cached PyTorch checkpoint (`PramaLLC/BEN3` `ben3.pth`) using the existing venv at `~/projects/talking-head-physic-presentation/.venv`.
- **BatchNorm folding:** Folds all 14 `BatchNorm2d` layers inside `refinenet{1..4}.resConfUnit{1,2}` directly into their preceding `Conv2d` weights and biases at conversion time, eliminating BN ops at runtime.
- **Precision:** Stores heavy projection/conv/MLP weights as `F16` (~215 MB total), keeping 1D biases, `LayerNorm` weights/biases, `LayerScale` gammas, `cls_token`, and `register_tokens` in `F32` for numerical stability.
- Writes a self-describing GGUF file (`models/ben3-fp16.gguf`) readable via system `/usr/include/gguf.h`.

### 2. Native `ggml-vulkan` Inference Engine (`src/engine/`)
- Links against system Debian packages: `libggml-dev` (`1.1.1`) + `libggml1-backend-vulkan` (with automatic CPU fallback for CI/testing).
- Exact port of `DPTSegmentation` (`ben3/model.py` + `transformers` `DINOv3ViTModel`):
  - **Input:** RGB `float32` tensor `[W, H, 3, 1]` (ggml column-major), ImageNet-normalized (`mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]`). Default `W=384, H=512` (`patch_w=24, patch_h=32`, 768 patch tokens + 5 prefix tokens = 773 tokens). Supports any `(W, H)` divisible by 32.
  - **DINOv3 ViT-B/16 Encoder:**
    - Patch embedding `Conv2d(3→768, k=16, s=16)` + prepend `cls_token` (1) and `register_tokens` (4).
    - Precomputed 2D RoPE `(cos, sin)` tables (`rope_theta=100.0`, normalized patch center coords in `[-1, 1]`), padded with `cos=1, sin=0` for the 5 prefix tokens so RoPE applies to all 773 tokens without per-layer split/concat.
    - 12 Transformer blocks: `LayerNorm(1e-5)` → QKV (`k_proj` has no bias) → RoPE → `ggml_flash_attn_ext` (12 heads, `head_dim=64`, non-causal) → `o_proj` → `LayerScale` → residual → `LayerNorm` → MLP (`768→3072` `GELU-erf` `→768`) → `LayerScale` → residual.
    - Tap intermediate hidden states at indices `[2, 5, 8, 11]` (matching `outputs.hidden_states[idx]`, i.e., after blocks 1, 4, 7, 10 — verified against PyTorch) and drop the 5 prefix tokens.
  - **DPT Segmentation Decoder:**
    - `projects[0..3]` (`1×1` convs → channels `256, 512, 1024, 1024`).
    - `resize_layers`: `ConvTranspose2d(k=4, s=4, p=0)`, `ConvTranspose2d(k=2, s=2, p=0)`, `Identity`, `Conv2d(k=3, s=2, p=1)`.
    - `scratch.layer{1..4}_rn` (`3×3` convs → `256` channels, no bias).
    - `refinenet{4..1}`: `ResidualConvUnit` (ReLU → 3×3 conv → ReLU → 3×3 conv + skip) → bilinear `ggml_interpolate` (`align_corners=False`) → `1×1` `out_conv`.
    - `classifier_head`: global average pool → `Linear(256→64)` → ReLU → `Linear(64→3)` → `argmax` selects `best_idx ∈ {0, 1, 2}`.
    - `mask_head`: `3×3` conv (`256→128`) → `ConvTranspose2d(128→64, k=4, s=2, p=1)` (via `ggml_conv_transpose_2d_p0` + `[1:-1, 1:-1]` slice) → ReLU → `3×3` conv (`64→64`) → ReLU → bilinear `ggml_interpolate` to `(W, H)` → 3 mask heads (`3×3` `64→32` → ReLU → `1×1` `32→1`) → `sigmoid` → pick `best_idx`.
  - **Graph reuse:** Allocate the `ggml_gallocr_t` computation graph once per `(W, H)` resolution and reuse across every webcam frame (zero per-frame allocations).

### 3. Standalone CLI Tool (`src/cli/ben3_cli.cpp`)
- Loads `models/ben3-fp16.gguf`, runs inference on raw RGB/PPM images or frames extracted from `test_webcam_head.mp4` (`384×512`).
- Supports `--backend vulkan|cpu`, `--width`, `--height`, `--warmup`, `--iters` for FPS benchmarking and numerical parity diffs against PyTorch.

### 4. OBS Studio Video Filter Plugin (`src/obs/`)
- Standard `libobs` (`32.2.2`) video filter (`OBS_SOURCE_TYPE_FILTER`, `OBS_SOURCE_VIDEO`), installed to `~/.config/obs-studio/plugins/obs-ben3/bin/64bit/obs-ben3.so` + `data/ben3_mask.effect`.
- **OBS Filter Properties:**
  - `Model path` (`ben3-fp16.gguf`)
  - `Model input size` dropdown: `384×512 (Portrait, Recommended)`, `384×384 (Fast)`, `448×448`, `512×512`
  - **Center Crop controls:**
    - `Enable center crop` (default `true`)
    - `Crop width` (default `540` px on `1280×720`) & `Crop height` (default `720` px)
    - `Center offset X` / `Center offset Y` (pixels, default `0, 0`)
    - `Crop output frame` toggle (`true`: filter output shrinks to the cropped talking-head box; `false`: keeps full `1280×720` frame and zeros alpha outside the crop box)
  - **Mask post-processing (GPU shader `ben3_mask.effect`):**
    - `Threshold / Softness` (optional alpha curve / feathering)
    - `Temporal EMA smoothing` (reduces subtle frame-to-frame edge flicker)
    - `Debug mask view` toggle (renders grayscale alpha mask for easy alignment/tuning)
- **Threading & Zero-Stall Pipeline:**
  - OBS render thread renders the webcam source into a `gs_texrender_t` / downscaled ROI staging surface (`384×512`), copies to a double-buffered CPU/Vulkan staging slot only when the worker is idle (latest-frame-wins, never blocks OBS).
  - Dedicated C++ worker thread runs `Ben3Engine::infer()` and writes the `384×512` `R8` alpha mask into an atomic double-buffer.
  - OBS render thread uploads the newest mask texture and composites RGBA in `ben3_mask.effect` at full 30/60 fps with zero dropped OBS frames.

---

## Milestones

1. **Milestone 1 — GGUF Weight Converter:** Implement `tools/convert_ben3_to_gguf.py`, generate `models/ben3-fp16.gguf`, verify tensor count/shapes/BN folding against PyTorch.
2. **Milestone 2 — C++ `ggml-vulkan` Engine & CLI:** Build `src/engine/` + `src/cli/`, verify mask parity against PyTorch on `test_webcam_head.mp4` (`384×512`) and benchmark Vulkan FPS on `gfx1151` (target: ≥ 30 fps, < 33 ms/frame).
3. **Milestone 3 — OBS Plugin + Center Crop Shader:** Build `src/obs/`, install to `~/.config/obs-studio/plugins/obs-ben3/`, verify OBS loads the filter cleanly and processes `1280×720` webcam video with center crop.

---

## Verification & Testing Plan

### New Unit / UI Tests
- **Crop & geometry math unit tests (`tests/test_crop_math.cpp`):** Verify center crop clamping, X/Y offset edge cases, aspect-ratio mapping, and output dimension calculation for `1280×720` and non-standard resolutions.
- **2D RoPE & preprocessing unit tests (`tests/test_engine_math.cpp`):** Compare C++ `get_patches_center_coordinates` + `(cos, sin)` tables and ImageNet normalization against PyTorch reference values (`max_abs_err < 1e-5`) for `384×512`, `384×384`, and `512×512`.
- **GGUF converter unit check (`tools/verify_gguf.py`):** Validate that every expected tensor exists in `ben3-fp16.gguf` with expected dtype/shape and that folded Conv+BN matches unfolded PyTorch Conv+BN (`max_abs_err < 1e-4`).

### New Integration Tests
- **PyTorch vs. C++ `ggml` end-to-end mask parity test (`tests/test_parity.py`):** Run both PyTorch BEN3 (`384×512`) and `ben3_cli` (`--backend cpu` and `--backend vulkan`) on frames from `~/projects/talking-head-physic-presentation/ben3-test/test_webcam_head.mp4`; assert mean absolute alpha error `< 0.02` (FP16 vs FP32) and mask IoU `> 0.99`.
- **Vulkan sustained throughput & stability benchmark:** Run `ben3_cli --backend vulkan --width 384 --height 512 --iters 150` on `gfx1151`, confirming steady ≥ 30 fps, bounded VRAM (~0.5 GiB), and zero Vulkan/amdgpu errors.
- **OBS plugin load & live filter verification:** Install `obs-ben3.so` into `~/.config/obs-studio/plugins/obs-ben3/`, launch OBS (`obs --version` / headless or interactive log check), confirm `obs-ben3` module loads cleanly with no unresolved symbols (`ldd -r`), and verify filter properties + center-cropped alpha output on the `Webcam` source.

### Existing Tests Updated
- None (greenfield project in `/home/dcar/projects/neon-obs-ben3`).
