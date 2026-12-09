# neon-obs-ben3

Native C++/Vulkan OBS Studio video filter plugin for real-time talking-head background removal powered by [PramaLLC/BEN3](https://huggingface.co/PramaLLC/BEN3) (`ggml-vulkan`).

## Goals
- Real-time **30 fps** background removal on AMD `gfx1151` (Strix Halo) via `libggml` Vulkan backend (`libggml1-backend-vulkan`) — zero Python or LibTorch runtime dependency inside OBS.
- Built-in **talking-head center crop** on `1280×720` webcam feeds (default `540×720` 3:4 portrait crop → `384×512` BEN3 input, configurable in OBS filter properties).
- Dedicated async inference worker thread so OBS never stalls its render loop.

## Project Layout
- `plans/` — Implementation plan and design notes
- `tools/` — Offline Python scripts (`ben3.pth` → `ben3-fp16.gguf` converter & PyTorch parity checker)
- `src/engine/` — Standalone C++ `ggml-vulkan` BEN3 inference engine
- `src/cli/` — Standalone CLI benchmark & frame/video verification tool
- `src/obs/` — OBS Studio video filter plugin (`obs-ben3.so`) and GPU shader (`ben3_mask.effect`)
- `tests/` — Unit and integration tests
- `models/` — Local converted `.gguf` weights (gitignored)

## Dependencies (Debian)
```bash
sudo apt install cmake libobs-dev libggml-dev libggml1-backend-vulkan
```

See [plans/obs-ben3-plan.md](plans/obs-ben3-plan.md) for the full architecture and milestone breakdown.
