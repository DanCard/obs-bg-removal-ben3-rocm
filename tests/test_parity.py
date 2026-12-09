#!/usr/bin/env python3
"""End-to-end parity test: PyTorch BEN3 vs C++ ggml-vulkan & CPU ben3_cli."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from ben3 import BEN3


def save_ppm(path: Path, rgb: np.ndarray) -> None:
    h, w, c = rgb.shape
    assert c == 3 and rgb.dtype == np.uint8
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
        f.write(np.ascontiguousarray(rgb).tobytes())


def extract_frame_rgb(video_path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Failed to open {video_path}"
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, bgr = cap.read()
    cap.release()
    assert ok, f"Failed to read frame {frame_idx} from {video_path}"
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def run_pytorch_ref(rgb: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    ben = BEN3.from_pretrained("PramaLLC/BEN3", device="cpu", use_fp16=False)
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    x_norm = (x - ben._imagenet_mean) / ben._imagenet_std
    with torch.inference_mode():
        pred_masks, aux_out = ben.model(x_norm)
        probs = torch.sigmoid(pred_masks)
        best_idx = int(aux_out.argmax(dim=1).item())
        mask = probs[0, best_idx].numpy()
        scores = aux_out[0].numpy()
    return mask, best_idx, scores


def run_cli(cli: Path, model: Path, backend: str, ppm: Path, out_f32: Path) -> str:
    cmd = [
        str(cli),
        "--model", str(model),
        "--backend", backend,
        "--input", str(ppm),
        "--output-f32", str(out_f32),
        "--warmup", "0",
        "--iters", "1",
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return res.stdout


def compare_masks(name: str, ref: np.ndarray, test: np.ndarray) -> None:
    diff = np.abs(ref - test)
    mae = float(diff.mean())
    max_err = float(diff.max())
    ref_bin = ref >= 0.5
    test_bin = test >= 0.5
    inter = np.logical_and(ref_bin, test_bin).sum()
    union = np.logical_or(ref_bin, test_bin).sum()
    iou = float(inter / union) if union > 0 else 1.0
    print(f"[{name}] MAE={mae:.5f} | max_err={max_err:.5f} | IoU@0.5={iou:.5f}")
    assert mae < 0.02, f"{name}: MAE too high ({mae})"
    assert iou > 0.99, f"{name}: IoU too low ({iou})"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("/home/dcar/projects/talking-head-physic-presentation/ben3-test/test_webcam_head.mp4"),
    )
    parser.add_argument("--frame", type=int, default=40)
    parser.add_argument(
        "--cli",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "build" / "ben3_cli",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "models" / "ben3-fp16.gguf",
    )
    parser.add_argument("--backends", nargs="+", default=["vulkan", "cpu"])
    args = parser.parse_args()

    rgb = extract_frame_rgb(args.video, args.frame)
    h, w, _ = rgb.shape
    print(f"Testing frame {args.frame} ({w}x{h}) from {args.video.name}")

    ref_mask, ref_idx, ref_scores = run_pytorch_ref(rgb)
    print(f"[PyTorch FP32] best_idx={ref_idx} scores={np.round(ref_scores, 4).tolist()} "
          f"mask_mean={ref_mask.mean():.4f}")

    with tempfile.TemporaryDirectory() as td:
        ppm = Path(td) / "frame.ppm"
        save_ppm(ppm, rgb)
        for backend in args.backends:
            out_f32 = Path(td) / f"mask_{backend}.f32"
            stdout = run_cli(args.cli, args.model, backend, ppm, out_f32)
            for line in stdout.strip().splitlines():
                print(f"  ({backend}) {line}")
            test_mask = np.fromfile(out_f32, dtype=np.float32).reshape(h, w)
            compare_masks(f"PyTorch vs {backend}", ref_mask, test_mask)

    print("[PASS] End-to-end parity verified!")


if __name__ == "__main__":
    main()
