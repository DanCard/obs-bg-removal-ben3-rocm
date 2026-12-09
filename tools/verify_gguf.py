#!/usr/bin/env python3
"""Verify ben3 GGUF conversion: BN folding, fused PixelShuffle, and deconv->conv3x3."""

from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from ben3 import BEN3
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_ben3_to_gguf import (
    deconv4x4_s2_p1_to_conv3x3_ps2,
    fold_conv_bn,
    fuse_proj_and_deconv_ks,
)


def test_algebraic_equivalences(ckpt_path: Path) -> None:
    ben = BEN3(str(ckpt_path), device="cpu", use_fp16=False)
    sd = ben.model.state_dict()
    torch.manual_seed(42)

    # 1. BN folding across all 14 Conv+BN pairs
    x = torch.randn(1, 256, 32, 24)
    max_bn_err = 0.0
    for r in range(1, 5):
        refine = getattr(ben.model.seg_head.scratch, f"refinenet{r}")
        rcus = [2] if r == 4 else [1, 2]
        for u in rcus:
            rcu = getattr(refine, f"resConfUnit{u}")
            with torch.no_grad():
                ref = rcu(x)
            up = f"seg_head.scratch.refinenet{r}.resConfUnit{u}"
            w1, b1 = fold_conv_bn(
                sd[f"{up}.conv1.weight"], sd[f"{up}.conv1.bias"],
                sd[f"{up}.bn1.weight"], sd[f"{up}.bn1.bias"],
                sd[f"{up}.bn1.running_mean"], sd[f"{up}.bn1.running_var"],
            )
            w2, b2 = fold_conv_bn(
                sd[f"{up}.conv2.weight"], sd[f"{up}.conv2.bias"],
                sd[f"{up}.bn2.weight"], sd[f"{up}.bn2.bias"],
                sd[f"{up}.bn2.running_mean"], sd[f"{up}.bn2.running_var"],
            )
            with torch.no_grad():
                out = F.conv2d(F.relu(F.conv2d(F.relu(x), w1, b1, 1, 1)), w2, b2, 1, 1) + x
            err = float((ref - out).abs().max())
            max_bn_err = max(max_bn_err, err)
            assert err < 1e-4, f"BN fold mismatch: {err}"
    print(f"[PASS] BN folding (14 pairs, max_abs_err={max_bn_err:.2e})")

    # 2. Fused proj + ConvTranspose2d(k=s, s=s, p=0) -> Linear + PixelShuffle
    ph, pw = 32, 24
    tokens = torch.randn(1, ph * pw, 768)
    for idx, s, oc in [(0, 4, 256), (1, 2, 512)]:
        with torch.no_grad():
            x_sp = tokens.permute(0, 2, 1).reshape(1, 768, ph, pw)
            ref = ben.model.seg_head.resize_layers[idx](ben.model.seg_head.projects[idx](x_sp))

            wf, bf = fuse_proj_and_deconv_ks(
                sd[f"seg_head.projects.{idx}.weight"],
                sd[f"seg_head.projects.{idx}.bias"],
                sd[f"seg_head.resize_layers.{idx}.weight"],
                sd[f"seg_head.resize_layers.{idx}.bias"],
            )
            # Linear -> (1, ph, pw, oc, s, s) -> permute -> (1, oc, ph*s, pw*s)
            y = F.linear(tokens, wf, bf)  # (1, ph*pw, oc*s*s)
            y = y.reshape(1, ph, pw, oc, s, s).permute(0, 3, 1, 4, 2, 5).reshape(1, oc, ph * s, pw * s)
            err = float((ref - y).abs().max())
            assert err < 1e-4, f"Fused proj_up.{idx} mismatch: {err}"
            print(f"[PASS] Fused proj+deconv.{idx} (s={s}, max_abs_err={err:.2e})")

    # 3. mask.up_deconv (k=4, s=2, p=1) -> Conv2d(3x3, p=1) + 2x PixelShuffle
    x_feat = torch.randn(1, 128, 32, 24)
    with torch.no_grad():
        ref = ben.model.seg_head.mask_head.upsample_2x[0](x_feat)
        kw, kb = deconv4x4_s2_p1_to_conv3x3_ps2(
            sd["seg_head.mask_head.upsample_2x.0.weight"],
            sd["seg_head.mask_head.upsample_2x.0.bias"],
        )
        y = F.conv2d(x_feat, kw, kb, stride=1, padding=1)  # (1, 64*4, 32, 24)
        y = y.reshape(1, 64, 2, 2, 32, 24).permute(0, 1, 4, 2, 5, 3).reshape(1, 64, 64, 48)
        err = float((ref - y).abs().max())
        assert err < 1e-4, f"deconv4x4->conv3x3 mismatch: {err}"
        print(f"[PASS] deconv4x4_s2_p1 -> conv3x3+PS2 (max_abs_err={err:.2e})")


def test_gguf_load_via_libggml(gguf_path: Path, expected_tensors: int = 229) -> None:
    lib = ctypes.CDLL("libggml-base.so")

    class GgufInitParams(ctypes.Structure):
        _fields_ = [("no_alloc", ctypes.c_bool), ("ctx", ctypes.c_void_p)]

    lib.gguf_init_from_file.argtypes = [ctypes.c_char_p, GgufInitParams]
    lib.gguf_init_from_file.restype = ctypes.c_void_p
    lib.gguf_get_n_tensors.argtypes = [ctypes.c_void_p]
    lib.gguf_get_n_tensors.restype = ctypes.c_int64
    lib.gguf_get_n_kv.argtypes = [ctypes.c_void_p]
    lib.gguf_get_n_kv.restype = ctypes.c_int64
    lib.gguf_free.argtypes = [ctypes.c_void_p]

    params = GgufInitParams(no_alloc=True, ctx=None)
    ctx = lib.gguf_init_from_file(str(gguf_path).encode("utf-8"), params)
    assert ctx, f"libggml failed to open {gguf_path}"
    try:
        n_tensors = lib.gguf_get_n_tensors(ctx)
        n_kv = lib.gguf_get_n_kv(ctx)
        print(f"[PASS] libggml parsed {gguf_path.name}: {n_tensors} tensors, {n_kv} metadata KVs")
        assert n_tensors == expected_tensors, f"Expected {expected_tensors} tensors, got {n_tensors}"
        assert n_kv == 14, f"Expected 14 metadata KVs, got {n_kv}"
    finally:
        lib.gguf_free(ctx)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gguf",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "models" / "ben3-fp16.gguf",
    )
    args = parser.parse_args()
    ckpt_path = Path(hf_hub_download("PramaLLC/BEN3", "ben3.pth"))
    test_algebraic_equivalences(ckpt_path)
    test_gguf_load_via_libggml(args.gguf)


if __name__ == "__main__":
    main()
