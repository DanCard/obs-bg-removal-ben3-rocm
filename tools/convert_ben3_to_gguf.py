#!/usr/bin/env python3
"""Convert PramaLLC/BEN3 PyTorch checkpoint (ben3.pth) to optimized GGUF format.

Optimizations baked into the exported weights (100% mathematically equivalent):
- Folds all 14 BatchNorm2d layers in refinenet ResidualConvUnits into Conv2d.
- Drops unused weights (encoder layer 11, encoder.norm, mask_token,
  refinenet4.resConfUnit1).
- Fuses Q, K, V projections into a single (2304, 768) matrix per ViT block.
- Fuses dpt.proj.{0,1} + dpt.resize.{0,1} (ConvTranspose2d k=s, p=0) into a
  single Linear + PixelShuffle projection.
- Converts mask.up_deconv (ConvTranspose2d 128->64, k=4, s=2, p=1) into an
  exact equivalent 3x3 Conv2d (128->256, k=3, s=1, p=1) + 2x PixelShuffle,
  eliminating ALL ConvTranspose2d ops from the runtime graph.
"""

from __future__ import annotations

import argparse
import os
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1


def fold_conv_bn(
    conv_w: torch.Tensor,
    conv_b: torch.Tensor,
    bn_w: torch.Tensor,
    bn_b: torch.Tensor,
    bn_mean: torch.Tensor,
    bn_var: torch.Tensor,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold Conv2d(x) -> BatchNorm2d into an equivalent Conv2d."""
    w = conv_w.to(torch.float64)
    b = conv_b.to(torch.float64)
    gamma = bn_w.to(torch.float64)
    beta = bn_b.to(torch.float64)
    mean = bn_mean.to(torch.float64)
    var = bn_var.to(torch.float64)

    scale = gamma / torch.sqrt(var + eps)
    w_folded = w * scale.view(-1, 1, 1, 1)
    b_folded = (b - mean) * scale + beta
    return w_folded.to(torch.float32), b_folded.to(torch.float32)


def fuse_proj_and_deconv_ks(
    proj_w: torch.Tensor,  # (C_mid, 768, 1, 1)
    proj_b: torch.Tensor,  # (C_mid,)
    deconv_w: torch.Tensor,  # (C_mid, C_out, s, s)
    deconv_b: torch.Tensor,  # (C_out,)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse 1x1 proj + ConvTranspose2d(k=s, s=s, p=0) into Linear(768 -> C_out*s*s).

    Output channel ordering: (C_out, ky, kx) with kx fastest (matching
    PixelShuffle [s*s, C_out, pw, ph] in ggml).
    """
    pw = proj_w.squeeze(-1).squeeze(-1).to(torch.float64)  # (C_mid, 768)
    pb = proj_b.to(torch.float64)  # (C_mid,)
    dw = deconv_w.to(torch.float64)  # (C_mid, C_out, s, s)
    db = deconv_b.to(torch.float64)  # (C_out,)

    c_mid, c_out, s, _ = dw.shape
    # (C_out, s, s, C_mid) @ (C_mid, 768) -> (C_out, s, s, 768)
    dw_perm = dw.permute(1, 2, 3, 0).contiguous()  # (C_out, ky, kx, C_mid)
    w_fused = torch.matmul(dw_perm.view(-1, c_mid), pw)  # (C_out*s*s, 768)
    b_fused = torch.matmul(dw_perm.view(-1, c_mid), pb) + db.repeat_interleave(s * s)
    return w_fused.to(torch.float32), b_fused.to(torch.float32)


def deconv4x4_s2_p1_to_conv3x3_ps2(
    deconv_w: torch.Tensor,  # (IC, OC, 4, 4)
    deconv_b: torch.Tensor,  # (OC,)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert ConvTranspose2d(IC, OC, k=4, s=2, p=1) to Conv2d(IC, OC*4, k=3, s=1, p=1) + 2x PixelShuffle.

    Output channel ordering: (OC, py, px) where px is fastest in ggml
    (i.e. channel index = (oc * 2 + py) * 2 + px).
    """
    w = deconv_w.to(torch.float64)
    b = deconv_b.to(torch.float64)
    ic, oc, kh, kw = w.shape
    assert kh == 4 and kw == 4

    # k_out: (OC, py=2, px=2, IC, dy=3, dx=3)
    k_out = torch.zeros((oc, 2, 2, ic, 3, 3), dtype=torch.float64)
    # py=0 (oy=2y): iy=y-1 (dy=0) uses ky=3; iy=y (dy=1) uses ky=1
    # py=1 (oy=2y+1): iy=y (dy=1) uses ky=2; iy=y+1 (dy=2) uses ky=0
    y_map = [
        [(0, 3), (1, 1)],  # py=0: (dy, ky)
        [(1, 2), (2, 0)],  # py=1: (dy, ky)
    ]
    x_map = [
        [(0, 3), (1, 1)],  # px=0: (dx, kx)
        [(1, 2), (2, 0)],  # px=1: (dx, kx)
    ]

    w_oc_ic = w.permute(1, 0, 2, 3)  # (OC, IC, ky, kx)
    for py in (0, 1):
        for px in (0, 1):
            for dy, ky in y_map[py]:
                for dx, kx in x_map[px]:
                    k_out[:, py, px, :, dy, dx] = w_oc_ic[:, :, ky, kx]

    k_flat = k_out.reshape(oc * 4, ic, 3, 3).contiguous()
    b_flat = b.repeat_interleave(4).contiguous()
    return k_flat.to(torch.float32), b_flat.to(torch.float32)


def build_export_tensors(
    sd: Dict[str, torch.Tensor], weight_dtype: str = "fp16"
) -> List[Tuple[str, np.ndarray, int]]:
    """Return ordered list of (gguf_name, numpy_array, ggml_type)."""
    use_fp16 = weight_dtype == "fp16"
    tensors: List[Tuple[str, np.ndarray, int]] = []

    def add(name: str, tensor: torch.Tensor, allow_fp16: bool) -> None:
        t = tensor.detach().cpu().contiguous()
        if allow_fp16 and use_fp16:
            arr = t.to(torch.float16).numpy()
            gtype = GGML_TYPE_F16
        else:
            arr = t.to(torch.float32).numpy()
            gtype = GGML_TYPE_F32
        tensors.append((name, arr, gtype))

    # --- Encoder embeddings ---
    cls_tok = sd["encoder.embeddings.cls_token"].squeeze(0)  # (1, 768)
    reg_tok = sd["encoder.embeddings.register_tokens"].squeeze(0)  # (4, 768)
    prefix_tok = torch.cat([cls_tok, reg_tok], dim=0)  # (5, 768)
    add("enc.prefix_tokens", prefix_tok, allow_fp16=False)
    add("enc.patch_embed.w", sd["encoder.embeddings.patch_embeddings.weight"], allow_fp16=True)
    add("enc.patch_embed.b", sd["encoder.embeddings.patch_embeddings.bias"], allow_fp16=False)

    # --- Encoder layers 0..10 (11 active layers; fused QKV) ---
    for i in range(11):
        p = f"encoder.layer.{i}"
        gp = f"enc.blk.{i}"
        add(f"{gp}.norm1.w", sd[f"{p}.norm1.weight"], allow_fp16=False)
        add(f"{gp}.norm1.b", sd[f"{p}.norm1.bias"], allow_fp16=False)

        qkv_w = torch.cat(
            [
                sd[f"{p}.attention.q_proj.weight"],
                sd[f"{p}.attention.k_proj.weight"],
                sd[f"{p}.attention.v_proj.weight"],
            ],
            dim=0,
        )  # (2304, 768)
        qkv_b = torch.cat(
            [
                sd[f"{p}.attention.q_proj.bias"],
                torch.zeros_like(sd[f"{p}.attention.q_proj.bias"]),
                sd[f"{p}.attention.v_proj.bias"],
            ],
            dim=0,
        )  # (2304,)
        add(f"{gp}.attn.qkv.w", qkv_w, allow_fp16=True)
        add(f"{gp}.attn.qkv.b", qkv_b, allow_fp16=False)

        add(f"{gp}.attn.o.w", sd[f"{p}.attention.o_proj.weight"], allow_fp16=True)
        add(f"{gp}.attn.o.b", sd[f"{p}.attention.o_proj.bias"], allow_fp16=False)
        add(f"{gp}.ls1", sd[f"{p}.layer_scale1.lambda1"], allow_fp16=False)

        add(f"{gp}.norm2.w", sd[f"{p}.norm2.weight"], allow_fp16=False)
        add(f"{gp}.norm2.b", sd[f"{p}.norm2.bias"], allow_fp16=False)
        add(f"{gp}.mlp.up.w", sd[f"{p}.mlp.up_proj.weight"], allow_fp16=True)
        add(f"{gp}.mlp.up.b", sd[f"{p}.mlp.up_proj.bias"], allow_fp16=False)
        add(f"{gp}.mlp.down.w", sd[f"{p}.mlp.down_proj.weight"], allow_fp16=True)
        add(f"{gp}.mlp.down.b", sd[f"{p}.mlp.down_proj.bias"], allow_fp16=False)
        add(f"{gp}.ls2", sd[f"{p}.layer_scale2.lambda1"], allow_fp16=False)

    # --- DPT projections + resize layers ---
    # Layers 0 & 1: fused proj + ConvTranspose2d(k=s, s=s, p=0) -> Linear + PixelShuffle
    w0, b0 = fuse_proj_and_deconv_ks(
        sd["seg_head.projects.0.weight"],
        sd["seg_head.projects.0.bias"],
        sd["seg_head.resize_layers.0.weight"],
        sd["seg_head.resize_layers.0.bias"],
    )
    add("dpt.proj_up.0.w", w0, allow_fp16=True)
    add("dpt.proj_up.0.b", b0, allow_fp16=False)

    w1, b1 = fuse_proj_and_deconv_ks(
        sd["seg_head.projects.1.weight"],
        sd["seg_head.projects.1.bias"],
        sd["seg_head.resize_layers.1.weight"],
        sd["seg_head.resize_layers.1.bias"],
    )
    add("dpt.proj_up.1.w", w1, allow_fp16=True)
    add("dpt.proj_up.1.b", b1, allow_fp16=False)

    # Layers 2 & 3: standard 1x1 proj + (Identity for 2, stride-2 3x3 conv for 3)
    for i in (2, 3):
        w = sd[f"seg_head.projects.{i}.weight"].squeeze(-1).squeeze(-1)
        b = sd[f"seg_head.projects.{i}.bias"]
        add(f"dpt.proj.{i}.w", w, allow_fp16=True)
        add(f"dpt.proj.{i}.b", b, allow_fp16=False)

    add("dpt.resize.3.w", sd["seg_head.resize_layers.3.weight"], allow_fp16=True)
    add("dpt.resize.3.b", sd["seg_head.resize_layers.3.bias"], allow_fp16=False)

    # --- DPT scratch.layer{1..4}_rn (3x3 conv, no bias) ---
    for i in range(1, 5):
        add(f"dpt.rn.{i}.w", sd[f"seg_head.scratch.layer{i}_rn.weight"], allow_fp16=True)

    # --- DPT refinenet{1..4} (fold BatchNorm2d into Conv2d) ---
    for r in range(1, 5):
        rp = f"seg_head.scratch.refinenet{r}"
        gp = f"dpt.refine.{r}"
        add(f"{gp}.out.w", sd[f"{rp}.out_conv.weight"].squeeze(-1).squeeze(-1), allow_fp16=True)
        add(f"{gp}.out.b", sd[f"{rp}.out_conv.bias"], allow_fp16=False)

        rcus = [2] if r == 4 else [1, 2]
        for u in rcus:
            up = f"{rp}.resConfUnit{u}"
            gup = f"{gp}.rcu{u}"
            for c in (1, 2):
                wf, bf = fold_conv_bn(
                    sd[f"{up}.conv{c}.weight"],
                    sd[f"{up}.conv{c}.bias"],
                    sd[f"{up}.bn{c}.weight"],
                    sd[f"{up}.bn{c}.bias"],
                    sd[f"{up}.bn{c}.running_mean"],
                    sd[f"{up}.bn{c}.running_var"],
                )
                add(f"{gup}.conv{c}.w", wf, allow_fp16=True)
                add(f"{gup}.conv{c}.b", bf, allow_fp16=False)

    # --- Classifier head ---
    add("cls.fc1.w", sd["seg_head.classifier_head.2.weight"], allow_fp16=True)
    add("cls.fc1.b", sd["seg_head.classifier_head.2.bias"], allow_fp16=False)
    add("cls.fc2.w", sd["seg_head.classifier_head.4.weight"], allow_fp16=True)
    add("cls.fc2.b", sd["seg_head.classifier_head.4.bias"], allow_fp16=False)

    # --- Mask head ---
    add("mask.conv1.w", sd["seg_head.mask_head.output_conv1.weight"], allow_fp16=True)
    add("mask.conv1.b", sd["seg_head.mask_head.output_conv1.bias"], allow_fp16=False)

    # Convert ConvTranspose2d(128->64, k=4, s=2, p=1) -> Conv2d(128->256, k=3, s=1, p=1) + PS2
    up_w, up_b = deconv4x4_s2_p1_to_conv3x3_ps2(
        sd["seg_head.mask_head.upsample_2x.0.weight"],
        sd["seg_head.mask_head.upsample_2x.0.bias"],
    )
    add("mask.up_conv3x3.w", up_w, allow_fp16=True)
    add("mask.up_conv3x3.b", up_b, allow_fp16=False)

    add("mask.up_conv.w", sd["seg_head.mask_head.upsample_2x.2.weight"], allow_fp16=True)
    add("mask.up_conv.b", sd["seg_head.mask_head.upsample_2x.2.bias"], allow_fp16=False)

    for m in range(3):
        add(f"mask.head.{m}.c1.w", sd[f"seg_head.mask_head.mask_heads.{m}.0.weight"], allow_fp16=True)
        add(f"mask.head.{m}.c1.b", sd[f"seg_head.mask_head.mask_heads.{m}.0.bias"], allow_fp16=False)
        add(
            f"mask.head.{m}.c2.w",
            sd[f"seg_head.mask_head.mask_heads.{m}.2.weight"].squeeze(-1).squeeze(-1),
            allow_fp16=True,
        )
        add(f"mask.head.{m}.c2.b", sd[f"seg_head.mask_head.mask_heads.{m}.2.bias"], allow_fp16=False)

    return tensors


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(
    out_path: Path,
    metadata: List[Tuple[str, int, object]],
    tensors: List[Tuple[str, np.ndarray, int]],
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    offsets: List[int] = []
    cur_offset = 0
    for _, arr, _ in tensors:
        rem = cur_offset % alignment
        if rem != 0:
            cur_offset += alignment - rem
        offsets.append(cur_offset)
        cur_offset += arr.nbytes

    with open(out_path, "wb") as f:
        f.write(GGUF_MAGIC)
        f.write(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(metadata)))

        for key, vtype, val in metadata:
            f.write(_pack_string(key))
            f.write(struct.pack("<I", vtype))
            if vtype == GGUF_TYPE_STRING:
                f.write(_pack_string(str(val)))
            elif vtype == GGUF_TYPE_UINT32:
                f.write(struct.pack("<I", int(val)))
            elif vtype == GGUF_TYPE_FLOAT32:
                f.write(struct.pack("<f", float(val)))
            else:
                raise ValueError(f"Unsupported GGUF value type: {vtype}")

        for (name, arr, gtype), offset in zip(tensors, offsets):
            f.write(_pack_string(name))
            f.write(struct.pack("<I", arr.ndim))
            for dim in reversed(arr.shape):
                f.write(struct.pack("<Q", int(dim)))
            f.write(struct.pack("<IQ", gtype, offset))

        pos = f.tell()
        rem = pos % alignment
        if rem != 0:
            f.write(b"\x00" * (alignment - rem))

        data_start = f.tell()
        for (_, arr, _), offset in zip(tensors, offsets):
            target = data_start + offset
            pad = target - f.tell()
            if pad > 0:
                f.write(b"\x00" * pad)
            f.write(np.ascontiguousarray(arr).tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert BEN3 ben3.pth to optimized GGUF")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "models" / "ben3-fp16.gguf",
    )
    parser.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    args = parser.parse_args()

    ckpt_path = args.input or Path(hf_hub_download("PramaLLC/BEN3", "ben3.pth"))
    print(f"Loading checkpoint: {ckpt_path}")
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    tensors = build_export_tensors(sd, weight_dtype=args.dtype)
    metadata = [
        ("general.architecture", GGUF_TYPE_STRING, "ben3"),
        ("general.name", GGUF_TYPE_STRING, "PramaLLC/BEN3"),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
        ("ben3.format_version", GGUF_TYPE_UINT32, 2),
        ("ben3.patch_size", GGUF_TYPE_UINT32, 16),
        ("ben3.hidden_size", GGUF_TYPE_UINT32, 768),
        ("ben3.intermediate_size", GGUF_TYPE_UINT32, 3072),
        ("ben3.num_layers", GGUF_TYPE_UINT32, 11),
        ("ben3.num_heads", GGUF_TYPE_UINT32, 12),
        ("ben3.num_register_tokens", GGUF_TYPE_UINT32, 4),
        ("ben3.rope_theta", GGUF_TYPE_FLOAT32, 100.0),
        ("ben3.layer_norm_eps", GGUF_TYPE_FLOAT32, 1e-5),
        ("ben3.dpt_features", GGUF_TYPE_UINT32, 256),
        ("ben3.num_outputs", GGUF_TYPE_UINT32, 3),
    ]

    write_gguf(args.output, metadata, tensors)
    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"Wrote {len(tensors)} tensors ({args.dtype}) -> {args.output} ({size_mb:.2f} MiB)")


if __name__ == "__main__":
    main()
