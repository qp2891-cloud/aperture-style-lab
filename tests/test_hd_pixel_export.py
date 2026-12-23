"""Tests for Track 2-B degradation, alignment gate, losses, FP16 ONNX export, and 4 verification gates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from aperture_style_lab.dataset.matcher import match_folders
from aperture_style_lab.dataset.store import DatasetStore
from aperture_style_lab.hd.degradation import (
    SyntheticDegrader,
    check_strict_pair_alignment,
    score_gt_sharpness,
)
from aperture_style_lab.hd.losses import HdRestorationLoss, detect_perceptual_backend
from aperture_style_lab.hd.pixel_export import (
    export_hd_pixel_package,
    list_exported_hd_pixel_models,
)
from aperture_style_lab.hd.pixel_models import NAFNetLite1x, SPANLite2x, build_hd_pixel_model
from aperture_style_lab.hd.pixel_train import generate_hd_pixel_preview, train_hd_pixel_model


def _make_textured_image(h: int = 256, w: int = 256) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 140 + 45 * np.sin(xx * 0.25) + 30 * np.cos(yy * 0.21)
    g = 110 + 35 * np.sin(xx * 0.22 + 0.7) + 25 * np.cos(yy * 0.19)
    b = 95 + 30 * np.sin(xx * 0.18 + 1.4) + 20 * np.cos(yy * 0.24)
    img = np.stack([r, g, b], axis=-1)
    # Add fine crisp edges simulating hair/eyelash texture for sharpness filter
    stripes = (((xx.astype(int) // 4) + (yy.astype(int) // 8)) % 2) == 0
    img[stripes] += 22.0
    return np.clip(img, 0, 255).astype(np.uint8)


def test_degradation_and_strict_alignment_gate() -> None:
    gt = _make_textured_image(256, 256)
    sc = score_gt_sharpness(gt, min_dim=256, min_tenengrad=10.0, min_lap_var=5.0)
    assert sc["accepted"] is True

    deg1 = SyntheticDegrader(preset="medium", scale=1)(gt, np.random.default_rng(1))
    assert deg1.shape == gt.shape and deg1.dtype == np.uint8

    deg2 = SyntheticDegrader(preset="medium", scale=2)(gt, np.random.default_rng(2))
    assert deg2.shape == (128, 128, 3)

    # Identical (with slight tone grading) passes strict alignment
    graded = np.clip(gt.astype(np.float32) * 1.08 + 5.0, 0, 255).astype(np.uint8)
    ok_res = check_strict_pair_alignment(gt, graded)
    assert ok_res["passed"] is True, ok_res

    # Shifted image (> 1.5 px) MUST fail strict alignment
    shifted = np.roll(gt, shift=6, axis=1)
    bad_res = check_strict_pair_alignment(gt, shifted)
    assert bad_res["passed"] is False, bad_res


def test_hybrid_loss_builtin_fallback_runs_without_downloads() -> None:
    info = detect_perceptual_backend()
    assert "active" in info
    crit = HdRestorationLoss(perceptual_mode="builtin")
    assert crit.perceptual_backend == "builtin_freq_ssim"
    p = torch.rand(2, 3, 64, 64, requires_grad=True)
    t = torch.rand(2, 3, 64, 64)
    loss, parts = crit(p, t)
    assert torch.isfinite(loss)
    assert parts["total"] > 0.0
    loss.backward()
    assert p.grad is not None and torch.isfinite(p.grad).all()


def test_default_production_models_pass_all_4_fp16_gates(tmp_path: Path) -> None:
    # Default NAFNetLite1x(width=24) < 5 MB
    naf = NAFNetLite1x(width=24)
    info_naf = export_hd_pixel_package(naf, "prod_nafnet", out_root=tmp_path, verify=True)
    assert info_naf["total_bytes"] < 5 * 1024 * 1024, info_naf["size_mb"]
    assert info_naf["verification"]["passed"] is True, info_naf["verification"]
    assert info_naf["parts"] == []

    # Default SPANLite2x(channels=40) < 2 MB
    span = SPANLite2x(channels=40)
    info_span = export_hd_pixel_package(span, "prod_span2x", out_root=tmp_path, verify=True)
    assert info_span["total_bytes"] < 2 * 1024 * 1024, info_span["size_mb"]
    assert info_span["verification"]["passed"] is True, info_span["verification"]
    assert len(list_exported_hd_pixel_models(tmp_path)) == 2


def test_active_nonzero_weights_pass_all_4_fp16_gates(tmp_path: Path) -> None:
    torch.manual_seed(0)
    naf = NAFNetLite1x(width=16)
    with torch.no_grad():
        for name, p in naf.named_parameters():
            if "beta" in name or "gamma" in name:
                p.fill_(0.25)
        naf.ending.weight.normal_(0.0, 0.04)
    info_naf = export_hd_pixel_package(naf, "active_nafnet", out_root=tmp_path, verify=True)
    assert info_naf["verification"]["passed"] is True, info_naf["verification"]
    assert info_naf["verification"]["gate3_fp32_vs_ort_fp16"]["psnr_db"] >= 45.0
    assert info_naf["verification"]["gate4_tiled_hann_seam"]["tiled_mae_u8"] < 0.8

    span = SPANLite2x(channels=24)
    with torch.no_grad():
        span.up_conv.weight.normal_(0.0, 0.04)
    info_span = export_hd_pixel_package(span, "active_span2x", out_root=tmp_path, verify=True)
    assert info_span["verification"]["passed"] is True, info_span["verification"]
    assert info_span["verification"]["gate3_fp32_vs_ort_fp16"]["psnr_db"] >= 45.0
    assert info_span["verification"]["gate4_tiled_hann_seam"]["tiled_mae_u8"] < 0.8


def test_hd_pixel_chunking_manifest(tmp_path: Path) -> None:
    small_model = build_hd_pixel_model("span_lite_2x", channels=16, num_blocks=2)
    info = export_hd_pixel_package(
        small_model,
        "chunk_test_span",
        out_root=tmp_path,
        chunk_limit_bytes=20_000,
        verify=True,
    )
    assert len(info["parts"]) >= 2
    assert info["verification"]["passed"] is True
    for part in info["parts"]:
        assert (Path(info["export_dir"]) / part).is_file()


def test_hd_pixel_smoke_training_and_preview(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    ed_dir = tmp_path / "edited"
    raw_dir.mkdir()
    ed_dir.mkdir()
    gt = _make_textured_image(256, 256)
    Image.fromarray(gt, mode="RGB").save(raw_dir / "IMG_001.jpg", quality=92)
    Image.fromarray(gt, mode="RGB").save(ed_dir / "IMG_001_ed.jpg", quality=96)

    store = DatasetStore(base_dir=tmp_path / "datasets")
    ds = match_folders(raw_dir, ed_dir, dataset_name="pix_ds")
    store.save(ds)

    rep = train_hd_pixel_model(
        store,
        ds["name"],
        "smoke_naf",
        arch="nafnet_lite_1x",
        preset="light",
        steps=2,
        batch_size=1,
        patch_size=64,
        width=12,
        perceptual_mode="builtin",
        min_gt_dim=128,
        device="cpu",
        exports_dir=tmp_path / "exports",
    )
    assert rep["verification"]["passed"] is True, rep["verification"]
    prev = generate_hd_pixel_preview(gt, arch="nafnet_lite_1x", preset="medium", crop_size=128)
    assert prev["gt_u8"].shape == (128, 128, 3)
    assert prev["restored_u8"].shape == (128, 128, 3)
