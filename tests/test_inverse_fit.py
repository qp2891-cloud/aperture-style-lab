"""Tests for Step 2 inverse slider fitting, Style Prior, and alignment fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from aperture_style_lab.config import get_profile_keys, load_contract
from aperture_style_lab.dataset.store import DatasetStore
from aperture_style_lab.renderer.aperture_torch import ApertureTorchRenderer
from aperture_style_lab.renderer.golden_verify import generate_golden_samples
from aperture_style_lab.renderer.inverse_fit import (
    build_style_prior,
    fit_dataset,
    fit_single_pair,
    load_fits,
)


def _render_to_pil(img_u8: np.ndarray, sliders: dict[str, float], profile: str = "core13") -> Image.Image:
    x = torch.from_numpy(img_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    rend = ApertureTorchRenderer(profile=profile)
    with torch.no_grad():
        out = rend(x, sliders, exact_js=True, include_detail=True)
    out_u8 = np.clip(np.floor(out.squeeze(0).permute(1, 2, 0).numpy() * 255.0 + 0.5), 0, 255).astype(np.uint8)
    return Image.fromarray(out_u8, mode="RGB")


def _make_ref_photo(path: Path, rgb: tuple[int, int, int]) -> None:
    img = Image.new("RGB", (160, 120), rgb)
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 140, 100], fill=(min(255, rgb[0] + 35), min(255, rgb[1] + 20), max(0, rgb[2] - 10)))
    img.save(path, format="JPEG", quality=92)


def test_core13_ground_truth_recovery_with_style_prior(tmp_path: Path) -> None:
    sample = generate_golden_samples(w=192, h=144)[0]
    gt_sliders = {
        "exp": 14,
        "con": 10,
        "high": -20,
        "shad": 18,
        "white": 6,
        "black": -4,
        "temp": 16,
        "tint": 4,
        "vib": 15,
        "sat": 5,
        "clarity": 12,
        "sharp": 10,
        "vig": -22,
    }
    raw_img = Image.fromarray(sample["image_u8"], mode="RGB")
    edit_img = _render_to_pil(sample["image_u8"], gt_sliders, profile="core13")

    ref1 = tmp_path / "ref1.jpg"
    ref2 = tmp_path / "ref2.jpg"
    _make_ref_photo(ref1, (190, 145, 110))
    _make_ref_photo(ref2, (205, 160, 125))
    prior = build_style_prior([ref1, ref2], device="cpu", max_side=160)
    assert prior is not None and prior.count == 2

    res = fit_single_pair(
        raw_img,
        edit_img,
        profile="core13",
        steps=100,
        resolution=160,
        prior=prior,
        prior_weight=0.02,
        reg_weight=0.002,
        device="cpu",
    )
    assert res["alignment_mode"] == "aligned"
    assert len(res["feature_68d"]) == 68
    assert res["metrics"]["psnr_db"] is not None and res["metrics"]["psnr_db"] >= 30.0, res["metrics"]
    assert res["metrics"]["mae_u8"] is not None and res["metrics"]["mae_u8"] < 5.0, res["metrics"]


def test_cropped_pair_falls_back_to_histogram_only_and_full40_bounds() -> None:
    sample = generate_golden_samples(w=240, h=180)[2]
    raw_img = Image.fromarray(sample["image_u8"], mode="RGB")
    # Heavy off-center 50% crop triggers histogram_only
    cropped_edit = raw_img.crop((10, 80, 130, 170))
    res_crop = fit_single_pair(
        raw_img,
        cropped_edit,
        profile="core13",
        steps=25,
        resolution=128,
        device="cpu",
    )
    assert res_crop["alignment_mode"] == "histogram_only"
    assert res_crop["metrics"]["psnr_db"] is None
    assert res_crop["metrics"]["hist_l1"] >= 0.0

    # full40 profile sanity & contract bound check
    contract = load_contract()
    specs = contract["slider_specs"]
    full_edit = _render_to_pil(sample["image_u8"], sample["sliders"], profile="full40")
    res_40 = fit_single_pair(
        raw_img,
        full_edit,
        profile="full40",
        steps=30,
        resolution=128,
        device="cpu",
    )
    assert set(res_40["sliders"].keys()) == set(get_profile_keys("full40"))
    for k, v in res_40["sliders"].items():
        assert float(specs[k]["min"]) <= v <= float(specs[k]["max"]), f"{k}={v} out of range"


def test_fit_dataset_roundtrip(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    edit_dir = tmp_path / "edit"
    raw_dir.mkdir()
    edit_dir.mkdir()
    s0 = generate_golden_samples(w=160, h=120)[0]
    raw_p = raw_dir / "IMG_0001.jpg"
    edit_p = edit_dir / "IMG_0001_edit.jpg"
    ref_p = edit_dir / "ref.jpg"
    Image.fromarray(s0["image_u8"], mode="RGB").save(raw_p, format="JPEG", quality=94)
    _render_to_pil(s0["image_u8"], {"exp": 12, "temp": 14, "vig": -18}, "core13").save(
        edit_p, format="JPEG", quality=94
    )
    _make_ref_photo(ref_p, (185, 150, 120))

    store = DatasetStore(base_dir=tmp_path / "datasets")
    store.save(
        {
            "schema_version": "1.0.0",
            "name": "fit_demo",
            "profile": "core13",
            "raw_dir": str(raw_dir),
            "edited_dir": str(edit_dir),
            "raw_files": [{"id": "raw_1", "filename": "IMG_0001.jpg", "path": str(raw_p)}],
            "items": [
                {
                    "id": "edit_1",
                    "edited": {"filename": "IMG_0001_edit.jpg", "path": str(edit_p)},
                    "matched_raw_id": "raw_1",
                    "matched_raw_path": str(raw_p),
                    "matched_raw_filename": "IMG_0001.jpg",
                    "auto_status": "auto_matched",
                    "review_status": "confirmed",
                    "scores": {"confidence": 0.99},
                },
                {
                    "id": "edit_ref",
                    "edited": {"filename": "ref.jpg", "path": str(ref_p)},
                    "matched_raw_id": None,
                    "matched_raw_path": None,
                    "matched_raw_filename": None,
                    "auto_status": "reference_only",
                    "review_status": "reference_only",
                    "scores": {"confidence": 0.1},
                },
            ],
            "warnings": [],
        }
    )

    payload = fit_dataset(
        store,
        "fit_demo",
        profile="core13",
        steps=40,
        resolution=128,
        prior_weight=0.05,
        device="cpu",
    )
    assert payload["summary"]["fitted_count"] == 1
    assert payload["summary"]["reference_only_prior_count"] == 1
    loaded = load_fits(store, "fit_demo", profile="core13")
    assert loaded["summary"]["fitted_count"] == 1
    assert len(loaded["items"][0]["feature_68d"]) == 68
