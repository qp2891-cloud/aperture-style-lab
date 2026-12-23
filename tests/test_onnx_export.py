"""Tests for Step 3 Residual MLP training, <100KB ONNX export, and DPO preference tuning."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from aperture_style_lab.config import get_profile_keys
from aperture_style_lab.dataset.store import DatasetStore
from aperture_style_lab.features.extractor import extract_features_from_pil
from aperture_style_lab.io.manifest import TrainingStats, validate_style_manifest
from aperture_style_lab.renderer.aperture_torch import ApertureTorchRenderer
from aperture_style_lab.renderer.golden_verify import generate_golden_samples
from aperture_style_lab.training.export_onnx import (
    MAX_MODEL_SIZE_BYTES,
    export_style_package,
    list_exported_styles,
)
from aperture_style_lab.training.model import StylePredictorMLP, load_checkpoint
from aperture_style_lab.training.preference import (
    PreferenceFeedbackRecord,
    append_feedback,
    load_feedback,
    summarize_feedback,
    tune_model_with_preferences,
)
from aperture_style_lab.training.train import train_style_model


def _render_to_pil(img_u8: np.ndarray, sliders: dict[str, float], profile: str = "core13") -> Image.Image:
    x = torch.from_numpy(img_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    rend = ApertureTorchRenderer(profile=profile)
    with torch.no_grad():
        out = rend(x, sliders, exact_js=True, include_detail=True)
    out_u8 = np.clip(np.floor(out.squeeze(0).permute(1, 2, 0).numpy() * 255.0 + 0.5), 0, 255).astype(np.uint8)
    return Image.fromarray(out_u8, mode="RGB")


def test_onnx_export_core13_and_full40_under_100kb(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    for profile, expected_dim in (("core13", 13), ("full40", 40)):
        model = StylePredictorMLP(profile=profile, in_dim=68, hidden_dim=64)
        model.set_feature_stats(
            rng.uniform(0.0, 0.5, size=(68,)).astype(np.float32),
            rng.uniform(0.1, 0.5, size=(68,)).astype(np.float32),
        )
        info = export_style_package(
            model,
            f"test_{profile}",
            out_root=tmp_path / "exports",
            training_stats=TrainingStats(paired_count=10, val_slider_mae=2.5, val_render_psnr_db=34.2),
            opset=17,
            verify=True,
        )
        onnx_path = Path(info["onnx_path"])
        manifest_path = Path(info["manifest_path"])
        assert onnx_path.is_file()
        assert manifest_path.is_file()
        assert not list(onnx_path.parent.glob("*.data*"))
        assert info["size_bytes"] < MAX_MODEL_SIZE_BYTES
        assert info["ort_max_abs_err"] < 1e-4

        manifest = validate_style_manifest(json.loads(manifest_path.read_text(encoding="utf-8")))
        assert manifest.profile == profile
        assert manifest.input.shape == [1, 68]
        assert manifest.output.shape == [1, expected_dim]
        assert manifest.output.keys == get_profile_keys(profile)
        assert manifest.output.vig_sign_convention == "negative_darkens_positive_brightens"
        assert manifest.model.sha256 == info["sha256"]

    listed = list_exported_styles(tmp_path / "exports")
    assert {x["style_name"] for x in listed} == {"test_core13", "test_full40"}


def test_two_stage_train_and_dpo_preference_tuning(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    edit_dir = tmp_path / "edited"
    raw_dir.mkdir()
    edit_dir.mkdir()
    store = DatasetStore(base_dir=tmp_path / "workspace" / "datasets")
    exports_dir = tmp_path / "exports"

    samples = generate_golden_samples(w=128, h=96)
    target_sliders = {
        "exp": 12.0,
        "con": 10.0,
        "high": -18.0,
        "shad": 16.0,
        "white": 4.0,
        "black": -4.0,
        "temp": 18.0,
        "tint": 4.0,
        "vib": 12.0,
        "sat": 2.0,
        "clarity": 8.0,
        "sharp": 10.0,
        "vig": -20.0,
    }

    fit_items = []
    ds_items = []
    raw_files = []
    for i in range(6):
        img_u8 = samples[i % 3]["image_u8"].copy()
        # Slightly vary brightness per synthetic image so features are diverse
        scale = 0.85 + i * 0.06
        img_u8 = np.clip(img_u8.astype(np.float32) * scale, 0, 255).astype(np.uint8)
        raw_p = raw_dir / f"IMG_{i:04d}.jpg"
        edit_p = edit_dir / f"IMG_{i:04d}_edit.jpg"
        raw_pil = Image.fromarray(img_u8, mode="RGB")
        edit_pil = _render_to_pil(img_u8, target_sliders, profile="core13")
        raw_pil.save(raw_p, format="JPEG", quality=92)
        edit_pil.save(edit_p, format="JPEG", quality=92)
        feat = extract_features_from_pil(raw_pil).tolist()

        raw_files.append({"id": f"raw_{i}", "filename": raw_p.name, "path": str(raw_p)})
        ds_items.append(
            {
                "id": f"edit_{i}",
                "edited": {"filename": edit_p.name, "path": str(edit_p)},
                "matched_raw_id": f"raw_{i}",
                "matched_raw_path": str(raw_p),
                "matched_raw_filename": raw_p.name,
                "auto_status": "auto_matched",
                "review_status": "confirmed",
                "scores": {"confidence": 0.99},
            }
        )
        fit_items.append(
            {
                "item_id": f"edit_{i}",
                "raw_path": str(raw_p),
                "raw_filename": raw_p.name,
                "edited_path": str(edit_p),
                "edited_filename": edit_p.name,
                "alignment_mode": "aligned",
                "sliders": target_sliders,
                "feature_68d": feat,
                "metrics": {"psnr_db": 35.0, "mae_u8": 2.0},
            }
        )

    # Add 1 reference_only image to exercise Style Prior during Stage B
    ref_p = edit_dir / "ref.jpg"
    ref_img = Image.new("RGB", (128, 96), (190, 148, 118))
    ImageDraw.Draw(ref_img).rectangle([16, 16, 112, 80], fill=(220, 175, 138))
    ref_img.save(ref_p, format="JPEG", quality=92)
    ds_items.append(
        {
            "id": "edit_ref",
            "edited": {"filename": ref_p.name, "path": str(ref_p)},
            "matched_raw_id": None,
            "matched_raw_path": None,
            "matched_raw_filename": None,
            "auto_status": "reference_only",
            "review_status": "reference_only",
            "scores": {"confidence": 0.1},
        }
    )

    store.save(
        {
            "schema_version": "1.0.0",
            "name": "train_demo",
            "profile": "core13",
            "raw_dir": str(raw_dir),
            "edited_dir": str(edit_dir),
            "raw_files": raw_files,
            "items": ds_items,
            "warnings": [],
        }
    )
    fits_file = tmp_path / "workspace" / "datasets" / "train_demo" / "fits_core13.json"
    fits_file.write_text(json.dumps({"items": fit_items}), encoding="utf-8")

    # Stage A + Stage B training & ONNX export
    report = train_style_model(
        store,
        "train_demo",
        "warm_style",
        profile="core13",
        epochs=80,
        e2e_epochs=4,
        e2e_resolution=96,
        prior_weight=0.02,
        device="cpu",
        exports_dir=exports_dir,
        run_golden=False,
    )
    assert report["export"]["size_bytes"] < MAX_MODEL_SIZE_BYTES
    assert report["export"]["ort_max_abs_err"] < 1e-4
    assert report["metrics"]["val_slider_mae"] < 15.0

    # Append feedback_logs.jsonl strongly preferring warmer + brighter Candidate B
    cand_a = dict(target_sliders)
    cand_b = dict(target_sliders)
    cand_b["temp"] = 48.0
    cand_b["exp"] = 35.0
    for i in range(4):
        append_feedback(
            store,
            "train_demo",
            PreferenceFeedbackRecord(
                dataset_name="train_demo",
                style_name="warm_style",
                profile="core13",
                model_version="warm_style:r0",
                photo_id=f"raw_{i}",
                photo_path=raw_files[i]["path"],
                feature_68d=fit_items[i]["feature_68d"],
                candidate_a=cand_a,
                candidate_b=cand_b,
                winner="b",
            ),
        )

    recs = load_feedback(store, "train_demo", style_name="warm_style", profile="core13")
    summary = summarize_feedback(recs)
    assert summary["total"] == 4
    assert summary["b_wins"] == 4

    model_before, _ = load_checkpoint(report["checkpoint_path"], device="cpu")
    with torch.no_grad():
        x0 = torch.tensor([fit_items[0]["feature_68d"]], dtype=torch.float32)
        pred_before = model_before(x0).squeeze(0).numpy()

    dpo_res = tune_model_with_preferences(
        store,
        "train_demo",
        "warm_style",
        profile="core13",
        steps=50,
        lr=1e-3,
        beta=2.5,
        kl_weight=0.05,
        supervised_anchor_weight=0.02,
        device="cpu",
        exports_dir=exports_dir,
    )
    assert dpo_res["preference_rounds"] == 1
    assert dpo_res["export"]["size_bytes"] < MAX_MODEL_SIZE_BYTES
    assert dpo_res["mean_dist_to_winner_after"] < dpo_res["mean_dist_to_winner_before"], dpo_res

    model_after, meta_after = load_checkpoint(report["checkpoint_path"], device="cpu")
    assert meta_after["training_stats"]["preference_rounds"] == 1
    with torch.no_grad():
        pred_after = model_after(x0).squeeze(0).numpy()
    temp_idx = get_profile_keys("core13").index("temp")
    assert pred_before[temp_idx] < pred_after[temp_idx] < 70.0, (
        f"Expected DPO to push temp warmer without saturating: before={pred_before[temp_idx]}, after={pred_after[temp_idx]}"
    )
