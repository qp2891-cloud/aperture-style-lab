"""Tests for Track 2-A HD Policy MLP training, <100KB ONNX export, preview, and Cauchy DPO."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aperture_style_lab.dataset.matcher import match_folders
from aperture_style_lab.dataset.store import DatasetStore
from aperture_style_lab.hd.policy_export import list_exported_hd_policies, validate_hd_policy_manifest
from aperture_style_lab.hd.policy_model import load_hd_policy_checkpoint
from aperture_style_lab.hd.policy_train import (
    HdPreferenceFeedbackRecord,
    append_hd_feedback,
    generate_hd_ab_candidates,
    hd_policy_checkpoint_path,
    render_hd_policy_preview_u8,
    train_hd_policy_model,
    tune_hd_policy_with_preferences,
)


def _make_synthetic_dataset(tmp_path: Path) -> tuple[DatasetStore, str]:
    raw_dir = tmp_path / "raw"
    ed_dir = tmp_path / "edited"
    raw_dir.mkdir()
    ed_dir.mkdir()
    rng = np.random.default_rng(123)
    for i in range(4):
        yy, xx = np.mgrid[0:256, 0:256]
        base = np.stack(
            [
                np.clip(80 + xx * 0.45 + 30 * (i % 2), 0, 255),
                np.clip(70 + yy * 0.42, 0, 255),
                np.clip(90 + (xx + yy) * 0.2, 0, 255),
            ],
            axis=-1,
        ).astype(np.float32)
        noisy = np.clip(base + rng.normal(0, 8.0 + i * 2.0, size=base.shape), 0, 255).astype(np.uint8)
        clean = np.clip(base, 0, 255).astype(np.uint8)
        Image.fromarray(noisy, mode="RGB").save(raw_dir / f"IMG_{i:04d}.jpg", quality=92)
        Image.fromarray(clean, mode="RGB").save(ed_dir / f"IMG_{i:04d}_edit.jpg", quality=96)
    # Extra reference-only photo
    ref_arr = np.clip(rng.normal(130, 12, size=(256, 256, 3)), 0, 255).astype(np.uint8)
    Image.fromarray(ref_arr, mode="RGB").save(ed_dir / "REF_001.jpg", quality=95)

    store = DatasetStore(base_dir=tmp_path / "datasets")
    ds = match_folders(raw_dir, ed_dir, dataset_name="hd_pol_ds")
    for it in ds["items"]:
        if it.get("matched_raw_id"):
            it["review_status"] = "confirmed"
    store.save(ds)
    return store, ds["name"]


@pytest.mark.parametrize("profile", ["hd_core9", "hd_full15"])
def test_hd_policy_train_export_and_dpo(tmp_path: Path, profile: str) -> None:
    store, ds_name = _make_synthetic_dataset(tmp_path)
    exports_dir = tmp_path / "exports"
    pol_name = f"pol_{profile}"

    rep = train_hd_policy_model(
        store,
        ds_name,
        pol_name,
        profile=profile,
        epochs=20,
        hidden_dim=64,
        device="cpu",
        exports_dir=exports_dir,
    )
    assert rep["export"]["size_bytes"] < 102_400
    assert rep["export"]["ort_max_abs_err"] < 1e-4
    manifest = validate_hd_policy_manifest(rep["manifest"])
    assert manifest.profile == profile
    assert manifest.output.shape == [1, 9 if profile == "hd_core9" else 15]
    assert len(list_exported_hd_policies(exports_dir)) == 1

    # A/B candidate generation + preview + Cauchy DPO improvement without saturation
    import torch
    from aperture_style_lab.hd.policy_model import params_tensor_to_dict

    ckpt = hd_policy_checkpoint_path(store, ds_name, pol_name)
    model, _ = load_hd_policy_checkpoint(ckpt, device="cpu")
    smoke_feat = [0.4] * 36
    smoke_a, smoke_b, label = generate_hd_ab_candidates(model, smoke_feat, seed=0)
    assert label
    dummy_rgb = np.full((64, 64, 3), 140, dtype=np.uint8)
    prev = render_hd_policy_preview_u8(dummy_rgb, smoke_b)
    assert prev.shape == dummy_rgb.shape and prev.dtype == np.uint8

    # Log 4 consistent preference records over distinct feature vectors (prefer crisper eye/hair + skinHlf)
    feats = [[0.25 + 0.1 * i] * 36 for i in range(4)]
    with torch.no_grad():
        pre_eye = float(params_tensor_to_dict(model(torch.tensor([feats[0]], dtype=torch.float32)), profile=profile)["eye"])
    for i, feat in enumerate(feats):
        with torch.no_grad():
            cand_a = params_tensor_to_dict(model(torch.tensor([feat], dtype=torch.float32)), profile=profile, round_values=True)
        cand_b = dict(cand_a)
        cand_b["eye"] = min(100.0, round(cand_a["eye"] + 14.0, 2))
        cand_b["hair"] = min(100.0, round(cand_a["hair"] + 14.0, 2))
        cand_b["skinHlf"] = min(100.0, round(cand_a["skinHlf"] + 12.0, 2))
        rec = HdPreferenceFeedbackRecord(
            dataset_name=ds_name,
            policy_name=pol_name,
            profile=profile,  # type: ignore[arg-type]
            photo_id=f"p{i}",
            photo_path="dummy.jpg",
            feature_36d=feat,
            candidate_a=cand_a,
            candidate_b=cand_b,
            winner="b",
        )
        append_hd_feedback(store, ds_name, rec)

    dpo = tune_hd_policy_with_preferences(
        store,
        ds_name,
        pol_name,
        profile=profile,
        steps=45,
        lr=1e-3,
        device="cpu",
        exports_dir=exports_dir,
    )
    assert dpo["preference_rounds"] == 1
    assert dpo["mean_dist_to_winner_after"] < dpo["mean_dist_to_winner_before"]
    assert dpo["win_acc_after"] >= dpo["win_acc_before"]
    assert dpo["ort_max_abs_err"] < 1e-4

    tuned_model, _ = load_hd_policy_checkpoint(ckpt, device="cpu")
    with torch.no_grad():
        post_eye = float(params_tensor_to_dict(tuned_model(torch.tensor([feats[0]], dtype=torch.float32)), profile=profile)["eye"])
    assert pre_eye < post_eye < 98.0
