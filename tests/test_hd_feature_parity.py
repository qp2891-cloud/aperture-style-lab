"""Tests for Track 2-A 36D HD feature JS <-> Python parity and baseline policy safety rails."""

from __future__ import annotations

import numpy as np

from aperture_style_lab.hd.features import (
    HD_FEATURE_DIM,
    analyze_image_rgb_u8,
    apply_hd_safety_rails,
    compute_baseline_hd_policy,
    extract_hd_features_from_rgb_u8,
)
from aperture_style_lab.renderer.golden_verify import run_golden_verification


def test_golden_verification_includes_gate3_hd_feature_parity() -> None:
    report = run_golden_verification()
    assert report["passed"] is True, report
    assert "hd_feature_parity" in report
    assert len(report["hd_feature_parity"]) == 4  # 3 golden + 1 768x512 multi-patch
    for row in report["hd_feature_parity"]:
        assert row["passed"] is True, row
        assert row["max_abs_err"] < 1e-4
        assert row["baseline_policy_match"] is True


def test_hd_feature_shape_and_safety_rails() -> None:
    rng = np.random.default_rng(7)
    img = np.clip(rng.normal(128.0, 28.0, size=(320, 420, 3)), 0, 255).astype(np.uint8)
    vec = extract_hd_features_from_rgb_u8(img, iso=6400, face_box=[120, 60, 260, 220])
    assert vec.shape == (HD_FEATURE_DIM,)
    assert vec.dtype == np.float32
    assert np.all(np.isfinite(vec))
    assert vec[27] == 1.0  # has_face_flag
    assert vec[31] == 1.0  # has_iso_flag

    diag = analyze_image_rgb_u8(img, iso=6400, face_box=[120, 60, 260, 220])
    base9 = compute_baseline_hd_policy(diag, profile="hd_core9")
    base15 = compute_baseline_hd_policy(diag, profile="hd_full15")
    assert len(base9) == 9
    assert len(base15) == 15

    # P0-1 safety rail caps aggressive hdStrength on noisy >=400px image
    clamped = apply_hd_safety_rails({"hdStrength": 95.0, "sharp": 90.0, "clarity": 80.0}, diag)
    assert clamped["hdStrength"] <= 35.0
