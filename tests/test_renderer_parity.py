"""Tests for ApertureTorchRenderer parity, gradients, and vig sign convention."""

from __future__ import annotations

import torch

from aperture_style_lab.config import get_profile_keys
from aperture_style_lab.renderer.aperture_torch import ApertureTorchRenderer
from aperture_style_lab.renderer.golden_verify import generate_golden_samples, run_golden_verification


def test_unified_golden_verification_passes() -> None:
    report = run_golden_verification()
    assert report["passed"] is True, f"Golden verification failed: {report}"
    assert report["max_feature_err"] < 1e-4
    assert report["max_tone_mae_u8"] < 0.5
    assert report["max_full_mae_u8"] < 1.0
    assert report["max_smooth_full_mae_u8"] < 1.5
    assert len(report["feature_parity"]) == 3
    assert len(report["renderer_parity"]) == 3
    assert all(r["heuristic_base_match"] for r in report["feature_parity"])


def test_gradients_finite_for_all_core13_and_full40_params() -> None:
    # Use sample 3 (colorful multi-hue + checkerboard edge strip) so all 40 params see signal
    img_u8 = generate_golden_samples(w=96, h=72)[2]["image_u8"]
    x = torch.from_numpy(img_u8.astype("float32") / 255.0).permute(2, 0, 1).unsqueeze(0)
    target = (x * 0.85 + 0.10).clamp(0.0, 1.0)

    for profile in ("core13", "full40"):
        keys = get_profile_keys(profile)
        renderer = ApertureTorchRenderer(profile=profile)
        # Non-zero starting point inside bounds so sharp > 0 and all tone/HSL/curve branches activate
        init = torch.full((1, len(keys)), 10.0, dtype=torch.float32, requires_grad=True)
        pred = renderer(x, init, exact_js=False, include_detail=True)
        loss = torch.nn.functional.l1_loss(pred, target)
        loss.backward()

        assert init.grad is not None
        assert torch.all(torch.isfinite(init.grad)), f"Non-finite gradient in {profile}: {init.grad}"
        assert float(init.grad.abs().sum().item()) > 0.0

        # Also check zero initialization produces zero NaNs
        z0 = torch.zeros((1, len(keys)), dtype=torch.float32, requires_grad=True)
        loss0 = torch.nn.functional.l1_loss(renderer(x, z0, exact_js=False, include_detail=True), target)
        loss0.backward()
        assert z0.grad is not None
        assert torch.all(torch.isfinite(z0.grad)), f"NaN gradient at zero init in {profile}: {z0.grad}"


def test_vignette_sign_convention() -> None:
    """vig < 0 must darken corners; vig > 0 must brighten corners."""
    x = torch.full((1, 3, 80, 100), 0.5, dtype=torch.float32)
    rend = ApertureTorchRenderer(profile="core13")
    with torch.no_grad():
        dark = rend(x, {"vig": -50.0}, exact_js=True, include_detail=True)
        bright = rend(x, {"vig": 50.0}, exact_js=True, include_detail=True)

    center_d = float(dark[0, :, 40, 50].mean().item())
    corner_d = float(dark[0, :, 0, 0].mean().item())
    center_b = float(bright[0, :, 40, 50].mean().item())
    corner_b = float(bright[0, :, 0, 0].mean().item())

    assert corner_d < center_d - 0.15, f"Expected vig=-50 to darken corners (center={center_d}, corner={corner_d})"
    assert corner_b > center_b + 0.10, f"Expected vig=+50 to brighten corners (center={center_b}, corner={corner_b})"
