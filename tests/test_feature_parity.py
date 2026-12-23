"""JS <-> Python numerical parity tests for the 68D feature extractor & heuristic base."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from aperture_style_lab.config import REFERENCE_JS_EXTRACTOR_PATH, load_contract
from aperture_style_lab.features.extractor import (
    FEATURE_DIM,
    compute_heuristic_base,
    extract_features_from_rgb_u8,
)


def _make_parity_images(w: int = 160, h: int = 120) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    nx = xx / (w - 1)
    ny = yy / (h - 1)

    # 1. Dark shadow image
    dark = np.clip(np.stack([nx * 35, ny * 30, (nx + ny) * 18], axis=-1), 0, 255).astype(np.uint8)

    # 2. Bright highlight image
    bright = np.clip(np.stack([220 + nx * 35, 210 + ny * 45, 200 + nx * 50], axis=-1), 0, 255).astype(np.uint8)

    # 3. Skin-toned portrait gradient + warm center / cool edge
    skin = np.zeros((h, w, 3), dtype=np.uint8)
    skin[:, :, 0] = np.clip(185 + 35 * (1 - np.hypot(nx - 0.5, ny - 0.5)), 0, 255).astype(np.uint8)
    skin[:, :, 1] = np.clip(135 + 25 * (1 - np.hypot(nx - 0.5, ny - 0.5)), 0, 255).astype(np.uint8)
    skin[:, :, 2] = np.clip(105 + 15 * ny, 0, 255).astype(np.uint8)

    # 4. Multi-hue colorful landscape
    hue_r = (0.5 + 0.5 * np.sin(nx * 6.28318)) * 255
    hue_g = (0.5 + 0.5 * np.sin(nx * 6.28318 + 2.094)) * 255
    hue_b = (0.5 + 0.5 * np.sin(ny * 6.28318 + 4.188)) * 255
    colorful = np.clip(np.stack([hue_r, hue_g, hue_b], axis=-1), 0, 255).astype(np.uint8)

    # 5. High-contrast edge/vignette + texture noise
    dist = np.hypot((xx + 0.5 - w * 0.5) / (w * 0.5), (yy + 0.5 - h * 0.5) / (h * 0.5))
    vig = np.clip(1.15 - 0.55 * dist, 0.25, 1.0)
    checker = (((xx.astype(int) // 8) + (yy.astype(int) // 8)) % 2) * 160 + 40
    noise = rng.integers(-20, 21, size=(h, w))
    edge_img = np.clip((checker + noise) * vig, 0, 255).astype(np.uint8)
    edges_rgb = np.stack([edge_img, np.clip(edge_img * 0.96, 0, 255).astype(np.uint8), np.clip(edge_img * 1.04, 0, 255).astype(np.uint8)], axis=-1)

    return {
        "dark": dark,
        "bright": bright,
        "skin": skin,
        "colorful": colorful,
        "edges": edges_rgb,
    }


def _run_js_extractor(images: dict[str, np.ndarray], tmp_path: Path) -> dict[str, dict]:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js not available for JS parity verification")

    payload = {}
    for name, rgb in images.items():
        h, w, _ = rgb.shape
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[:, :, :3] = rgb
        rgba[:, :, 3] = 255
        bin_path = tmp_path / f"{name}.rgba"
        bin_path.write_bytes(rgba.tobytes())
        payload[name] = {"path": str(bin_path), "w": w, "h": h}

    driver = f"""
const fs = require('fs');
const ext = require({json.dumps(str(REFERENCE_JS_EXTRACTOR_PATH))});
const specs = {json.dumps(payload)};
const out = {{}};
for (const [name, spec] of Object.entries(specs)) {{
  const buf = fs.readFileSync(spec.path);
  const rgba = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  out[name] = {{
    features: Array.from(ext.extractFeaturesFromRGBA(rgba, spec.w, spec.h)),
    heuristic: ext.computeHeuristicBase(rgba, spec.w, spec.h),
  }};
}}
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run([node, "-e", driver], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def test_contract_feature_dim_matches() -> None:
    contract = load_contract()
    assert contract["feature_spec"]["dim"] == FEATURE_DIM
    assert len(contract["feature_spec"]["feature_names"]) == FEATURE_DIM
    assert len(contract["profiles"]["core13"]) == 13
    assert len(contract["profiles"]["full40"]) == 40
    assert contract["slider_specs"]["sharp"]["min"] == 0
    assert contract["slider_specs"]["sharp"]["max"] == 100
    assert contract["vig_sign_convention"] == "negative_darkens_positive_brightens"


def test_js_python_68d_feature_and_heuristic_parity(tmp_path: Path) -> None:
    images = _make_parity_images()
    js_results = _run_js_extractor(images, tmp_path)

    for name, rgb in images.items():
        py_feat = extract_features_from_rgb_u8(rgb)
        js_feat = np.asarray(js_results[name]["features"], dtype=np.float32)

        assert py_feat.shape == (FEATURE_DIM,)
        assert js_feat.shape == (FEATURE_DIM,)
        assert np.all(np.isfinite(py_feat)), f"Non-finite python feature for {name}"
        assert np.all(np.isfinite(js_feat)), f"Non-finite JS feature for {name}"

        max_err = float(np.max(np.abs(py_feat - js_feat)))
        assert max_err < 1e-4, f"Feature parity exceeded 1e-4 on {name}: max_err={max_err}"

        py_base = compute_heuristic_base(rgb)
        js_base = js_results[name]["heuristic"]
        assert py_base == js_base, f"Heuristic base mismatch on {name}: py={py_base} js={js_base}"
