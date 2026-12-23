"""Unified Golden Verification Gate (68D feature parity + 3 golden render samples).

Checks via Node.js reference implementations:
  1. Gate 1 (Input Features): 68D extractor JS <-> Python max_abs_err < 1e-4
     and exact heuristic_base match on all 3 golden samples (resized to 160x120).
  2. Gate 2 (Renderer Output): PyTorch renderer <-> JS reference renderer on 3 samples:
     - Tone (+HSL +Curve) pass: exact_js MAE < 0.5 / 255
     - Full pass (with clarity, sharp, vig): exact_js MAE < 1.0 / 255 (smooth < 1.5 / 255)
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from ..config import CONTRACTS_DIR, REFERENCE_JS_EXTRACTOR_PATH, REFERENCE_JS_HD_EXTRACTOR_PATH
from ..features.extractor import (
    FEATURE_HEIGHT,
    FEATURE_WIDTH,
    compute_heuristic_base,
    extract_features_from_rgb_u8,
)
from ..hd.features import compute_baseline_hd_policy, extract_hd_features_from_rgb_u8
from .aperture_torch import ApertureTorchRenderer

REFERENCE_JS_RENDERER_PATH = CONTRACTS_DIR / "reference_tone_renderer.js"


def generate_golden_samples(w: int = 256, h: int = 192) -> list[dict[str, Any]]:
    """Generate 3 deterministic synthetic golden test cases covering core13 & full40."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    nx = xx / max(1, w - 1)
    ny = yy / max(1, h - 1)
    rad = np.hypot((nx - 0.5) * 2.0, (ny - 0.5) * 2.0)

    # Sample 1: Warm portrait (skin tones, bright highlight corner, soft backdrop edges)
    s1 = np.zeros((h, w, 3), dtype=np.float64)
    face_mask = (np.hypot((nx - 0.5) / 0.22, (ny - 0.45) / 0.30) <= 1.0).astype(np.float64)
    s1[:, :, 0] = 48.0 + 135.0 * (1.0 - ny * 0.45) + 45.0 * face_mask
    s1[:, :, 1] = 42.0 + 105.0 * (1.0 - ny * 0.50) + 25.0 * face_mask
    s1[:, :, 2] = 55.0 + 75.0 * (1.0 - ny * 0.40) + 8.0 * face_mask
    # Add highlight window patch & dark hair/frame block for softProtectHighlights & sharp tests
    win = (nx > 0.72) & (ny < 0.38)
    s1[win, 0] = 248.0
    s1[win, 1] = 240.0
    s1[win, 2] = 226.0
    stripe = (((xx.astype(int) // 6) % 2) == 0) & (nx < 0.22)
    s1[stripe] = np.clip(s1[stripe] + 40.0, 0.0, 255.0)
    img1 = np.clip(np.floor(s1 + 0.5), 0, 255).astype(np.uint8)

    # Sample 2: Cool high-key cinematic (bright sky, deep shadow silhouette, crisp geometric edges)
    s2 = np.zeros((h, w, 3), dtype=np.float64)
    s2[:, :, 0] = 165.0 + 75.0 * (1.0 - ny)
    s2[:, :, 1] = 185.0 + 60.0 * (1.0 - ny)
    s2[:, :, 2] = 215.0 + 38.0 * (1.0 - ny)
    bldg = (ny > 0.58) & (((xx.astype(int) // 24) % 2) == 0)
    s2[bldg] = np.array([28.0, 34.0, 48.0])
    bldg2 = (ny > 0.68) & (((xx.astype(int) // 24) % 2) == 1)
    s2[bldg2] = np.array([45.0, 52.0, 68.0])
    img2 = np.clip(np.floor(s2 + 0.5), 0, 255).astype(np.uint8)

    # Sample 3: Multi-hue landscape for full40 HSL & parametric curve parity
    hue_r = (0.5 + 0.48 * np.sin(nx * 2.0 * math.pi)) * 235.0 + 10.0
    hue_g = (0.5 + 0.48 * np.sin(nx * 2.0 * math.pi + 2.094)) * 235.0 + 10.0
    hue_b = (0.5 + 0.48 * np.sin(ny * 2.0 * math.pi + 4.188)) * 235.0 + 10.0
    band_mix = np.clip(1.0 - 0.35 * rad, 0.45, 1.0)
    s3 = np.stack([hue_r * band_mix, hue_g * band_mix, hue_b * band_mix], axis=-1)
    # Add fine checkerboard strip to exercise clarity & sharpness
    chk = ((((xx.astype(int) // 5) + (yy.astype(int) // 5)) % 2) == 0) & (ny > 0.72)
    s3[chk] = np.clip(s3[chk] * 0.6 + 90.0, 0.0, 255.0)
    img3 = np.clip(np.floor(s3 + 0.5), 0, 255).astype(np.uint8)

    return [
        {
            "name": "golden_01_warm_portrait",
            "profile": "core13",
            "image_u8": img1,
            "sliders": {
                "exp": 16,
                "con": 12,
                "high": -28,
                "shad": 24,
                "white": 8,
                "black": -6,
                "temp": 18,
                "tint": 6,
                "vib": 22,
                "sat": 5,
                "clarity": 18,
                "sharp": 25,
                "vig": -28,
            },
        },
        {
            "name": "golden_02_cool_cinematic",
            "profile": "core13",
            "image_u8": img2,
            "sliders": {
                "exp": -10,
                "con": 18,
                "high": -18,
                "shad": -16,
                "white": 14,
                "black": 12,
                "temp": -22,
                "tint": -8,
                "vib": -12,
                "sat": -15,
                "clarity": -20,
                "sharp": 30,
                "vig": 24,
            },
        },
        {
            "name": "golden_03_full40_hsl_curve",
            "profile": "full40",
            "image_u8": img3,
            "sliders": {
                "exp": 8,
                "con": 10,
                "high": -20,
                "shad": 18,
                "white": 6,
                "black": -4,
                "temp": 10,
                "tint": 4,
                "vib": 16,
                "sat": -8,
                "clarity": 14,
                "sharp": 20,
                "vig": -18,
                "hsl_h_red": 18,
                "hsl_h_orange": -12,
                "hsl_h_yellow": 14,
                "hsl_h_green": -28,
                "hsl_h_aqua": 20,
                "hsl_h_blue": -16,
                "hsl_h_purple": 22,
                "hsl_h_magenta": -10,
                "hsl_s_red": 25,
                "hsl_s_orange": 15,
                "hsl_s_yellow": -20,
                "hsl_s_green": -30,
                "hsl_s_aqua": 22,
                "hsl_s_blue": 18,
                "hsl_s_purple": -12,
                "hsl_s_magenta": 14,
                "hsl_l_red": 10,
                "hsl_l_orange": 16,
                "hsl_l_yellow": -10,
                "hsl_l_green": -18,
                "hsl_l_aqua": 8,
                "hsl_l_blue": -14,
                "hsl_l_purple": 12,
                "hsl_l_magenta": -6,
                "curve_hl": -22,
                "curve_lt": 16,
                "curve_dk": 20,
            },
        },
    ]


def _compute_psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.9
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def _generate_hd_multipatch_sample(w: int = 768, h: int = 512) -> dict[str, Any]:
    """Generate a deterministic 768x512 synthetic portrait to exercise multi-patch HD diagnostics."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    nx = xx / max(1, w - 1)
    ny = yy / max(1, h - 1)
    rng = np.random.default_rng(2026)

    arr = np.zeros((h, w, 3), dtype=np.float64)
    # Dark concert-like backdrop with subtle gradient
    arr[:, :, 0] = 22.0 + 35.0 * (1.0 - ny)
    arr[:, :, 1] = 26.0 + 30.0 * (1.0 - ny)
    arr[:, :, 2] = 44.0 + 48.0 * ny
    # Warm skin ellipse centered inside faceBox [260, 110, 500, 350]
    face = np.hypot((xx - 380.0) / 96.0, (yy - 230.0) / 112.0) <= 1.0
    arr[face, 0] = 196.0
    arr[face, 1] = 152.0
    arr[face, 2] = 128.0
    # Add deterministic sensor noise (high-ISO) and sharp edge detail
    arr += rng.normal(0.0, 5.5, size=(h, w, 3))
    stripe = (((xx.astype(int) // 8) % 2) == 0) & (nx > 0.72) & (ny > 0.25) & (ny < 0.75)
    arr[stripe] += 42.0
    img = np.clip(np.floor(arr + 0.5), 0, 255).astype(np.uint8)
    return {
        "name": "golden_hd_multipatch_768x512",
        "image_u8": img,
        "iso": 3200,
        "face_box": [260, 110, 500, 350],
    }


def run_golden_verification(
    feature_err_limit: float = 1e-4,
    tone_mae_limit: float = 0.5,
    full_mae_limit: float = 1.0,
    smooth_full_mae_limit: float = 1.5,
    hd_feature_err_limit: float = 1e-4,
) -> dict[str, Any]:
    """Run unified Gate 1 (68D features), Gate 2 (3-sample renderer), and Gate 3 (36D HD diagnostics)."""
    node = shutil.which("node")
    if not node:
        raise RuntimeError("Node.js is required for JS <-> Python golden verification.")

    samples = generate_golden_samples()
    hd_mp = _generate_hd_multipatch_sample()
    feature_results: list[dict[str, Any]] = []
    renderer_results: list[dict[str, Any]] = []
    hd_feature_results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        js_specs: list[dict[str, Any]] = []
        for s in samples:
            img_u8 = s["image_u8"]
            h, w, _ = img_u8.shape
            rgba = np.empty((h, w, 4), dtype=np.uint8)
            rgba[:, :, :3] = img_u8
            rgba[:, :, 3] = 255

            # 160x120 resized buffer for Gate 1 feature parity
            feat_img = np.asarray(
                Image.fromarray(img_u8, mode="RGB").resize(
                    (FEATURE_WIDTH, FEATURE_HEIGHT), Image.Resampling.BILINEAR
                ),
                dtype=np.uint8,
            )
            feat_rgba = np.empty((FEATURE_HEIGHT, FEATURE_WIDTH, 4), dtype=np.uint8)
            feat_rgba[:, :, :3] = feat_img
            feat_rgba[:, :, 3] = 255

            in_path = tmp_dir / f"{s['name']}_full.rgba"
            feat_path = tmp_dir / f"{s['name']}_160x120.rgba"
            tone_out = tmp_dir / f"{s['name']}_tone.rgba"
            full_out = tmp_dir / f"{s['name']}_detail.rgba"
            in_path.write_bytes(rgba.tobytes())
            feat_path.write_bytes(feat_rgba.tobytes())

            js_specs.append(
                {
                    "name": s["name"],
                    "w": w,
                    "h": h,
                    "in_path": str(in_path),
                    "feat_path": str(feat_path),
                    "tone_out": str(tone_out),
                    "full_out": str(full_out),
                    "sliders": s["sliders"],
                }
            )
            s["_feat_rgb"] = feat_img
            s["_tone_out"] = tone_out
            s["_full_out"] = full_out

        # Gate 3 multi-patch RGBA sample
        mp_u8 = hd_mp["image_u8"]
        mh, mw, _ = mp_u8.shape
        mp_rgba = np.empty((mh, mw, 4), dtype=np.uint8)
        mp_rgba[:, :, :3] = mp_u8
        mp_rgba[:, :, 3] = 255
        mp_path = tmp_dir / f"{hd_mp['name']}.rgba"
        mp_path.write_bytes(mp_rgba.tobytes())

        hd_js_specs = [
            {
                "name": s["name"],
                "w": int(s["image_u8"].shape[1]),
                "h": int(s["image_u8"].shape[0]),
                "in_path": str(tmp_dir / f"{s['name']}_full.rgba"),
                "iso": 0,
                "faceBox": None,
            }
            for s in samples
        ] + [
            {
                "name": hd_mp["name"],
                "w": mw,
                "h": mh,
                "in_path": str(mp_path),
                "iso": hd_mp["iso"],
                "faceBox": hd_mp["face_box"],
            }
        ]

        driver = f"""
const fs = require('fs');
const feat = require({json.dumps(str(REFERENCE_JS_EXTRACTOR_PATH))});
const rend = require({json.dumps(str(REFERENCE_JS_RENDERER_PATH))});
const hdFeat = require({json.dumps(str(REFERENCE_JS_HD_EXTRACTOR_PATH))});
const specs = {json.dumps(js_specs)};
const hdSpecs = {json.dumps(hd_js_specs)};
const summary = {{ styles: {{}}, hd: {{}} }};
for (const sp of specs) {{
  const fBuf = fs.readFileSync(sp.feat_path);
  const fRgba = new Uint8Array(fBuf.buffer, fBuf.byteOffset, fBuf.byteLength);
  const features = Array.from(feat.extractFeaturesFromRGBA(fRgba, {FEATURE_WIDTH}, {FEATURE_HEIGHT}));
  const heuristic = feat.computeHeuristicBase(fRgba, {FEATURE_WIDTH}, {FEATURE_HEIGHT});

  const iBuf = fs.readFileSync(sp.in_path);
  const iRgba = new Uint8Array(iBuf.buffer, iBuf.byteOffset, iBuf.byteLength);
  const toneRgba = rend.renderFull(iRgba, sp.w, sp.h, sp.sliders, false);
  const fullRgba = rend.renderFull(iRgba, sp.w, sp.h, sp.sliders, true);
  fs.writeFileSync(sp.tone_out, Buffer.from(toneRgba.buffer, toneRgba.byteOffset, toneRgba.byteLength));
  fs.writeFileSync(sp.full_out, Buffer.from(fullRgba.buffer, fullRgba.byteOffset, fullRgba.byteLength));
  summary.styles[sp.name] = {{ features, heuristic }};
}}
for (const hs of hdSpecs) {{
  const hBuf = fs.readFileSync(hs.in_path);
  const hRgba = new Uint8Array(hBuf.buffer, hBuf.byteOffset, hBuf.byteLength);
  const opts = {{ iso: hs.iso, faceBox: hs.faceBox }};
  const hdFeatures = Array.from(hdFeat.extractHdFeaturesFromRGBA(hRgba, hs.w, hs.h, opts));
  const hdBaseline = hdFeat.computeBaselineHdPolicy(hRgba, hs.w, hs.h, opts);
  summary.hd[hs.name] = {{ hdFeatures, hdBaseline }};
}}
process.stdout.write(JSON.stringify(summary));
"""
        proc = subprocess.run([node, "-e", driver], capture_output=True, text=True, check=True)
        raw_out = json.loads(proc.stdout)
        js_summary = raw_out["styles"]
        js_hd = raw_out["hd"]

        renderers = {
            "core13": ApertureTorchRenderer(profile="core13"),
            "full40": ApertureTorchRenderer(profile="full40"),
        }

        for s in samples:
            name = s["name"]
            profile = s["profile"]
            img_u8 = s["image_u8"]
            h, w, _ = img_u8.shape

            # Gate 1: 68D feature parity
            py_feat = extract_features_from_rgb_u8(s["_feat_rgb"])
            js_feat = np.asarray(js_summary[name]["features"], dtype=np.float32)
            feat_err = float(np.max(np.abs(py_feat - js_feat)))
            py_base = compute_heuristic_base(s["_feat_rgb"])
            js_base = js_summary[name]["heuristic"]
            base_match = py_base == js_base
            feature_results.append(
                {
                    "name": name,
                    "max_abs_err": feat_err,
                    "heuristic_base_match": base_match,
                    "passed": bool(feat_err < feature_err_limit and base_match),
                }
            )

            # Gate 2: Renderer parity
            js_tone = np.frombuffer(s["_tone_out"].read_bytes(), dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
            js_full = np.frombuffer(s["_full_out"].read_bytes(), dtype=np.uint8).reshape(h, w, 4)[:, :, :3]

            x = torch.from_numpy(img_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
            rend = renderers[profile]
            with torch.no_grad():
                py_tone_t = rend(x, s["sliders"], exact_js=True, include_detail=False)
                py_full_t = rend(x, s["sliders"], exact_js=True, include_detail=True)
                py_smooth_t = rend(x, s["sliders"], exact_js=False, include_detail=True)

            def _to_u8(t: torch.Tensor) -> np.ndarray:
                arr = t.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0
                return np.clip(np.floor(arr + 0.5), 0, 255).astype(np.uint8)

            py_tone = _to_u8(py_tone_t)
            py_full = _to_u8(py_full_t)
            py_smooth = _to_u8(py_smooth_t)

            tone_mae = float(np.mean(np.abs(py_tone.astype(np.float64) - js_tone.astype(np.float64))))
            full_mae = float(np.mean(np.abs(py_full.astype(np.float64) - js_full.astype(np.float64))))
            smooth_mae = float(np.mean(np.abs(py_smooth.astype(np.float64) - js_full.astype(np.float64))))

            renderer_results.append(
                {
                    "name": name,
                    "profile": profile,
                    "tone_mae_u8": round(tone_mae, 4),
                    "tone_psnr_db": round(_compute_psnr_u8(py_tone, js_tone), 2),
                    "tone_max_u8": int(np.max(np.abs(py_tone.astype(np.int32) - js_tone.astype(np.int32)))),
                    "full_mae_u8": round(full_mae, 4),
                    "full_psnr_db": round(_compute_psnr_u8(py_full, js_full), 2),
                    "full_max_u8": int(np.max(np.abs(py_full.astype(np.int32) - js_full.astype(np.int32)))),
                    "smooth_full_mae_u8": round(smooth_mae, 4),
                    "passed": bool(
                        tone_mae < tone_mae_limit
                        and full_mae < full_mae_limit
                        and smooth_mae < smooth_full_mae_limit
                    ),
                }
            )

        # Gate 3: 36D HD Diagnostics feature parity + exact baseline policy match
        hd_cases = [
            {"name": s["name"], "image_u8": s["image_u8"], "iso": 0, "face_box": None}
            for s in samples
        ] + [hd_mp]
        for hc in hd_cases:
            hname = hc["name"]
            py_hdf = extract_hd_features_from_rgb_u8(
                hc["image_u8"], iso=hc["iso"], face_box=hc["face_box"]
            )
            js_hdf = np.asarray(js_hd[hname]["hdFeatures"], dtype=np.float32)
            hd_err = float(np.max(np.abs(py_hdf - js_hdf)))
            py_pol = compute_baseline_hd_policy(
                hc["image_u8"], profile=None, iso=hc["iso"], face_box=hc["face_box"]
            )
            js_pol = {k: float(v) for k, v in js_hd[hname]["hdBaseline"].items()}
            pol_match = py_pol == js_pol
            hd_feature_results.append(
                {
                    "name": hname,
                    "max_abs_err": hd_err,
                    "baseline_policy_match": pol_match,
                    "passed": bool(hd_err < hd_feature_err_limit and pol_match),
                }
            )

    max_feature_err = max(r["max_abs_err"] for r in feature_results)
    max_hd_feature_err = max(r["max_abs_err"] for r in hd_feature_results)
    max_tone_mae = max(r["tone_mae_u8"] for r in renderer_results)
    max_full_mae = max(r["full_mae_u8"] for r in renderer_results)
    max_smooth_mae = max(r["smooth_full_mae_u8"] for r in renderer_results)
    passed = (
        all(r["passed"] for r in feature_results)
        and all(r["passed"] for r in renderer_results)
        and all(r["passed"] for r in hd_feature_results)
    )

    return {
        "passed": passed,
        "limits": {
            "feature_max_abs_err": feature_err_limit,
            "tone_mae_u8": tone_mae_limit,
            "full_mae_u8": full_mae_limit,
            "smooth_full_mae_u8": smooth_full_mae_limit,
            "hd_feature_max_abs_err": hd_feature_err_limit,
        },
        "max_feature_err": max_feature_err,
        "max_hd_feature_err": max_hd_feature_err,
        "max_tone_mae_u8": max_tone_mae,
        "max_full_mae_u8": max_full_mae,
        "max_smooth_full_mae_u8": max_smooth_mae,
        "feature_parity": feature_results,
        "renderer_parity": renderer_results,
        "hd_feature_parity": hd_feature_results,
    }
