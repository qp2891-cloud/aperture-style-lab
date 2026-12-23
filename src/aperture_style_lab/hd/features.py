"""Exact Python mirror of contracts/reference_hd_feature_extractor.js (36D aw_hd_diag_v1).

Follows aperture-world-portrait-hd/engine/diagnostics.js multi-patch 1:1 analysis,
JS Math.floor(x + 0.5) rounding, sorted percentile indexing, and P0-1/P0-4/P0-6 safety rails.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image

from ..config import DEFAULT_HD_PROFILE, get_hd_profile_keys, load_hd_contract

HD_FEATURE_DIM = 36


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _js_round(v: float) -> int:
    return int(math.floor(v + 0.5))


def _pct_sorted(values: np.ndarray, q: float) -> float:
    if values.size == 0:
        return 0.0
    s = np.sort(values)
    idx = min(int(s.size) - 1, int(math.floor(s.size * q)))
    return float(s[idx])


def _analyze_patch_rgb_u8(
    rgb_u8: np.ndarray,
    *,
    raw_w: int,
    raw_h: int,
    iso: float = 0.0,
    face_box: Optional[Sequence[float]] = None,
) -> dict[str, Any]:
    h, w, _ = rgb_u8.shape
    n = w * h
    iso_val = max(0.0, float(iso or 0.0))

    has_face = face_box is not None and len(face_box) == 4
    face_w_px = max(0.0, float(face_box[2]) - float(face_box[0])) if has_face else 0.0
    face_h_px = max(0.0, float(face_box[3]) - float(face_box[1])) if has_face else 0.0

    r = rgb_u8[:, :, 0].astype(np.float64)
    g = rgb_u8[:, :, 1].astype(np.float64)
    b = rgb_u8[:, :, 2].astype(np.float64)

    # Match JS Float32Array storage for Y/Cb/Cr planes
    y_plane = (0.299 * r + 0.587 * g + 0.114 * b).astype(np.float32)
    cb_plane = (-0.1687 * r - 0.3313 * g + 0.5 * b).astype(np.float32)
    cr_plane = (0.5 * r - 0.4187 * g - 0.0813 * b).astype(np.float32)

    y_f64 = y_plane.astype(np.float64)
    y_sum = float(y_f64.sum())
    y_sq_sum = float((y_f64 * y_f64).sum())
    luma_mean = y_sum / n if n else 0.0
    luma_std = math.sqrt(max(0.0, y_sq_sum / n - luma_mean * luma_mean)) if n else 0.0

    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat_mean = float(((mx - mn) / np.maximum(1.0, mx)).sum() / n) if n else 0.0
    highlight_clip_pct = float((y_f64 > 246.0).sum() / n) if n else 0.0
    shadow_clip_pct = float((y_f64 < 10.0).sum() / n) if n else 0.0

    # Exact JS luminance histogram (clamp(floor(y + 0.5), 0, 255))
    y_idx = np.clip(np.floor(y_f64 + 0.5).astype(np.int64), 0, 255)
    lum_hist = np.bincount(y_idx.ravel(), minlength=256)

    # 1. Resolution score
    max_dim = max(raw_w, raw_h)
    min_dim = min(raw_w, raw_h)
    if max_dim < 720:
        res_score = 95
    elif max_dim < 1080:
        res_score = int(_clamp(_js_round(90.0 - ((max_dim - 720.0) / 360.0) * 30.0), 60, 90))
    elif max_dim < 1600:
        res_score = int(_clamp(_js_round(58.0 - ((max_dim - 1080.0) / 520.0) * 33.0), 25, 58))
    elif max_dim < 2400:
        res_score = int(_clamp(_js_round(24.0 - ((max_dim - 1600.0) / 800.0) * 18.0), 6, 24))
    else:
        res_score = 4
    if face_w_px > 0 and face_w_px < 140:
        res_score = max(res_score, int(_clamp(_js_round(88.0 - (face_w_px / 140.0) * 40.0), 45, 88)))

    # 2-5. Strided 2px analysis grid matching `for (y = 2; y < h - 2; y += 2)`
    if h > 4 and w > 4:
        ys = np.arange(2, h - 2, 2)
        xs = np.arange(2, w - 2, 2)
        yc = y_f64[np.ix_(ys, xs)]
        y_xm1 = y_f64[np.ix_(ys, xs - 1)]
        y_xp1 = y_f64[np.ix_(ys, xs + 1)]
        y_ym1 = y_f64[np.ix_(ys - 1, xs)]
        y_yp1 = y_f64[np.ix_(ys + 1, xs)]

        gx = y_xp1 - y_xm1
        gy = y_yp1 - y_ym1
        agx = np.abs(gx)
        agy = np.abs(gy)
        gmag = np.hypot(gx, gy)

        lap9 = (
            y_f64[np.ix_(ys - 1, xs - 1)]
            - 2.0 * y_ym1
            + y_f64[np.ix_(ys - 1, xs + 1)]
            - 2.0 * y_xm1
            + 4.0 * yc
            - 2.0 * y_xp1
            + y_f64[np.ix_(ys + 1, xs - 1)]
            - 2.0 * y_yp1
            + y_f64[np.ix_(ys + 1, xs + 1)]
        )
        lap4 = 4.0 * yc - y_xm1 - y_xp1 - y_ym1 - y_yp1

        lap_cnt = int(lap4.size)
        lap_sum = float(lap4.sum())
        lap_sq_sum = float((lap4 * lap4).sum())
        tenengrad_sum = float((gx * gx + gy * gy).sum())
        edge_density_cnt = int((gmag > 20.0).sum())

        flat_mask = (agx + agy < 32.0) & (yc >= 10.0) & (yc <= 246.0)
        al_flat = np.abs(lap9)[flat_mask]

        cb_f64 = cb_plane.astype(np.float64)
        cr_f64 = cr_plane.astype(np.float64)
        cb_c = cb_f64[np.ix_(ys, xs)]
        cr_c = cr_f64[np.ix_(ys, xs)]
        dcb = np.abs(
            cb_c
            - 0.25
            * (
                cb_f64[np.ix_(ys, xs - 1)]
                + cb_f64[np.ix_(ys, xs + 1)]
                + cb_f64[np.ix_(ys - 1, xs)]
                + cb_f64[np.ix_(ys + 1, xs)]
            )
        )
        dcr = np.abs(
            cr_c
            - 0.25
            * (
                cr_f64[np.ix_(ys, xs - 1)]
                + cr_f64[np.ix_(ys, xs + 1)]
                + cr_f64[np.ix_(ys - 1, xs)]
                + cr_f64[np.ix_(ys + 1, xs)]
            )
        )
        chr_flat = (dcb + dcr)[flat_mask]

        dark_mask = flat_mask & (yc < 64.0)
        dark_noise_cnt = int(dark_mask.sum())
        dark_noise_sum = float(np.abs(lap9)[dark_mask].sum()) if dark_noise_cnt > 0 else 0.0

        skin_mask = (cb_c >= -51.0) & (cb_c <= -1.0) & (cr_c >= 5.0) & (cr_c <= 45.0) & (yc > 55.0) & (yc < 230.0)
        skin_flat_cnt = int(skin_mask.sum())
        skin_mid_energy = float(np.abs(lap4)[skin_mask].sum()) if skin_flat_cnt > 0 else 0.0

        # 8-angle directional gradient histogram
        dir_bins = np.zeros(8, dtype=np.float64)
        strong_g = gmag > 14.0
        if np.any(strong_g):
            ang = np.arctan2(gy[strong_g], gx[strong_g])
            ang = np.where(ang < 0.0, ang + math.pi, ang)
            bins = np.minimum(7, np.floor((ang / math.pi) * 8.0).astype(np.int64))
            np.add.at(dir_bins, bins, gmag[strong_g])

        # Oversharpening / ringing check
        xx_grid = xs[None, :]
        yy_grid = ys[:, None]
        h_edge = (agx > 26.0) & (agx > agy * 1.4) & (xx_grid >= 3) & (xx_grid < w - 3)
        v_edge = (~h_edge) & (agy > 26.0) & (agy > agx * 1.4) & (yy_grid >= 3) & (yy_grid < h - 3)

        strong_edge_cnt = int(h_edge.sum()) + int(v_edge.sum())
        overshoot_cnt = 0
        if np.any(h_edge):
            ri, ci = np.where(h_edge)
            yy_h = ys[ri]
            xx_h = xs[ci]
            p0 = y_f64[yy_h, xx_h - 3]
            p1 = y_f64[yy_h, xx_h - 1]
            p2 = y_f64[yy_h, xx_h + 1]
            p3 = y_f64[yy_h, xx_h + 3]
            lo_s = np.minimum(p0, p3)
            hi_s = np.maximum(p0, p3)
            over = np.maximum(np.maximum(p1 - hi_s, p2 - hi_s), np.maximum(lo_s - p1, lo_s - p2))
            overshoot_cnt += int((over > 8.5).sum())
        if np.any(v_edge):
            ri, ci = np.where(v_edge)
            yy_v = ys[ri]
            xx_v = xs[ci]
            p0 = y_f64[yy_v - 3, xx_v]
            p1 = y_f64[yy_v - 1, xx_v]
            p2 = y_f64[yy_v + 1, xx_v]
            p3 = y_f64[yy_v + 3, xx_v]
            lo_s = np.minimum(p0, p3)
            hi_s = np.maximum(p0, p3)
            over = np.maximum(np.maximum(p1 - hi_s, p2 - hi_s), np.maximum(lo_s - p1, lo_s - p2))
            overshoot_cnt += int((over > 8.5).sum())
    else:
        lap_cnt = 0
        lap_sum = 0.0
        lap_sq_sum = 0.0
        tenengrad_sum = 0.0
        edge_density_cnt = 0
        al_flat = np.empty(0, dtype=np.float64)
        chr_flat = np.empty(0, dtype=np.float64)
        dark_noise_cnt = 0
        dark_noise_sum = 0.0
        skin_flat_cnt = 0
        skin_mid_energy = 0.0
        dir_bins = np.zeros(8, dtype=np.float64)
        strong_edge_cnt = 0
        overshoot_cnt = 0

    sig_l = _pct_sorted(al_flat, 0.55) / 4.2
    sig_c = _pct_sorted(chr_flat, 0.65) * 1.55
    iso_boost = 24 if iso_val >= 6400 else (18 if iso_val >= 3200 else (12 if iso_val >= 1600 else (6 if iso_val >= 800 else 0)))
    noise_lum_score = int(_clamp(_js_round(sig_l * 11.0 + iso_boost * 1.0), 0, 100))
    noise_chroma_score = int(_clamp(_js_round(sig_c * 14.0 + iso_boost * 1.1), 0, 100))
    noise_score = int(_clamp(_js_round(noise_lum_score * 0.55 + noise_chroma_score * 0.45), 0, 100))

    lap_mean = lap_sum / lap_cnt if lap_cnt else 0.0
    lap_var = max(0.0, lap_sq_sum / lap_cnt - lap_mean * lap_mean) if lap_cnt else 0.0
    tenengrad = tenengrad_sum / lap_cnt if lap_cnt else 0.0
    edge_density = edge_density_cnt / lap_cnt if lap_cnt else 0.0

    noise_lap_penalty = sig_l * sig_l * 14.0
    eff_lap_var = max(0.0, lap_var - noise_lap_penalty)
    if eff_lap_var < 120.0:
        defocus_score = int(_clamp(_js_round(92.0 - (eff_lap_var / 120.0) * 35.0), 55, 92))
    elif eff_lap_var < 420.0:
        defocus_score = int(_clamp(_js_round(55.0 - ((eff_lap_var - 120.0) / 300.0) * 35.0), 20, 55))
    else:
        defocus_score = int(_clamp(_js_round(20.0 - min(20.0, ((eff_lap_var - 420.0) / 800.0) * 20.0)), 0, 20))
    if tenengrad < 320.0:
        defocus_score = max(defocus_score, int(_clamp(_js_round((1.0 - tenengrad / 320.0) * 65.0), 10, 68)))

    # 4-directional 2nd-derivative variances
    if h > 2 and w > 2:
        c2 = 2.0 * y_f64[1 : h - 1, 1 : w - 1]
        v0 = y_f64[1 : h - 1, 2:w] - c2 + y_f64[1 : h - 1, 0 : w - 2]
        v90 = y_f64[2:h, 1 : w - 1] - c2 + y_f64[0 : h - 2, 1 : w - 1]
        v45 = y_f64[2:h, 2:w] - c2 + y_f64[0 : h - 2, 0 : w - 2]
        v135 = y_f64[2:h, 0 : w - 2] - c2 + y_f64[0 : h - 2, 2:w]
        d_cnt = int(c2.size)

        def _dir_var(arr: np.ndarray) -> float:
            s = float(arr.sum())
            sq = float((arr * arr).sum())
            return max(0.01, sq / d_cnt - (s / d_cnt) * (s / d_cnt))

        d0_var = _dir_var(v0)
        d90_var = _dir_var(v90)
        d45_var = _dir_var(v45)
        d135_var = _dir_var(v135)
    else:
        d0_var = d90_var = d45_var = d135_var = 1.0

    d2_min = min(d0_var, d90_var, d45_var, d135_var)
    d2_max = max(d0_var, d90_var, d45_var, d135_var)
    d2_ratio = d2_max / max(0.01, d2_min)

    dir_sum = float(dir_bins.sum())
    dir_max = float(dir_bins.max())
    dir_min = float(dir_bins.min())
    aniso_ratio = (dir_max / max(1e-3, dir_min)) if dir_sum > 10.0 else 1.0

    # 6. JPEG 8x8 blockiness ratio
    if h > 2 and w > 2:
        dx = np.abs(y_f64[1 : h - 1, 2:w] - y_f64[1 : h - 1, 1 : w - 1])
        dy = np.abs(y_f64[2:h, 1 : w - 1] - y_f64[1 : h - 1, 1 : w - 1])
        xs_in = np.arange(1, w - 1)
        ys_in = np.arange(1, h - 1)
        bx_mask = (xs_in & 7) == 7
        by_mask = (ys_in & 7) == 7
        b_diff = float(dx[:, bx_mask].sum()) + float(dy[by_mask, :].sum())
        b_cnt = int(dx[:, bx_mask].size) + int(dy[by_mask, :].size)
        i_diff = float(dx[:, ~bx_mask].sum()) + float(dy[~by_mask, :].sum())
        i_cnt = int(dx[:, ~bx_mask].size) + int(dy[~by_mask, :].size)
    else:
        b_diff = i_diff = 0.0
        b_cnt = i_cnt = 0

    block_ratio = ((b_diff / b_cnt) / max(0.4, i_diff / i_cnt)) if (b_cnt and i_cnt) else 1.0
    jpeg_block_score = (
        int(_clamp(_js_round(((block_ratio - 1.02) / 0.34) * 95.0), 0, 100))
        if block_ratio > 1.02
        else 0
    )

    is_blurred = defocus_score >= 65 and tenengrad < 220.0 and jpeg_block_score < 30
    not_collapsed_defocus = eff_lap_var >= 10.0
    is_strongly_directional = d2_ratio >= 5.2 or aniso_ratio >= 5.2
    if is_blurred and not_collapsed_defocus and is_strongly_directional:
        motion_blur_score = int(
            _clamp(_js_round(52.0 + min(43.0, (max(d2_ratio, aniso_ratio) - 4.5) * 10.0)), 52, 95)
        )
    else:
        motion_blur_score = int(_clamp(_js_round(max(0.0, min(d2_ratio, aniso_ratio) - 4.2) * 8.0), 0, 32))

    overshoot_ratio = (overshoot_cnt / strong_edge_cnt) if strong_edge_cnt >= 15 else 0.0
    oversharpen_score = (
        int(_clamp(_js_round(((overshoot_ratio - 0.08) / 0.32) * 95.0), 0, 100))
        if overshoot_ratio > 0.08
        else 0
    )

    skin_pixel_ratio = (skin_flat_cnt / lap_cnt) if lap_cnt else 0.0
    mean_skin_lap = (skin_mid_energy / skin_flat_cnt) if skin_flat_cnt > 60 else 5.0
    skin_texture_loss_score = (
        int(_clamp(_js_round((1.0 - _clamp((mean_skin_lap - 1.0) / 5.5, 0.0, 1.0)) * 80.0), 0, 85))
        if skin_flat_cnt > 60
        else 0
    )

    # 9. Low-light & shadow detail loss (exact JS histogram percentile loop)
    acc = 0
    p10 = 128
    p25 = 128
    p50 = 128
    for b_idx in range(256):
        acc += int(lum_hist[b_idx])
        if acc >= n * 0.10 and p10 == 128 and b_idx < 128:
            p10 = b_idx
        if acc >= n * 0.25 and p25 == 128 and b_idx < 128:
            p25 = b_idx
        if acc >= n * 0.50:
            p50 = b_idx
            break

    dark_avg_noise = (dark_noise_sum / dark_noise_cnt / 4.2) if dark_noise_cnt > 20 else 0.0
    low_light_score = int(
        _clamp(
            _js_round(
                _clamp((105.0 - p25) / 85.0, 0.0, 1.0) * 75.0
                + _clamp((dark_avg_noise - 1.0) / 4.5, 0.0, 1.0) * 25.0
            ),
            0,
            100,
        )
    )

    face_width_ratio = _clamp(face_w_px / max_dim, 0.0, 1.0) if (max_dim > 0 and face_w_px > 0) else 0.0
    face_area_ratio = (
        _clamp((face_w_px * face_h_px) / (raw_w * raw_h), 0.0, 1.0)
        if (raw_w > 0 and raw_h > 0 and face_w_px > 0 and face_h_px > 0)
        else 0.0
    )

    return {
        "axes": {
            "resolution": res_score,
            "defocus": defocus_score,
            "motionBlur": motion_blur_score,
            "jpegBlock": jpeg_block_score,
            "noiseLum": noise_lum_score,
            "noiseChroma": noise_chroma_score,
            "noise": noise_score,
            "oversharpen": oversharpen_score,
            "skinTextureLoss": skin_texture_loss_score,
            "lowLight": low_light_score,
        },
        "metrics": {
            "rawW": raw_w,
            "rawH": raw_h,
            "maxDim": max_dim,
            "minDim": min_dim,
            "iso": iso_val,
            "sigL": sig_l,
            "sigC": sig_c,
            "effLapVar": eff_lap_var,
            "tenengrad": tenengrad,
            "anisoRatio": aniso_ratio,
            "d2Ratio": d2_ratio,
            "blockRatio": block_ratio,
            "overshootRatio": overshoot_ratio,
            "meanSkinLap": mean_skin_lap,
            "skinPixelRatio": skin_pixel_ratio,
            "highlightClipPct": highlight_clip_pct,
            "shadowClipPct": shadow_clip_pct,
            "faceWidthRatio": face_width_ratio,
            "faceAreaRatio": face_area_ratio,
            "hasFace": 1 if has_face else 0,
            "p10": p10,
            "p25": p25,
            "p50": p50,
            "lumaStd": luma_std,
            "satMean": sat_mean,
            "edgeDensity": edge_density,
        },
    }


def analyze_image_rgb_u8(
    rgb_u8: np.ndarray,
    *,
    iso: float = 0.0,
    face_box: Optional[Sequence[float]] = None,
) -> dict[str, Any]:
    """Run multi-patch 1:1 HD quality diagnostics matching engine/diagnostics.js."""
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB uint8 array, got shape {rgb_u8.shape}.")
    arr = np.ascontiguousarray(rgb_u8[:, :, :3], dtype=np.uint8)
    ih, iw, _ = arr.shape
    has_face = face_box is not None and len(face_box) == 4

    if max(iw, ih) <= 640:
        sw = min(iw, 512)
        sh = min(ih, 512)
        sx = (math.floor(max(0.0, (iw - sw) * 0.5) / 8.0)) * 8
        sy = (math.floor(max(0.0, (ih - sh) * 0.4) / 8.0)) * 8
        patch = arr if (sw == iw and sh == ih and sx == 0 and sy == 0) else arr[sy : sy + sh, sx : sx + sw]
        return _analyze_patch_rgb_u8(patch, raw_w=iw, raw_h=ih, iso=iso, face_box=face_box)

    ps = 256
    coords: list[tuple[int, int]] = []
    if has_face:
        cx = (float(face_box[0]) + float(face_box[2])) * 0.5  # type: ignore[index]
        cy = (float(face_box[1]) + float(face_box[3])) * 0.5  # type: ignore[index]
        fx = int(_clamp(math.floor((cx - ps / 2.0) / 8.0) * 8, 0, max(0, iw - ps)))
        fy = int(_clamp(math.floor((cy - ps / 2.0) / 8.0) * 8, 0, max(0, ih - ps)))
        coords.append((fx, fy))
    coords.append((math.floor(max(0.0, (iw - ps) * 0.5) / 8.0) * 8, math.floor(max(0.0, (ih - ps) * 0.25) / 8.0) * 8))
    coords.append((math.floor(max(0.0, (iw - ps) * 0.5) / 8.0) * 8, math.floor(max(0.0, (ih - ps) * 0.5) / 8.0) * 8))
    coords.append((math.floor(max(0.0, (iw - ps) * 0.4) / 8.0) * 8, math.floor(max(0.0, (ih - ps) * 0.65) / 8.0) * 8))

    pw = min(ps, iw)
    ph = min(ps, ih)
    best_diag: Optional[dict[str, Any]] = None
    max_noise = -1
    max_jpeg = -1

    for k, (sx, sy) in enumerate(coords[:4]):
        patch = arr[sy : sy + ph, sx : sx + pw]
        d = _analyze_patch_rgb_u8(patch, raw_w=iw, raw_h=ih, iso=iso, face_box=face_box)
        if best_diag is None:
            best_diag = d
        if d["axes"]["noise"] > max_noise:
            max_noise = d["axes"]["noise"]
            best_diag["axes"]["noise"] = d["axes"]["noise"]
            best_diag["axes"]["noiseLum"] = max(best_diag["axes"]["noiseLum"], d["axes"]["noiseLum"])
            best_diag["axes"]["noiseChroma"] = max(best_diag["axes"]["noiseChroma"], d["axes"]["noiseChroma"])
            best_diag["metrics"]["sigL"] = max(best_diag["metrics"]["sigL"], d["metrics"]["sigL"])
            best_diag["metrics"]["sigC"] = max(best_diag["metrics"]["sigC"], d["metrics"]["sigC"])
        if d["axes"]["jpegBlock"] > max_jpeg:
            max_jpeg = d["axes"]["jpegBlock"]
            best_diag["axes"]["jpegBlock"] = d["axes"]["jpegBlock"]
            best_diag["metrics"]["blockRatio"] = max(best_diag["metrics"]["blockRatio"], d["metrics"]["blockRatio"])
        if d["axes"]["motionBlur"] > best_diag["axes"]["motionBlur"]:
            best_diag["axes"]["motionBlur"] = d["axes"]["motionBlur"]
        if d["axes"]["defocus"] > best_diag["axes"]["defocus"] and k == 0:
            best_diag["axes"]["defocus"] = d["axes"]["defocus"]

    assert best_diag is not None
    return best_diag


def diag_to_features_36(diag: dict[str, Any]) -> np.ndarray:
    """Convert diagnostic dict to normalized 36D float32 feature vector."""
    a = diag["axes"]
    m = diag["metrics"]
    f = np.zeros(HD_FEATURE_DIM, dtype=np.float32)
    f[0] = a["noiseLum"] / 100.0
    f[1] = a["noiseChroma"] / 100.0
    f[2] = a["noise"] / 100.0
    f[3] = _clamp(m["sigL"] / 10.0, 0.0, 2.0)
    f[4] = _clamp(m["sigC"] / 10.0, 0.0, 2.0)
    f[5] = _clamp(m["sigC"] / max(0.1, m["sigL"] + m["sigC"]), 0.0, 1.0)
    f[6] = a["lowLight"] / 100.0
    f[7] = m["p10"] / 255.0
    f[8] = m["p25"] / 255.0
    f[9] = m["p50"] / 255.0
    f[10] = a["defocus"] / 100.0
    f[11] = a["motionBlur"] / 100.0
    f[12] = _clamp(math.log1p(max(0.0, m["effLapVar"])) / 8.0, 0.0, 2.0)
    f[13] = _clamp(math.log1p(max(0.0, m["tenengrad"])) / 10.0, 0.0, 2.0)
    f[14] = _clamp(math.log1p(max(0.0, m["d2Ratio"])) / 4.0, 0.0, 2.0)
    f[15] = _clamp(math.log1p(max(0.0, m["anisoRatio"])) / 4.0, 0.0, 2.0)
    f[16] = a["jpegBlock"] / 100.0
    f[17] = _clamp((m["blockRatio"] - 1.0) / 0.5, -1.0, 2.0)
    f[18] = a["oversharpen"] / 100.0
    f[19] = _clamp(m["overshootRatio"], 0.0, 1.0)
    f[20] = a["skinTextureLoss"] / 100.0
    f[21] = _clamp(m["skinPixelRatio"], 0.0, 1.0)
    f[22] = _clamp(math.log1p(max(0.0, m["meanSkinLap"])) / 4.0, 0.0, 2.0)
    f[23] = _clamp(m["highlightClipPct"], 0.0, 1.0)
    f[24] = _clamp(m["shadowClipPct"], 0.0, 1.0)
    f[25] = _clamp(m["faceWidthRatio"], 0.0, 1.0)
    f[26] = _clamp(m["faceAreaRatio"], 0.0, 1.0)
    f[27] = 1.0 if m["hasFace"] else 0.0
    f[28] = _clamp(math.log1p(max(0.0, m["maxDim"])) / 10.0, 0.0, 2.0)
    f[29] = _clamp(math.log1p(max(0.0, m["minDim"])) / 10.0, 0.0, 2.0)
    f[30] = _clamp(math.log1p(m["iso"]) / 11.0, 0.0, 2.0) if m["iso"] > 0 else 0.0
    f[31] = 1.0 if m["iso"] > 0 else 0.0
    f[32] = _clamp((m["rawW"] / max(1.0, m["rawH"])) / 2.5, 0.0, 2.0)
    f[33] = _clamp(m["lumaStd"] / 128.0, 0.0, 2.0)
    f[34] = _clamp(m["satMean"], 0.0, 1.0)
    f[35] = _clamp(m["edgeDensity"], 0.0, 1.0)
    return f


def extract_hd_features_from_rgb_u8(
    rgb_u8: np.ndarray,
    *,
    iso: float = 0.0,
    face_box: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Extract exact 36D aw_hd_diag_v1 feature vector from RGB uint8 array."""
    return diag_to_features_36(analyze_image_rgb_u8(rgb_u8, iso=iso, face_box=face_box))


def extract_hd_features_from_pil(
    img: Image.Image,
    *,
    iso: float = 0.0,
    face_box: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Extract exact 36D aw_hd_diag_v1 feature vector from a PIL image."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return extract_hd_features_from_rgb_u8(arr, iso=iso, face_box=face_box)


def _baseline_from_diag_all15(diag: dict[str, Any]) -> dict[str, float]:
    a = diag["axes"]
    m = diag["metrics"]
    max_dim = m["maxDim"] or 0
    run_nr = (a["noise"] >= 30 or a["noiseChroma"] >= 38) if max_dim >= 256 else (a["noise"] >= 55)
    nr_strength = int(_clamp(_js_round(35.0 + a["noise"] * 0.65), 35, 96)) if run_nr else 0
    fg_ratio = (86 if a["noise"] >= 55 else (72 if a["noise"] >= 42 else 55)) if run_nr else 50
    sharpen_atten = _clamp(1.0 - (a["oversharpen"] - 20.0) / 100.0, 0.35, 0.9) if a["oversharpen"] >= 30 else 1.0
    is_true_motion_blur = a["motionBlur"] >= 48 and a["motionBlur"] >= a["defocus"] * 0.90

    if run_nr and a["noise"] >= 42 and max_dim >= 400:
        hd_strength = 0
    elif is_true_motion_blur:
        hd_strength = 85
    elif a["resolution"] >= 60 and max_dim < 400:
        hd_strength = int(_clamp(_js_round((68.0 + a["defocus"] * 0.16) * sharpen_atten), 42, 92))
    elif a["resolution"] >= 60:
        hd_strength = int(_clamp(_js_round((60.0 + a["defocus"] * 0.14) * sharpen_atten), 38, 86))
    elif a["jpegBlock"] >= 32 or (a["defocus"] >= 36 and not run_nr) or a["resolution"] >= 28:
        hd_strength = int(
            _clamp(_js_round((52.0 + max(a["defocus"], a["jpegBlock"]) * 0.28) * sharpen_atten), 30, 82)
        )
    else:
        hd_strength = 0 if a["oversharpen"] >= 45 else 32

    skin_hlf_factor = 1.15 if a["skinTextureLoss"] >= 45 else (0.85 if a["noise"] >= 55 else 1.0)
    skin_hlf = int(_clamp(_js_round(skin_hlf_factor * 75.0), 40, 100))
    skin_prot = int(_clamp(_js_round(58.0 + a["skinTextureLoss"] * 0.25 - a["noise"] * 0.08), 40, 88))
    eye = int(_clamp(_js_round((68.0 + a["defocus"] * 0.28) * sharpen_atten), 28, 92))
    hair = int(_clamp(_js_round((66.0 + a["defocus"] * 0.26) * sharpen_atten), 28, 90))
    eyebrow = int(_clamp(_js_round((52.0 + a["defocus"] * 0.24) * sharpen_atten), 22, 82))
    lip = int(_clamp(_js_round((28.0 + a["defocus"] * 0.12) * sharpen_atten), 12, 55))
    iris_lift = int(_clamp(_js_round(50.0 + a["lowLight"] * 0.15 - a["oversharpen"] * 0.12), 25, 78))
    bg_calm = int(_clamp(_js_round(54.0 + a["noise"] * 0.25), 40, 88))
    iso_val = m["iso"]
    iso_boost = 24 if iso_val >= 6400 else (18 if iso_val >= 3200 else (12 if iso_val >= 1600 else (6 if iso_val >= 800 else 0)))
    nr_col = int(_clamp(_js_round(m["sigC"] * 14.0 + iso_boost * 1.2), 20, 92))
    nr_lum = int(_clamp(_js_round(m["sigL"] * 11.0 + iso_boost * 1.1), 16, 85))
    sharp = int(_clamp(_js_round((a["noiseLum"] * 0.28 + max(0, a["defocus"] - 25) * 0.18) * sharpen_atten), 0, 32))
    if a["oversharpen"] >= 45:
        clarity = int(_clamp(_js_round(-10.0 - (a["oversharpen"] - 45.0) * 0.25), -28, 0))
    else:
        clarity = int(_clamp(_js_round(a["defocus"] * 0.12 - a["noise"] * 0.10), -18, 18))

    return {
        "nrStrength": float(nr_strength),
        "fgRatio": float(fg_ratio),
        "hdStrength": float(hd_strength),
        "skinProt": float(skin_prot),
        "skinHlf": float(skin_hlf),
        "eye": float(eye),
        "hair": float(hair),
        "sharp": float(sharp),
        "clarity": float(clarity),
        "eyebrow": float(eyebrow),
        "lip": float(lip),
        "irisLift": float(iris_lift),
        "bgCalm": float(bg_calm),
        "nrCol": float(nr_col),
        "nrLum": float(nr_lum),
    }


def compute_baseline_hd_policy(
    rgb_or_diag: np.ndarray | dict[str, Any],
    *,
    profile: Optional[str] = None,
    iso: float = 0.0,
    face_box: Optional[Sequence[float]] = None,
) -> dict[str, float]:
    """Compute Aperture World diagnostics.js baseline HD parameters."""
    diag = (
        rgb_or_diag
        if isinstance(rgb_or_diag, dict)
        else analyze_image_rgb_u8(rgb_or_diag, iso=iso, face_box=face_box)
    )
    full = _baseline_from_diag_all15(diag)
    if profile is None:
        return full
    keys = get_hd_profile_keys(profile)
    return {k: full[k] for k in keys}


def apply_hd_safety_rails(params: dict[str, float], diag: dict[str, Any]) -> dict[str, float]:
    """Clamp predicted HD params to contract bounds and enforce P0-1 / oversharpen guards."""
    contract = load_hd_contract()
    specs = contract["param_specs"]
    a = diag["axes"]
    max_dim = diag["metrics"]["maxDim"] or 0
    out: dict[str, float] = {}
    for k, v in params.items():
        if k not in specs:
            continue
        lo = float(specs[k]["min"])
        hi = float(specs[k]["max"])
        out[k] = round(_clamp(float(v), lo, hi), 2)

    # P0-1: Cap aggressive HD boost on noisy high-res images
    if a["noise"] >= 42 and max_dim >= 400 and "hdStrength" in out:
        out["hdStrength"] = min(out["hdStrength"], 35.0)
    # Oversharpening halo guard
    if a["oversharpen"] >= 35:
        atten = _clamp(1.0 - (a["oversharpen"] - 20.0) / 100.0, 0.35, 0.9)
        for sk in ("sharp", "hdStrength"):
            if sk in out:
                out[sk] = round(out[sk] * atten, 2)
        if "clarity" in out and out["clarity"] > 10.0:
            out["clarity"] = round(out["clarity"] * atten, 2)
    return out


def estimate_hd_targets_from_pair(
    raw_rgb: np.ndarray,
    edited_rgb: np.ndarray,
    *,
    profile: str = DEFAULT_HD_PROFILE,
    iso: float = 0.0,
) -> dict[str, Any]:
    """Infer optimal HD policy targets from a raw <-> edited pair's measured quality deltas."""
    raw_diag = analyze_image_rgb_u8(raw_rgb, iso=iso)
    ed_diag = analyze_image_rgb_u8(edited_rgb, iso=0.0)
    base = _baseline_from_diag_all15(raw_diag)

    noise_drop = float(raw_diag["axes"]["noise"] - ed_diag["axes"]["noise"])
    chr_drop = float(raw_diag["axes"]["noiseChroma"] - ed_diag["axes"]["noiseChroma"])
    lum_drop = float(raw_diag["axes"]["noiseLum"] - ed_diag["axes"]["noiseLum"])
    sharp_gain = float(raw_diag["axes"]["defocus"] - ed_diag["axes"]["defocus"])
    std_gain = float(ed_diag["metrics"]["lumaStd"] - raw_diag["metrics"]["lumaStd"])

    raw_skin_lap = max(0.5, float(raw_diag["metrics"]["meanSkinLap"]))
    ed_skin_lap = float(ed_diag["metrics"]["meanSkinLap"])
    skin_retain = _clamp(ed_skin_lap / raw_skin_lap, 0.4, 1.4)

    target = dict(base)
    if noise_drop > 2.0 or raw_diag["axes"]["noise"] >= 30:
        target["nrStrength"] = _clamp(base["nrStrength"] + noise_drop * 1.15, 0.0, 96.0)
        target["fgRatio"] = _clamp(base["fgRatio"] + (skin_retain - 0.85) * 30.0, 28.0, 90.0)
        target["nrLum"] = _clamp(base["nrLum"] + lum_drop * 0.9, 10.0, 90.0)
        target["nrCol"] = _clamp(base["nrCol"] + chr_drop * 1.0, 14.0, 95.0)
        target["bgCalm"] = _clamp(base["bgCalm"] + noise_drop * 0.4, 35.0, 92.0)

    if sharp_gain > 2.0 or std_gain > 2.0:
        target["hdStrength"] = _clamp(base["hdStrength"] + sharp_gain * 0.9, 0.0, 95.0)
        target["eye"] = _clamp(base["eye"] + sharp_gain * 0.45, 28.0, 95.0)
        target["hair"] = _clamp(base["hair"] + sharp_gain * 0.45, 28.0, 95.0)
        target["eyebrow"] = _clamp(base["eyebrow"] + sharp_gain * 0.35, 22.0, 90.0)
        target["sharp"] = _clamp(base["sharp"] + sharp_gain * 0.65, 0.0, 55.0)
        target["clarity"] = _clamp(base["clarity"] + std_gain * 0.8 + sharp_gain * 0.2, -30.0, 45.0)

    target["skinHlf"] = _clamp(base["skinHlf"] + (skin_retain - 0.9) * 35.0, 40.0, 100.0)
    target["skinProt"] = _clamp(base["skinProt"] + (skin_retain - 0.9) * 28.0, 40.0, 95.0)

    safe_all = apply_hd_safety_rails(target, raw_diag)
    keys = get_hd_profile_keys(profile)
    return {
        "feature_36d": diag_to_features_36(raw_diag).tolist(),
        "targets": {k: safe_all[k] for k in keys},
        "raw_axes": raw_diag["axes"],
        "edited_axes": ed_diag["axes"],
        "deltas": {
            "noise_drop": round(noise_drop, 2),
            "sharp_gain": round(sharp_gain, 2),
            "skin_retain_ratio": round(skin_retain, 3),
        },
    }
