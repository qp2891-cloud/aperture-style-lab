"""68D deterministic image feature extractor (aw_160x120_v1).

Matches contracts/reference_feature_extractor.js bit-for-bit (< 1e-6 float32 parity)
using float64 accumulation and explicit floor(x + 0.5) rounding (no banker's rounding).
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

FEATURE_SPEC_NAME = "aw_160x120_v1"
FEATURE_WIDTH = 160
FEATURE_HEIGHT = 120
FEATURE_DIM = 68
HSL_CENTERS = np.array([0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 275.0, 320.0], dtype=np.float64)


def _round_half_up_scalar(x: float) -> int:
    return int(math.floor(x + 0.5))


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _percentile_from_hist(hist: np.ndarray, total: int, q: float) -> int:
    thr = total * q
    cumsum = np.cumsum(hist, dtype=np.int64)
    hits = np.nonzero(cumsum >= thr)[0]
    return int(hits[0]) if hits.size > 0 else 128


def extract_features_from_rgba_u8(rgba_u8: np.ndarray) -> np.ndarray:
    """Extract 68D float32 feature vector from an HxWx4 uint8 RGBA array."""
    if rgba_u8.ndim != 3 or rgba_u8.shape[2] != 4:
        raise ValueError(f"Expected HxWx4 RGBA array, got shape {rgba_u8.shape}")
    height, width, _ = rgba_u8.shape
    rgb = rgba_u8[:, :, :3].astype(np.float64)
    valid = rgba_u8[:, :, 3] >= 128
    return _extract_core(rgb, valid, width, height)


def extract_features_from_rgb_u8(rgb_u8: np.ndarray) -> np.ndarray:
    """Extract 68D float32 feature vector from an HxWx3 uint8 RGB array."""
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {rgb_u8.shape}")
    height, width, _ = rgb_u8.shape
    rgb = rgb_u8.astype(np.float64)
    valid = np.ones((height, width), dtype=bool)
    return _extract_core(rgb, valid, width, height)


def extract_features_from_pil(
    img: Image.Image,
    width: int = FEATURE_WIDTH,
    height: int = FEATURE_HEIGHT,
) -> np.ndarray:
    """Resize PIL image (stretch bilinear) to 160x120 and extract 68D float32 features."""
    if img.mode == "RGBA":
        resized = img.resize((width, height), Image.Resampling.BILINEAR)
        return extract_features_from_rgba_u8(np.asarray(resized, dtype=np.uint8))
    rgb_img = img.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    return extract_features_from_rgb_u8(np.asarray(rgb_img, dtype=np.uint8))


def _extract_core(rgb: np.ndarray, valid: np.ndarray, width: int, height: int) -> np.ndarray:
    out = np.zeros(FEATURE_DIM, dtype=np.float32)
    total = int(np.count_nonzero(valid))
    if total == 0:
        return out

    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    y_float = 0.299 * r + 0.587 * g + 0.114 * b
    y_u8 = np.clip(np.floor(y_float + 0.5), 0, 255).astype(np.int64)

    rv = r[valid]
    gv = g[valid]
    bv = b[valid]
    yv = y_float[valid]
    yu = y_u8[valid]

    hist_y = np.bincount(yu, minlength=256)
    hist16 = np.bincount(yu >> 4, minlength=16)

    dark_cnt = int(np.count_nonzero(yu < 16))
    bright_cnt = int(np.count_nonzero(yu > 242))

    mid_mask = (yu > 28) & (yu < 228)
    mid_cnt = int(np.count_nonzero(mid_mask))
    if mid_cnt > 40:
        mr = float(np.mean(rv[mid_mask]))
        mg = float(np.mean(gv[mid_mask]))
        mb = float(np.mean(bv[mid_mask]))
        my = max(32.0, (mr + mg + mb) / 3.0)
        rb_bias = _clamp((mr - mb) / my, -1.0, 1.0)
        gm_bias = _clamp((mg - (mr + mb) * 0.5) / my, -1.0, 1.0)
    else:
        rb_bias = 0.0
        gm_bias = 0.0

    mx = np.maximum(np.maximum(rv, gv), bv)
    mn = np.minimum(np.minimum(rv, gv), bv)
    sat_hsv = np.where(mx > 0.0, (mx - mn) / np.where(mx > 0.0, mx, 1.0), 0.0)
    sat_idx = np.clip(np.floor(sat_hsv * 255.0 + 0.5), 0, 255).astype(np.int64)
    hist_sat = np.bincount(sat_idx, minlength=256)

    # Block 1: Core 9
    p5_u8 = _percentile_from_hist(hist_y, total, 0.05)
    p50_u8 = _percentile_from_hist(hist_y, total, 0.50)
    p95_u8 = _percentile_from_hist(hist_y, total, 0.95)
    feats: list[float] = [
        p5_u8 / 255.0,
        p50_u8 / 255.0,
        p95_u8 / 255.0,
        (p95_u8 - p5_u8) / 255.0,
        dark_cnt / total,
        bright_cnt / total,
        float(np.sum(sat_hsv) / total),
        rb_bias,
        gm_bias,
    ]

    # Block 2: Extended Luma 7
    mean_y_raw = float(np.sum(yv) / total)
    mean_y2_raw = float(np.sum(yv * yv) / total)
    variance = max(0.0, mean_y2_raw - mean_y_raw * mean_y_raw)
    feats.extend([
        _percentile_from_hist(hist_y, total, 0.01) / 255.0,
        _percentile_from_hist(hist_y, total, 0.10) / 255.0,
        _percentile_from_hist(hist_y, total, 0.25) / 255.0,
        _percentile_from_hist(hist_y, total, 0.75) / 255.0,
        _percentile_from_hist(hist_y, total, 0.90) / 255.0,
        mean_y_raw / 255.0,
        _clamp(math.sqrt(variance) / 128.0, 0.0, 2.0),
    ])

    # Block 3: 16-bin luma histogram
    feats.extend((hist16 / float(total)).tolist())

    # Block 4: 3-zone color cast (9)
    zone_masks = [
        yu < 64,
        (yu >= 64) & (yu < 192),
        yu >= 192,
    ]
    for zm in zone_masks:
        cnt = int(np.count_nonzero(zm))
        feats.append(cnt / total)
        if cnt >= 16:
            zr = float(np.sum(rv[zm]) / cnt)
            zg = float(np.sum(gv[zm]) / cnt)
            zb = float(np.sum(bv[zm]) / cnt)
            zy = max(16.0, (zr + zg + zb) / 3.0)
            feats.append(_clamp((zr - zb) / zy, -1.0, 1.0))
            feats.append(_clamp((zg - 0.5 * (zr + zb)) / zy, -1.0, 1.0))
        else:
            feats.extend([0.0, 0.0])

    # Block 5: Saturation quantiles & skin proxy (7)
    feats.extend([
        _percentile_from_hist(hist_sat, total, 0.25) / 255.0,
        _percentile_from_hist(hist_sat, total, 0.50) / 255.0,
        _percentile_from_hist(hist_sat, total, 0.90) / 255.0,
    ])
    rn = rv / 255.0
    gn = gv / 255.0
    bn = bv / 255.0
    rb_diff = rn - bn
    skin_mask = (rn > gn) & (gn > bn) & (rb_diff > 0.06) & (rb_diff < 0.45)
    skin_cnt = int(np.count_nonzero(skin_mask))
    feats.append(skin_cnt / total)
    if skin_cnt >= 16:
        sr = float(np.sum(rv[skin_mask]) / skin_cnt)
        sg = float(np.sum(gv[skin_mask]) / skin_cnt)
        sb = float(np.sum(bv[skin_mask]) / skin_cnt)
        sy = max(16.0, (sr + sg + sb) / 3.0)
        feats.extend([
            float(np.sum(yv[skin_mask]) / skin_cnt) / 255.0,
            _clamp((sr - sb) / sy, -1.0, 1.0),
            float(np.sum(sat_hsv[skin_mask]) / skin_cnt),
        ])
    else:
        feats.extend([0.0, 0.0, 0.0])

    # Block 6: 8-hue-band share & mean HSL saturation (16)
    band_weight = np.zeros(8, dtype=np.float64)
    band_sat_sum = np.zeros(8, dtype=np.float64)

    mxn = mx / 255.0
    mnn = mn / 255.0
    dn = mxn - mnn
    nz = dn > 1e-6
    if np.any(nz):
        l_hsl = np.where(nz, (mxn + mnn) * 0.5, 0.0)
        denom = np.where(l_hsl > 0.5, 2.0 - mxn - mnn, mxn + mnn)
        safe_denom = np.where(nz & (denom > 1e-12), denom, 1.0)
        s_hsl = np.where(nz, dn / safe_denom, 0.0)
        act = nz & (s_hsl >= 0.08)
        if np.any(act):
            ar = rn[act]
            ag = gn[act]
            ab = bn[act]
            amx = mx[act]
            ar_u = rv[act]
            ag_u = gv[act]
            ad = dn[act]
            asat = s_hsl[act]

            h_seg = np.where(
                amx == ar_u,
                (ag - ab) / ad + np.where(ag < ab, 6.0, 0.0),
                np.where(amx == ag_u, (ab - ar) / ad + 2.0, (ar - ag) / ad + 4.0),
            )
            h_deg = (h_seg * 60.0 + 360.0) % 360.0

            n_bands = len(HSL_CENTERS)
            last_c = HSL_CENTERS[-1]
            wrap_span = 360.0 - last_c + HSL_CENTERS[0]

            i_a = np.full(h_deg.shape, n_bands - 1, dtype=np.int64)
            i_b = np.zeros(h_deg.shape, dtype=np.int64)
            span = np.full(h_deg.shape, wrap_span, dtype=np.float64)
            dist = np.where(h_deg >= last_c, h_deg - last_c, h_deg + (360.0 - last_c))

            for bi in range(n_bands - 1):
                c0 = HSL_CENTERS[bi]
                c1 = HSL_CENTERS[bi + 1]
                in_seg = (h_deg >= c0) & (h_deg < c1)
                if np.any(in_seg):
                    i_a[in_seg] = bi
                    i_b[in_seg] = bi + 1
                    span[in_seg] = c1 - c0
                    dist[in_seg] = h_deg[in_seg] - c0

            t = np.clip(np.where(span > 0.0, dist / span, 0.0), 0.0, 1.0)
            w_b = 0.5 * (1.0 - np.cos(math.pi * t))
            w_a = 1.0 - w_b

            np.add.at(band_weight, i_a, w_a)
            np.add.at(band_weight, i_b, w_b)
            np.add.at(band_sat_sum, i_a, w_a * asat)
            np.add.at(band_sat_sum, i_b, w_b * asat)

    feats.extend((band_weight / float(total)).tolist())
    for bi in range(8):
        if band_weight[bi] >= 1.0:
            feats.append(float(band_sat_sum[bi] / band_weight[bi]))
        else:
            feats.append(0.0)

    # Block 7: Spatial & detail stats (4)
    cx = width * 0.5
    cy = height * 0.5
    xs = (np.arange(width, dtype=np.float64) + 0.5 - cx) / cx
    ys = (np.arange(height, dtype=np.float64) + 0.5 - cy) / cy
    d_norm = np.hypot(xs[None, :], ys[:, None])[valid]
    c_mask = d_norm <= 0.55
    e_mask = d_norm >= 0.85
    c_cnt = int(np.count_nonzero(c_mask))
    e_cnt = int(np.count_nonzero(e_mask))
    if c_cnt > 0 and e_cnt > 0:
        mean_yc = float(np.sum(yv[c_mask]) / c_cnt)
        mean_ye = float(np.sum(yv[e_mask]) / e_cnt)
        mean_sc = float(np.sum(sat_hsv[c_mask]) / c_cnt)
        mean_se = float(np.sum(sat_hsv[e_mask]) / e_cnt)
        feats.append(_clamp((mean_ye + 1.0) / (mean_yc + 1.0) - 1.0, -1.0, 1.0))
        feats.append(_clamp((mean_se + 0.05) / (mean_sc + 0.05) - 1.0, -1.0, 1.0))
    else:
        feats.extend([0.0, 0.0])

    # Local contrast across 10x10 blocks (16x12 on 160x120)
    block_w = math.ceil(width / 10)
    block_h = math.ceil(height / 10)
    by_grid = (np.arange(height, dtype=np.int64) // 10)[:, None]
    bx_grid = (np.arange(width, dtype=np.int64) // 10)[None, :]
    b_idx_grid = by_grid * block_w + bx_grid
    b_idx_v = b_idx_grid[valid]
    b_sum = np.bincount(b_idx_v, weights=yv, minlength=block_w * block_h)
    b_cnt = np.bincount(b_idx_v, minlength=block_w * block_h)
    b_mean = np.where(b_cnt > 0, b_sum / np.where(b_cnt > 0, b_cnt, 1), 0.0)
    lc_mean = float(np.sum(np.abs(yv - b_mean[b_idx_v])) / total)
    feats.append(_clamp((lc_mean / 255.0) * 4.0, 0.0, 1.0))

    # 4-neighbor Laplacian edge energy over interior pixels
    if height >= 3 and width >= 3:
        v_int = (
            valid[1:-1, 1:-1]
            & valid[1:-1, :-2]
            & valid[1:-1, 2:]
            & valid[:-2, 1:-1]
            & valid[2:, 1:-1]
        )
        edge_cnt = int(np.count_nonzero(v_int))
        if edge_cnt > 0:
            avg_nb = 0.25 * (
                y_float[1:-1, :-2]
                + y_float[1:-1, 2:]
                + y_float[:-2, 1:-1]
                + y_float[2:, 1:-1]
            )
            diff = np.abs(y_float[1:-1, 1:-1] - avg_nb)[v_int]
            feats.append(_clamp((float(np.sum(diff)) / edge_cnt / 255.0) * 4.0, 0.0, 1.0))
        else:
            feats.append(0.0)
    else:
        feats.append(0.0)

    out[:] = np.asarray(feats, dtype=np.float32)
    return out


def compute_heuristic_base(rgb_u8: np.ndarray, alpha_u8: np.ndarray | None = None) -> dict[str, int]:
    """Exact Python mirror of _analyzePhotoForAiStyle(p) in aperture-world-portrait-hd."""
    base = {
        "exp": 0, "con": 0, "high": 0, "shad": 0, "white": 0, "black": 0,
        "temp": 0, "tint": 0, "vib": 0, "sat": 0, "clarity": 0, "sharp": 0, "vig": 0,
    }
    valid = np.ones(rgb_u8.shape[:2], dtype=bool) if alpha_u8 is None else (alpha_u8 >= 128)
    total = int(np.count_nonzero(valid))
    if total == 0:
        return base

    rgb = rgb_u8.astype(np.float64)
    rv = rgb[:, :, 0][valid]
    gv = rgb[:, :, 1][valid]
    bv = rgb[:, :, 2][valid]

    yu = np.clip(np.floor(0.299 * rv + 0.587 * gv + 0.114 * bv + 0.5), 0, 255).astype(np.int64)
    hist = np.bincount(yu, minlength=256)
    dark_cnt = int(np.count_nonzero(yu < 16))
    bright_cnt = int(np.count_nonzero(yu > 242))
    mid_mask = (yu > 28) & (yu < 228)
    mid_cnt = int(np.count_nonzero(mid_mask))

    mx = np.maximum(np.maximum(rv, gv), bv)
    mn = np.minimum(np.minimum(rv, gv), bv)
    sat = np.where(mx > 0.0, (mx - mn) / np.where(mx > 0.0, mx, 1.0), 0.0)

    p5 = _percentile_from_hist(hist, total, 0.05)
    p50 = _percentile_from_hist(hist, total, 0.50)
    p95 = _percentile_from_hist(hist, total, 0.95)
    dark_pct = (dark_cnt * 100.0) / total
    bright_pct = (bright_cnt * 100.0) / total
    dr = p95 - p5
    avg_sat = float(np.sum(sat) / total)

    base["exp"] = int(_clamp(_round_half_up_scalar((124 - p50) * 0.48), -28, 32))
    if bright_pct > 1.5 or p95 > 236:
        base["high"] = int(_clamp(-_round_half_up_scalar(12 + bright_pct * 3.2 + (p95 - 232) * 0.6), -46, -10))
    if dark_pct > 2.5 or p5 < 22:
        base["shad"] = int(_clamp(_round_half_up_scalar(10 + dark_pct * 2.4 + (22 - p5) * 0.5), 10, 38))
    if dr < 145:
        base["con"] = int(_clamp(_round_half_up_scalar((145 - dr) * 0.22), 6, 20))
    elif dr > 228:
        base["con"] = -6
    if mid_cnt > 40:
        mr = float(np.sum(rv[mid_mask]) / mid_cnt)
        mg = float(np.sum(gv[mid_mask]) / mid_cnt)
        mb = float(np.sum(bv[mid_mask]) / mid_cnt)
        my = max(32.0, (mr + mg + mb) / 3.0)
        rb_bias = (mr - mb) / my
        gm_bias = (mg - (mr + mb) * 0.5) / my
        base["temp"] = int(_clamp(_round_half_up_scalar(-rb_bias * 52), -30, 30))
        base["tint"] = int(_clamp(_round_half_up_scalar(-gm_bias * 42), -16, 16))
    if avg_sat < 0.22:
        base["vib"] = int(_clamp(_round_half_up_scalar((0.24 - avg_sat) * 90), 6, 18))
    elif avg_sat > 0.48:
        base["vib"] = -6
    return base
