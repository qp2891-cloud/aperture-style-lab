"""Synthetic camera degradation pipeline, GT sharpness filter, and strict real-pair alignment gate."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from PIL import Image
from scipy.ndimage import convolve, gaussian_filter

from ..io.image_loader import load_image_safe

DegradationPreset = Literal["light", "medium", "heavy"]


def score_gt_sharpness(
    rgb_u8: np.ndarray,
    *,
    min_dim: int = 512,
    min_tenengrad: float = 80.0,
    min_lap_var: float = 20.0,
) -> dict[str, Any]:
    """Score whether a candidate image is sharp & large enough for Track 2-B GT training."""
    h, w, _ = rgb_u8.shape
    max_side = max(h, w)
    # Work on center crop capped at 512 for fast deterministic filtering
    cw = min(w, 512)
    ch = min(h, 512)
    sx = max(0, (w - cw) // 2)
    sy = max(0, (h - ch) // 2)
    patch = rgb_u8[sy : sy + ch, sx : sx + cw, :3].astype(np.float64)
    y = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]

    gx = y[1:-1, 2:] - y[1:-1, :-2]
    gy = y[2:, 1:-1] - y[:-2, 1:-1]
    tenengrad = float(np.mean(gx * gx + gy * gy)) if y.shape[0] > 2 and y.shape[1] > 2 else 0.0
    lap4 = 4.0 * y[1:-1, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:] - y[:-2, 1:-1] - y[2:, 1:-1]
    lap_var = float(np.var(lap4)) if lap4.size else 0.0

    size_ok = max_side >= min_dim
    sharp_ok = (tenengrad >= min_tenengrad) and (lap_var >= min_lap_var)
    score = round(math.log1p(tenengrad) * 0.6 + math.log1p(lap_var) * 0.4, 3)
    return {
        "width": int(w),
        "height": int(h),
        "max_dim": int(max_side),
        "tenengrad": round(tenengrad, 2),
        "lap_var": round(lap_var, 2),
        "sharpness_score": score,
        "size_ok": bool(size_ok),
        "sharp_ok": bool(sharp_ok),
        "accepted": bool(size_ok and sharp_ok),
    }


def collect_gt_pool(
    dataset: dict[str, Any],
    *,
    min_dim: int = 512,
    min_tenengrad: float = 80.0,
    min_lap_var: float = 20.0,
    max_scan: int = 200,
) -> dict[str, Any]:
    """Filter edited + reference_only photos into a sharp high-res GT pool with graceful fallback."""
    candidates: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    rejected_count = 0

    for item in dataset.get("items", [])[:max_scan]:
        status = item.get("review_status", "pending")
        if status == "rejected":
            rejected_count += 1
            continue
        ed_info = item.get("edited") or {}
        path = Path(ed_info.get("path") or item.get("edited_path", ""))
        ed_name = ed_info.get("filename") or item.get("edited_filename") or path.name
        if not path.is_file():
            rejected_count += 1
            continue
        res = load_image_safe(path, max_side=1280, prefer_embedded_preview=True)
        if not res.ok or res.image is None:
            rejected_count += 1
            continue
        arr = np.asarray(res.image.convert("RGB"), dtype=np.uint8)
        sc = score_gt_sharpness(
            arr,
            min_dim=min_dim,
            min_tenengrad=min_tenengrad,
            min_lap_var=min_lap_var,
        )
        entry = {
            "item_id": item.get("id"),
            "filename": ed_name,
            "path": str(path),
            "review_status": status,
            "is_confirmed_pair": status == "confirmed" and bool(item.get("matched_raw_id")),
            "matched_raw_id": item.get("matched_raw_id"),
            **sc,
        }
        candidates.append(entry)
        if sc["accepted"]:
            accepted.append(entry)
        else:
            rejected_count += 1

    fallback_used = False
    if not accepted and candidates:
        fallback_used = True
        candidates_sorted = sorted(candidates, key=lambda x: x["sharpness_score"], reverse=True)
        accepted = candidates_sorted[: max(1, min(len(candidates_sorted), 8))]

    return {
        "total_scanned": len(candidates),
        "accepted_count": len(accepted),
        "rejected_count": max(0, len(candidates) - len(accepted)),
        "fallback_used": fallback_used,
        "min_dim": min_dim,
        "min_tenengrad": min_tenengrad,
        "items": accepted,
    }


def _to_luma_f64(rgb_u8: np.ndarray) -> np.ndarray:
    arr = rgb_u8.astype(np.float64)
    return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]


def _sobel_mag_zero_mean(y: np.ndarray) -> np.ndarray:
    gx = (
        -y[:-2, :-2]
        + y[:-2, 2:]
        - 2.0 * y[1:-1, :-2]
        + 2.0 * y[1:-1, 2:]
        - y[2:, :-2]
        + y[2:, 2:]
    )
    gy = (
        -y[:-2, :-2]
        - 2.0 * y[:-2, 1:-1]
        - y[:-2, 2:]
        + y[2:, :-2]
        + 2.0 * y[2:, 1:-1]
        + y[2:, 2:]
    )
    mag = np.hypot(gx, gy)
    return mag - float(mag.mean())


def _phase_corr_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """2D FFT phase correlation shift estimate with parabolic sub-pixel refinement."""
    h, w = a.shape
    win_y = np.hanning(h)[:, None]
    win_x = np.hanning(w)[None, :]
    win = win_y * win_x
    fa = np.fft.rfft2((a - a.mean()) * win)
    fb = np.fft.rfft2((b - b.mean()) * win)
    cross = fa * np.conj(fb)
    denom = np.abs(cross)
    cross = cross / np.maximum(denom, 1e-9)
    cc = np.fft.irfft2(cross, s=(h, w))
    iy, ix = np.unravel_index(int(np.argmax(cc)), cc.shape)

    def _subpix(prev_v: float, cur_v: float, next_v: float) -> float:
        d = prev_v - 2.0 * cur_v + next_v
        if abs(d) < 1e-9:
            return 0.0
        return max(-0.5, min(0.5, 0.5 * (prev_v - next_v) / d))

    dy_sub = _subpix(float(cc[(iy - 1) % h, ix]), float(cc[iy, ix]), float(cc[(iy + 1) % h, ix]))
    dx_sub = _subpix(float(cc[iy, (ix - 1) % w]), float(cc[iy, ix]), float(cc[iy, (ix + 1) % w]))
    dy = float(iy - h if iy > h // 2 else iy) + dy_sub
    dx = float(ix - w if ix > w // 2 else ix) + dx_sub
    return dx, dy


def _structural_ssim_luma(a: np.ndarray, b: np.ndarray) -> float:
    """Normalized structural SSIM term on luma to tolerate color/tone grading shifts."""
    mu_a = gaussian_filter(a, sigma=1.5)
    mu_b = gaussian_filter(b, sigma=1.5)
    sig_a = np.maximum(0.0, gaussian_filter(a * a, sigma=1.5) - mu_a * mu_a)
    sig_b = np.maximum(0.0, gaussian_filter(b * b, sigma=1.5) - mu_b * mu_b)
    sig_ab = gaussian_filter(a * b, sigma=1.5) - mu_a * mu_b
    c2 = (0.03 * 255.0) ** 2
    ssim_map = (2.0 * sig_ab + c2) / (sig_a + sig_b + c2)
    return float(np.mean(ssim_map))


def check_strict_pair_alignment(
    raw_rgb: np.ndarray,
    edited_rgb: np.ndarray,
    *,
    max_shift_px: float = 1.5,
    min_edge_corr: float = 0.80,
    min_ssim: float = 0.82,
) -> dict[str, Any]:
    """3-gate alignment check preventing crop/liquify/retouch blurring in Track 2-B."""
    if raw_rgb.shape[:2] != edited_rgb.shape[:2]:
        return {
            "passed": False,
            "reason": "shape_mismatch",
            "shift_px": 999.0,
            "edge_corr": 0.0,
            "ssim": 0.0,
        }
    ya = _to_luma_f64(raw_rgb)
    yb = _to_luma_f64(edited_rgb)

    dx, dy = _phase_corr_shift(ya, yb)
    shift_px = float(math.hypot(dx, dy))

    ea = _sobel_mag_zero_mean(ya)
    eb = _sobel_mag_zero_mean(yb)
    norm_a = float(np.linalg.norm(ea))
    norm_b = float(np.linalg.norm(eb))
    edge_corr = float(np.sum(ea * eb) / max(1e-9, norm_a * norm_b)) if (norm_a > 1e-6 and norm_b > 1e-6) else 0.0

    # Zero-mean normalized luma SSIM tolerates exposure/WB styling while catching spatial shifts
    ya_n = (ya - ya.mean()) / max(1.0, float(ya.std())) * 40.0 + 128.0
    yb_n = (yb - yb.mean()) / max(1.0, float(yb.std())) * 40.0 + 128.0
    ssim_val = _structural_ssim_luma(ya_n, yb_n)

    passed = (shift_px <= max_shift_px) and (edge_corr >= min_edge_corr) and (ssim_val >= min_ssim)
    return {
        "passed": bool(passed),
        "shift_dx": round(dx, 3),
        "shift_dy": round(dy, 3),
        "shift_px": round(shift_px, 3),
        "edge_corr": round(edge_corr, 4),
        "ssim": round(ssim_val, 4),
    }


def sample_detail_weighted_crop(
    rgb_u8: np.ndarray,
    crop_size: int,
    rng: np.random.Generator,
    *,
    candidates: int = 4,
    augment: bool = True,
) -> np.ndarray:
    """Sample a square crop preferring high-detail / skin regions over flat empty bokeh."""
    h, w, _ = rgb_u8.shape
    if h < crop_size or w < crop_size:
        pad_h = max(0, crop_size - h)
        pad_w = max(0, crop_size - w)
        rgb_u8 = np.pad(rgb_u8, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        h, w, _ = rgb_u8.shape

    best_crop: Optional[np.ndarray] = None
    best_score = -1.0
    max_y = max(0, h - crop_size)
    max_x = max(0, w - crop_size)

    for _ in range(max(1, candidates)):
        y0 = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
        x0 = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
        crop = rgb_u8[y0 : y0 + crop_size, x0 : x0 + crop_size, :3]
        if candidates == 1:
            best_crop = crop
            break
        sub = crop[::2, ::2].astype(np.float32)
        y = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
        cb = -0.168736 * sub[:, :, 0] - 0.331264 * sub[:, :, 1] + 0.5 * sub[:, :, 2] + 128.0
        cr = 0.5 * sub[:, :, 0] - 0.418688 * sub[:, :, 1] - 0.081312 * sub[:, :, 2] + 128.0
        gx = np.abs(y[:, 1:] - y[:, :-1]).mean() if y.shape[1] > 1 else 0.0
        gy = np.abs(y[1:, :] - y[:-1, :]).mean() if y.shape[0] > 1 else 0.0
        skin_ratio = float(
            np.mean((cb >= 77.0) & (cb <= 127.0) & (cr >= 133.0) & (cr <= 173.0) & (y > 45.0) & (y < 230.0))
        )
        score = float(gx + gy) + skin_ratio * 8.0 + float(rng.uniform(0.0, 1.5))
        if score > best_score:
            best_score = score
            best_crop = crop

    assert best_crop is not None
    out = np.ascontiguousarray(best_crop, dtype=np.uint8)
    if augment:
        k = int(rng.integers(0, 4))
        if k:
            out = np.rot90(out, k)
        if rng.random() < 0.5:
            out = out[:, ::-1, :]
        out = np.ascontiguousarray(out, dtype=np.uint8)
    return out


def _make_gaussian_psf(ksize: int, sigma_x: float, sigma_y: float, angle: float) -> np.ndarray:
    half = ksize // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
    ca = math.cos(angle)
    sa = math.sin(angle)
    xr = ca * xx + sa * yy
    yr = -sa * xx + ca * yy
    k = np.exp(-0.5 * ((xr / max(0.15, sigma_x)) ** 2 + (yr / max(0.15, sigma_y)) ** 2))
    k /= max(1e-8, float(k.sum()))
    return k.astype(np.float32)


def _make_motion_psf(ksize: int, angle: float) -> np.ndarray:
    k = np.zeros((ksize, ksize), dtype=np.float32)
    half = ksize // 2
    ca = math.cos(angle)
    sa = math.sin(angle)
    steps = ksize * 4
    for i in range(steps):
        t = -half + (i / max(1, steps - 1)) * (ksize - 1)
        x = int(round(half + ca * t))
        y = int(round(half + sa * t))
        if 0 <= x < ksize and 0 <= y < ksize:
            k[y, x] += 1.0
    if k.sum() <= 0:
        k[half, half] = 1.0
    k /= float(k.sum())
    return k


class SyntheticDegrader:
    """Realistic camera degradation: PSF blur -> optional 2x downscale -> Poisson-Gaussian noise -> JPEG."""

    _PRESET_PARAMS: dict[str, dict[str, float]] = {
        "light": {
            "blur_prob": 0.45,
            "sigma_max": 1.1,
            "motion_prob": 0.15,
            "shot_max": 0.008,
            "read_max": 0.018,
            "chroma_max": 0.016,
            "jpeg_min": 76,
            "jpeg_max": 95,
            "double_jpeg_prob": 0.10,
        },
        "medium": {
            "blur_prob": 0.65,
            "sigma_max": 1.8,
            "motion_prob": 0.25,
            "shot_max": 0.020,
            "read_max": 0.040,
            "chroma_max": 0.032,
            "jpeg_min": 60,
            "jpeg_max": 90,
            "double_jpeg_prob": 0.22,
        },
        "heavy": {
            "blur_prob": 0.80,
            "sigma_max": 2.4,
            "motion_prob": 0.35,
            "shot_max": 0.038,
            "read_max": 0.068,
            "chroma_max": 0.050,
            "jpeg_min": 48,
            "jpeg_max": 82,
            "double_jpeg_prob": 0.35,
        },
    }

    def __init__(self, preset: DegradationPreset = "medium", scale: int = 1) -> None:
        if preset not in self._PRESET_PARAMS:
            raise ValueError(f"Unsupported degradation preset '{preset}'.")
        if scale not in (1, 2):
            raise ValueError(f"Unsupported scale {scale}. Expected 1 or 2.")
        self.preset = preset
        self.scale = scale
        self.cfg = self._PRESET_PARAMS[preset]

    def __call__(self, gt_u8: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        img = gt_u8[:, :, :3].astype(np.float32) / 255.0

        # 1. Optical defocus or mild directional motion blur PSF
        if rng.random() < self.cfg["blur_prob"]:
            ksize = int(rng.choice([3, 5, 7]))
            if rng.random() < self.cfg["motion_prob"]:
                kernel = _make_motion_psf(ksize, float(rng.uniform(0.0, math.pi)))
            else:
                sx = float(rng.uniform(0.35, self.cfg["sigma_max"]))
                sy = float(rng.uniform(0.35, self.cfg["sigma_max"]))
                kernel = _make_gaussian_psf(ksize, sx, sy, float(rng.uniform(0.0, math.pi)))
            for c in range(3):
                img[:, :, c] = convolve(img[:, :, c], kernel, mode="reflect")

        # 2. If 2x SR mode, random downscale before sensor noise & JPEG compression
        if self.scale == 2:
            h, w, _ = img.shape
            nh = max(16, h // 2)
            nw = max(16, w // 2)
            interp = rng.choice(
                [Image.Resampling.BICUBIC, Image.Resampling.BILINEAR, Image.Resampling.BOX]
            )
            pil_down = Image.fromarray(
                np.clip(img * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8), mode="RGB"
            ).resize((nw, nh), interp)
            img = np.asarray(pil_down, dtype=np.float32) / 255.0

        # 3. High-ISO Poisson shot + Gaussian read noise + correlated Cb/Cr chroma blotches
        shot_std = float(rng.uniform(0.0, self.cfg["shot_max"]))
        read_std = float(rng.uniform(0.002, self.cfg["read_max"]))
        noise_var = np.maximum(0.0, img) * shot_std * shot_std + read_std * read_std
        img = img + rng.normal(0.0, 1.0, size=img.shape).astype(np.float32) * np.sqrt(noise_var)

        if rng.random() < 0.75:
            chroma_std = float(rng.uniform(0.002, self.cfg["chroma_max"]))
            c_sigma = float(rng.uniform(0.8, 1.8))
            cb_n = gaussian_filter(rng.normal(0.0, chroma_std, size=img.shape[:2]).astype(np.float32), sigma=c_sigma)
            cr_n = gaussian_filter(rng.normal(0.0, chroma_std, size=img.shape[:2]).astype(np.float32), sigma=c_sigma)
            img[:, :, 0] += 1.402 * cr_n
            img[:, :, 1] += -0.344136 * cb_n - 0.714136 * cr_n
            img[:, :, 2] += 1.772 * cb_n

        u8 = np.clip(np.floor(img * 255.0 + 0.5), 0.0, 255.0).astype(np.uint8)

        # 4. In-memory JPEG compression (plus optional 2nd pass)
        pil_img = Image.fromarray(u8, mode="RGB")
        q1 = int(rng.integers(int(self.cfg["jpeg_min"]), int(self.cfg["jpeg_max"]) + 1))
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=q1)
        buf.seek(0)
        pil_img = Image.open(buf).convert("RGB")
        if rng.random() < self.cfg["double_jpeg_prob"]:
            q2 = int(rng.integers(int(self.cfg["jpeg_min"]), int(self.cfg["jpeg_max"]) + 1))
            buf2 = io.BytesIO()
            pil_img.save(buf2, format="JPEG", quality=q2)
            buf2.seek(0)
            pil_img = Image.open(buf2).convert("RGB")

        return np.asarray(pil_img, dtype=np.uint8)
