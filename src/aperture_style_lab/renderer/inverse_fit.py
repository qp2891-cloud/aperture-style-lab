"""GPU/CPU differentiable slider inverse fitting & `reference_only` Style Prior.

Recovers optimal Aperture sliders per confirmed (raw <-> edited) pair using
AdamW + CosineAnnealingLR over ApertureTorchRenderer(exact_js=False).
Cropped/misaligned pairs automatically fall back to `histogram_only` fitting.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..config import DEFAULT_PROFILE, get_profile_keys, load_contract
from ..dataset.matcher import compute_edge_descriptor
from ..dataset.store import DatasetStore
from ..features.extractor import (
    FEATURE_HEIGHT,
    FEATURE_WIDTH,
    compute_heuristic_base,
    extract_features_from_pil,
)
from ..io.image_loader import load_image_safe
from .aperture_torch import ApertureTorchRenderer, sliders_tensor_to_dict


def _resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _pil_to_tensor(img: Image.Image, device: torch.device) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def _resize_long_side(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side:
        return img.convert("RGB")
    scale = max_side / float(max(w, h))
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    return img.convert("RGB").resize((nw, nh), Image.Resampling.LANCZOS)


def _pil_to_gray_u8(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.convert("RGB"), dtype=np.float64)
    y = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    return np.clip(np.floor(y + 0.5), 0, 255).astype(np.uint8)


def rgb_to_lab_torch(rgb: torch.Tensor) -> torch.Tensor:
    """Convert sRGB (B,3,H,W) in [0,1] to normalized CIELAB (L/100, a/128, b/128)."""
    x = rgb.clamp(0.0, 1.0)
    lin = torch.where(
        x <= 0.04045,
        x / 12.92,
        torch.pow(((x + 0.055) / 1.055).clamp_min(1e-6), 2.4),
    )
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
    # sRGB D65 -> XYZ normalized by white point (0.95047, 1.0, 1.08883)
    xn = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    yn = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    zn = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    delta = 6.0 / 29.0
    delta3 = delta ** 3
    inv_3d2 = 1.0 / (3.0 * delta * delta)

    def _f(t: torch.Tensor) -> torch.Tensor:
        return torch.where(
            t > delta3,
            torch.pow(t.clamp_min(1e-6), 1.0 / 3.0),
            t * inv_3d2 + (4.0 / 29.0),
        )

    fx, fy, fz = _f(xn), _f(yn), _f(zn)
    l_ch = (116.0 * fy - 16.0) / 100.0
    a_ch = (500.0 * (fx - fy)) / 128.0
    b_ch = (200.0 * (fy - fz)) / 128.0
    return torch.cat([l_ch, a_ch, b_ch], dim=1)


def _gaussian_window(window_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g = g / g.sum()
    w2d = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
    return w2d.repeat(3, 1, 1, 1)


def ssim_loss_torch(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Differentiable 1 - SSIM loss over (B,3,H,W) images in [0,1]."""
    _, _, h, w = pred.shape
    ws = min(window_size, h, w)
    if ws % 2 == 0:
        ws = max(3, ws - 1)
    win = _gaussian_window(ws, 1.5, pred.device, pred.dtype)
    pad = ws // 2

    mu1 = F.conv2d(pred, win, padding=pad, groups=3)
    mu2 = F.conv2d(target, win, padding=pad, groups=3)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2

    sig1_sq = (F.conv2d(pred * pred, win, padding=pad, groups=3) - mu1_sq).clamp_min(0.0)
    sig2_sq = (F.conv2d(target * target, win, padding=pad, groups=3) - mu2_sq).clamp_min(0.0)
    sig12 = F.conv2d(pred * target, win, padding=pad, groups=3) - mu12

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2.0 * mu12 + c1) * (2.0 * sig12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sig1_sq + sig2_sq + c2)
    ssim_map = num / den.clamp_min(1e-6)
    return 1.0 - ssim_map.mean()


def soft_histogram_torch(rgb: torch.Tensor, n_bins: int = 32) -> torch.Tensor:
    """Differentiable Gaussian RBF soft histogram over R, G, B, and BT.601 luma.

    Returns shape (4, n_bins) averaged across batch & spatial dims.
    """
    device, dtype = rgb.device, rgb.dtype
    y = rgb[:, 0:1] * 0.299 + rgb[:, 1:2] * 0.587 + rgb[:, 2:3] * 0.114
    rgby = torch.cat([rgb, y], dim=1)  # (B, 4, H, W)
    # Downsample slightly for fast histogram computation on large frames
    if rgby.shape[2] * rgby.shape[3] > 128 * 128:
        rgby = F.interpolate(rgby, size=(96, 128), mode="bilinear", align_corners=False)
    flat = rgby.permute(1, 0, 2, 3).reshape(4, -1).clamp(0.0, 1.0)  # (4, N)
    centers = torch.linspace(0.0, 1.0, n_bins, device=device, dtype=dtype)[None, None, :]  # (1, 1, K)
    sigma = 1.0 / float(n_bins)
    diff = flat.unsqueeze(-1) - centers  # (4, N, K)
    weights = torch.exp(-0.5 * (diff / sigma) ** 2)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return weights.mean(dim=1)  # (4, K)


def _lab_moments(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lab = rgb_to_lab_torch(rgb)
    flat = lab.permute(1, 0, 2, 3).reshape(3, -1)
    mean = flat.mean(dim=1)
    std = torch.sqrt(flat.var(dim=1, unbiased=False) + 1e-6)
    return mean, std


@dataclass
class StylePrior:
    count: int
    lab_mean: torch.Tensor
    lab_std: torch.Tensor
    luma_quantiles: torch.Tensor
    soft_hist: torch.Tensor

    def to(self, device: torch.device) -> "StylePrior":
        return StylePrior(
            count=self.count,
            lab_mean=self.lab_mean.to(device),
            lab_std=self.lab_std.to(device),
            luma_quantiles=self.luma_quantiles.to(device),
            soft_hist=self.soft_hist.to(device),
        )


def build_style_prior(
    ref_paths: list[Path | str],
    device: torch.device | str = "cpu",
    max_side: int = 256,
) -> Optional[StylePrior]:
    """Compute aggregate style distribution statistics from `reference_only` photos."""
    dev = torch.device(device)
    lab_means: list[torch.Tensor] = []
    lab_stds: list[torch.Tensor] = []
    q_list: list[torch.Tensor] = []
    hist_list: list[torch.Tensor] = []
    q_levels = torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90], device=dev, dtype=torch.float32)

    with torch.no_grad():
        for rp in ref_paths:
            res = load_image_safe(Path(rp), max_side=max_side, prefer_embedded_preview=True)
            if not res.ok or res.image is None:
                continue
            t = _pil_to_tensor(res.image, dev)
            lm, ls = _lab_moments(t)
            y = (t[:, 0] * 0.299 + t[:, 1] * 0.587 + t[:, 2] * 0.114).reshape(-1).clamp(0.0, 1.0)
            qs = torch.quantile(y, q_levels)
            sh = soft_histogram_torch(t, n_bins=32)
            lab_means.append(lm)
            lab_stds.append(ls)
            q_list.append(qs)
            hist_list.append(sh)

    if not lab_means:
        return None
    return StylePrior(
        count=len(lab_means),
        lab_mean=torch.stack(lab_means).mean(dim=0).detach(),
        lab_std=torch.stack(lab_stds).mean(dim=0).detach(),
        luma_quantiles=torch.stack(q_list).mean(dim=0).detach(),
        soft_hist=torch.stack(hist_list).mean(dim=0).detach(),
    )


def style_prior_loss(pred: torch.Tensor, prior: StylePrior) -> torch.Tensor:
    """Compute distribution alignment loss toward `reference_only` StylePrior."""
    lm, ls = _lab_moments(pred)
    y = (pred[:, 0] * 0.299 + pred[:, 1] * 0.587 + pred[:, 2] * 0.114).reshape(-1).clamp(0.0, 1.0)
    q_levels = torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90], device=pred.device, dtype=pred.dtype)
    qs = torch.quantile(y, q_levels)
    sh = soft_histogram_torch(pred, n_bins=prior.soft_hist.shape[-1])
    return (
        F.l1_loss(lm, prior.lab_mean)
        + F.l1_loss(ls, prior.lab_std)
        + F.l1_loss(qs, prior.luma_quantiles)
        + 4.0 * F.l1_loss(sh, prior.soft_hist)
    )


def check_pair_alignment(raw_img: Image.Image, edit_img: Image.Image) -> tuple[str, float]:
    """Classify pair as 'aligned' or 'histogram_only' using aspect ratio + edge correlation."""
    rw, rh = raw_img.size
    ew, eh = edit_img.size
    ar_r = rw / max(1.0, float(rh))
    ar_e = ew / max(1.0, float(eh))
    ar_diff = abs(ar_r - ar_e) / max(ar_r, ar_e)

    e_r = compute_edge_descriptor(_pil_to_gray_u8(raw_img))
    e_e = compute_edge_descriptor(_pil_to_gray_u8(edit_img))
    corr = float(np.dot(e_r, e_e))
    if ar_diff <= 0.08 and corr >= 0.55:
        return "aligned", round(corr, 4)
    return "histogram_only", round(corr, 4)


def _decode_params(z: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    return lo + (hi - lo) * torch.sigmoid(z)


def _encode_params_init(init_vals: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    u = ((init_vals - lo) / (hi - lo)).clamp(1e-3, 1.0 - 1e-3)
    return torch.log(u / (1.0 - u))


def _compute_psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.9
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def fit_single_pair(
    raw_img: Image.Image,
    edit_img: Image.Image,
    *,
    profile: str = DEFAULT_PROFILE,
    steps: int = 220,
    resolution: int = 384,
    lr: float = 0.08,
    prior: Optional[StylePrior] = None,
    prior_weight: float = 0.08,
    reg_weight: float = 0.004,
    device: str = "auto",
) -> dict[str, Any]:
    """Invert optimal Aperture sliders from a single (raw, edited) PIL image pair."""
    dev = _resolve_device(device)
    keys = get_profile_keys(profile)
    contract = load_contract()
    specs = contract["slider_specs"]
    lo = torch.tensor([float(specs[k]["min"]) for k in keys], device=dev, dtype=torch.float32)
    hi = torch.tensor([float(specs[k]["max"]) for k in keys], device=dev, dtype=torch.float32)

    align_mode, edge_corr = check_pair_alignment(raw_img, edit_img)

    # Extract 68D feature vector & warm-start heuristic from 160x120 raw
    raw_160 = raw_img.convert("RGB").resize((FEATURE_WIDTH, FEATURE_HEIGHT), Image.Resampling.BILINEAR)
    raw_160_np = np.asarray(raw_160, dtype=np.uint8)
    feat_68d = extract_features_from_pil(raw_img)
    heur = compute_heuristic_base(raw_160_np)

    edit_work = _resize_long_side(edit_img, resolution)
    if align_mode == "aligned":
        raw_work = raw_img.convert("RGB").resize(edit_work.size, Image.Resampling.LANCZOS)
    else:
        raw_work = _resize_long_side(raw_img, resolution)

    raw_t = _pil_to_tensor(raw_work, dev)
    edit_t = _pil_to_tensor(edit_work, dev)

    # Warm-start unconstrained logits from 0.35 * heuristic_base (sharp starts near 0)
    init_list = []
    for k in keys:
        if k == "sharp":
            init_list.append(2.0)
        else:
            init_list.append(max(-85.0, min(85.0, 0.35 * float(heur.get(k, 0.0)))))
    init_vals = torch.tensor(init_list, device=dev, dtype=torch.float32)
    z = torch.nn.Parameter(_encode_params_init(init_vals, lo, hi))

    renderer = ApertureTorchRenderer(profile=profile).to(dev)
    opt = torch.optim.AdamW([z], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)

    local_prior = prior.to(dev) if prior is not None else None
    with torch.no_grad():
        edit_hist = soft_histogram_torch(edit_t, n_bins=32)
        edit_lab_m, edit_lab_s = _lab_moments(edit_t)

    best_loss = float("inf")
    best_params: Optional[torch.Tensor] = None

    for _ in range(max(1, steps)):
        opt.zero_grad()
        params = _decode_params(z, lo, hi)
        pred = renderer(raw_t, params, exact_js=False, include_detail=True)

        norm_p = params / 100.0
        reg_loss = reg_weight * (norm_p * norm_p).mean()
        p_hist = soft_histogram_torch(pred, n_bins=32)
        hist_loss = 4.0 * F.l1_loss(p_hist, edit_hist)

        if align_mode == "aligned":
            l1_rgb = F.l1_loss(pred, edit_t)
            l1_lab = F.l1_loss(rgb_to_lab_torch(pred), rgb_to_lab_torch(edit_t))
            ssim_l = ssim_loss_torch(pred, edit_t)
            loss = 0.35 * l1_rgb + 0.65 * l1_lab + 0.25 * ssim_l + 0.25 * hist_loss + reg_loss
        else:
            pm, ps = _lab_moments(pred)
            moment_loss = F.l1_loss(pm, edit_lab_m) + F.l1_loss(ps, edit_lab_s)
            loss = hist_loss + 0.5 * moment_loss + reg_loss

        if local_prior is not None and prior_weight > 0.0:
            loss = loss + prior_weight * style_prior_loss(pred, local_prior)

        val = float(loss.detach().item())
        if math.isfinite(val) and val < best_loss:
            best_loss = val
            best_params = params.detach().clone()

        loss.backward()
        torch.nn.utils.clip_grad_norm_([z], 5.0)
        opt.step()
        sched.step()

    if best_params is None:
        best_params = _decode_params(z.detach(), lo, hi)

    sliders_out = sliders_tensor_to_dict(best_params, profile=profile, round_values=True)

    # Evaluate final metrics in exact_js=True mode
    with torch.no_grad():
        exact_pred = renderer(raw_t, sliders_out, exact_js=True, include_detail=True)
        pred_u8 = np.clip(
            np.floor(exact_pred.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5),
            0,
            255,
        ).astype(np.uint8)
        edit_u8 = np.clip(
            np.floor(edit_t.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5),
            0,
            255,
        ).astype(np.uint8)
        final_hist_l1 = float(F.l1_loss(soft_histogram_torch(exact_pred, 32), edit_hist).item())

    if align_mode == "aligned":
        mae_u8 = float(np.mean(np.abs(pred_u8.astype(np.float64) - edit_u8.astype(np.float64))))
        psnr_db = _compute_psnr_u8(pred_u8, edit_u8)
        with torch.no_grad():
            ssim_val = float(1.0 - ssim_loss_torch(exact_pred, edit_t).item())
    else:
        mae_u8 = -1.0
        psnr_db = -1.0
        ssim_val = -1.0

    return {
        "profile": profile,
        "alignment_mode": align_mode,
        "edge_corr": edge_corr,
        "sliders": sliders_out,
        "heuristic_base": heur,
        "feature_68d": [round(float(v), 6) for v in feat_68d.tolist()],
        "metrics": {
            "final_loss": round(best_loss, 5),
            "mae_u8": round(mae_u8, 3) if mae_u8 >= 0 else None,
            "psnr_db": round(psnr_db, 2) if psnr_db >= 0 else None,
            "ssim": round(ssim_val, 4) if ssim_val >= 0 else None,
            "hist_l1": round(final_hist_l1, 5),
        },
        "work_size": list(raw_work.size),
    }


def _fits_path(store: DatasetStore, dataset_name: str, profile: str) -> Path:
    ds_file = store._dataset_path(dataset_name)
    return ds_file.parent / f"fits_{profile}.json"


def load_fits(store: DatasetStore, dataset_name: str, profile: str = DEFAULT_PROFILE) -> dict[str, Any]:
    path = _fits_path(store, dataset_name, profile)
    if not path.is_file():
        raise FileNotFoundError(f"Fits file not found for dataset '{dataset_name}' ({profile}).")
    return json.loads(path.read_text(encoding="utf-8"))


def fit_dataset(
    store: DatasetStore,
    dataset_name: str,
    *,
    profile: str = DEFAULT_PROFILE,
    steps: int = 220,
    resolution: int = 384,
    lr: float = 0.08,
    prior_weight: float = 0.08,
    reg_weight: float = 0.004,
    device: str = "auto",
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> dict[str, Any]:
    """Run inverse fitting on all confirmed pairs of a dataset with reference_only Style Prior."""
    dataset = store.load(dataset_name)
    dev = _resolve_device(device)

    confirmed = [
        it for it in dataset.get("items", [])
        if it.get("review_status") == "confirmed" and it.get("matched_raw_path")
    ]
    if not confirmed:
        raise ValueError(
            f"Dataset '{dataset_name}' has no confirmed pairs. Confirm pairs in Step 1 first."
        )

    ref_paths = [
        Path(it["edited"]["path"])
        for it in dataset.get("items", [])
        if it.get("review_status") == "reference_only" and it.get("edited", {}).get("path")
    ]
    prior = build_style_prior(ref_paths, device=dev, max_side=256) if ref_paths else None

    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    total = len(confirmed)

    for idx, it in enumerate(confirmed, start=1):
        edit_path = Path(it["edited"]["path"])
        raw_path = Path(it["matched_raw_path"])
        if progress_cb is not None:
            progress_cb(idx, total, edit_path.name)

        r_raw = load_image_safe(raw_path, max_side=max(resolution * 2, 768), prefer_embedded_preview=True)
        r_edit = load_image_safe(edit_path, max_side=max(resolution * 2, 768), prefer_embedded_preview=True)
        if not r_raw.ok or r_raw.image is None:
            errors.append({"item_id": it["id"], "filename": raw_path.name, "error": r_raw.warning or "raw load failed"})
            continue
        if not r_edit.ok or r_edit.image is None:
            errors.append({"item_id": it["id"], "filename": edit_path.name, "error": r_edit.warning or "edit load failed"})
            continue

        fit_res = fit_single_pair(
            r_raw.image,
            r_edit.image,
            profile=profile,
            steps=steps,
            resolution=resolution,
            lr=lr,
            prior=prior,
            prior_weight=prior_weight,
            reg_weight=reg_weight,
            device=str(dev),
        )
        fit_res["item_id"] = it["id"]
        fit_res["raw_path"] = str(raw_path)
        fit_res["raw_filename"] = it.get("matched_raw_filename") or raw_path.name
        fit_res["edited_path"] = str(edit_path)
        fit_res["edited_filename"] = it["edited"]["filename"]
        results.append(fit_res)

    aligned_metrics = [r["metrics"] for r in results if r["alignment_mode"] == "aligned" and r["metrics"]["psnr_db"] is not None]
    avg_psnr = round(float(np.mean([m["psnr_db"] for m in aligned_metrics])), 2) if aligned_metrics else None
    avg_mae = round(float(np.mean([m["mae_u8"] for m in aligned_metrics])), 3) if aligned_metrics else None

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "dataset_name": dataset["name"],
        "profile": profile,
        "device": str(dev),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "hyperparams": {
            "steps": steps,
            "resolution": resolution,
            "lr": lr,
            "prior_weight": prior_weight,
            "reg_weight": reg_weight,
        },
        "summary": {
            "fitted_count": len(results),
            "aligned_count": len(aligned_metrics),
            "histogram_only_count": len(results) - len(aligned_metrics),
            "reference_only_prior_count": prior.count if prior is not None else 0,
            "error_count": len(errors),
            "avg_psnr_db": avg_psnr,
            "avg_mae_u8": avg_mae,
        },
        "items": results,
        "errors": errors,
    }

    target = _fits_path(store, dataset["name"], profile)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)
    return payload
