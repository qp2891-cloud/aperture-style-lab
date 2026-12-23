"""Track 2-B HD pixel model fine-tuner (RTX 5070 Ti bf16 AMP + EMA, CPU-safe smoke fallback)."""

from __future__ import annotations

import copy
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
from PIL import Image

from ..config import EXPORTS_DIR
from ..dataset.store import DatasetStore, sanitize_dataset_name
from ..io.image_loader import load_image_safe
from .degradation import (
    DegradationPreset,
    SyntheticDegrader,
    check_strict_pair_alignment,
    collect_gt_pool,
    sample_detail_weighted_crop,
)
from .losses import HdRestorationLoss
from .pixel_export import export_hd_pixel_package
from .pixel_models import (
    NAFNetLite1x,
    SPANLite2x,
    build_hd_pixel_model,
    load_hd_pixel_checkpoint,
    save_hd_pixel_checkpoint,
)


def hd_pixel_dir(store: DatasetStore, dataset_name: str, hd_model_name: str) -> Path:
    safe_model = sanitize_dataset_name(hd_model_name)
    return store._dataset_path(dataset_name).parent / "hd_pixel" / safe_model


def hd_pixel_checkpoint_path(store: DatasetStore, dataset_name: str, hd_model_name: str) -> Path:
    return hd_pixel_dir(store, dataset_name, hd_model_name) / "hd_pixel.pt"


def hd_pixel_report_path(store: DatasetStore, dataset_name: str, hd_model_name: str) -> Path:
    return hd_pixel_dir(store, dataset_name, hd_model_name) / "hd_pixel_report.json"


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _psnr_np(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.9
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def _load_rgb_u8(path: Path, max_side: int = 1024) -> np.ndarray:
    res = load_image_safe(path, max_side=max_side, prefer_embedded_preview=True)
    if not res.ok or res.image is None:
        raise ValueError(res.warning or f"Failed to load image: {path}")
    return np.asarray(res.image.convert("RGB"), dtype=np.uint8)


def _collect_aligned_real_pairs(
    ds: dict[str, Any],
    *,
    max_pairs: int = 12,
    max_side: int = 1024,
) -> list[tuple[np.ndarray, np.ndarray]]:
    raw_by_id = {str(r["id"]): r for r in ds.get("raw_files", [])}
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for item in ds.get("items", []):
        if len(pairs) >= max_pairs:
            break
        if item.get("review_status") != "confirmed":
            continue
        raw_id = item.get("matched_raw_id")
        if not raw_id or str(raw_id) not in raw_by_id:
            continue
        raw_path = Path(raw_by_id[str(raw_id)]["path"])
        ed_info = item.get("edited") or {}
        ed_path = Path(ed_info.get("path") or item.get("edited_path", ""))
        if not raw_path.is_file() or not ed_path.is_file():
            continue
        try:
            raw_u8 = _load_rgb_u8(raw_path, max_side=max_side)
            ed_u8 = _load_rgb_u8(ed_path, max_side=max_side)
        except Exception:
            continue
        align = check_strict_pair_alignment(raw_u8, ed_u8)
        if align["passed"]:
            pairs.append((raw_u8, ed_u8))
    return pairs


def _u8_to_tensor(u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(u8, dtype=np.float32) / 255.0).permute(2, 0, 1)


def _tensor_to_u8(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0
    return np.clip(np.floor(arr + 0.5), 0.0, 255.0).astype(np.uint8)


def train_hd_pixel_model(
    store: DatasetStore,
    dataset_name: str,
    hd_model_name: str,
    *,
    arch: str = "nafnet_lite_1x",
    preset: DegradationPreset = "medium",
    steps: int = 80,
    batch_size: int = 4,
    patch_size: int = 128,
    lr: float = 2e-4,
    width: Optional[int] = None,
    channels: Optional[int] = None,
    real_pair_ratio: float = 0.0,
    perceptual_mode: str = "auto",
    warm_start_checkpoint: Optional[Path | str] = None,
    min_gt_dim: int = 512,
    device: str = "auto",
    exports_dir: Path | str | None = None,
    seed: int = 42,
    progress_cb: Optional[Callable[[int, int, float], None]] = None,
) -> dict[str, Any]:
    """Fine-tune NAFNetLite1x or SPANLite2x with synthetic degradation (+ optional aligned real pairs)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = _resolve_device(device)
    ds = store.load(dataset_name)
    safe_model = sanitize_dataset_name(hd_model_name)

    pool = collect_gt_pool(ds, min_dim=min_gt_dim)
    if not pool["items"]:
        raise ValueError("No GT images found in dataset for Track 2-B training.")

    gt_images: list[np.ndarray] = []
    for entry in pool["items"][:32]:
        try:
            gt_images.append(_load_rgb_u8(Path(entry["path"]), max_side=1024))
        except Exception:
            continue
    if not gt_images:
        raise ValueError("Failed to decode any GT images from dataset pool.")

    scale = 1 if arch == "nafnet_lite_1x" else 2
    align_to = 16 if scale == 1 else 8
    ps = max(align_to * 2, (int(patch_size) // align_to) * align_to)
    if scale == 2 and (ps // 2) % align_to != 0:
        ps = max(align_to * 4, ((ps + align_to * 2 - 1) // (align_to * 2)) * (align_to * 2))

    degrader = SyntheticDegrader(preset=preset, scale=scale)
    real_pairs = _collect_aligned_real_pairs(ds) if (real_pair_ratio > 0.0 and scale == 1) else []

    if warm_start_checkpoint:
        model, _ = load_hd_pixel_checkpoint(warm_start_checkpoint, device=dev)
        if model.arch != arch:
            raise ValueError(f"Warm-start checkpoint arch '{model.arch}' != requested '{arch}'.")
    else:
        kwargs: dict[str, Any] = {}
        if arch == "nafnet_lite_1x" and width is not None:
            kwargs["width"] = int(width)
        elif arch == "span_lite_2x" and channels is not None:
            kwargs["channels"] = int(channels)
        model = build_hd_pixel_model(arch, **kwargs).to(dev)

    ema_model = copy.deepcopy(model).to(dev).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    criterion = HdRestorationLoss(perceptual_mode=perceptual_mode).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    # Deterministic validation pair set
    val_rng = np.random.default_rng(seed + 1001)
    val_gts = [sample_detail_weighted_crop(gt_images[i % len(gt_images)], ps, val_rng, candidates=3, augment=False) for i in range(min(3, len(gt_images)))]
    val_lqs = [degrader(g, rng=val_rng) for g in val_gts]

    def _eval_psnr(net: NAFNetLite1x | SPANLite2x) -> tuple[float, float]:
        net.eval()
        deg_psnrs: list[float] = []
        res_psnrs: list[float] = []
        with torch.no_grad():
            for gt_u8, lq_u8 in zip(val_gts, val_lqs):
                if scale == 2:
                    up_lq = np.asarray(
                        Image.fromarray(lq_u8, mode="RGB").resize((ps, ps), Image.Resampling.BICUBIC),
                        dtype=np.uint8,
                    )
                    deg_psnrs.append(_psnr_np(gt_u8, up_lq))
                else:
                    deg_psnrs.append(_psnr_np(gt_u8, lq_u8))
                pred_t = net(_u8_to_tensor(lq_u8).unsqueeze(0).to(dev)).squeeze(0)
                res_psnrs.append(_psnr_np(gt_u8, _tensor_to_u8(pred_t)))
        return float(np.mean(deg_psnrs)), float(np.mean(res_psnrs))

    deg_psnr, val_psnr_before = _eval_psnr(model)
    history: list[dict[str, float]] = []
    last_losses: dict[str, float] = {}
    ema_decay = 0.985

    model.train()
    for step in range(1, max(1, steps) + 1):
        lq_batch: list[torch.Tensor] = []
        gt_batch: list[torch.Tensor] = []
        for _ in range(max(1, batch_size)):
            if real_pairs and float(rng.random()) < real_pair_ratio:
                raw_u8, ed_u8 = real_pairs[int(rng.integers(0, len(real_pairs)))]
                # Sample identical crop coordinates on strictly aligned pair
                h, w, _ = ed_u8.shape
                if h >= ps and w >= ps:
                    y0 = int(rng.integers(0, h - ps + 1))
                    x0 = int(rng.integers(0, w - ps + 1))
                    lq_c = raw_u8[y0 : y0 + ps, x0 : x0 + ps]
                    gt_c = ed_u8[y0 : y0 + ps, x0 : x0 + ps]
                    lq_batch.append(_u8_to_tensor(lq_c))
                    gt_batch.append(_u8_to_tensor(gt_c))
                    continue

            src_gt = gt_images[int(rng.integers(0, len(gt_images)))]
            gt_crop = sample_detail_weighted_crop(src_gt, ps, rng, candidates=4, augment=True)
            lq_crop = degrader(gt_crop, rng=rng)
            lq_batch.append(_u8_to_tensor(lq_crop))
            gt_batch.append(_u8_to_tensor(gt_crop))

        lq_t = torch.stack(lq_batch, dim=0).to(dev)
        gt_t = torch.stack(gt_batch, dim=0).to(dev)

        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                pred_t = model(lq_t)
                loss, parts = criterion(pred_t, gt_t)
        else:
            pred_t = model(lq_t)
            loss, parts = criterion(pred_t, gt_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            for ep, mp in zip(ema_model.parameters(), model.parameters()):
                ep.mul_(ema_decay).add_(mp.detach(), alpha=1.0 - ema_decay)

        last_losses = parts
        if step == 1 or step == steps or step % max(1, steps // 8) == 0:
            history.append({"step": float(step), "loss": round(parts["total"], 5)})
            if progress_cb:
                progress_cb(step, steps, parts["total"])

    _, val_psnr_raw = _eval_psnr(model)
    _, val_psnr_ema = _eval_psnr(ema_model)
    best_model = ema_model if val_psnr_ema >= val_psnr_raw else model
    val_psnr_after = max(val_psnr_raw, val_psnr_ema)

    training_stats = {
        "gt_pool_accepted": pool["accepted_count"],
        "gt_pool_fallback": pool["fallback_used"],
        "aligned_real_pairs": len(real_pairs),
        "degradation_preset": preset,
        "perceptual_backend": criterion.perceptual_backend,
        "steps": steps,
        "patch_size": ps,
        "degraded_psnr_db": round(deg_psnr, 2),
        "val_psnr_before_db": round(val_psnr_before, 2),
        "val_psnr_after_db": round(val_psnr_after, 2),
        "final_losses": {k: round(v, 5) for k, v in last_losses.items()},
    }
    meta = {
        "dataset_name": ds["name"],
        "hd_model_name": safe_model,
        "arch": best_model.arch,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "device": str(dev),
        "training_stats": training_stats,
    }
    ckpt_path = hd_pixel_checkpoint_path(store, ds["name"], safe_model)
    save_hd_pixel_checkpoint(best_model, ckpt_path, meta=meta)

    export_info = export_hd_pixel_package(
        best_model,
        safe_model,
        out_root=exports_dir if exports_dir is not None else EXPORTS_DIR,
        training_stats=training_stats,
        opset=17,
        verify=True,
    )

    report = {
        "track": "hd_pixel",
        "dataset_name": ds["name"],
        "hd_model_name": safe_model,
        "arch": best_model.arch,
        "role": best_model.role,
        "scale": best_model.scale,
        "checkpoint_path": str(ckpt_path),
        "history": history,
        "metrics": training_stats,
        "export": {
            "export_dir": export_info["export_dir"],
            "onnx_path": export_info["onnx_path"],
            "manifest_path": export_info["manifest_path"],
            "total_bytes": export_info["total_bytes"],
            "size_mb": export_info["size_mb"],
            "sha256": export_info["sha256"],
            "parts": export_info["parts"],
        },
        "verification": export_info["verification"],
        "manifest": export_info["manifest"],
    }
    rp = hd_pixel_report_path(store, ds["name"], safe_model)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def generate_hd_pixel_preview(
    gt_rgb_u8: np.ndarray,
    *,
    arch: str = "nafnet_lite_1x",
    preset: DegradationPreset = "medium",
    crop_size: int = 256,
    checkpoint_path: Optional[Path | str] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate 3-up (GT / Synthetic Degraded / Model Restored) preview buffers and PSNR stats."""
    rng = np.random.default_rng(seed)
    scale = 1 if arch == "nafnet_lite_1x" else 2
    align_to = 16 if scale == 1 else 8
    cs = max(align_to * 4, (int(crop_size) // align_to) * align_to)
    if scale == 2 and (cs // 2) % align_to != 0:
        cs = max(align_to * 4, ((cs + align_to * 2 - 1) // (align_to * 2)) * (align_to * 2))

    gt_crop = sample_detail_weighted_crop(gt_rgb_u8, cs, rng, candidates=4, augment=False)
    degrader = SyntheticDegrader(preset=preset, scale=scale)
    lq_u8 = degrader(gt_crop, rng=rng)

    if checkpoint_path and Path(checkpoint_path).is_file():
        model, _ = load_hd_pixel_checkpoint(checkpoint_path, device="cpu")
        source = "trained_checkpoint"
    else:
        model = build_hd_pixel_model(arch)
        source = "base_untrained"
    model.eval()

    with torch.no_grad():
        pred_t = model(_u8_to_tensor(lq_u8).unsqueeze(0)).squeeze(0)
    restored_u8 = _tensor_to_u8(pred_t)

    if scale == 2:
        lq_display = np.asarray(
            Image.fromarray(lq_u8, mode="RGB").resize((cs, cs), Image.Resampling.BICUBIC),
            dtype=np.uint8,
        )
    else:
        lq_display = lq_u8

    return {
        "gt_u8": gt_crop,
        "degraded_u8": lq_display,
        "restored_u8": restored_u8,
        "source": source,
        "scale": scale,
        "degraded_psnr_db": round(_psnr_np(gt_crop, lq_display), 2),
        "restored_psnr_db": round(_psnr_np(gt_crop, restored_u8), 2),
    }
