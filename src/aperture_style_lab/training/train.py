"""Two-stage style predictor trainer (Stage A regression + Stage B E2E renderer fine-tune)."""

from __future__ import annotations

import copy
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..config import DEFAULT_PROFILE, EXPORTS_DIR, get_profile_keys
from ..dataset.store import DatasetStore, sanitize_dataset_name
from ..io.image_loader import load_image_safe
from ..io.manifest import TrainingStats
from ..renderer.aperture_torch import ApertureTorchRenderer
from ..renderer.inverse_fit import (
    _pil_to_tensor,
    _resize_long_side,
    build_style_prior,
    load_fits,
    rgb_to_lab_torch,
    soft_histogram_torch,
    ssim_loss_torch,
    style_prior_loss,
)
from .export_onnx import export_style_package
from .model import StylePredictorMLP, save_checkpoint


def _resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def model_checkpoint_path(store: DatasetStore, dataset_name: str, style_name: str) -> Path:
    ds_file = store._dataset_path(dataset_name)
    safe_style = sanitize_dataset_name(style_name)
    return ds_file.parent / "models" / safe_style / "model.pt"


def train_report_path(store: DatasetStore, dataset_name: str, style_name: str) -> Path:
    return model_checkpoint_path(store, dataset_name, style_name).parent / "train_report.json"


def _sample_weight(item: dict[str, Any]) -> float:
    if item.get("alignment_mode") != "aligned":
        return 0.6
    psnr = (item.get("metrics") or {}).get("psnr_db")
    if psnr is None:
        return 0.6
    return float(max(0.4, min(1.0, (float(psnr) - 18.0) / 14.0)))


def _psnr_u8(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = np.clip(np.floor(pred.detach().cpu().clamp(0.0, 1.0).numpy() * 255.0 + 0.5), 0, 255)
    t = np.clip(np.floor(target.detach().cpu().clamp(0.0, 1.0).numpy() * 255.0 + 0.5), 0, 255)
    mse = float(np.mean((p - t) ** 2))
    if mse <= 1e-12:
        return 99.9
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def _preload_e2e_pair(
    item: dict[str, Any],
    resolution: int,
    device: torch.device,
) -> Optional[dict[str, Any]]:
    raw_p = Path(item.get("raw_path", ""))
    edit_p = Path(item.get("edited_path", ""))
    if not raw_p.is_file() or not edit_p.is_file():
        return None
    r_raw = load_image_safe(raw_p, max_side=max(resolution * 2, 512), prefer_embedded_preview=True)
    r_edit = load_image_safe(edit_p, max_side=max(resolution * 2, 512), prefer_embedded_preview=True)
    if not r_raw.ok or r_raw.image is None or not r_edit.ok or r_edit.image is None:
        return None
    edit_work = _resize_long_side(r_edit.image, resolution)
    if item.get("alignment_mode") == "aligned":
        raw_work = r_raw.image.convert("RGB").resize(edit_work.size, resample=3)
    else:
        raw_work = _resize_long_side(r_raw.image, resolution)
    raw_t = _pil_to_tensor(raw_work, device)
    edit_t = _pil_to_tensor(edit_work, device)
    with torch.no_grad():
        edit_hist = soft_histogram_torch(edit_t, n_bins=32)
    return {
        "raw_t": raw_t,
        "edit_t": edit_t,
        "edit_hist": edit_hist,
        "aligned": item.get("alignment_mode") == "aligned",
    }


def train_style_model(
    store: DatasetStore,
    dataset_name: str,
    style_name: str,
    *,
    profile: str = DEFAULT_PROFILE,
    epochs: int = 180,
    e2e_epochs: int = 30,
    hidden_dim: int = 64,
    lr: float = 3e-3,
    e2e_lr: float = 5e-4,
    batch_size: int = 16,
    val_ratio: float = 0.2,
    e2e_resolution: int = 160,
    prior_weight: float = 0.05,
    anchor_weight: float = 0.35,
    device: str = "auto",
    exports_dir: Path | str | None = None,
    run_golden: bool = False,
    seed: int = 42,
    progress_cb: Optional[Callable[[str, int, int, float], None]] = None,
) -> dict[str, Any]:
    """Train StylePredictorMLP in 2 stages and export <100KB ONNX + manifest package."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = _resolve_device(device)
    safe_style = sanitize_dataset_name(style_name)
    keys = get_profile_keys(profile)

    dataset = store.load(dataset_name)
    fits = load_fits(store, dataset["name"], profile=profile)
    fit_items = [it for it in fits.get("items", []) if len(it.get("feature_68d", [])) == 68]
    if not fit_items:
        raise ValueError(
            f"Dataset '{dataset_name}' ({profile}) has no fitted samples. Run Step 2 inverse fitting first."
        )

    x_all = np.asarray([it["feature_68d"] for it in fit_items], dtype=np.float32)
    y_all = np.asarray([[float(it["sliders"].get(k, 0.0)) for k in keys] for it in fit_items], dtype=np.float32)
    w_all = np.asarray([_sample_weight(it) for it in fit_items], dtype=np.float32)

    n = len(fit_items)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    small_dataset_fallback = n < 5
    if small_dataset_fallback:
        train_idx = perm
        val_idx = perm
    else:
        val_n = max(1, int(round(n * val_ratio)))
        val_idx = perm[:val_n]
        train_idx = perm[val_n:]

    x_tr = x_all[train_idx]
    feat_mean = x_tr.mean(axis=0)
    feat_std = np.maximum(x_tr.std(axis=0), 1e-3)

    model = StylePredictorMLP(profile=profile, in_dim=68, hidden_dim=hidden_dim).to(dev)
    model.set_feature_stats(feat_mean, feat_std)

    x_tr_t = torch.from_numpy(x_all[train_idx]).to(dev)
    y_tr_t = torch.from_numpy(y_all[train_idx]).to(dev)
    w_tr_t = torch.from_numpy(w_all[train_idx]).to(dev)
    feat_std_t = torch.from_numpy(feat_std).to(dev)

    x_val_t = torch.from_numpy(x_all[val_idx]).to(dev)
    y_val_t = torch.from_numpy(y_all[val_idx]).to(dev)

    # --- Stage A: Quality-weighted Huber supervised regression ---
    opt_a = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=max(1, epochs), eta_min=lr * 0.05)

    best_val_mae = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    n_tr = x_tr_t.shape[0]
    bs = max(1, min(batch_size, n_tr))

    last_stage_a_loss = 0.0
    for ep in range(1, max(1, epochs) + 1):
        model.train()
        order = torch.randperm(n_tr, device=dev)
        ep_loss = 0.0
        steps_ep = 0
        for start in range(0, n_tr, bs):
            idx = order[start : start + bs]
            xb = x_tr_t[idx]
            if n_tr >= 2:
                xb = xb + torch.randn_like(xb) * (0.03 * feat_std_t)
            yb = y_tr_t[idx]
            wb = w_tr_t[idx].unsqueeze(1)
            opt_a.zero_grad()
            pred = model(xb)
            per_elem = F.smooth_l1_loss(pred, yb, beta=5.0, reduction="none")
            loss = (per_elem * wb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_a.step()
            ep_loss += float(loss.detach().item())
            steps_ep += 1
        sched_a.step()
        last_stage_a_loss = ep_loss / max(1, steps_ep)

        model.eval()
        with torch.no_grad():
            val_pred = model(x_val_t)
            val_mae = float(torch.mean(torch.abs(val_pred - y_val_t)).item())
            if val_mae <= best_val_mae:
                best_val_mae = val_mae
                best_state = copy.deepcopy(model.state_dict())

        if progress_cb is not None and (ep == 1 or ep % max(1, epochs // 10) == 0 or ep == epochs):
            progress_cb("stage_a", ep, epochs, val_mae)

    model.load_state_dict(best_state)

    # --- Stage B: End-to-End differentiable renderer fine-tuning ---
    ref_paths = [
        Path(it["edited"]["path"])
        for it in dataset.get("items", [])
        if it.get("review_status") == "reference_only" and it.get("edited", {}).get("path")
    ]
    prior = build_style_prior(ref_paths, device=dev, max_side=min(256, e2e_resolution)) if ref_paths else None

    renderer = ApertureTorchRenderer(profile=profile).to(dev)
    last_stage_b_loss: Optional[float] = None
    e2e_train_pairs: list[tuple[int, dict[str, Any]]] = []

    if e2e_epochs > 0:
        for local_pos, global_i in enumerate(train_idx.tolist()):
            pair = _preload_e2e_pair(fit_items[global_i], e2e_resolution, dev)
            if pair is not None:
                e2e_train_pairs.append((local_pos, pair))

    if e2e_epochs > 0 and e2e_train_pairs:
        opt_b = torch.optim.AdamW(model.parameters(), lr=e2e_lr, weight_decay=1e-3)
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=max(1, e2e_epochs), eta_min=e2e_lr * 0.1)

        for ep in range(1, e2e_epochs + 1):
            model.train()
            ep_loss = 0.0
            for local_pos, pair in e2e_train_pairs:
                opt_b.zero_grad()
                xb = x_tr_t[local_pos : local_pos + 1]
                yb = y_tr_t[local_pos : local_pos + 1]
                pred_sliders = model(xb)
                pred_rgb = renderer(pair["raw_t"], pred_sliders, exact_js=False, include_detail=True)

                if pair["aligned"]:
                    l1_rgb = F.l1_loss(pred_rgb, pair["edit_t"])
                    l1_lab = F.l1_loss(rgb_to_lab_torch(pred_rgb), rgb_to_lab_torch(pair["edit_t"]))
                    ssim_l = ssim_loss_torch(pred_rgb, pair["edit_t"])
                    img_loss = 0.35 * l1_rgb + 0.65 * l1_lab + 0.20 * ssim_l
                else:
                    p_hist = soft_histogram_torch(pred_rgb, n_bins=32)
                    img_loss = 4.0 * F.l1_loss(p_hist, pair["edit_hist"])

                anchor = F.smooth_l1_loss(pred_sliders, yb, beta=5.0) / 100.0
                loss = img_loss + anchor_weight * anchor
                if prior is not None and prior_weight > 0.0:
                    loss = loss + prior_weight * style_prior_loss(pred_rgb, prior)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt_b.step()
                ep_loss += float(loss.detach().item())
            sched_b.step()
            last_stage_b_loss = ep_loss / max(1, len(e2e_train_pairs))

            if progress_cb is not None and (ep == 1 or ep % max(1, e2e_epochs // 5) == 0 or ep == e2e_epochs):
                progress_cb("stage_b", ep, e2e_epochs, last_stage_b_loss)

    # --- Evaluation ---
    model.eval()
    with torch.no_grad():
        val_pred = model(x_val_t)
        val_slider_mae = float(torch.mean(torch.abs(val_pred - y_val_t)).item())

    val_psnrs: list[float] = []
    for local_pos, global_i in enumerate(val_idx.tolist()):
        pair = _preload_e2e_pair(fit_items[global_i], e2e_resolution, dev)
        if pair is None or not pair["aligned"]:
            continue
        with torch.no_grad():
            ps = model(x_val_t[local_pos : local_pos + 1])
            pr = renderer(pair["raw_t"], ps, exact_js=True, include_detail=True)
            val_psnrs.append(_psnr_u8(pr, pair["edit_t"]))
    val_render_psnr_db = round(float(np.mean(val_psnrs)), 2) if val_psnrs else 0.0

    golden_feat_err = 0.0
    golden_mae_u8 = 0.0
    if run_golden:
        from ..renderer.golden_verify import run_golden_verification

        gv = run_golden_verification()
        golden_feat_err = float(gv["max_feature_err"])
        golden_mae_u8 = float(gv["max_full_mae_u8"])

    now_iso = datetime.now(timezone.utc).isoformat()
    ref_count = len(ref_paths)
    stats = TrainingStats(
        paired_count=n,
        reference_only_count=ref_count,
        golden_feature_max_err=golden_feat_err,
        golden_parity_mae_u8=golden_mae_u8,
        val_slider_mae=round(val_slider_mae, 4),
        val_render_psnr_db=val_render_psnr_db,
        preference_rounds=0,
    )

    ckpt_path = model_checkpoint_path(store, dataset["name"], safe_style)
    meta = {
        "dataset_name": dataset["name"],
        "style_name": safe_style,
        "profile": profile,
        "trained_at": now_iso,
        "device": str(dev),
        "small_dataset_fallback": small_dataset_fallback,
        "training_stats": stats.model_dump(),
        "hyperparams": {
            "epochs": epochs,
            "e2e_epochs": e2e_epochs,
            "hidden_dim": hidden_dim,
            "lr": lr,
            "e2e_lr": e2e_lr,
            "batch_size": batch_size,
            "e2e_resolution": e2e_resolution,
            "prior_weight": prior_weight,
            "anchor_weight": anchor_weight,
            "seed": seed,
        },
    }
    save_checkpoint(model, ckpt_path, meta=meta)

    export_info = export_style_package(
        model,
        safe_style,
        out_root=exports_dir if exports_dir is not None else EXPORTS_DIR,
        training_stats=stats,
        opset=17,
        verify=True,
    )

    report = {
        "schema_version": "1.0.0",
        "dataset_name": dataset["name"],
        "style_name": safe_style,
        "profile": profile,
        "device": str(dev),
        "trained_at": now_iso,
        "checkpoint_path": str(ckpt_path),
        "small_dataset_fallback": small_dataset_fallback,
        "metrics": {
            "train_count": int(len(train_idx)),
            "val_count": int(len(val_idx)),
            "stage_a_final_loss": round(last_stage_a_loss, 4),
            "stage_b_final_loss": round(last_stage_b_loss, 4) if last_stage_b_loss is not None else None,
            "val_slider_mae": round(val_slider_mae, 4),
            "val_render_psnr_db": val_render_psnr_db,
            "ort_max_abs_err": export_info["ort_max_abs_err"],
            "model_size_kb": export_info["size_kb"],
            "preference_rounds": 0,
        },
        "export": {
            "export_dir": export_info["export_dir"],
            "onnx_path": export_info["onnx_path"],
            "manifest_path": export_info["manifest_path"],
            "size_bytes": export_info["size_bytes"],
            "size_kb": export_info["size_kb"],
            "sha256": export_info["sha256"],
            "ort_max_abs_err": export_info["ort_max_abs_err"],
        },
        "manifest": export_info["manifest"],
    }
    rp = train_report_path(store, dataset["name"], safe_style)
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
