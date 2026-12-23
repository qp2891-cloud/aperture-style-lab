"""Automatic background DPO fine-tuning with validation gating, auto-promotion, and auto-rollback."""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..config import (
    DEFAULT_HD_PROFILE,
    DEFAULT_PROFILE,
    EXPORTS_DIR,
    get_hd_profile_keys,
    get_profile_keys,
    load_hd_contract,
)
from ..dataset.store import DatasetStore, sanitize_dataset_name
from ..hd.policy_export import HdPolicyTrainingStats, export_hd_policy_package
from ..hd.policy_model import load_hd_policy_checkpoint, save_hd_policy_checkpoint
from ..hd.policy_train import (
    hd_policy_checkpoint_path,
    hd_policy_report_path,
    load_hd_feedback,
)
from ..io.manifest import TrainingStats
from ..renderer.inverse_fit import load_fits
from .export_onnx import export_style_package
from .model import load_checkpoint, save_checkpoint
from .preference import load_feedback
from .train import model_checkpoint_path, train_report_path

TrackName = Literal["style", "hd_policy"]
DEFAULT_AUTO_DPO_THRESHOLD = 25
MIN_AUTO_DPO_THRESHOLD = 1
MAX_AUTO_DPO_THRESHOLD = 500


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def auto_dpo_state_path(store: DatasetStore, dataset_name: str) -> Path:
    return store._dataset_path(dataset_name).parent / "auto_dpo_state.json"


def _entry_key(track: str, name: str, profile: str) -> str:
    return f"{track}:{sanitize_dataset_name(name)}:{profile}"


def _split_train_val(records: list[Any]) -> tuple[list[Any], list[Any]]:
    """Deterministic holdout split for validation gating."""
    n = len(records)
    if n < 4:
        return list(records), list(records)
    val_n = max(1, min(10, int(round(n * 0.25))))
    if n - val_n < 2:
        val_n = max(1, n - 2)
    return list(records[:-val_n]), list(records[-val_n:])


def _eval_pref_metrics(
    pred_norm: torch.Tensor,
    y_w: torch.Tensor,
    y_l: torch.Tensor,
) -> tuple[float, float, float]:
    """Return (win_accuracy, mean_dist_to_winner, mean_margin) on normalized predictions."""
    dist_w_sq = torch.mean((pred_norm - y_w) ** 2, dim=-1)
    dist_l_sq = torch.mean((pred_norm - y_l) ** 2, dim=-1)
    win_acc = float((dist_w_sq < dist_l_sq).float().mean().item())
    dist_w = torch.sqrt(dist_w_sq + 1e-12)
    dist_l = torch.sqrt(dist_l_sq + 1e-12)
    mean_dist = float(dist_w.mean().item())
    mean_margin = float((dist_l - dist_w).mean().item())
    return win_acc, mean_dist, mean_margin


def _should_promote(
    *,
    base_acc: float,
    cand_acc: float,
    base_dist: float,
    cand_dist: float,
    base_margin: float,
    cand_margin: float,
    sup_mae_before: Optional[float] = None,
    sup_mae_after: Optional[float] = None,
) -> tuple[bool, str]:
    """Decide whether candidate improves over baseline without regressions."""
    if not all(np.isfinite([cand_acc, cand_dist, cand_margin])):
        return False, "candidate_non_finite"
    if cand_acc < base_acc - 1e-6:
        return False, f"val_win_acc_regressed ({base_acc:.3f} -> {cand_acc:.3f})"
    if sup_mae_before is not None and sup_mae_after is not None:
        if not np.isfinite(sup_mae_after):
            return False, "supervised_mae_non_finite"
        max_allowed = max(sup_mae_before * 1.45 + 0.03, sup_mae_before + 0.08)
        if sup_mae_after > max_allowed:
            return False, f"supervised_drift_exceeded ({sup_mae_before:.4f} -> {sup_mae_after:.4f})"

    acc_improved = cand_acc > base_acc + 1e-6
    dist_improved = cand_dist < base_dist - 1e-4
    margin_improved = cand_margin > base_margin + 1e-4

    if acc_improved:
        return True, f"val_win_acc_improved ({base_acc:.3f} -> {cand_acc:.3f})"
    if dist_improved or margin_improved:
        return (
            True,
            f"val_alignment_improved (dist {base_dist:.4f}->{cand_dist:.4f}, margin {base_margin:.4f}->{cand_margin:.4f})",
        )
    return False, "no_validation_improvement"


def _backup_checkpoint(ckpt_path: Path, old_version: int) -> Optional[Path]:
    if not ckpt_path.is_file():
        return None
    bak_path = ckpt_path.with_name(f"{ckpt_path.stem}.v{old_version}.pt.bak")
    if not bak_path.exists():
        shutil.copy2(ckpt_path, bak_path)
    return bak_path


def evaluate_and_tune_style(
    store: DatasetStore,
    dataset_name: str,
    style_name: str,
    *,
    profile: str = DEFAULT_PROFILE,
    steps: int = 50,
    lr: float = 5e-4,
    beta: float = 2.0,
    sigma: float = 0.25,
    kl_weight: float = 0.15,
    dpop_lambda: float = 1.0,
    winner_anchor_weight: float = 0.50,
    supervised_anchor_weight: float = 0.10,
    device: str = "auto",
    exports_dir: Path | str | None = None,
    candidate_post_hook: Optional[Callable[[torch.nn.Module], None]] = None,
) -> dict[str, Any]:
    """Run DPO fine-tuning on a cloned StylePredictorMLP, validate against live model, and promote or rollback."""
    dev = _resolve_device(device)
    safe_style = sanitize_dataset_name(style_name)
    ckpt_path = model_checkpoint_path(store, dataset_name, safe_style)
    base_model, meta = load_checkpoint(ckpt_path, device=dev)
    if base_model.profile != profile:
        raise ValueError(f"Checkpoint profile '{base_model.profile}' != requested '{profile}'.")

    all_recs = load_feedback(store, dataset_name, style_name=safe_style, profile=profile)
    actionable = [r for r in all_recs if r.winner in ("a", "b")]
    if not actionable:
        raise ValueError(f"No actionable style A/B feedback records for '{safe_style}' ({profile}).")

    train_recs, val_recs = _split_train_val(actionable)
    keys = get_profile_keys(profile)

    def _pack(recs: list[Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.tensor([r.feature_68d for r in recs], device=dev, dtype=torch.float32)
        y_w = (
            torch.tensor(
                [[float((r.candidate_a if r.winner == "a" else r.candidate_b).get(k, 0.0)) for k in keys] for r in recs],
                device=dev,
                dtype=torch.float32,
            )
            / 100.0
        )
        y_l = (
            torch.tensor(
                [[float((r.candidate_b if r.winner == "a" else r.candidate_a).get(k, 0.0)) for k in keys] for r in recs],
                device=dev,
                dtype=torch.float32,
            )
            / 100.0
        )
        return x, y_w, y_l

    x_tr, y_w_tr, y_l_tr = _pack(train_recs)
    x_val, y_w_val, y_l_val = _pack(val_recs)

    x_fit: Optional[torch.Tensor] = None
    y_fit: Optional[torch.Tensor] = None
    try:
        fits = load_fits(store, dataset_name, profile=profile)
        fit_items = [it for it in fits.get("items", []) if len(it.get("feature_68d", [])) == 68]
        if fit_items:
            x_fit = torch.tensor([it["feature_68d"] for it in fit_items], device=dev, dtype=torch.float32)
            y_fit = (
                torch.tensor(
                    [[float(it["sliders"].get(k, 0.0)) for k in keys] for it in fit_items],
                    device=dev,
                    dtype=torch.float32,
                )
                / 100.0
            )
    except FileNotFoundError:
        pass

    ref_model = copy.deepcopy(base_model).to(dev).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    cand_model = copy.deepcopy(base_model).to(dev)

    with torch.no_grad():
        p_ref_tr = ref_model(x_tr) / 100.0
        p_ref_val = ref_model(x_val) / 100.0
        base_acc, base_dist, base_margin = _eval_pref_metrics(p_ref_val, y_w_val, y_l_val)
        sup_mae_before = (
            float(torch.mean(torch.abs(ref_model(x_fit) / 100.0 - y_fit)).item())
            if (x_fit is not None and y_fit is not None)
            else None
        )

    opt = torch.optim.AdamW(cand_model.parameters(), lr=lr, weight_decay=1e-4)
    denom_var = max(1e-4, sigma * sigma)
    logr_w = -0.5 * torch.log1p(((y_w_tr - p_ref_tr) ** 2).sum(dim=-1) / denom_var)
    logr_l = -0.5 * torch.log1p(((y_l_tr - p_ref_tr) ** 2).sum(dim=-1) / denom_var)

    final_loss = 0.0
    cand_model.train()
    for _ in range(max(1, steps)):
        opt.zero_grad()
        p = cand_model(x_tr) / 100.0
        logp_w = -0.5 * torch.log1p(((y_w_tr - p) ** 2).sum(dim=-1) / denom_var)
        logp_l = -0.5 * torch.log1p(((y_l_tr - p) ** 2).sum(dim=-1) / denom_var)
        dpop_pen = F.relu(logr_w - logp_w)
        margin = beta * ((logp_w - logr_w) - (logp_l - logr_l) - dpop_lambda * dpop_pen)
        dpo_loss = -F.logsigmoid(margin).mean()
        kl_loss = F.mse_loss(p, p_ref_tr)
        winner_loss = F.mse_loss(p, y_w_tr)
        loss = dpo_loss + kl_weight * kl_loss + winner_anchor_weight * winner_loss
        if x_fit is not None and y_fit is not None and supervised_anchor_weight > 0.0:
            pf = cand_model(x_fit) / 100.0
            loss = loss + supervised_anchor_weight * F.smooth_l1_loss(pf, y_fit, beta=0.05)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cand_model.parameters(), 2.0)
        opt.step()
        final_loss = float(loss.detach().item())

    if candidate_post_hook is not None:
        candidate_post_hook(cand_model)

    cand_model.eval()
    with torch.no_grad():
        p_cand_val = cand_model(x_val) / 100.0
        cand_acc, cand_dist, cand_margin = _eval_pref_metrics(p_cand_val, y_w_val, y_l_val)
        sup_mae_after = (
            float(torch.mean(torch.abs(cand_model(x_fit) / 100.0 - y_fit)).item())
            if (x_fit is not None and y_fit is not None)
            else None
        )

    prev_stats_raw = dict(meta.get("training_stats", {}))
    prev_rounds = int(prev_stats_raw.get("preference_rounds", 0))
    old_version = max(1, prev_rounds + 1)

    promote, reason = _should_promote(
        base_acc=base_acc,
        cand_acc=cand_acc,
        base_dist=base_dist,
        cand_dist=cand_dist,
        base_margin=base_margin,
        cand_margin=cand_margin,
        sup_mae_before=sup_mae_before,
        sup_mae_after=sup_mae_after,
    )

    out_root = Path(exports_dir) if exports_dir is not None else EXPORTS_DIR
    export_summary: Optional[dict[str, Any]] = None
    new_version = old_version

    if promote:
        updated_stats_raw = dict(prev_stats_raw)
        updated_stats_raw["preference_rounds"] = prev_rounds + 1
        updated_stats = TrainingStats.model_validate(updated_stats_raw)

        # Stage ONNX export & ORT parity verification before touching live checkpoint/export
        try:
            with tempfile.TemporaryDirectory(prefix="aw_style_stage_") as stage_dir:
                stage_info = export_style_package(
                    cand_model,
                    safe_style,
                    out_root=Path(stage_dir),
                    training_stats=updated_stats,
                    opset=17,
                    verify=True,
                )
            if float(stage_info["ort_max_abs_err"]) >= 1e-4 or float(stage_info["size_kb"]) >= 100.0:
                promote = False
                reason = (
                    f"onnx_gate_failed (err={stage_info['ort_max_abs_err']}, size_kb={stage_info['size_kb']})"
                )
        except Exception as exc:
            promote = False
            reason = f"onnx_stage_error: {exc}"

    if promote:
        new_version = old_version + 1
        _backup_checkpoint(ckpt_path, old_version)
        meta["training_stats"] = updated_stats.model_dump()
        meta["last_dpo_tuned_at"] = datetime.now(timezone.utc).isoformat()
        meta["auto_dpo_version"] = new_version
        save_checkpoint(cand_model, ckpt_path, meta=meta)

        export_info = export_style_package(
            cand_model,
            safe_style,
            out_root=out_root,
            training_stats=updated_stats,
            opset=17,
            verify=True,
        )
        export_summary = {
            "onnx_path": export_info["onnx_path"],
            "manifest_path": export_info["manifest_path"],
            "size_bytes": export_info["size_bytes"],
            "size_kb": export_info["size_kb"],
            "sha256": export_info["sha256"],
            "ort_max_abs_err": export_info["ort_max_abs_err"],
        }

        rp = train_report_path(store, dataset_name, safe_style)
        if rp.is_file():
            try:
                rep = json.loads(rp.read_text(encoding="utf-8"))
                rep.setdefault("metrics", {})["preference_rounds"] = updated_stats.preference_rounds
                rep["metrics"]["ort_max_abs_err"] = export_info["ort_max_abs_err"]
                rep["metrics"]["model_size_kb"] = export_info["size_kb"]
                rep["export"] = {
                    "export_dir": export_info["export_dir"],
                    **export_summary,
                }
                rep["manifest"] = export_info["manifest"]
                rp.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

    return {
        "track": "style",
        "name": safe_style,
        "profile": profile,
        "decision": "promoted" if promote else "rolled_back",
        "promoted": promote,
        "reason": reason,
        "old_version": old_version,
        "new_version": new_version,
        "actionable_total": len(actionable),
        "train_pairs": len(train_recs),
        "val_pairs": len(val_recs),
        "final_loss": round(final_loss, 5),
        "val_win_acc_before": round(base_acc, 4),
        "val_win_acc_after": round(cand_acc, 4),
        "val_dist_before": round(base_dist, 5),
        "val_dist_after": round(cand_dist, 5),
        "val_margin_before": round(base_margin, 5),
        "val_margin_after": round(cand_margin, 5),
        "sup_mae_before": round(sup_mae_before, 5) if sup_mae_before is not None else None,
        "sup_mae_after": round(sup_mae_after, 5) if sup_mae_after is not None else None,
        "export": export_summary,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def evaluate_and_tune_hd_policy(
    store: DatasetStore,
    dataset_name: str,
    policy_name: str,
    *,
    profile: str = DEFAULT_HD_PROFILE,
    steps: int = 50,
    lr: float = 5e-4,
    beta: float = 2.0,
    sigma: float = 0.25,
    kl_weight: float = 0.15,
    dpop_lambda: float = 1.0,
    winner_anchor_weight: float = 0.50,
    device: str = "auto",
    exports_dir: Path | str | None = None,
    candidate_post_hook: Optional[Callable[[torch.nn.Module], None]] = None,
) -> dict[str, Any]:
    """Run DPO fine-tuning on a cloned HdPolicyMLP, validate against live model, and promote or rollback."""
    dev = _resolve_device(device)
    safe_pol = sanitize_dataset_name(policy_name)
    ckpt_path = hd_policy_checkpoint_path(store, dataset_name, safe_pol)
    base_model, meta = load_hd_policy_checkpoint(ckpt_path, device=dev)
    if base_model.profile != profile:
        raise ValueError(f"HD policy checkpoint profile '{base_model.profile}' != requested '{profile}'.")

    all_recs = load_hd_feedback(store, dataset_name, policy_name=safe_pol, profile=profile)
    actionable = [r for r in all_recs if r.winner in ("a", "b")]
    if not actionable:
        raise ValueError(f"No actionable HD A/B feedback records for '{safe_pol}' ({profile}).")

    train_recs, val_recs = _split_train_val(actionable)
    keys = get_hd_profile_keys(profile)
    specs = load_hd_contract()["param_specs"]
    lo_t = torch.tensor([float(specs[k]["min"]) for k in keys], device=dev, dtype=torch.float32)
    spans_t = torch.tensor(
        [max(1.0, float(specs[k]["max"]) - float(specs[k]["min"])) for k in keys],
        device=dev,
        dtype=torch.float32,
    )

    def _pack(recs: list[Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.tensor([r.feature_36d for r in recs], device=dev, dtype=torch.float32)
        y_w = (
            torch.tensor(
                [
                    [float((r.candidate_a if r.winner == "a" else r.candidate_b).get(k, specs[k]["default"])) for k in keys]
                    for r in recs
                ],
                device=dev,
                dtype=torch.float32,
            )
            - lo_t
        ) / spans_t
        y_l = (
            torch.tensor(
                [
                    [float((r.candidate_b if r.winner == "a" else r.candidate_a).get(k, specs[k]["default"])) for k in keys]
                    for r in recs
                ],
                device=dev,
                dtype=torch.float32,
            )
            - lo_t
        ) / spans_t
        return x, y_w, y_l

    x_tr, y_w_tr, y_l_tr = _pack(train_recs)
    x_val, y_w_val, y_l_val = _pack(val_recs)

    ref_model = copy.deepcopy(base_model).to(dev).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    cand_model = copy.deepcopy(base_model).to(dev)

    with torch.no_grad():
        p_ref_tr = (ref_model(x_tr) - lo_t) / spans_t
        p_ref_val = (ref_model(x_val) - lo_t) / spans_t
        base_acc, base_dist, base_margin = _eval_pref_metrics(p_ref_val, y_w_val, y_l_val)

    opt = torch.optim.AdamW(cand_model.parameters(), lr=lr, weight_decay=1e-4)
    denom_var = max(1e-4, sigma * sigma)
    logr_w = -0.5 * torch.log1p(((y_w_tr - p_ref_tr) ** 2).sum(dim=-1) / denom_var)
    logr_l = -0.5 * torch.log1p(((y_l_tr - p_ref_tr) ** 2).sum(dim=-1) / denom_var)

    final_loss = 0.0
    cand_model.train()
    for _ in range(max(1, steps)):
        opt.zero_grad()
        p = (cand_model(x_tr) - lo_t) / spans_t
        logp_w = -0.5 * torch.log1p(((y_w_tr - p) ** 2).sum(dim=-1) / denom_var)
        logp_l = -0.5 * torch.log1p(((y_l_tr - p) ** 2).sum(dim=-1) / denom_var)
        dpop_pen = F.relu(logr_w - logp_w)
        margin = beta * ((logp_w - logr_w) - (logp_l - logr_l) - dpop_lambda * dpop_pen)
        dpo_loss = -F.logsigmoid(margin).mean()
        kl_loss = F.mse_loss(p, p_ref_tr)
        winner_loss = F.mse_loss(p, y_w_tr)
        loss = dpo_loss + kl_weight * kl_loss + winner_anchor_weight * winner_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cand_model.parameters(), 2.0)
        opt.step()
        final_loss = float(loss.detach().item())

    if candidate_post_hook is not None:
        candidate_post_hook(cand_model)

    cand_model.eval()
    with torch.no_grad():
        p_cand_val = (cand_model(x_val) - lo_t) / spans_t
        cand_acc, cand_dist, cand_margin = _eval_pref_metrics(p_cand_val, y_w_val, y_l_val)

    stats_raw = dict(meta.get("training_stats", {}))
    prev_rounds = int(stats_raw.get("preference_rounds", 0))
    old_version = max(1, prev_rounds + 1)

    promote, reason = _should_promote(
        base_acc=base_acc,
        cand_acc=cand_acc,
        base_dist=base_dist,
        cand_dist=cand_dist,
        base_margin=base_margin,
        cand_margin=cand_margin,
    )

    out_root = Path(exports_dir) if exports_dir is not None else EXPORTS_DIR
    export_summary: Optional[dict[str, Any]] = None
    new_version = old_version

    if promote:
        updated_stats_raw = dict(stats_raw)
        updated_stats_raw["preference_rounds"] = prev_rounds + 1
        updated_stats = HdPolicyTrainingStats.model_validate(updated_stats_raw)

        try:
            with tempfile.TemporaryDirectory(prefix="aw_hd_stage_") as stage_dir:
                stage_info = export_hd_policy_package(
                    cand_model,
                    safe_pol,
                    out_root=Path(stage_dir),
                    training_stats=updated_stats,
                    opset=17,
                    verify=True,
                )
            if float(stage_info["ort_max_abs_err"]) >= 1e-4 or float(stage_info["size_kb"]) >= 100.0:
                promote = False
                reason = (
                    f"onnx_gate_failed (err={stage_info['ort_max_abs_err']}, size_kb={stage_info['size_kb']})"
                )
        except Exception as exc:
            promote = False
            reason = f"onnx_stage_error: {exc}"

    if promote:
        new_version = old_version + 1
        _backup_checkpoint(ckpt_path, old_version)
        meta["training_stats"] = updated_stats.model_dump()
        meta["last_dpo_tuned_at"] = datetime.now(timezone.utc).isoformat()
        meta["auto_dpo_version"] = new_version
        save_hd_policy_checkpoint(cand_model, ckpt_path, meta=meta)

        export_info = export_hd_policy_package(
            cand_model,
            safe_pol,
            out_root=out_root,
            training_stats=updated_stats,
            opset=17,
            verify=True,
        )
        export_summary = {
            "onnx_path": export_info["onnx_path"],
            "manifest_path": export_info["manifest_path"],
            "size_bytes": export_info["size_bytes"],
            "size_kb": export_info["size_kb"],
            "sha256": export_info["sha256"],
            "ort_max_abs_err": export_info["ort_max_abs_err"],
        }

        rp = hd_policy_report_path(store, dataset_name, safe_pol)
        if rp.is_file():
            try:
                rep = json.loads(rp.read_text(encoding="utf-8"))
                rep.setdefault("metrics", {})["preference_rounds"] = updated_stats.preference_rounds
                rep["metrics"]["ort_max_abs_err"] = export_info["ort_max_abs_err"]
                rep["metrics"]["model_size_kb"] = export_info["size_kb"]
                rep["export"] = {
                    "export_dir": export_info["export_dir"],
                    **export_summary,
                }
                rep["manifest"] = export_info["manifest"]
                rp.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

    return {
        "track": "hd_policy",
        "name": safe_pol,
        "profile": profile,
        "decision": "promoted" if promote else "rolled_back",
        "promoted": promote,
        "reason": reason,
        "old_version": old_version,
        "new_version": new_version,
        "actionable_total": len(actionable),
        "train_pairs": len(train_recs),
        "val_pairs": len(val_recs),
        "final_loss": round(final_loss, 5),
        "val_win_acc_before": round(base_acc, 4),
        "val_win_acc_after": round(cand_acc, 4),
        "val_dist_before": round(base_dist, 5),
        "val_dist_after": round(cand_dist, 5),
        "val_margin_before": round(base_margin, 5),
        "val_margin_after": round(cand_margin, 5),
        "export": export_summary,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


class AutoDpoManager:
    """Tracks vote counters, triggers background DPO fine-tuning at N votes, and handles promotion/rollback."""

    def __init__(
        self,
        store: DatasetStore,
        exports_dir: Path,
        *,
        default_threshold: int = DEFAULT_AUTO_DPO_THRESHOLD,
        default_steps: int = 50,
        default_device: str = "auto",
    ) -> None:
        self.store = store
        self.exports_dir = Path(exports_dir)
        self.default_threshold = max(MIN_AUTO_DPO_THRESHOLD, min(MAX_AUTO_DPO_THRESHOLD, int(default_threshold)))
        self.default_steps = int(default_steps)
        self.default_device = default_device
        self._lock = threading.Lock()
        self._threads: dict[tuple[str, str], threading.Thread] = {}
        self._running_keys: set[tuple[str, str]] = set()
        self.candidate_post_hook: Optional[Callable[[torch.nn.Module], None]] = None

    def _load_state_file(self, dataset_name: str) -> dict[str, Any]:
        path = auto_dpo_state_path(self.store, dataset_name)
        if not path.is_file():
            return {"entries": {}}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("entries"), dict):
                return data
        except Exception:
            pass
        return {"entries": {}}

    def _save_state_file(self, dataset_name: str, data: dict[str, Any]) -> None:
        path = auto_dpo_state_path(self.store, dataset_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    def _checkpoint_version(self, dataset_name: str, track: TrackName, name: str) -> int:
        safe_name = sanitize_dataset_name(name)
        try:
            if track == "style":
                rp = train_report_path(self.store, dataset_name, safe_name)
                if rp.is_file():
                    rep = json.loads(rp.read_text(encoding="utf-8"))
                    rounds = int((rep.get("metrics") or {}).get("preference_rounds", 0))
                    return max(1, rounds + 1)
                ckpt = model_checkpoint_path(self.store, dataset_name, safe_name)
                if ckpt.is_file():
                    _, meta = load_checkpoint(ckpt, device="cpu")
                    rounds = int((meta.get("training_stats") or {}).get("preference_rounds", 0))
                    return max(1, rounds + 1)
            else:
                rp = hd_policy_report_path(self.store, dataset_name, safe_name)
                if rp.is_file():
                    rep = json.loads(rp.read_text(encoding="utf-8"))
                    rounds = int((rep.get("metrics") or {}).get("preference_rounds", 0))
                    return max(1, rounds + 1)
                ckpt = hd_policy_checkpoint_path(self.store, dataset_name, safe_name)
                if ckpt.is_file():
                    _, meta = load_hd_policy_checkpoint(ckpt, device="cpu")
                    rounds = int((meta.get("training_stats") or {}).get("preference_rounds", 0))
                    return max(1, rounds + 1)
        except Exception:
            pass
        return 1

    def _vote_counts(self, dataset_name: str, track: TrackName, name: str, profile: str) -> tuple[int, int]:
        safe_name = sanitize_dataset_name(name)
        if track == "style":
            recs = load_feedback(self.store, dataset_name, style_name=safe_name, profile=profile)
        else:
            recs = load_hd_feedback(self.store, dataset_name, policy_name=safe_name, profile=profile)
        actionable = sum(1 for r in recs if r.winner in ("a", "b"))
        return len(recs), actionable

    def _ensure_entry_unlocked(
        self,
        data: dict[str, Any],
        dataset_name: str,
        track: TrackName,
        name: str,
        profile: str,
    ) -> tuple[str, dict[str, Any]]:
        safe_name = sanitize_dataset_name(name)
        ek = _entry_key(track, safe_name, profile)
        entries = data.setdefault("entries", {})
        entry = entries.get(ek)
        ckpt_ver = self._checkpoint_version(dataset_name, track, safe_name)
        if entry is None:
            entry = {
                "dataset_name": dataset_name,
                "track": track,
                "name": safe_name,
                "profile": profile,
                "threshold": self.default_threshold,
                "auto_enabled": True,
                "version": ckpt_ver,
                "last_tuned_actionable_count": 0,
                "status": "idle",
                "status_message": "",
                "started_at": None,
                "finished_at": None,
                "last_error": None,
                "last_run": None,
                "history": [],
            }
            entries[ek] = entry
        else:
            entry["version"] = max(int(entry.get("version", 1)), ckpt_ver)
        return ek, entry

    def _format_status(
        self,
        dataset_name: str,
        ek: str,
        entry: dict[str, Any],
        *,
        total_votes: int,
        actionable_total: int,
    ) -> dict[str, Any]:
        threshold = max(MIN_AUTO_DPO_THRESHOLD, min(MAX_AUTO_DPO_THRESHOLD, int(entry.get("threshold", self.default_threshold))))
        last_tuned = int(entry.get("last_tuned_actionable_count", 0))
        since_last = max(0, actionable_total - last_tuned)
        version = max(1, int(entry.get("version", 1)))
        is_running = (dataset_name, ek) in self._running_keys
        status = "running" if is_running else str(entry.get("status", "idle"))
        if status == "running" and not is_running:
            # Recover cleanly if server restarted mid-job
            status = "idle"
        msg = "자동 학습 중..." if status == "running" else str(entry.get("status_message", ""))
        return {
            "dataset_name": dataset_name,
            "track": entry["track"],
            "name": entry["name"],
            "profile": entry["profile"],
            "version": version,
            "version_label": f"v{version}",
            "threshold": threshold,
            "auto_enabled": bool(entry.get("auto_enabled", True)),
            "total_votes": total_votes,
            "actionable_total": actionable_total,
            "last_tuned_actionable_count": last_tuned,
            "votes_since_last": since_last,
            "progress_current": min(since_last, threshold),
            "progress_target": threshold,
            "status": status,
            "status_message": msg,
            "running": status == "running",
            "last_error": entry.get("last_error"),
            "last_run": entry.get("last_run"),
            "history": list(entry.get("history", []))[-10:],
        }

    def get_status(self, dataset_name: str, track: TrackName, name: str, profile: str) -> dict[str, Any]:
        safe_ds = sanitize_dataset_name(dataset_name)
        safe_name = sanitize_dataset_name(name)
        total_votes, actionable = self._vote_counts(safe_ds, track, safe_name, profile)
        with self._lock:
            data = self._load_state_file(safe_ds)
            ek, entry = self._ensure_entry_unlocked(data, safe_ds, track, safe_name, profile)
            return self._format_status(safe_ds, ek, entry, total_votes=total_votes, actionable_total=actionable)

    def update_config(
        self,
        dataset_name: str,
        track: TrackName,
        name: str,
        profile: str,
        *,
        threshold: Optional[int] = None,
        auto_enabled: Optional[bool] = None,
    ) -> dict[str, Any]:
        safe_ds = sanitize_dataset_name(dataset_name)
        safe_name = sanitize_dataset_name(name)
        with self._lock:
            data = self._load_state_file(safe_ds)
            ek, entry = self._ensure_entry_unlocked(data, safe_ds, track, safe_name, profile)
            if threshold is not None:
                entry["threshold"] = max(MIN_AUTO_DPO_THRESHOLD, min(MAX_AUTO_DPO_THRESHOLD, int(threshold)))
            if auto_enabled is not None:
                entry["auto_enabled"] = bool(auto_enabled)
            self._save_state_file(safe_ds, data)
        return self.get_status(safe_ds, track, safe_name, profile)

    def _spawn_worker_unlocked(
        self,
        safe_ds: str,
        track: TrackName,
        safe_name: str,
        profile: str,
        ek: str,
        entry: dict[str, Any],
        data: dict[str, Any],
        *,
        steps: Optional[int] = None,
        device: Optional[str] = None,
    ) -> None:
        run_key = (safe_ds, ek)
        if run_key in self._running_keys:
            return
        self._running_keys.add(run_key)
        entry["status"] = "running"
        entry["status_message"] = "자동 학습 중..."
        entry["started_at"] = datetime.now(timezone.utc).isoformat()
        entry["last_error"] = None
        self._save_state_file(safe_ds, data)

        use_steps = steps if steps is not None else self.default_steps
        use_device = device if device is not None else self.default_device
        hook = self.candidate_post_hook

        def _worker() -> None:
            try:
                if track == "style":
                    result = evaluate_and_tune_style(
                        self.store,
                        safe_ds,
                        safe_name,
                        profile=profile,
                        steps=use_steps,
                        device=use_device,
                        exports_dir=self.exports_dir,
                        candidate_post_hook=hook,
                    )
                else:
                    result = evaluate_and_tune_hd_policy(
                        self.store,
                        safe_ds,
                        safe_name,
                        profile=profile,
                        steps=use_steps,
                        device=use_device,
                        exports_dir=self.exports_dir,
                        candidate_post_hook=hook,
                    )

                with self._lock:
                    cur_data = self._load_state_file(safe_ds)
                    _, cur_entry = self._ensure_entry_unlocked(cur_data, safe_ds, track, safe_name, profile)
                    cur_entry["last_tuned_actionable_count"] = int(result["actionable_total"])
                    cur_entry["finished_at"] = datetime.now(timezone.utc).isoformat()
                    cur_entry["last_run"] = result
                    hist = list(cur_entry.get("history", []))
                    hist.append(result)
                    cur_entry["history"] = hist[-20:]
                    if result["promoted"]:
                        cur_entry["version"] = int(result["new_version"])
                        cur_entry["status"] = "upgraded"
                        cur_entry["status_message"] = f"v{result['new_version']} 업그레이드 완료!"
                    else:
                        cur_entry["version"] = int(result["old_version"])
                        cur_entry["status"] = "rolled_back"
                        cur_entry["status_message"] = f"검증 미개선 · v{result['old_version']} 자동 롤백 유지"
                    self._save_state_file(safe_ds, cur_data)
            except Exception as exc:
                with self._lock:
                    cur_data = self._load_state_file(safe_ds)
                    _, cur_entry = self._ensure_entry_unlocked(cur_data, safe_ds, track, safe_name, profile)
                    cur_entry["status"] = "failed"
                    cur_entry["last_error"] = str(exc)
                    cur_entry["status_message"] = f"자동 학습 오류: {str(exc)[:80]}"
                    cur_entry["finished_at"] = datetime.now(timezone.utc).isoformat()
                    self._save_state_file(safe_ds, cur_data)
            finally:
                with self._lock:
                    self._running_keys.discard(run_key)

        t = threading.Thread(target=_worker, name=f"auto-dpo-{ek}", daemon=True)
        self._threads[run_key] = t
        t.start()

    def _checkpoint_exists(self, dataset_name: str, track: TrackName, name: str) -> bool:
        safe_name = sanitize_dataset_name(name)
        if track == "style":
            return model_checkpoint_path(self.store, dataset_name, safe_name).is_file()
        return hd_policy_checkpoint_path(self.store, dataset_name, safe_name).is_file()

    def on_vote_recorded(
        self,
        dataset_name: str,
        track: TrackName,
        name: str,
        profile: str,
        *,
        winner: str,
    ) -> dict[str, Any]:
        """Check whether vote threshold N has been reached and launch background auto-DPO if so."""
        safe_ds = sanitize_dataset_name(dataset_name)
        safe_name = sanitize_dataset_name(name)
        total_votes, actionable = self._vote_counts(safe_ds, track, safe_name, profile)
        triggered = False
        with self._lock:
            data = self._load_state_file(safe_ds)
            ek, entry = self._ensure_entry_unlocked(data, safe_ds, track, safe_name, profile)
            threshold = max(
                MIN_AUTO_DPO_THRESHOLD,
                min(MAX_AUTO_DPO_THRESHOLD, int(entry.get("threshold", self.default_threshold))),
            )
            since_last = max(0, actionable - int(entry.get("last_tuned_actionable_count", 0)))
            if (
                winner in ("a", "b")
                and bool(entry.get("auto_enabled", True))
                and since_last >= threshold
                and self._checkpoint_exists(safe_ds, track, safe_name)
                and (safe_ds, ek) not in self._running_keys
            ):
                self._spawn_worker_unlocked(safe_ds, track, safe_name, profile, ek, entry, data)
                triggered = True
            status_payload = self._format_status(
                safe_ds, ek, entry, total_votes=total_votes, actionable_total=actionable
            )
        status_payload["triggered"] = triggered
        return status_payload

    def trigger_now(
        self,
        dataset_name: str,
        track: TrackName,
        name: str,
        profile: str,
        *,
        steps: Optional[int] = None,
        device: Optional[str] = None,
    ) -> dict[str, Any]:
        """Manually trigger background auto-DPO validation & promotion immediately."""
        safe_ds = sanitize_dataset_name(dataset_name)
        safe_name = sanitize_dataset_name(name)
        total_votes, actionable = self._vote_counts(safe_ds, track, safe_name, profile)
        if actionable <= 0:
            raise ValueError("자동 DPO 학습을 실행하려면 A/B 선택 투표가 최소 1건 이상 필요합니다.")
        with self._lock:
            data = self._load_state_file(safe_ds)
            ek, entry = self._ensure_entry_unlocked(data, safe_ds, track, safe_name, profile)
            already_running = (safe_ds, ek) in self._running_keys
            if not already_running:
                self._spawn_worker_unlocked(
                    safe_ds, track, safe_name, profile, ek, entry, data, steps=steps, device=device
                )
            payload = self._format_status(safe_ds, ek, entry, total_votes=total_votes, actionable_total=actionable)
        payload["triggered"] = not already_running
        return payload

    def wait_idle(self, timeout: float = 60.0) -> bool:
        """Wait for all active background auto-DPO threads to finish (helper for tests)."""
        with self._lock:
            threads = list(self._threads.values())
        for t in threads:
            if t.is_alive():
                t.join(timeout=timeout)
        with self._lock:
            return len(self._running_keys) == 0
