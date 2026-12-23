"""Preference feedback JSONL schema, A/B candidate generator, and continuous DPO tuning."""

from __future__ import annotations

import copy
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field

from ..config import DEFAULT_PROFILE, EXPORTS_DIR, get_profile_keys, load_contract
from ..dataset.store import DatasetStore, sanitize_dataset_name
from ..io.manifest import TrainingStats
from ..renderer.aperture_torch import sliders_tensor_to_dict
from ..renderer.inverse_fit import load_fits
from .export_onnx import export_style_package
from .model import StylePredictorMLP, load_checkpoint, save_checkpoint
from .train import model_checkpoint_path, train_report_path


class PreferenceFeedbackRecord(BaseModel):
    """Schema for a single row in `workspace/datasets/<name>/feedback_logs.jsonl`."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    dataset_name: str
    style_name: str
    profile: Literal["core13", "full40"] = DEFAULT_PROFILE
    model_version: str = ""
    photo_id: str
    photo_path: str
    feature_68d: list[float] = Field(..., min_length=68, max_length=68)
    candidate_a: dict[str, float]
    candidate_b: dict[str, float]
    candidate_a_label: str = "model_current"
    candidate_b_label: str = "explore_variant"
    winner: Literal["a", "b", "tie", "skip"]
    manual_sliders: Optional[dict[str, float]] = None
    tags: list[str] = Field(default_factory=list)
    notes: str = ""


_EXPLORE_PRESETS: list[tuple[str, dict[str, float]]] = [
    ("warmer_softer", {"temp": 10.0, "tint": 3.0, "shad": 10.0, "high": -8.0, "clarity": -6.0, "vib": 6.0}),
    ("cooler_crisp", {"temp": -10.0, "con": 8.0, "clarity": 8.0, "sharp": 8.0, "sat": -4.0}),
    ("brighter_airy", {"exp": 10.0, "shad": 12.0, "high": -6.0, "black": 6.0, "con": -6.0}),
    ("moody_contrast", {"exp": -8.0, "con": 12.0, "black": -8.0, "vig": -12.0, "sat": -6.0}),
    ("vivid_pop", {"vib": 12.0, "sat": 6.0, "con": 6.0, "high": -10.0, "clarity": 6.0}),
]


def feedback_log_path(store: DatasetStore, dataset_name: str) -> Path:
    return store._dataset_path(dataset_name).parent / "feedback_logs.jsonl"


def append_feedback(
    store: DatasetStore,
    dataset_name: str,
    record: PreferenceFeedbackRecord,
) -> Path:
    path = feedback_log_path(store, dataset_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record.model_dump(), ensure_ascii=False) + "\n")
    return path


def load_feedback(
    store: DatasetStore,
    dataset_name: str,
    *,
    style_name: Optional[str] = None,
    profile: Optional[str] = None,
) -> list[PreferenceFeedbackRecord]:
    path = feedback_log_path(store, dataset_name)
    if not path.is_file():
        return []
    safe_style = sanitize_dataset_name(style_name) if style_name else None
    out: list[PreferenceFeedbackRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = PreferenceFeedbackRecord.model_validate_json(line)
        if safe_style is not None and sanitize_dataset_name(rec.style_name) != safe_style:
            continue
        if profile is not None and rec.profile != profile:
            continue
        out.append(rec)
    return out


def summarize_feedback(records: list[PreferenceFeedbackRecord]) -> dict[str, Any]:
    a_wins = sum(1 for r in records if r.winner == "a")
    b_wins = sum(1 for r in records if r.winner == "b")
    ties = sum(1 for r in records if r.winner == "tie")
    skips = sum(1 for r in records if r.winner == "skip")
    return {
        "total": len(records),
        "actionable_ab": a_wins + b_wins,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "ties": ties,
        "skips": skips,
        "recent": [r.model_dump() for r in records[-8:]],
    }


def generate_ab_candidates(
    model: StylePredictorMLP,
    feature_68d: np.ndarray | list[float],
    seed: Optional[int] = None,
) -> tuple[dict[str, float], dict[str, float], str]:
    """Generate Candidate A (model prediction) and Candidate B (bounded exploration variant)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(feature_68d, dtype=np.float32).reshape(1, 68)
    model_dev = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        pred_t = model(torch.from_numpy(x).to(model_dev))
    cand_a = sliders_tensor_to_dict(pred_t, profile=model.profile, round_values=True)

    contract = load_contract()
    specs = contract["slider_specs"]
    choice = int(rng.integers(0, len(_EXPLORE_PRESETS) + 1))
    cand_b = dict(cand_a)

    if choice < len(_EXPLORE_PRESETS):
        label, deltas = _EXPLORE_PRESETS[choice]
        scale = float(rng.uniform(0.75, 1.25))
        for k, d in deltas.items():
            if k in cand_b:
                lo = float(specs[k]["min"])
                hi = float(specs[k]["max"])
                cand_b[k] = round(max(lo, min(hi, cand_b[k] + d * scale)), 2)
    else:
        label = "random_gaussian"
        for k in model.keys:
            lo = float(specs[k]["min"])
            hi = float(specs[k]["max"])
            noise = float(rng.normal(0.0, 8.0))
            cand_b[k] = round(max(lo, min(hi, cand_b[k] + noise)), 2)

    return cand_a, cand_b, label


def tune_model_with_preferences(
    store: DatasetStore,
    dataset_name: str,
    style_name: str,
    *,
    profile: str = DEFAULT_PROFILE,
    steps: int = 60,
    lr: float = 5e-4,
    beta: float = 2.0,
    sigma: float = 0.25,
    kl_weight: float = 0.15,
    dpop_lambda: float = 1.0,
    winner_anchor_weight: float = 0.50,
    supervised_anchor_weight: float = 0.10,
    device: str = "auto",
    exports_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Fine-tune StylePredictorMLP via heavy-tailed Cauchy DPO (with DPOP overshoot guard) on feedback_logs.jsonl."""
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    safe_style = sanitize_dataset_name(style_name)
    ckpt_path = model_checkpoint_path(store, dataset_name, safe_style)
    model, meta = load_checkpoint(ckpt_path, device=dev)
    if model.profile != profile:
        raise ValueError(
            f"Checkpoint profile '{model.profile}' does not match requested profile '{profile}'."
        )

    all_recs = load_feedback(store, dataset_name, style_name=safe_style, profile=profile)
    actionable = [r for r in all_recs if r.winner in ("a", "b")]
    if not actionable:
        raise ValueError(
            f"No actionable A/B feedback records (winner 'a' or 'b') found for '{safe_style}' ({profile})."
        )

    keys = get_profile_keys(profile)
    x_pref = torch.tensor([r.feature_68d for r in actionable], device=dev, dtype=torch.float32)
    y_w_list = []
    y_l_list = []
    for r in actionable:
        w_dict = r.candidate_a if r.winner == "a" else r.candidate_b
        l_dict = r.candidate_b if r.winner == "a" else r.candidate_a
        y_w_list.append([float(w_dict.get(k, 0.0)) for k in keys])
        y_l_list.append([float(l_dict.get(k, 0.0)) for k in keys])
    y_w = torch.tensor(y_w_list, device=dev, dtype=torch.float32) / 100.0
    y_l = torch.tensor(y_l_list, device=dev, dtype=torch.float32) / 100.0

    # Optional supervised anchor from Step 2 fits to preserve overall style stability
    x_fit: Optional[torch.Tensor] = None
    y_fit: Optional[torch.Tensor] = None
    try:
        fits = load_fits(store, dataset_name, profile=profile)
        fit_items = [it for it in fits.get("items", []) if len(it.get("feature_68d", [])) == 68]
        if fit_items:
            x_fit = torch.tensor([it["feature_68d"] for it in fit_items], device=dev, dtype=torch.float32)
            y_fit = torch.tensor(
                [[float(it["sliders"].get(k, 0.0)) for k in keys] for it in fit_items],
                device=dev,
                dtype=torch.float32,
            ) / 100.0
    except FileNotFoundError:
        pass

    ref_model = copy.deepcopy(model).to(dev).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        p_ref = ref_model(x_pref) / 100.0
        dist_w_pre = torch.mean((p_ref - y_w) ** 2, dim=-1)
        dist_l_pre = torch.mean((p_ref - y_l) ** 2, dim=-1)
        pre_win_acc = float((dist_w_pre < dist_l_pre).float().mean().item())
        pre_mean_dist = float(torch.sqrt(dist_w_pre).mean().item())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    denom_var = max(1e-4, sigma * sigma)
    logr_w = -0.5 * torch.log1p(((y_w - p_ref) ** 2).sum(dim=-1) / denom_var)
    logr_l = -0.5 * torch.log1p(((y_l - p_ref) ** 2).sum(dim=-1) / denom_var)

    final_loss = 0.0
    model.train()
    for _ in range(max(1, steps)):
        opt.zero_grad()
        p = model(x_pref) / 100.0
        logp_w = -0.5 * torch.log1p(((y_w - p) ** 2).sum(dim=-1) / denom_var)
        logp_l = -0.5 * torch.log1p(((y_l - p) ** 2).sum(dim=-1) / denom_var)
        dpop_pen = F.relu(logr_w - logp_w)
        margin = beta * ((logp_w - logr_w) - (logp_l - logr_l) - dpop_lambda * dpop_pen)
        dpo_loss = -F.logsigmoid(margin).mean()
        kl_loss = F.mse_loss(p, p_ref)
        winner_loss = F.mse_loss(p, y_w)
        loss = dpo_loss + kl_weight * kl_loss + winner_anchor_weight * winner_loss
        if x_fit is not None and y_fit is not None and supervised_anchor_weight > 0.0:
            pf = model(x_fit) / 100.0
            loss = loss + supervised_anchor_weight * F.smooth_l1_loss(pf, y_fit, beta=0.05)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        final_loss = float(loss.detach().item())

    model.eval()
    with torch.no_grad():
        p_post = model(x_pref) / 100.0
        dist_w_post = torch.mean((p_post - y_w) ** 2, dim=-1)
        dist_l_post = torch.mean((p_post - y_l) ** 2, dim=-1)
        post_win_acc = float((dist_w_post < dist_l_post).float().mean().item())
        post_mean_dist = float(torch.sqrt(dist_w_post).mean().item())

    prev_stats_raw = dict(meta.get("training_stats", {}))
    prev_rounds = int(prev_stats_raw.get("preference_rounds", 0))
    prev_stats_raw["preference_rounds"] = prev_rounds + 1
    updated_stats = TrainingStats.model_validate(prev_stats_raw)
    meta["training_stats"] = updated_stats.model_dump()
    meta["last_dpo_tuned_at"] = datetime.now(timezone.utc).isoformat()
    save_checkpoint(model, ckpt_path, meta=meta)

    export_info = export_style_package(
        model,
        safe_style,
        out_root=exports_dir if exports_dir is not None else EXPORTS_DIR,
        training_stats=updated_stats,
        opset=17,
        verify=True,
    )

    # Update train_report.json if present so UI displays latest round & ONNX stats
    rp = train_report_path(store, dataset_name, safe_style)
    if rp.is_file():
        try:
            rep = json.loads(rp.read_text(encoding="utf-8"))
            rep["metrics"]["preference_rounds"] = updated_stats.preference_rounds
            rep["metrics"]["ort_max_abs_err"] = export_info["ort_max_abs_err"]
            rep["metrics"]["model_size_kb"] = export_info["size_kb"]
            rep["export"] = {
                "export_dir": export_info["export_dir"],
                "onnx_path": export_info["onnx_path"],
                "manifest_path": export_info["manifest_path"],
                "size_bytes": export_info["size_bytes"],
                "size_kb": export_info["size_kb"],
                "sha256": export_info["sha256"],
                "ort_max_abs_err": export_info["ort_max_abs_err"],
            }
            rep["manifest"] = export_info["manifest"]
            rp.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    return {
        "style_name": safe_style,
        "profile": profile,
        "actionable_pairs": len(actionable),
        "preference_rounds": updated_stats.preference_rounds,
        "final_loss": round(final_loss, 5),
        "pre_win_accuracy": round(pre_win_acc, 4),
        "post_win_accuracy": round(post_win_acc, 4),
        "mean_dist_to_winner_before": round(pre_mean_dist, 5),
        "mean_dist_to_winner_after": round(post_mean_dist, 5),
        "export": {
            "onnx_path": export_info["onnx_path"],
            "manifest_path": export_info["manifest_path"],
            "size_bytes": export_info["size_bytes"],
            "size_kb": export_info["size_kb"],
            "sha256": export_info["sha256"],
            "ort_max_abs_err": export_info["ort_max_abs_err"],
        },
        "manifest": export_info["manifest"],
    }
