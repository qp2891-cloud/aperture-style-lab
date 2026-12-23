"""Track 2-A HD policy trainer, preview renderer, feedback JSONL, and Cauchy DPO tuner."""

from __future__ import annotations

import copy
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field
from scipy.ndimage import gaussian_filter

from ..config import DEFAULT_HD_PROFILE, EXPORTS_DIR, get_hd_profile_keys, load_hd_contract
from ..dataset.store import DatasetStore, sanitize_dataset_name
from ..io.image_loader import load_image_safe
from .features import (
    HD_FEATURE_DIM,
    analyze_image_rgb_u8,
    compute_baseline_hd_policy,
    diag_to_features_36,
    estimate_hd_targets_from_pair,
)
from .policy_export import HdPolicyTrainingStats, export_hd_policy_package
from .policy_model import (
    HdPolicyMLP,
    load_hd_policy_checkpoint,
    params_tensor_to_dict,
    save_hd_policy_checkpoint,
)


class HdPreferenceFeedbackRecord(BaseModel):
    """Schema for a single row in `workspace/datasets/<name>/hd_feedback_logs.jsonl`."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    track: Literal["hd_policy"] = "hd_policy"
    dataset_name: str
    policy_name: str
    profile: Literal["hd_core9", "hd_full15"] = DEFAULT_HD_PROFILE
    model_version: str = ""
    photo_id: str
    photo_path: str
    feature_36d: list[float] = Field(..., min_length=HD_FEATURE_DIM, max_length=HD_FEATURE_DIM)
    candidate_a: dict[str, float]
    candidate_b: dict[str, float]
    candidate_a_label: str = "policy_current"
    candidate_b_label: str = "explore_variant"
    winner: Literal["a", "b", "tie", "skip"]
    tags: list[str] = Field(default_factory=list)
    notes: str = ""


_HD_EXPLORE_PRESETS: list[tuple[str, dict[str, float]]] = [
    ("crisper_eyes_hair", {"eye": 16.0, "hair": 16.0, "eyebrow": 12.0, "hdStrength": 18.0, "sharp": 12.0, "clarity": 10.0}),
    ("stronger_nr_cleaner", {"nrStrength": 22.0, "fgRatio": 14.0, "nrLum": 18.0, "nrCol": 20.0, "bgCalm": 14.0, "sharp": -6.0}),
    ("natural_skin_pores", {"skinHlf": 18.0, "skinProt": 16.0, "nrStrength": -12.0, "fgRatio": -14.0, "hdStrength": -8.0}),
    ("gentle_low_halo", {"sharp": -14.0, "clarity": -12.0, "hdStrength": -16.0, "skinProt": 10.0, "eye": -6.0}),
    ("punchy_clarity", {"clarity": 18.0, "sharp": 10.0, "irisLift": 14.0, "lip": 10.0, "hdStrength": 12.0}),
]


def hd_policy_dir(store: DatasetStore, dataset_name: str, policy_name: str) -> Path:
    safe_policy = sanitize_dataset_name(policy_name)
    return store._dataset_path(dataset_name).parent / "hd_policy" / safe_policy


def hd_policy_checkpoint_path(store: DatasetStore, dataset_name: str, policy_name: str) -> Path:
    return hd_policy_dir(store, dataset_name, policy_name) / "hd_policy.pt"


def hd_policy_report_path(store: DatasetStore, dataset_name: str, policy_name: str) -> Path:
    return hd_policy_dir(store, dataset_name, policy_name) / "hd_policy_report.json"


def hd_feedback_log_path(store: DatasetStore, dataset_name: str) -> Path:
    return store._dataset_path(dataset_name).parent / "hd_feedback_logs.jsonl"


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _extract_iso_from_entry(entry: dict[str, Any]) -> float:
    exif = entry.get("exif") or {}
    val = exif.get("iso") or exif.get("ISOSpeedRatings") or entry.get("iso") or 0
    try:
        return max(0.0, float(val))
    except Exception:
        return 0.0


def _collect_hd_policy_samples(
    ds: dict[str, Any],
    *,
    profile: str,
    max_side: int = 768,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, list[dict[str, Any]]]:
    """Build (X, Y, sample_weights, paired_count, prior_count, summary_rows) from dataset."""
    keys = get_hd_profile_keys(profile)
    raw_by_id = {str(r["id"]): r for r in ds.get("raw_files", [])}
    feats: list[list[float]] = []
    targets: list[list[float]] = []
    weights: list[float] = []
    summary_rows: list[dict[str, Any]] = []
    paired_count = 0
    prior_count = 0

    for item in ds.get("items", []):
        status = item.get("review_status", "pending")
        if status == "rejected":
            continue
        ed_info = item.get("edited") or {}
        ed_path = Path(ed_info.get("path") or item.get("edited_path", ""))
        ed_name = ed_info.get("filename") or item.get("edited_filename") or ed_path.name
        if not ed_path.is_file():
            continue

        ed_res = load_image_safe(ed_path, max_side=max_side, prefer_embedded_preview=True)
        if not ed_res.ok or ed_res.image is None:
            continue
        ed_u8 = np.asarray(ed_res.image.convert("RGB"), dtype=np.uint8)

        raw_id = item.get("matched_raw_id")
        if status == "confirmed" and raw_id and str(raw_id) in raw_by_id:
            raw_entry = raw_by_id[str(raw_id)]
            raw_path = Path(raw_entry.get("path", ""))
            if raw_path.is_file():
                raw_res = load_image_safe(raw_path, max_side=max_side, prefer_embedded_preview=True)
                if raw_res.ok and raw_res.image is not None:
                    raw_u8 = np.asarray(raw_res.image.convert("RGB"), dtype=np.uint8)
                    iso = _extract_iso_from_entry(raw_entry)
                    est = estimate_hd_targets_from_pair(raw_u8, ed_u8, profile=profile, iso=iso)
                    feats.append(est["feature_36d"])
                    targets.append([float(est["targets"][k]) for k in keys])
                    weights.append(1.0)
                    paired_count += 1
                    summary_rows.append(
                        {
                            "item_id": item.get("id"),
                            "source": "confirmed_pair",
                            "filename": ed_name,
                            "axes": est["raw_axes"],
                            "deltas": est["deltas"],
                        }
                    )
                    continue

        # Fallback: reference_only or pending edited photos act as diagnostics baseline priors
        iso = _extract_iso_from_entry(ed_info or item)
        diag = analyze_image_rgb_u8(ed_u8, iso=iso)
        base = compute_baseline_hd_policy(diag, profile=profile)
        feats.append(diag_to_features_36(diag).tolist())
        targets.append([float(base[k]) for k in keys])
        weights.append(0.35)
        prior_count += 1
        summary_rows.append(
            {
                "item_id": item.get("id"),
                "source": "prior",
                "filename": ed_name,
                "axes": diag["axes"],
            }
        )

    if not feats:
        raise ValueError("No usable images found in dataset to train Track 2-A HD policy model.")

    return (
        np.asarray(feats, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(weights, dtype=np.float32),
        paired_count,
        prior_count,
        summary_rows,
    )


def train_hd_policy_model(
    store: DatasetStore,
    dataset_name: str,
    policy_name: str,
    *,
    profile: str = DEFAULT_HD_PROFILE,
    epochs: int = 160,
    hidden_dim: int = 64,
    lr: float = 2e-3,
    max_side: int = 768,
    device: str = "auto",
    exports_dir: Path | str | None = None,
    seed: int = 42,
    progress_cb: Optional[Callable[[int, int, float], None]] = None,
) -> dict[str, Any]:
    """Train Track 2-A HdPolicyMLP and export <100 KB FP32 ONNX + manifest."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = _resolve_device(device)
    ds = store.load(dataset_name)
    safe_policy = sanitize_dataset_name(policy_name)

    x_np, y_np, w_np, paired_count, prior_count, summary_rows = _collect_hd_policy_samples(
        ds, profile=profile, max_side=max_side
    )
    keys = get_hd_profile_keys(profile)
    contract = load_hd_contract()
    specs = contract["param_specs"]
    spans = np.array([max(1.0, float(specs[k]["max"]) - float(specs[k]["min"])) for k in keys], dtype=np.float32)

    n = x_np.shape[0]
    feat_mean = x_np.mean(axis=0)
    feat_std = np.maximum(x_np.std(axis=0), 1e-2)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    if n >= 6:
        val_n = max(1, int(round(n * 0.2)))
        val_idx = perm[:val_n]
        tr_idx = perm[val_n:]
    else:
        val_idx = perm
        tr_idx = perm

    x_tr = torch.from_numpy(x_np[tr_idx]).to(dev)
    y_tr = torch.from_numpy(y_np[tr_idx]).to(dev)
    w_tr = torch.from_numpy(w_np[tr_idx]).to(dev).unsqueeze(-1)
    x_val = torch.from_numpy(x_np[val_idx]).to(dev)
    y_val = torch.from_numpy(y_np[val_idx]).to(dev)
    spans_t = torch.from_numpy(spans).to(dev)

    model = HdPolicyMLP(profile=profile, in_dim=HD_FEATURE_DIM, hidden_dim=hidden_dim).to(dev)
    model.set_feature_stats(feat_mean, feat_std)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_val_mae = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, max(1, epochs) + 1):
        model.train()
        opt.zero_grad()
        jitter = torch.randn_like(x_tr) * 0.015
        pred = model(x_tr + jitter)
        err = (pred - y_tr) / spans_t
        per_elem = F.smooth_l1_loss(err, torch.zeros_like(err), beta=0.05, reduction="none")
        loss = (per_elem * w_tr).sum() / (w_tr.sum() * float(len(keys)) + 1e-6)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(x_val)
            val_mae = float(torch.mean(torch.abs(val_pred - y_val)).item())
        if val_mae <= best_val_mae:
            best_val_mae = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if progress_cb and (ep == 1 or ep == epochs or ep % max(1, epochs // 8) == 0):
            progress_cb(ep, epochs, val_mae)

    model.load_state_dict(best_state)
    model.eval()

    avg_axes: dict[str, float] = {}
    if summary_rows:
        axis_keys = list(summary_rows[0]["axes"].keys())
        for ak in axis_keys:
            avg_axes[ak] = round(float(np.mean([r["axes"][ak] for r in summary_rows])), 2)

    stats = HdPolicyTrainingStats(
        paired_count=paired_count,
        prior_count=prior_count,
        val_mae=round(best_val_mae, 4),
        golden_hd_feature_max_err=0.0,
        preference_rounds=0,
    )
    meta = {
        "dataset_name": ds["name"],
        "policy_name": safe_policy,
        "profile": profile,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "device": str(dev),
        "epochs": epochs,
        "avg_axes": avg_axes,
        "training_stats": stats.model_dump(),
    }
    ckpt_path = hd_policy_checkpoint_path(store, ds["name"], safe_policy)
    save_hd_policy_checkpoint(model, ckpt_path, meta=meta)

    export_info = export_hd_policy_package(
        model,
        safe_policy,
        out_root=exports_dir if exports_dir is not None else EXPORTS_DIR,
        training_stats=stats,
        opset=17,
        verify=True,
    )

    report = {
        "track": "hd_policy",
        "dataset_name": ds["name"],
        "policy_name": safe_policy,
        "profile": profile,
        "checkpoint_path": str(ckpt_path),
        "avg_axes": avg_axes,
        "samples": summary_rows[:24],
        "metrics": {
            "paired_count": paired_count,
            "prior_count": prior_count,
            "val_mae": round(best_val_mae, 4),
            "model_size_kb": export_info["size_kb"],
            "ort_max_abs_err": export_info["ort_max_abs_err"],
            "preference_rounds": 0,
            "device": str(dev),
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
    rp = hd_policy_report_path(store, ds["name"], safe_policy)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def append_hd_feedback(
    store: DatasetStore,
    dataset_name: str,
    record: HdPreferenceFeedbackRecord,
) -> Path:
    path = hd_feedback_log_path(store, dataset_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record.model_dump(), ensure_ascii=False) + "\n")
    return path


def load_hd_feedback(
    store: DatasetStore,
    dataset_name: str,
    *,
    policy_name: Optional[str] = None,
    profile: Optional[str] = None,
) -> list[HdPreferenceFeedbackRecord]:
    path = hd_feedback_log_path(store, dataset_name)
    if not path.is_file():
        return []
    safe_pol = sanitize_dataset_name(policy_name) if policy_name else None
    out: list[HdPreferenceFeedbackRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = HdPreferenceFeedbackRecord.model_validate_json(line)
        if safe_pol is not None and sanitize_dataset_name(rec.policy_name) != safe_pol:
            continue
        if profile is not None and rec.profile != profile:
            continue
        out.append(rec)
    return out


def summarize_hd_feedback(records: list[HdPreferenceFeedbackRecord]) -> dict[str, Any]:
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


def generate_hd_ab_candidates(
    model: HdPolicyMLP,
    feature_36d: np.ndarray | list[float],
    seed: Optional[int] = None,
) -> tuple[dict[str, float], dict[str, float], str]:
    """Generate Candidate A (current HD policy) and Candidate B (bounded exploration variant)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(feature_36d, dtype=np.float32).reshape(1, HD_FEATURE_DIM)
    model_dev = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        pred_t = model(torch.from_numpy(x).to(model_dev))
    cand_a = params_tensor_to_dict(pred_t, profile=model.profile, round_values=True)

    contract = load_hd_contract()
    specs = contract["param_specs"]
    choice = int(rng.integers(0, len(_HD_EXPLORE_PRESETS) + 1))
    cand_b = dict(cand_a)

    if choice < len(_HD_EXPLORE_PRESETS):
        label, deltas = _HD_EXPLORE_PRESETS[choice]
        scale = float(rng.uniform(0.75, 1.25))
        for k, d in deltas.items():
            if k in cand_b:
                lo = float(specs[k]["min"])
                hi = float(specs[k]["max"])
                cand_b[k] = round(max(lo, min(hi, cand_b[k] + d * scale)), 2)
    else:
        label = "random_hd_explore"
        for k in model.keys:
            lo = float(specs[k]["min"])
            hi = float(specs[k]["max"])
            cand_b[k] = round(max(lo, min(hi, cand_b[k] + float(rng.normal(0.0, 10.0)))), 2)

    return cand_a, cand_b, label


def render_hd_policy_preview_u8(rgb_u8: np.ndarray, params: dict[str, float]) -> np.ndarray:
    """Fast visual proxy simulating HD denoise, HLF skin pore retention, and crisp detail/clarity."""
    arr = rgb_u8.astype(np.float32)
    y = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    cb = -0.168736 * arr[:, :, 0] - 0.331264 * arr[:, :, 1] + 0.5 * arr[:, :, 2] + 128.0
    cr = 0.5 * arr[:, :, 0] - 0.418688 * arr[:, :, 1] - 0.081312 * arr[:, :, 2] + 128.0

    nr_str = float(params.get("nrStrength", 0.0)) / 100.0
    fg_ratio = float(params.get("fgRatio", 50.0)) / 100.0
    nr_col = float(params.get("nrCol", 24.0)) / 100.0
    nr_lum = float(params.get("nrLum", 18.0)) / 100.0
    hd_str = float(params.get("hdStrength", 32.0)) / 100.0
    skin_hlf = float(params.get("skinHlf", 75.0)) / 100.0
    skin_prot = float(params.get("skinProt", 60.0)) / 100.0
    eye_val = float(params.get("eye", 72.0)) / 100.0
    hair_val = float(params.get("hair", 72.0)) / 100.0
    sharp = float(params.get("sharp", 12.0)) / 100.0
    clarity = float(params.get("clarity", 0.0)) / 100.0

    skin_mask = (
        (cb >= 77.0) & (cb <= 127.0) & (cr >= 133.0) & (cr <= 173.0) & (y > 45.0) & (y < 235.0)
    ).astype(np.float32)
    skin_mask = gaussian_filter(skin_mask, sigma=1.5)

    # Chroma denoising
    c_sigma = 0.6 + 2.2 * max(nr_str, nr_col * 0.7)
    cb_out = cb * (1.0 - min(0.85, nr_str * 0.65 + nr_col * 0.25)) + gaussian_filter(cb, sigma=c_sigma) * min(0.85, nr_str * 0.65 + nr_col * 0.25)
    cr_out = cr * (1.0 - min(0.85, nr_str * 0.65 + nr_col * 0.25)) + gaussian_filter(cr, sigma=c_sigma) * min(0.85, nr_str * 0.65 + nr_col * 0.25)

    # Luminance denoising + skin HLF pore preservation
    y_smooth = gaussian_filter(y, sigma=0.7 + 1.4 * max(nr_str, nr_lum * 0.6))
    y_hf = y - y_smooth
    nr_weight = np.clip(nr_str * 0.65 + nr_lum * 0.20, 0.0, 0.85) * (
        1.0 - skin_mask * (1.0 - fg_ratio * 0.65) * (0.4 + 0.4 * skin_prot)
    )
    y_den = y * (1.0 - nr_weight) + y_smooth * nr_weight
    y_den = y_den + skin_mask * skin_hlf * 0.35 * y_hf

    # Midtone clarity & detail sharpening (eye/hair proxy boosted outside flat skin)
    y_mid = gaussian_filter(y_den, sigma=3.0)
    detail_gain = 0.35 * hd_str + 0.85 * sharp + 0.25 * (0.5 * (eye_val + hair_val)) * (1.0 - 0.6 * skin_mask)
    y_out = y_den + (y_den - gaussian_filter(y_den, sigma=1.0)) * detail_gain + (y_den - y_mid) * (0.45 * clarity)

    cb_d = cb_out - 128.0
    cr_d = cr_out - 128.0
    r_out = y_out + 1.402 * cr_d
    g_out = y_out - 0.344136 * cb_d - 0.714136 * cr_d
    b_out = y_out + 1.772 * cb_d
    out = np.stack([r_out, g_out, b_out], axis=-1)
    return np.clip(np.floor(out + 0.5), 0.0, 255.0).astype(np.uint8)


def tune_hd_policy_with_preferences(
    store: DatasetStore,
    dataset_name: str,
    policy_name: str,
    *,
    profile: str = DEFAULT_HD_PROFILE,
    steps: int = 60,
    lr: float = 5e-4,
    beta: float = 2.0,
    sigma: float = 0.25,
    kl_weight: float = 0.15,
    dpop_lambda: float = 1.0,
    winner_anchor_weight: float = 0.50,
    device: str = "auto",
    exports_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Fine-tune HdPolicyMLP via heavy-tailed Cauchy DPO (+ DPOP) on hd_feedback_logs.jsonl."""
    dev = _resolve_device(device)
    safe_policy = sanitize_dataset_name(policy_name)
    ckpt_path = hd_policy_checkpoint_path(store, dataset_name, safe_policy)
    model, meta = load_hd_policy_checkpoint(ckpt_path, device=dev)
    if model.profile != profile:
        raise ValueError(
            f"HD policy checkpoint profile '{model.profile}' != requested '{profile}'."
        )

    all_recs = load_hd_feedback(store, dataset_name, policy_name=safe_policy, profile=profile)
    actionable = [r for r in all_recs if r.winner in ("a", "b")]
    if not actionable:
        raise ValueError(
            f"No actionable HD A/B feedback records (winner 'a' or 'b') found for '{safe_policy}' ({profile})."
        )

    keys = get_hd_profile_keys(profile)
    contract = load_hd_contract()
    specs = contract["param_specs"]
    lo = np.array([float(specs[k]["min"]) for k in keys], dtype=np.float32)
    spans = np.array([max(1.0, float(specs[k]["max"]) - float(specs[k]["min"])) for k in keys], dtype=np.float32)
    lo_t = torch.from_numpy(lo).to(dev)
    spans_t = torch.from_numpy(spans).to(dev)

    x_pref = torch.tensor([r.feature_36d for r in actionable], device=dev, dtype=torch.float32)
    y_w = (
        torch.tensor(
            [[float((r.candidate_a if r.winner == "a" else r.candidate_b).get(k, specs[k]["default"])) for k in keys] for r in actionable],
            device=dev,
            dtype=torch.float32,
        )
        - lo_t
    ) / spans_t
    y_l = (
        torch.tensor(
            [[float((r.candidate_b if r.winner == "a" else r.candidate_a).get(k, specs[k]["default"])) for k in keys] for r in actionable],
            device=dev,
            dtype=torch.float32,
        )
        - lo_t
    ) / spans_t

    ref_model = copy.deepcopy(model).to(dev).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        p_ref = (ref_model(x_pref) - lo_t) / spans_t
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
        p = (model(x_pref) - lo_t) / spans_t
        logp_w = -0.5 * torch.log1p(((y_w - p) ** 2).sum(dim=-1) / denom_var)
        logp_l = -0.5 * torch.log1p(((y_l - p) ** 2).sum(dim=-1) / denom_var)
        dpop_pen = F.relu(logr_w - logp_w)
        margin = beta * ((logp_w - logr_w) - (logp_l - logr_l) - dpop_lambda * dpop_pen)
        dpo_loss = -F.logsigmoid(margin).mean()
        kl_loss = F.mse_loss(p, p_ref)
        winner_loss = F.mse_loss(p, y_w)
        loss = dpo_loss + kl_weight * kl_loss + winner_anchor_weight * winner_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        final_loss = float(loss.detach().item())

    model.eval()
    with torch.no_grad():
        p_post = (model(x_pref) - lo_t) / spans_t
        dist_w_post = torch.mean((p_post - y_w) ** 2, dim=-1)
        dist_l_post = torch.mean((p_post - y_l) ** 2, dim=-1)
        post_win_acc = float((dist_w_post < dist_l_post).float().mean().item())
        post_mean_dist = float(torch.sqrt(dist_w_post).mean().item())

    stats_raw = dict(meta.get("training_stats", {}))
    stats_raw["preference_rounds"] = int(stats_raw.get("preference_rounds", 0)) + 1
    updated_stats = HdPolicyTrainingStats.model_validate(stats_raw)
    meta["training_stats"] = updated_stats.model_dump()
    meta["last_dpo_tuned_at"] = datetime.now(timezone.utc).isoformat()
    save_hd_policy_checkpoint(model, ckpt_path, meta=meta)

    export_info = export_hd_policy_package(
        model,
        safe_policy,
        out_root=exports_dir if exports_dir is not None else EXPORTS_DIR,
        training_stats=updated_stats,
        opset=17,
        verify=True,
    )

    rp = hd_policy_report_path(store, dataset_name, safe_policy)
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
        "policy_name": safe_policy,
        "profile": profile,
        "actionable_pairs": len(actionable),
        "preference_rounds": updated_stats.preference_rounds,
        "win_acc_before": round(pre_win_acc, 4),
        "win_acc_after": round(post_win_acc, 4),
        "mean_dist_to_winner_before": round(pre_mean_dist, 4),
        "mean_dist_to_winner_after": round(post_mean_dist, 4),
        "final_loss": round(final_loss, 5),
        "size_kb": export_info["size_kb"],
        "ort_max_abs_err": export_info["ort_max_abs_err"],
        "export_dir": export_info["export_dir"],
        "manifest": export_info["manifest"],
    }
