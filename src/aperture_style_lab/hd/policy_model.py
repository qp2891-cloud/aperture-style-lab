"""Lightweight Residual MLP mapping 36D HD diagnostics features to Aperture HD policy params.

Embeds z-score feature standardization and contract-bounded tanh output scaling directly
inside the PyTorch/ONNX graph (~42-50 KB single-file FP32 Opset 17 ONNX).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import DEFAULT_HD_PROFILE, get_hd_profile_keys, load_hd_contract


class HdPolicyMLP(nn.Module):
    """36 -> hidden -> Residual -> D HD parameter policy predictor (<100 KB FP32 ONNX)."""

    def __init__(
        self,
        profile: str = DEFAULT_HD_PROFILE,
        in_dim: int = 36,
        hidden_dim: int = 64,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.profile = profile
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout
        self.keys = get_hd_profile_keys(profile)
        self.out_dim = len(self.keys)

        contract = load_hd_contract()
        specs = contract["param_specs"]
        lo = torch.tensor([float(specs[k]["min"]) for k in self.keys], dtype=torch.float32)
        hi = torch.tensor([float(specs[k]["max"]) for k in self.keys], dtype=torch.float32)
        defaults = torch.tensor([float(specs[k]["default"]) for k in self.keys], dtype=torch.float32)

        center = 0.5 * (lo + hi)
        half = (0.5 * (hi - lo)).clamp_min(1e-3)
        self.register_buffer("feat_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(in_dim, dtype=torch.float32))
        self.register_buffer("out_center", center)
        self.register_buffer("out_half", half)

        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim)
        self.res_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.res_norm = nn.LayerNorm(hidden_dim)
        self.res_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, self.out_dim)

        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            for i in range(self.out_dim):
                ratio = float(((defaults[i] - center[i]) / half[i]).clamp(-0.985, 0.985).item())
                bias_val = max(-2.5, min(2.5, math.atanh(ratio)))
                self.head.bias[i] = bias_val

    def set_feature_stats(
        self,
        mean: np.ndarray | torch.Tensor,
        std: np.ndarray | torch.Tensor,
    ) -> None:
        m = torch.as_tensor(mean, dtype=torch.float32, device=self.feat_mean.device).reshape(self.in_dim)
        s = torch.as_tensor(std, dtype=torch.float32, device=self.feat_std.device).reshape(self.in_dim)
        with torch.no_grad():
            self.feat_mean.copy_(m)
            self.feat_std.copy_(s.clamp_min(1e-3))

    def forward(self, hd_features: torch.Tensor) -> torch.Tensor:
        x = ((hd_features - self.feat_mean) / self.feat_std.clamp_min(1e-4)).clamp(-8.0, 8.0)
        h = F.silu(self.in_norm(self.in_proj(x)))
        r = self.res_fc2(self.drop(F.silu(self.res_norm(self.res_fc1(h)))))
        h = h + r
        u = self.head(h)
        return self.out_center + self.out_half * torch.tanh(u)


def params_tensor_to_dict(
    t: torch.Tensor,
    *,
    profile: str = DEFAULT_HD_PROFILE,
    round_values: bool = False,
) -> dict[str, float]:
    keys = get_hd_profile_keys(profile)
    contract = load_hd_contract()
    specs = contract["param_specs"]
    vec = t.detach().cpu().reshape(-1).tolist()
    out: dict[str, float] = {}
    for k, v in zip(keys, vec):
        lo = float(specs[k]["min"])
        hi = float(specs[k]["max"])
        clamped = max(lo, min(hi, float(v)))
        out[k] = round(clamped, 2) if round_values else clamped
    return out


def save_hd_policy_checkpoint(
    model: HdPolicyMLP,
    path: Path | str,
    meta: Optional[dict[str, Any]] = None,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0.0",
        "arch": {
            "profile": model.profile,
            "in_dim": model.in_dim,
            "hidden_dim": model.hidden_dim,
            "dropout": model.dropout_rate,
        },
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": meta or {},
    }
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    return out_path


def load_hd_policy_checkpoint(
    path: Path | str,
    device: str | torch.device = "cpu",
) -> tuple[HdPolicyMLP, dict[str, Any]]:
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"HD policy checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = payload["arch"]
    model = HdPolicyMLP(
        profile=arch["profile"],
        in_dim=int(arch.get("in_dim", 36)),
        hidden_dim=int(arch.get("hidden_dim", 64)),
        dropout=float(arch.get("dropout", 0.08)),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, dict(payload.get("meta", {}))
