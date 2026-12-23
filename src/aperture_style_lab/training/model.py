"""Lightweight Residual MLP mapping 68D photo features to Aperture slider targets.

Embeds input z-score standardization and contract-bounded tanh output scaling
directly inside the PyTorch/ONNX graph so runtime inference requires zero external stats.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import DEFAULT_PROFILE, get_profile_keys, load_contract


class StylePredictorMLP(nn.Module):
    """68 -> hidden -> Residual -> D slider predictor (~55-65 KB FP32 ONNX)."""

    def __init__(
        self,
        profile: str = DEFAULT_PROFILE,
        in_dim: int = 68,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.profile = profile
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout
        self.keys = get_profile_keys(profile)
        self.out_dim = len(self.keys)

        contract = load_contract()
        specs = contract["slider_specs"]
        lo = torch.tensor([float(specs[k]["min"]) for k in self.keys], dtype=torch.float32)
        hi = torch.tensor([float(specs[k]["max"]) for k in self.keys], dtype=torch.float32)

        self.register_buffer("feat_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(in_dim, dtype=torch.float32))
        self.register_buffer("out_center", 0.5 * (lo + hi))
        self.register_buffer("out_half", 0.5 * (hi - lo))

        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim)
        self.res_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.res_norm = nn.LayerNorm(hidden_dim)
        self.res_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, self.out_dim)

        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head.bias)
        if "sharp" in self.keys:
            # sharp range is [0, 100]; initialize near ~1.2 instead of 50.0
            with torch.no_grad():
                self.head.bias[self.keys.index("sharp")] = -2.2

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

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = ((features - self.feat_mean) / self.feat_std.clamp_min(1e-4)).clamp(-8.0, 8.0)
        h = F.silu(self.in_norm(self.in_proj(x)))
        r = self.res_fc2(self.drop(F.silu(self.res_norm(self.res_fc1(h)))))
        h = h + r
        u = self.head(h)
        return self.out_center + self.out_half * torch.tanh(u)


def save_checkpoint(
    model: StylePredictorMLP,
    path: Path | str,
    meta: Optional[dict[str, Any]] = None,
) -> Path:
    """Save model weights, architecture config, and training metadata."""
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


def load_checkpoint(
    path: Path | str,
    device: str | torch.device = "cpu",
) -> tuple[StylePredictorMLP, dict[str, Any]]:
    """Load a StylePredictorMLP checkpoint and its metadata dict."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = payload["arch"]
    model = StylePredictorMLP(
        profile=arch["profile"],
        in_dim=int(arch.get("in_dim", 68)),
        hidden_dim=int(arch.get("hidden_dim", 64)),
        dropout=float(arch.get("dropout", 0.1)),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, dict(payload.get("meta", {}))
