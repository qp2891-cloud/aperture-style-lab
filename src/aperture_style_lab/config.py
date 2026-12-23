"""Project paths, contract loading, and runtime environment inspection."""

from __future__ import annotations

import json
import platform
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from .io.image_loader import get_format_capabilities

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_DIR = PROJECT_ROOT / "contracts"
CONTRACT_PATH = CONTRACTS_DIR / "aperture_contract_v1.json"
REFERENCE_JS_EXTRACTOR_PATH = CONTRACTS_DIR / "reference_feature_extractor.js"
HD_CONTRACT_PATH = CONTRACTS_DIR / "aperture_hd_contract_v1.json"
REFERENCE_JS_HD_EXTRACTOR_PATH = CONTRACTS_DIR / "reference_hd_feature_extractor.js"

WORKSPACE_DIR = PROJECT_ROOT / "workspace"
DATASETS_DIR = WORKSPACE_DIR / "datasets"
THUMB_CACHE_DIR = WORKSPACE_DIR / ".thumb_cache"
EXPORTS_DIR = PROJECT_ROOT / "exports"

DEFAULT_PROFILE = "core13"
SUPPORTED_PROFILES = ("core13", "full40")
DEFAULT_HD_PROFILE = "hd_core9"
SUPPORTED_HD_PROFILES = ("hd_core9", "hd_full15")


@lru_cache(maxsize=1)
def load_contract() -> dict[str, Any]:
    """Load the single-source-of-truth Aperture contract JSON."""
    with CONTRACT_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_hd_contract() -> dict[str, Any]:
    """Load the single-source-of-truth Track 2 HD contract JSON."""
    with HD_CONTRACT_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_profile_keys(profile: str = DEFAULT_PROFILE) -> list[str]:
    """Return ordered slider keys for a supported profile ('core13' or 'full40')."""
    if profile not in SUPPORTED_PROFILES:
        raise ValueError(f"Unsupported profile '{profile}'. Expected one of {SUPPORTED_PROFILES}.")
    contract = load_contract()
    return list(contract["profiles"][profile])


def get_hd_profile_keys(profile: str = DEFAULT_HD_PROFILE) -> list[str]:
    """Return ordered HD parameter keys for a supported profile ('hd_core9' or 'hd_full15')."""
    if profile not in SUPPORTED_HD_PROFILES:
        raise ValueError(f"Unsupported HD profile '{profile}'. Expected one of {SUPPORTED_HD_PROFILES}.")
    contract = load_hd_contract()
    return list(contract["profiles"][profile])


def get_device_info() -> dict[str, Any]:
    """Inspect PyTorch/CUDA availability without requiring torch to be installed."""
    info: dict[str, Any] = {
        "torch_installed": False,
        "torch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "device_name": None,
        "compute_capability": None,
        "selected_device": "cpu",
        "rtx50_hint": None,
    }
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return info

    info["torch_installed"] = True
    info["torch_version"] = str(torch.__version__)
    info["cuda_version"] = getattr(torch.version, "cuda", None)
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        info["cuda_available"] = True
        info["device_name"] = torch.cuda.get_device_name(0)
        info["compute_capability"] = f"sm_{cap[0]}{cap[1]}"
        info["selected_device"] = "cuda"
        if cap[0] >= 12 and (info["cuda_version"] or "") < "12.8":
            info["rtx50_hint"] = (
                "Blackwell GPU detected (sm_120+): upgrade PyTorch to CUDA 12.8+ (cu128)."
            )
    return info


def get_hd_perceptual_backend_info() -> dict[str, Any]:
    """Safely inspect optional perceptual loss packages without downloading weights."""
    import importlib.util

    has_lpips = importlib.util.find_spec("lpips") is not None
    has_torchvision = importlib.util.find_spec("torchvision") is not None
    if has_lpips:
        active = "lpips"
    elif has_torchvision:
        active = "torchvision_vgg16"
    else:
        active = "builtin_freq_ssim"
    return {
        "active": active,
        "lpips_installed": has_lpips,
        "torchvision_installed": has_torchvision,
        "fallback": "builtin_freq_ssim",
    }


def get_system_info() -> dict[str, Any]:
    """Return consolidated runtime, format capability, and contract summary."""
    contract = load_contract()
    hd_contract = load_hd_contract()
    return {
        "app": "aperture-style-lab",
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "project_root": str(PROJECT_ROOT),
        "default_profile": DEFAULT_PROFILE,
        "supported_profiles": {
            p: {
                "key_count": len(contract["profiles"][p]),
                "keys": contract["profiles"][p],
            }
            for p in SUPPORTED_PROFILES
        },
        "feature_spec": {
            "name": contract["feature_spec"]["name"],
            "width": contract["feature_spec"]["width"],
            "height": contract["feature_spec"]["height"],
            "dim": contract["feature_spec"]["dim"],
        },
        "default_hd_profile": DEFAULT_HD_PROFILE,
        "hd_profiles": {
            p: {
                "key_count": len(hd_contract["profiles"][p]),
                "keys": hd_contract["profiles"][p],
            }
            for p in SUPPORTED_HD_PROFILES
        },
        "hd_feature_spec": {
            "name": hd_contract["feature_spec"]["name"],
            "dim": hd_contract["feature_spec"]["dim"],
            "patch_size": hd_contract["feature_spec"]["patch_size"],
            "max_patches": hd_contract["feature_spec"]["max_patches"],
        },
        "hd_perceptual_backend": get_hd_perceptual_backend_info(),
        "contract_version": contract["schema_version"],
        "compatible_app": contract["compatible_app"],
        "device": get_device_info(),
        "formats": get_format_capabilities(),
    }
