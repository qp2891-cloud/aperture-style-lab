"""Track 2: HD image quality enhancement (policy model + lightweight pixel fine-tuner)."""

from .features import (
    HD_FEATURE_DIM,
    analyze_image_rgb_u8,
    apply_hd_safety_rails,
    compute_baseline_hd_policy,
    estimate_hd_targets_from_pair,
    extract_hd_features_from_pil,
    extract_hd_features_from_rgb_u8,
)

__all__ = [
    "HD_FEATURE_DIM",
    "analyze_image_rgb_u8",
    "apply_hd_safety_rails",
    "compute_baseline_hd_policy",
    "estimate_hd_targets_from_pair",
    "extract_hd_features_from_pil",
    "extract_hd_features_from_rgb_u8",
]
