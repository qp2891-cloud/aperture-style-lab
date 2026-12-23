"""Deterministic 160x120 68D feature extraction matching JS reference spec."""

from .extractor import (
    FEATURE_DIM,
    FEATURE_SPEC_NAME,
    FEATURE_WIDTH,
    FEATURE_HEIGHT,
    compute_heuristic_base,
    extract_features_from_pil,
    extract_features_from_rgb_u8,
    extract_features_from_rgba_u8,
)

__all__ = [
    "FEATURE_DIM",
    "FEATURE_SPEC_NAME",
    "FEATURE_WIDTH",
    "FEATURE_HEIGHT",
    "compute_heuristic_base",
    "extract_features_from_pil",
    "extract_features_from_rgb_u8",
    "extract_features_from_rgba_u8",
]
