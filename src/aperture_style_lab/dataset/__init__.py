"""Step 1 auto-matching engine and dataset persistence store."""

from .matcher import (
    compute_dhash,
    compute_edge_descriptor,
    compute_phash,
    match_folders,
    normalize_stem,
    score_pair,
)
from .store import DatasetStore, recompute_summary, sanitize_dataset_name

__all__ = [
    "compute_dhash",
    "compute_edge_descriptor",
    "compute_phash",
    "match_folders",
    "normalize_stem",
    "score_pair",
    "DatasetStore",
    "recompute_summary",
    "sanitize_dataset_name",
]
