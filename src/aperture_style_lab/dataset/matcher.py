"""3-stage color-invariant photo pair matcher (raw <-> edited / reference_only).

Stage 1: Filename stem normalization (with camera frame ID extraction) + EXIF DateTimeOriginal.
Stage 2: Luminance-normalized pHash + dHash + percentile-stretched Sobel edge structure
         (including center-crop tolerance for mildly cropped edits).
Stage 3: Globally optimal 1:1 bipartite assignment with dummy unmatched columns so
         unpaired photos cleanly become `reference_only`.
"""

from __future__ import annotations

import difflib
import hashlib
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from ..io.image_loader import load_image_safe, scan_image_files

# Precompute 32x32 orthonormal DCT-II matrix for deterministic pHash
def _build_dct_matrix(n: int = 32) -> np.ndarray:
    mat = np.zeros((n, n), dtype=np.float64)
    scale0 = math.sqrt(1.0 / n)
    scale = math.sqrt(2.0 / n)
    for k in range(n):
        alpha = scale0 if k == 0 else scale
        for i in range(n):
            mat[k, i] = alpha * math.cos(math.pi * (2 * i + 1) * k / (2.0 * n))
    return mat


_DCT32 = _build_dct_matrix(32)

_CAMERA_ID_RE = re.compile(r"(?<![a-z0-9])([a-z]{1,4})[_-]?(\d{4,6})(?!\d)")
_SUFFIX_PATTERNS = [
    re.compile(r"\s*\(\d+\)$"),
    re.compile(
        r"(?:[_\s-]+)(?:edit(?:ed)?|retouch(?:ed)?|final|frame|aw|export(?:ed)?|web|sns|copy|graded?|color|toned?|out|orig|raw|hdr|v\d+|rev\d+|보정|수정|완성|최종|원본|리터칭|완)$"
    ),
]


def normalize_stem(filename: str) -> tuple[str, Optional[str]]:
    """Return (normalized_stem, canonical_camera_frame_id)."""
    stem = Path(filename).stem.lower().strip()
    frame_match = _CAMERA_ID_RE.search(stem)
    frame_id = f"{frame_match.group(1)}{frame_match.group(2)}" if frame_match else None

    cleaned = stem
    for _ in range(5):
        prev = cleaned
        for pat in _SUFFIX_PATTERNS:
            cleaned = pat.sub("", cleaned).strip(" _-")
        if cleaned == prev:
            break
    # Collapse separators for comparison
    cleaned = re.sub(r"[\s_-]+", "_", cleaned).strip("_")
    return cleaned or stem, frame_id


def _pil_to_gray_u8(img: Image.Image) -> np.ndarray:
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float64)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    return np.clip(np.floor(gray + 0.5), 0, 255).astype(np.uint8)


def compute_phash(gray_u8: np.ndarray) -> np.ndarray:
    """Compute 64-bit DCT perceptual hash (luminance only, color-invariant)."""
    img32 = Image.fromarray(gray_u8, mode="L").resize((32, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(img32, dtype=np.float64)
    dct = _DCT32 @ arr @ _DCT32.T
    low = dct[:8, :8].copy()
    ac_vals = low.reshape(-1)[1:]
    med = float(np.median(ac_vals))
    return (low > med).reshape(-1)


def compute_dhash(gray_u8: np.ndarray) -> np.ndarray:
    """Compute 64-bit horizontal gradient difference hash."""
    img9x8 = Image.fromarray(gray_u8, mode="L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(img9x8, dtype=np.float64)
    return (arr[:, 1:] > arr[:, :-1]).reshape(-1)


def compute_edge_descriptor(
    gray_u8: np.ndarray,
    center_crop: Optional[float] = None,
) -> np.ndarray:
    """Compute exposure/color-invariant 256D Sobel edge magnitude descriptor."""
    src = gray_u8
    if center_crop is not None and 0.1 < center_crop < 1.0:
        h, w = src.shape
        ch = max(8, int(round(h * center_crop)))
        cw = max(8, int(round(w * center_crop)))
        y0 = (h - ch) // 2
        x0 = (w - cw) // 2
        src = src[y0 : y0 + ch, x0 : x0 + cw]

    img64 = Image.fromarray(src, mode="L").resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(img64, dtype=np.float64)

    p5 = float(np.percentile(arr, 5))
    p95 = float(np.percentile(arr, 95))
    span = p95 - p5
    if span > 1e-6:
        norm = np.clip((arr - p5) / span, 0.0, 1.0)
    else:
        return np.zeros(256, dtype=np.float32)

    pad = np.pad(norm, ((1, 1), (1, 1)), mode="edge")
    gx = (
        -pad[:-2, :-2] + pad[:-2, 2:]
        - 2.0 * pad[1:-1, :-2] + 2.0 * pad[1:-1, 2:]
        - pad[2:, :-2] + pad[2:, 2:]
    )
    gy = (
        -pad[:-2, :-2] - 2.0 * pad[:-2, 1:-1] - pad[:-2, 2:]
        + pad[2:, :-2] + 2.0 * pad[2:, 1:-1] + pad[2:, 2:]
    )
    mag = np.sqrt(gx * gx + gy * gy + 1e-8)
    pooled = mag.reshape(16, 4, 16, 4).mean(axis=(1, 3)).reshape(-1)
    pooled = pooled - float(pooled.mean())
    norm_l2 = float(np.linalg.norm(pooled))
    if norm_l2 <= 1e-8:
        return np.zeros(256, dtype=np.float32)
    return (pooled / norm_l2).astype(np.float32)


@dataclass
class ImageSignature:
    id: str
    path: str
    rel_path: str
    filename: str
    norm_stem: str
    frame_id: Optional[str]
    exif_datetime: Optional[float]
    exif_datetime_str: Optional[str]
    format_family: str
    loader_used: str
    width: int
    height: int
    warning: Optional[str]
    phash: np.ndarray
    dhash: np.ndarray
    edge_full: np.ndarray
    edge_center: np.ndarray

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "path": self.path,
            "rel_path": self.rel_path,
            "filename": self.filename,
            "norm_stem": self.norm_stem,
            "frame_id": self.frame_id,
            "exif_datetime": self.exif_datetime,
            "exif_datetime_str": self.exif_datetime_str,
            "format_family": self.format_family,
            "loader_used": self.loader_used,
            "width": self.width,
            "height": self.height,
            "warning": self.warning,
        }


def _make_stable_id(prefix: str, rel_path: str) -> str:
    digest = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{digest}"


def _extract_signature(prefix: str, path: Path, root: Path) -> tuple[Optional[ImageSignature], Optional[dict[str, Any]]]:
    rel = path.relative_to(root).as_posix()
    res = load_image_safe(path, max_side=512, prefer_embedded_preview=True)
    if not res.ok or res.image is None or res.metadata is None:
        return None, {
            "path": str(path),
            "rel_path": rel,
            "filename": path.name,
            "role": prefix,
            "error_code": res.error_code or "decode_error",
            "message": res.warning or f"Failed to load {path.name}",
            "hint": res.hint,
        }

    gray = _pil_to_gray_u8(res.image)
    norm_s, frame_id = normalize_stem(path.name)
    sig = ImageSignature(
        id=_make_stable_id(prefix, rel),
        path=str(path),
        rel_path=rel,
        filename=path.name,
        norm_stem=norm_s,
        frame_id=frame_id,
        exif_datetime=res.metadata.exif_datetime,
        exif_datetime_str=res.metadata.exif_datetime_str,
        format_family=res.metadata.format_family,
        loader_used=res.loader_used,
        width=res.metadata.width,
        height=res.metadata.height,
        warning=res.warning,
        phash=compute_phash(gray),
        dhash=compute_dhash(gray),
        edge_full=compute_edge_descriptor(gray, center_crop=None),
        edge_center=compute_edge_descriptor(gray, center_crop=0.75),
    )
    warn_entry = None
    if res.warning:
        warn_entry = {
            "path": str(path),
            "rel_path": rel,
            "filename": path.name,
            "role": prefix,
            "error_code": "fallback_used",
            "message": res.warning,
            "hint": res.hint,
        }
    return sig, warn_entry


def score_pair(raw_sig: ImageSignature, edit_sig: ImageSignature) -> dict[str, float]:
    """Compute color-invariant similarity scores and final confidence between two signatures."""
    phash_sim = 1.0 - float(np.count_nonzero(raw_sig.phash != edit_sig.phash)) / 64.0
    dhash_sim = 1.0 - float(np.count_nonzero(raw_sig.dhash != edit_sig.dhash)) / 64.0

    dot_full = float(np.dot(raw_sig.edge_full, edit_sig.edge_full))
    dot_rc = float(np.dot(raw_sig.edge_center, edit_sig.edge_full))
    dot_ec = float(np.dot(raw_sig.edge_full, edit_sig.edge_center))
    edge_sim = max(0.0, min(1.0, max(dot_full, 0.96 * dot_rc, 0.96 * dot_ec)))

    visual_sim = 0.35 * phash_sim + 0.15 * dhash_sim + 0.50 * edge_sim

    # Stem similarity
    if raw_sig.norm_stem == edit_sig.norm_stem:
        stem_sim = 1.0
    elif raw_sig.frame_id and edit_sig.frame_id and raw_sig.frame_id == edit_sig.frame_id:
        stem_sim = 1.0
    else:
        ratio = difflib.SequenceMatcher(None, raw_sig.norm_stem, edit_sig.norm_stem).ratio()
        stem_sim = ratio if ratio >= 0.72 else 0.0

    # EXIF DateTimeOriginal proximity
    exif_sim = 0.0
    if raw_sig.exif_datetime is not None and edit_sig.exif_datetime is not None:
        dt = abs(raw_sig.exif_datetime - edit_sig.exif_datetime)
        if dt <= 2.0:
            exif_sim = 1.0
        elif dt < 15.0:
            exif_sim = (15.0 - dt) / 13.0

    # Visual floor safeguard: metadata can NEVER force a false pair on an unrelated photo
    if visual_sim < 0.42:
        confidence = visual_sim * 0.75
    else:
        bonus_stem = 0.15 if stem_sim >= 0.85 else 0.0
        confidence = min(1.0, visual_sim + 0.18 * exif_sim + bonus_stem)

    return {
        "confidence": round(confidence, 4),
        "visual_sim": round(visual_sim, 4),
        "phash_sim": round(phash_sim, 4),
        "dhash_sim": round(dhash_sim, 4),
        "edge_sim": round(edge_sim, 4),
        "exif_sim": round(exif_sim, 4),
        "stem_sim": round(stem_sim, 4),
    }


def match_folders(
    raw_dir: Path | str,
    edited_dir: Path | str,
    dataset_name: str = "default",
    profile: str = "core13",
    auto_threshold: float = 0.76,
    review_threshold: float = 0.54,
    visual_auto_floor: float = 0.58,
    visual_review_floor: float = 0.45,
    recursive: bool = True,
) -> dict[str, Any]:
    """Scan raw and edited folders, perform 1:1 optimal matching, and classify reference_only."""
    raw_root = Path(raw_dir).resolve()
    edited_root = Path(edited_dir).resolve()
    if not raw_root.exists() or not raw_root.is_dir():
        raise ValueError(f"Raw directory does not exist: {raw_root}")
    if not edited_root.exists() or not edited_root.is_dir():
        raise ValueError(f"Edited directory does not exist: {edited_root}")

    raw_paths = scan_image_files(raw_root, recursive=recursive)
    edited_paths = scan_image_files(edited_root, recursive=recursive)

    warnings: list[dict[str, Any]] = []
    raw_sigs: list[ImageSignature] = []
    for p in raw_paths:
        sig, warn = _extract_signature("raw", p, raw_root)
        if sig is not None:
            raw_sigs.append(sig)
        if warn is not None:
            warnings.append(warn)

    edit_sigs: list[ImageSignature] = []
    for p in edited_paths:
        sig, warn = _extract_signature("edit", p, edited_root)
        if sig is not None:
            edit_sigs.append(sig)
        if warn is not None:
            warnings.append(warn)

    n_e = len(edit_sigs)
    n_r = len(raw_sigs)

    score_grid: list[list[dict[str, float]]] = []
    assigned_raw_idx: list[Optional[int]] = [None] * n_e

    if n_e > 0 and n_r > 0:
        for ei in range(n_e):
            row_scores = [score_pair(raw_sigs[ri], edit_sigs[ei]) for ri in range(n_r)]
            score_grid.append(row_scores)

        # Build padded cost matrix: columns [0..n_r-1] are raw candidates,
        # columns [n_r..n_r+n_e-1] are dummy "unmatched / reference_only" slots.
        cost = np.full((n_e, n_r + n_e), fill_value=10.0, dtype=np.float64)
        for ei in range(n_e):
            for ri in range(n_r):
                sc = score_grid[ei][ri]
                if sc["confidence"] >= review_threshold and sc["visual_sim"] >= visual_review_floor:
                    cost[ei, ri] = -sc["confidence"]
            # Slightly worse than review_threshold so valid pairs above floor beat dummy
            cost[ei, n_r + ei] = -(review_threshold - 1e-4)

        row_ind, col_ind = linear_sum_assignment(cost)
        for ei, ci in zip(row_ind, col_ind):
            if ci < n_r and cost[ei, ci] < 0.0:
                assigned_raw_idx[ei] = int(ci)

    items: list[dict[str, Any]] = []
    for ei, esig in enumerate(edit_sigs):
        top_candidates: list[dict[str, Any]] = []
        if n_r > 0:
            ranked = sorted(
                ((ri, score_grid[ei][ri]) for ri in range(n_r)),
                key=lambda pair: pair[1]["confidence"],
                reverse=True,
            )[:3]
            for ri, sc in ranked:
                rs = raw_sigs[ri]
                top_candidates.append(
                    {
                        "raw_id": rs.id,
                        "filename": rs.filename,
                        "path": rs.path,
                        "scores": sc,
                    }
                )

        ri_assigned = assigned_raw_idx[ei]
        if ri_assigned is not None:
            sc = score_grid[ei][ri_assigned]
            rs = raw_sigs[ri_assigned]
            if sc["confidence"] >= auto_threshold and sc["visual_sim"] >= visual_auto_floor:
                auto_status = "auto_matched"
            else:
                auto_status = "needs_review"
            review_status = "pending"
            matched_raw_id = rs.id
            matched_raw_path = rs.path
            matched_raw_filename = rs.filename
            scores_out = sc
        else:
            auto_status = "reference_only"
            review_status = "reference_only"
            matched_raw_id = None
            matched_raw_path = None
            matched_raw_filename = None
            scores_out = (
                top_candidates[0]["scores"]
                if top_candidates
                else {
                    "confidence": 0.0,
                    "visual_sim": 0.0,
                    "phash_sim": 0.0,
                    "dhash_sim": 0.0,
                    "edge_sim": 0.0,
                    "exif_sim": 0.0,
                    "stem_sim": 0.0,
                }
            )

        items.append(
            {
                "id": esig.id,
                "edited": esig.to_meta_dict(),
                "matched_raw_id": matched_raw_id,
                "matched_raw_path": matched_raw_path,
                "matched_raw_filename": matched_raw_filename,
                "auto_status": auto_status,
                "review_status": review_status,
                "scores": scores_out,
                "top_candidates": top_candidates,
                "notes": "",
            }
        )

    # Sort items so needs_review come first, then auto_matched, then reference_only
    order = {"needs_review": 0, "auto_matched": 1, "reference_only": 2}
    items.sort(key=lambda it: (order.get(it["auto_status"], 9), -it["scores"]["confidence"], it["edited"]["filename"].lower()))

    now_iso = datetime.now(timezone.utc).isoformat()
    dataset: dict[str, Any] = {
        "schema_version": "1.0.0",
        "name": dataset_name,
        "profile": profile,
        "raw_dir": str(raw_root),
        "edited_dir": str(edited_root),
        "created_at": now_iso,
        "updated_at": now_iso,
        "thresholds": {
            "auto_threshold": auto_threshold,
            "review_threshold": review_threshold,
            "visual_auto_floor": visual_auto_floor,
            "visual_review_floor": visual_review_floor,
        },
        "raw_files": [r.to_meta_dict() for r in raw_sigs],
        "items": items,
        "warnings": warnings,
    }
    from .store import recompute_summary

    dataset["summary"] = recompute_summary(dataset)
    return dataset
