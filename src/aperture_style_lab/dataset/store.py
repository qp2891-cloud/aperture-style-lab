"""Atomic JSON persistence for Step 1 reviewed datasets."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from ..config import DATASETS_DIR

VALID_REVIEW_STATUSES = frozenset({"pending", "confirmed", "rejected", "reference_only"})
_UNSAFE_NAME_RE = re.compile(r"[^\w\-가-힣]+", re.UNICODE)


def sanitize_dataset_name(name: str) -> str:
    """Normalize a user-provided dataset name into a safe single path segment."""
    cleaned = _UNSAFE_NAME_RE.sub("_", (name or "").strip()).strip("._-")
    if not cleaned:
        raise ValueError("Dataset name must contain at least one alphanumeric or Hangul character.")
    return cleaned[:80]


def recompute_summary(dataset: dict[str, Any]) -> dict[str, int]:
    """Recompute counts across items, raw_files, and warnings."""
    items = dataset.get("items", [])
    auto_matched = 0
    needs_review = 0
    auto_reference_only = 0
    confirmed = 0
    rejected = 0
    pending = 0
    reference_only = 0

    for it in items:
        a_st = it.get("auto_status")
        if a_st == "auto_matched":
            auto_matched += 1
        elif a_st == "needs_review":
            needs_review += 1
        elif a_st == "reference_only":
            auto_reference_only += 1

        r_st = it.get("review_status")
        if r_st == "confirmed":
            confirmed += 1
        elif r_st == "rejected":
            rejected += 1
        elif r_st == "reference_only":
            reference_only += 1
        else:
            pending += 1

    return {
        "raw_count": len(dataset.get("raw_files", [])),
        "edited_count": len(items),
        "auto_matched": auto_matched,
        "needs_review": needs_review,
        "auto_reference_only": auto_reference_only,
        "confirmed": confirmed,
        "rejected": rejected,
        "pending": pending,
        "reference_only": reference_only,
        "warning_count": len(dataset.get("warnings", [])),
    }


class DatasetStore:
    """Manages `<base_dir>/<dataset_name>/dataset.json` with atomic writes."""

    def __init__(self, base_dir: Path | str | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else DATASETS_DIR
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _dataset_path(self, name: str) -> Path:
        safe = sanitize_dataset_name(name)
        return self.base_dir / safe / "dataset.json"

    def save(self, dataset: dict[str, Any]) -> Path:
        safe = sanitize_dataset_name(dataset["name"])
        dataset["name"] = safe
        dataset["updated_at"] = datetime.now(timezone.utc).isoformat()
        dataset["summary"] = recompute_summary(dataset)

        target = self.base_dir / safe / "dataset.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, target)
        return target

    def load(self, name: str) -> dict[str, Any]:
        path = self._dataset_path(name)
        if not path.exists():
            raise FileNotFoundError(f"Dataset '{name}' not found.")
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        data["summary"] = recompute_summary(data)
        return data

    def list_datasets(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        if not self.base_dir.exists():
            return results
        for child in sorted(self.base_dir.iterdir()):
            ds_file = child / "dataset.json"
            if not ds_file.is_file():
                continue
            try:
                with ds_file.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                results.append(
                    {
                        "name": data.get("name", child.name),
                        "profile": data.get("profile", "core13"),
                        "raw_dir": data.get("raw_dir", ""),
                        "edited_dir": data.get("edited_dir", ""),
                        "updated_at": data.get("updated_at", ""),
                        "summary": recompute_summary(data),
                    }
                )
            except Exception:
                continue
        results.sort(key=lambda d: d.get("updated_at", ""), reverse=True)
        return results

    def update_item(
        self,
        name: str,
        item_id: str,
        *,
        review_status: Optional[str] = None,
        matched_raw_id: Any = ...,
        notes: Optional[str] = None,
    ) -> tuple[dict[str, Any], dict[str, int]]:
        dataset = self.load(name)
        raw_by_id = {r["id"]: r for r in dataset.get("raw_files", [])}

        target_item: Optional[dict[str, Any]] = None
        for it in dataset.get("items", []):
            if it.get("id") == item_id:
                target_item = it
                break
        if target_item is None:
            raise KeyError(f"Item '{item_id}' not found in dataset '{name}'.")

        if matched_raw_id is not ...:
            if matched_raw_id is None or matched_raw_id == "":
                target_item["matched_raw_id"] = None
                target_item["matched_raw_path"] = None
                target_item["matched_raw_filename"] = None
                if review_status is None:
                    review_status = "reference_only"
            else:
                if matched_raw_id not in raw_by_id:
                    raise ValueError(f"Unknown raw_id '{matched_raw_id}' in dataset '{name}'.")
                raw_entry = raw_by_id[matched_raw_id]
                target_item["matched_raw_id"] = raw_entry["id"]
                target_item["matched_raw_path"] = raw_entry["path"]
                target_item["matched_raw_filename"] = raw_entry["filename"]
                # If reassigning from reference_only without explicit status, move to pending
                if review_status is None and target_item.get("review_status") == "reference_only":
                    review_status = "pending"

        if review_status is not None:
            if review_status not in VALID_REVIEW_STATUSES:
                raise ValueError(
                    f"Invalid review_status '{review_status}'. Must be one of {sorted(VALID_REVIEW_STATUSES)}."
                )
            target_item["review_status"] = review_status
            if review_status == "reference_only":
                target_item["matched_raw_id"] = None
                target_item["matched_raw_path"] = None
                target_item["matched_raw_filename"] = None

        if notes is not None:
            target_item["notes"] = str(notes)

        self.save(dataset)
        return target_item, dataset["summary"]

    def bulk_confirm(self, name: str, min_confidence: float = 0.76) -> tuple[int, dict[str, int]]:
        dataset = self.load(name)
        changed = 0
        for it in dataset.get("items", []):
            if (
                it.get("auto_status") == "auto_matched"
                and it.get("review_status") == "pending"
                and it.get("matched_raw_id")
                and float(it.get("scores", {}).get("confidence", 0.0)) >= min_confidence
            ):
                it["review_status"] = "confirmed"
                changed += 1
        self.save(dataset)
        return changed, dataset["summary"]
