"""FastAPI server for Step 1 dataset review, Step 2 inverse fitting, and Step 3 training/ONNX/DPO."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

from ..config import DEFAULT_PROFILE, EXPORTS_DIR, PROJECT_ROOT, WORKSPACE_DIR, get_system_info
from ..dataset.matcher import ScanCancelledError, match_folders
from ..dataset.store import DatasetStore, sanitize_dataset_name
from ..features.extractor import extract_features_from_pil
from ..io.image_loader import load_image_safe
from .auth import PinAuthManager, client_ip_key, is_direct_loopback, resolve_pin_config

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _clean_path_str(val: str) -> str:
    cleaned = (val or "").strip()
    while len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
        cleaned = cleaned[1:-1].strip()
    return cleaned.strip('"').strip("'").strip()


def _open_folder_dialog(title: str = "폴더 선택", initial_dir: Optional[str] = None) -> Optional[str]:
    """Open a native folder picker in a dedicated subprocess so Tk runs on a main thread."""
    init_dir = ""
    if initial_dir:
        cand = Path(_clean_path_str(initial_dir)).expanduser()
        if cand.exists() and cand.is_dir():
            init_dir = str(cand)

    tk_script = (
        "import json, sys, tkinter as tk\n"
        "from tkinter import filedialog\n"
        "title = sys.argv[1] if len(sys.argv) > 1 else '폴더 선택'\n"
        "init_dir = sys.argv[2] if len(sys.argv) > 2 else ''\n"
        "root = tk.Tk()\n"
        "root.withdraw()\n"
        "try:\n"
        "    root.attributes('-topmost', True)\n"
        "except Exception:\n"
        "    pass\n"
        "try:\n"
        "    root.update()\n"
        "except Exception:\n"
        "    pass\n"
        "selected = filedialog.askdirectory(parent=root, title=title, initialdir=init_dir or None, mustexist=True)\n"
        "root.destroy()\n"
        "print(json.dumps({'path': selected or ''}, ensure_ascii=True))\n"
    )
    env = os.environ.copy()
    if env.get("PYTHONUTF8") == "1":
        env["PYTHONUTF8"] = "0"

    proc = subprocess.run(
        [sys.executable, "-c", tk_script, title, init_dir],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"폴더 선택 창을 열 수 없습니다: {err or f'exit {proc.returncode}'}")

    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        return None
    payload = json.loads(lines[-1])
    selected = (payload.get("path") or "").strip()
    if not selected:
        return None
    if os.name == "nt":
        selected = os.path.normpath(selected)
    return selected


class ScanRequest(BaseModel):
    dataset_name: str = Field(..., min_length=1, max_length=80)
    raw_dir: str = Field(..., min_length=1)
    edited_dir: str = Field(..., min_length=1)
    profile: Literal["core13", "full40"] = "full40"
    auto_threshold: float = Field(0.76, ge=0.1, le=1.0)
    review_threshold: float = Field(0.54, ge=0.05, le=0.99)
    recursive: bool = True
    full_visual_scan: bool = False


class CancelScanRequest(BaseModel):
    job_id: Optional[str] = None


class BrowseFolderRequest(BaseModel):
    title: str = Field("폴더 선택", max_length=120)
    initial_dir: Optional[str] = None


class PatchItemRequest(BaseModel):
    review_status: Optional[Literal["pending", "confirmed", "rejected", "reference_only"]] = None
    matched_raw_id: Optional[str] = None
    notes: Optional[str] = None


class BulkConfirmRequest(BaseModel):
    min_confidence: float = Field(0.76, ge=0.0, le=1.0)


class FitRequest(BaseModel):
    profile: Literal["core13", "full40"] = DEFAULT_PROFILE
    steps: int = Field(220, ge=10, le=2000)
    resolution: int = Field(384, ge=64, le=1024)
    prior_weight: float = Field(0.08, ge=0.0, le=2.0)
    reg_weight: float = Field(0.004, ge=0.0, le=0.5)
    device: str = "auto"


class TrainRequest(BaseModel):
    style_name: str = Field(..., min_length=1, max_length=80)
    profile: Literal["core13", "full40"] = DEFAULT_PROFILE
    epochs: int = Field(180, ge=1, le=3000)
    e2e_epochs: int = Field(30, ge=0, le=500)
    hidden_dim: int = Field(64, ge=16, le=96)
    prior_weight: float = Field(0.05, ge=0.0, le=2.0)
    anchor_weight: float = Field(0.35, ge=0.0, le=5.0)
    e2e_resolution: int = Field(160, ge=64, le=512)
    run_golden: bool = False
    device: str = "auto"


class AbSampleRequest(BaseModel):
    style_name: str = Field(..., min_length=1, max_length=80)
    profile: Literal["core13", "full40"] = DEFAULT_PROFILE
    photo_path: Optional[str] = None
    seed: Optional[int] = None


class AbRenderRequest(BaseModel):
    photo_path: str = Field(..., min_length=1)
    profile: Literal["core13", "full40"] = DEFAULT_PROFILE
    sliders: dict[str, float]
    max_side: int = Field(1440, ge=64, le=2048)


class FeedbackRequest(BaseModel):
    style_name: str = Field(..., min_length=1, max_length=80)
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


class TuneDpoRequest(BaseModel):
    style_name: str = Field(..., min_length=1, max_length=80)
    profile: Literal["core13", "full40"] = DEFAULT_PROFILE
    steps: int = Field(60, ge=5, le=1000)
    lr: float = Field(5e-4, gt=0.0, le=0.1)
    beta: float = Field(2.0, gt=0.0, le=20.0)
    sigma: float = Field(0.25, gt=0.01, le=2.0)
    device: str = "auto"


class HdPolicyTrainRequest(BaseModel):
    policy_name: str = Field(..., min_length=1, max_length=80)
    profile: Literal["hd_core9", "hd_full15"] = "hd_core9"
    epochs: int = Field(160, ge=1, le=3000)
    hidden_dim: int = Field(64, ge=16, le=96)
    lr: float = Field(2e-3, gt=0.0, le=0.1)
    device: str = "auto"


class HdPolicyAbSampleRequest(BaseModel):
    policy_name: str = Field(..., min_length=1, max_length=80)
    profile: Literal["hd_core9", "hd_full15"] = "hd_core9"
    photo_path: Optional[str] = None
    seed: Optional[int] = None


class HdPolicyAbRenderRequest(BaseModel):
    photo_path: str = Field(..., min_length=1)
    params: dict[str, float]
    max_side: int = Field(1440, ge=64, le=2048)


class HdPolicyFeedbackRequest(BaseModel):
    policy_name: str = Field(..., min_length=1, max_length=80)
    profile: Literal["hd_core9", "hd_full15"] = "hd_core9"
    model_version: str = ""
    photo_id: str
    photo_path: str
    feature_36d: list[float] = Field(..., min_length=36, max_length=36)
    candidate_a: dict[str, float]
    candidate_b: dict[str, float]
    candidate_a_label: str = "policy_current"
    candidate_b_label: str = "explore_variant"
    winner: Literal["a", "b", "tie", "skip"]
    tags: list[str] = Field(default_factory=list)
    notes: str = ""


class HdPolicyTuneDpoRequest(BaseModel):
    policy_name: str = Field(..., min_length=1, max_length=80)
    profile: Literal["hd_core9", "hd_full15"] = "hd_core9"
    steps: int = Field(60, ge=5, le=1000)
    lr: float = Field(5e-4, gt=0.0, le=0.1)
    beta: float = Field(2.0, gt=0.0, le=20.0)
    sigma: float = Field(0.25, gt=0.01, le=2.0)
    device: str = "auto"


class HdPixelPreviewRequest(BaseModel):
    photo_path: Optional[str] = None
    arch: Literal["nafnet_lite_1x", "span_lite_2x"] = "nafnet_lite_1x"
    preset: Literal["light", "medium", "heavy"] = "medium"
    crop_size: int = Field(192, ge=64, le=384)
    hd_model_name: Optional[str] = None
    seed: int = 42


class HdPixelTrainRequest(BaseModel):
    hd_model_name: str = Field(..., min_length=1, max_length=80)
    arch: Literal["nafnet_lite_1x", "span_lite_2x"] = "nafnet_lite_1x"
    preset: Literal["light", "medium", "heavy"] = "medium"
    steps: int = Field(40, ge=1, le=5000)
    batch_size: int = Field(4, ge=1, le=32)
    patch_size: int = Field(128, ge=64, le=384)
    lr: float = Field(2e-4, gt=0.0, le=0.05)
    real_pair_ratio: float = Field(0.0, ge=0.0, le=0.5)
    perceptual_mode: Literal["auto", "lpips", "torchvision", "builtin"] = "auto"
    width: Optional[int] = Field(None, ge=8, le=64)
    channels: Optional[int] = Field(None, ge=8, le=64)
    device: str = "auto"


class PinLoginRequest(BaseModel):
    pin: str = Field(..., min_length=1, max_length=16)


class MobilePairRequest(BaseModel):
    dataset_name: str = Field(..., min_length=1, max_length=80)
    track: Literal["style", "hd_policy"] = "style"
    model_name: str = Field(..., min_length=1, max_length=80)
    profile: str = Field(..., min_length=1, max_length=32)
    exclude_photo_ids: list[str] = Field(default_factory=list)
    seed: Optional[int] = None


class MobileVoteRequest(BaseModel):
    dataset_name: str = Field(..., min_length=1, max_length=80)
    track: Literal["style", "hd_policy"] = "style"
    model_name: str = Field(..., min_length=1, max_length=80)
    profile: str = Field(..., min_length=1, max_length=32)
    model_version: str = ""
    photo_id: str
    photo_path: str
    feature_vector: list[float]
    candidate_a: dict[str, float]
    candidate_b: dict[str, float]
    candidate_a_label: str = "model_current"
    candidate_b_label: str = "explore_variant"
    winner: Literal["a", "b", "tie", "skip"]
    tags: list[str] = Field(default_factory=list)
    notes: str = ""


class AutoDpoConfigRequest(BaseModel):
    dataset_name: str = Field(..., min_length=1, max_length=80)
    track: Literal["style", "hd_policy"] = "style"
    model_name: str = Field(..., min_length=1, max_length=80)
    profile: str = Field(..., min_length=1, max_length=32)
    threshold: Optional[int] = Field(None, ge=1, le=500)
    auto_enabled: Optional[bool] = None


class AutoDpoTriggerRequest(BaseModel):
    dataset_name: str = Field(..., min_length=1, max_length=80)
    track: Literal["style", "hd_policy"] = "style"
    model_name: str = Field(..., min_length=1, max_length=80)
    profile: str = Field(..., min_length=1, max_length=32)
    steps: Optional[int] = Field(None, ge=5, le=1000)
    device: Optional[str] = None


class _MobileRenderCache:
    """Bounded thread-safe LRU store for short-lived mobile A/B render tokens."""

    def __init__(self, max_entries: int = 256) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._max_entries = max(16, int(max_entries))

    def put(self, payload: dict[str, Any]) -> str:
        token = uuid.uuid4().hex[:16]
        with self._lock:
            self._entries[token] = payload
            self._entries.move_to_end(token)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
        return token

    def get(self, token: str) -> Optional[dict[str, Any]]:
        with self._lock:
            entry = self._entries.get(token)
            if entry is not None:
                self._entries.move_to_end(token)
                return dict(entry)
            return None


class ScanJobManager:
    """Thread-safe tracker for background Step 1 folder matching scan jobs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._started_mono: dict[str, float] = {}
        self._latest_job_id: Optional[str] = None

    def _snapshot(self, job_id: str) -> Optional[dict[str, Any]]:
        job = self._jobs.get(job_id)
        if job is None:
            return None
        snap = dict(job)
        if snap.get("status") in ("running", "cancelling"):
            started = self._started_mono.get(job_id)
            if started is not None:
                snap["elapsed_sec"] = round(max(0.0, time.monotonic() - started), 1)
        return snap

    def get(self, job_id: Optional[str] = None) -> Optional[dict[str, Any]]:
        with self._lock:
            target_id = job_id or self._latest_job_id
            if not target_id:
                return None
            return self._snapshot(target_id)

    def cancel(self, job_id: Optional[str] = None) -> Optional[dict[str, Any]]:
        with self._lock:
            target_id = job_id or self._latest_job_id
            if not target_id or target_id not in self._jobs:
                return None
            ev = self._cancel_events.get(target_id)
            st = self._jobs[target_id]
            if st.get("status") == "running":
                if ev is not None:
                    ev.set()
                st["status"] = "cancelling"
                st["stage_label"] = "취소 요청됨…"
            return self._snapshot(target_id)

    def start(
        self,
        store: DatasetStore,
        safe_name: str,
        raw_path: Path,
        edited_path: Path,
        req: ScanRequest,
    ) -> dict[str, Any]:
        with self._lock:
            if self._latest_job_id:
                latest = self._jobs.get(self._latest_job_id)
                if latest and latest.get("status") in ("running", "cancelling"):
                    raise RuntimeError("이미 스캔 작업이 진행 중입니다.")

            job_id = uuid.uuid4().hex[:12]
            cancel_event = threading.Event()
            state: dict[str, Any] = {
                "job_id": job_id,
                "dataset_name": safe_name,
                "profile": req.profile,
                "full_visual_scan": bool(req.full_visual_scan),
                "status": "running",
                "stage": "listing",
                "stage_label": "파일 목록 수집 중",
                "current": 0,
                "total": 0,
                "percent": 0.0,
                "current_file": "",
                "raw_total": 0,
                "edited_total": 0,
                "raw_candidates": 0,
                "raw_skipped": 0,
                "elapsed_sec": 0.0,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
                "error": None,
                "summary": None,
                "scan_stats": None,
            }
            self._jobs[job_id] = state
            self._cancel_events[job_id] = cancel_event
            self._started_mono[job_id] = time.monotonic()
            self._latest_job_id = job_id

        def _on_progress(info: dict[str, Any]) -> None:
            with self._lock:
                st = self._jobs.get(job_id)
                if st is None:
                    return
                cur = int(info.get("current", 0))
                tot = int(info.get("total", 0))
                st["stage"] = str(info.get("stage", st["stage"]))
                if st.get("status") == "cancelling":
                    st["stage_label"] = "취소 요청됨…"
                else:
                    st["stage_label"] = str(info.get("stage_label", st["stage_label"]))
                st["current"] = cur
                st["total"] = tot
                st["percent"] = round((cur / tot) * 100.0, 1) if tot > 0 else 0.0
                st["current_file"] = str(info.get("current_file", ""))
                for k in ("raw_total", "edited_total", "raw_candidates", "raw_skipped"):
                    if k in info:
                        st[k] = int(info[k])
                started = self._started_mono.get(job_id)
                if started is not None:
                    st["elapsed_sec"] = round(max(0.0, time.monotonic() - started), 1)

        def _worker() -> None:
            try:
                dataset = match_folders(
                    raw_dir=raw_path,
                    edited_dir=edited_path,
                    dataset_name=safe_name,
                    profile=req.profile,
                    auto_threshold=req.auto_threshold,
                    review_threshold=req.review_threshold,
                    recursive=req.recursive,
                    full_visual_scan=req.full_visual_scan,
                    progress_cb=_on_progress,
                    cancel_event=cancel_event,
                )
                if cancel_event.is_set():
                    raise ScanCancelledError("Scan cancelled by user.")
                with self._lock:
                    st = self._jobs.get(job_id)
                    if st is not None:
                        st["stage"] = "saving"
                        st["stage_label"] = "데이터셋 저장 중"
                        st["percent"] = 99.0
                store.save(dataset)
                with self._lock:
                    st = self._jobs.get(job_id)
                    if st is not None:
                        st["status"] = "completed"
                        st["stage"] = "completed"
                        st["stage_label"] = "스캔 완료"
                        st["percent"] = 100.0
                        st["current_file"] = ""
                        st["summary"] = dataset.get("summary")
                        st["scan_stats"] = dataset.get("scan_stats")
                        st["finished_at"] = datetime.now(timezone.utc).isoformat()
                        started = self._started_mono.get(job_id)
                        if started is not None:
                            st["elapsed_sec"] = round(max(0.0, time.monotonic() - started), 1)
            except ScanCancelledError:
                with self._lock:
                    st = self._jobs.get(job_id)
                    if st is not None:
                        st["status"] = "cancelled"
                        st["stage"] = "cancelled"
                        st["stage_label"] = "스캔이 취소되었습니다"
                        st["current_file"] = ""
                        st["finished_at"] = datetime.now(timezone.utc).isoformat()
                        started = self._started_mono.get(job_id)
                        if started is not None:
                            st["elapsed_sec"] = round(max(0.0, time.monotonic() - started), 1)
            except Exception as exc:
                with self._lock:
                    st = self._jobs.get(job_id)
                    if st is not None:
                        st["status"] = "failed"
                        st["stage"] = "failed"
                        st["stage_label"] = "스캔 실패"
                        st["error"] = str(exc)
                        st["finished_at"] = datetime.now(timezone.utc).isoformat()
                        started = self._started_mono.get(job_id)
                        if started is not None:
                            st["elapsed_sec"] = round(max(0.0, time.monotonic() - started), 1)

        threading.Thread(target=_worker, daemon=True).start()
        return dict(state)


class FitJobManager:
    """Thread-safe tracker for background inverse-fitting jobs per (dataset, profile)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[tuple[str, str], dict[str, Any]] = {}

    def get(self, dataset_name: str, profile: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get((dataset_name, profile))
            return dict(job) if job is not None else None

    def start(self, store: DatasetStore, dataset_name: str, req: FitRequest, total_pairs: int) -> dict[str, Any]:
        key = (dataset_name, req.profile)
        with self._lock:
            existing = self._jobs.get(key)
            if existing and existing.get("status") == "running":
                return dict(existing)
            state: dict[str, Any] = {
                "dataset_name": dataset_name,
                "profile": req.profile,
                "status": "running",
                "current": 0,
                "total": total_pairs,
                "current_file": "",
                "error": None,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
            }
            self._jobs[key] = state

        def _worker() -> None:
            from ..renderer.inverse_fit import fit_dataset

            def _progress(cur: int, tot: int, fname: str) -> None:
                with self._lock:
                    st = self._jobs.get(key)
                    if st is not None:
                        st["current"] = cur
                        st["total"] = tot
                        st["current_file"] = fname

            try:
                fit_dataset(
                    store,
                    dataset_name,
                    profile=req.profile,
                    steps=req.steps,
                    resolution=req.resolution,
                    prior_weight=req.prior_weight,
                    reg_weight=req.reg_weight,
                    device=req.device,
                    progress_cb=_progress,
                )
                with self._lock:
                    st = self._jobs.get(key)
                    if st is not None:
                        st["status"] = "completed"
                        st["current"] = st["total"]
                        st["finished_at"] = datetime.now(timezone.utc).isoformat()
            except Exception as exc:
                with self._lock:
                    st = self._jobs.get(key)
                    if st is not None:
                        st["status"] = "failed"
                        st["error"] = str(exc)
                        st["finished_at"] = datetime.now(timezone.utc).isoformat()

        threading.Thread(target=_worker, daemon=True).start()
        return dict(state)


class TrainJobManager:
    """Thread-safe tracker for background training + ONNX export jobs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[tuple[str, str, str], dict[str, Any]] = {}

    def get(self, dataset_name: str, style_name: str, profile: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get((dataset_name, style_name, profile))
            return dict(job) if job is not None else None

    def start(
        self,
        store: DatasetStore,
        exports_dir: Path,
        dataset_name: str,
        style_name: str,
        req: TrainRequest,
    ) -> dict[str, Any]:
        key = (dataset_name, style_name, req.profile)
        with self._lock:
            existing = self._jobs.get(key)
            if existing and existing.get("status") == "running":
                return dict(existing)
            state: dict[str, Any] = {
                "dataset_name": dataset_name,
                "style_name": style_name,
                "profile": req.profile,
                "status": "running",
                "stage": "init",
                "current": 0,
                "total": req.epochs,
                "metric": None,
                "error": None,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
            }
            self._jobs[key] = state

        def _worker() -> None:
            from ..training.train import train_style_model

            def _progress(stage: str, cur: int, tot: int, val: float) -> None:
                with self._lock:
                    st = self._jobs.get(key)
                    if st is not None:
                        st["stage"] = stage
                        st["current"] = cur
                        st["total"] = tot
                        st["metric"] = round(float(val), 4)

            try:
                train_style_model(
                    store,
                    dataset_name,
                    style_name,
                    profile=req.profile,
                    epochs=req.epochs,
                    e2e_epochs=req.e2e_epochs,
                    hidden_dim=req.hidden_dim,
                    prior_weight=req.prior_weight,
                    anchor_weight=req.anchor_weight,
                    e2e_resolution=req.e2e_resolution,
                    device=req.device,
                    exports_dir=exports_dir,
                    run_golden=req.run_golden,
                    progress_cb=_progress,
                )
                with self._lock:
                    st = self._jobs.get(key)
                    if st is not None:
                        st["status"] = "completed"
                        st["stage"] = "exported"
                        st["current"] = st["total"]
                        st["finished_at"] = datetime.now(timezone.utc).isoformat()
            except Exception as exc:
                with self._lock:
                    st = self._jobs.get(key)
                    if st is not None:
                        st["status"] = "failed"
                        st["error"] = str(exc)
                        st["finished_at"] = datetime.now(timezone.utc).isoformat()

        threading.Thread(target=_worker, daemon=True).start()
        return dict(state)


class HdPolicyJobManager:
    """Thread-safe tracker for Track 2-A HD policy training jobs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[tuple[str, str, str], dict[str, Any]] = {}

    def get(self, dataset_name: str, policy_name: str, profile: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get((dataset_name, policy_name, profile))
            return dict(job) if job is not None else None

    def start(
        self,
        store: DatasetStore,
        exports_dir: Path,
        dataset_name: str,
        policy_name: str,
        req: HdPolicyTrainRequest,
    ) -> dict[str, Any]:
        key = (dataset_name, policy_name, req.profile)
        with self._lock:
            cur = self._jobs.get(key)
            if cur is not None and cur.get("status") == "running":
                return dict(cur)
            state: dict[str, Any] = {
                "dataset_name": dataset_name,
                "policy_name": policy_name,
                "profile": req.profile,
                "status": "running",
                "current": 0,
                "total": req.epochs,
                "metric": 0.0,
                "error": None,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
            }
            self._jobs[key] = state

        def _worker() -> None:
            from ..hd.policy_train import train_hd_policy_model

            def _progress(ep: int, tot: int, val_mae: float) -> None:
                with self._lock:
                    st = self._jobs.get(key)
                    if st is not None:
                        st["current"] = ep
                        st["total"] = tot
                        st["metric"] = round(float(val_mae), 4)

            try:
                train_hd_policy_model(
                    store,
                    dataset_name,
                    policy_name,
                    profile=req.profile,
                    epochs=req.epochs,
                    hidden_dim=req.hidden_dim,
                    lr=req.lr,
                    device=req.device,
                    exports_dir=exports_dir,
                    progress_cb=_progress,
                )
                with self._lock:
                    st = self._jobs.get(key)
                    if st is not None:
                        st["status"] = "completed"
                        st["current"] = st["total"]
                        st["finished_at"] = datetime.now(timezone.utc).isoformat()
            except Exception as exc:
                with self._lock:
                    st = self._jobs.get(key)
                    if st is not None:
                        st["status"] = "failed"
                        st["error"] = str(exc)
                        st["finished_at"] = datetime.now(timezone.utc).isoformat()

        threading.Thread(target=_worker, daemon=True).start()
        return dict(state)


class HdPixelJobManager:
    """Thread-safe tracker for Track 2-B HD pixel model fine-tuning jobs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[tuple[str, str], dict[str, Any]] = {}

    def get(self, dataset_name: str, hd_model_name: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get((dataset_name, hd_model_name))
            return dict(job) if job is not None else None

    def start(
        self,
        store: DatasetStore,
        exports_dir: Path,
        dataset_name: str,
        hd_model_name: str,
        req: HdPixelTrainRequest,
    ) -> dict[str, Any]:
        key = (dataset_name, hd_model_name)
        with self._lock:
            cur = self._jobs.get(key)
            if cur is not None and cur.get("status") == "running":
                return dict(cur)
            state: dict[str, Any] = {
                "dataset_name": dataset_name,
                "hd_model_name": hd_model_name,
                "arch": req.arch,
                "status": "running",
                "current": 0,
                "total": req.steps,
                "metric": 0.0,
                "error": None,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
            }
            self._jobs[key] = state

        def _worker() -> None:
            from ..hd.pixel_train import train_hd_pixel_model

            def _progress(step: int, tot: int, loss_val: float) -> None:
                with self._lock:
                    st = self._jobs.get(key)
                    if st is not None:
                        st["current"] = step
                        st["total"] = tot
                        st["metric"] = round(float(loss_val), 5)

            try:
                train_hd_pixel_model(
                    store,
                    dataset_name,
                    hd_model_name,
                    arch=req.arch,
                    preset=req.preset,
                    steps=req.steps,
                    batch_size=req.batch_size,
                    patch_size=req.patch_size,
                    lr=req.lr,
                    width=req.width,
                    channels=req.channels,
                    real_pair_ratio=req.real_pair_ratio,
                    perceptual_mode=req.perceptual_mode,
                    device=req.device,
                    exports_dir=exports_dir,
                    progress_cb=_progress,
                )
                with self._lock:
                    st = self._jobs.get(key)
                    if st is not None:
                        st["status"] = "completed"
                        st["current"] = st["total"]
                        st["finished_at"] = datetime.now(timezone.utc).isoformat()
            except Exception as exc:
                with self._lock:
                    st = self._jobs.get(key)
                    if st is not None:
                        st["status"] = "failed"
                        st["error"] = str(exc)
                        st["finished_at"] = datetime.now(timezone.utc).isoformat()

        threading.Thread(target=_worker, daemon=True).start()
        return dict(state)


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def create_app(
    workspace_dir: Path | str | None = None,
    exports_dir: Path | str | None = None,
    *,
    pin: Optional[str] = None,
    pin_bypass_local: Optional[bool] = None,
    auto_dpo_default_threshold: int = 25,
    auto_dpo_device: str = "auto",
    auto_dpo_steps: int = 50,
) -> FastAPI:
    """Create a FastAPI app bound to the given workspace and exports directories."""
    ws = Path(workspace_dir).resolve() if workspace_dir is not None else WORKSPACE_DIR.resolve()
    exp_dir = Path(exports_dir).resolve() if exports_dir is not None else EXPORTS_DIR.resolve()
    datasets_dir = ws / "datasets"
    thumb_cache_dir = ws / ".thumb_cache"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    thumb_cache_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    store = DatasetStore(base_dir=datasets_dir)
    scan_jobs = ScanJobManager()
    browse_lock = threading.Lock()
    fit_jobs = FitJobManager()
    train_jobs = TrainJobManager()
    hd_policy_jobs = HdPolicyJobManager()
    hd_pixel_jobs = HdPixelJobManager()
    mobile_render_cache = _MobileRenderCache(max_entries=256)

    from ..training.auto_dpo import AutoDpoManager

    auto_dpo = AutoDpoManager(
        store,
        exp_dir,
        default_threshold=auto_dpo_default_threshold,
        default_steps=auto_dpo_steps,
        default_device=auto_dpo_device,
    )

    if pin == "":
        eff_pin: Optional[str] = None
        eff_bypass = True if pin_bypass_local is None else bool(pin_bypass_local)
    else:
        eff_pin, eff_bypass = resolve_pin_config(
            PROJECT_ROOT,
            explicit_pin=pin,
            explicit_bypass_local=pin_bypass_local,
        )
    auth_manager = PinAuthManager(pin=eff_pin, bypass_local=eff_bypass)

    app = FastAPI(title="aperture-style-lab Studio", version="0.5.0")
    app.state.auth_manager = auth_manager
    app.state.auto_dpo = auto_dpo

    @app.middleware("http")
    async def pin_auth_middleware(request: Request, call_next: Any) -> Any:
        path = request.url.path
        if path.startswith("/api/") and not path.startswith("/api/auth/"):
            if not auth_manager.is_authenticated(request):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "PIN authentication required", "auth_required": True},
                )
        return await call_next(request)

    @app.get("/")
    def index() -> FileResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.is_file():
            raise HTTPException(status_code=500, detail="UI static file missing.")
        return FileResponse(html_path, media_type="text/html; charset=utf-8")

    @app.get("/mobile")
    def mobile_index() -> FileResponse:
        html_path = STATIC_DIR / "mobile.html"
        if not html_path.is_file():
            raise HTTPException(status_code=500, detail="Mobile UI static file missing.")
        return FileResponse(html_path, media_type="text/html; charset=utf-8")

    @app.get("/api/auth/status")
    def get_auth_status(request: Request) -> dict[str, Any]:
        return auth_manager.auth_status(request)

    @app.post("/api/auth/login")
    def post_auth_login(req: PinLoginRequest, request: Request, response: Response) -> dict[str, Any]:
        if not auth_manager.enabled:
            return {"ok": True, **auth_manager.auth_status(request), "authenticated": True}
        ip = client_ip_key(request)
        if not auth_manager.check_rate_limit(ip):
            raise HTTPException(status_code=429, detail="너무 많은 PIN 시도입니다. 1분 후 다시 시도해 주세요.")
        if not auth_manager.verify_pin(req.pin):
            auth_manager.record_failure(ip)
            raise HTTPException(status_code=401, detail="PIN이 일치하지 않습니다.")
        auth_manager.clear_failures(ip)
        auth_manager.set_session_cookie(request, response)
        return {
            "ok": True,
            "pin_enabled": True,
            "pin_length": auth_manager.pin_length,
            "local_bypass": False,
            "required": False,
            "authenticated": True,
        }

    @app.post("/api/auth/logout")
    def post_auth_logout(response: Response) -> dict[str, Any]:
        auth_manager.clear_session_cookie(response)
        return {"ok": True}

    @app.get("/api/system/info")
    def system_info() -> dict[str, Any]:
        return get_system_info()

    @app.get("/api/datasets")
    def list_datasets() -> dict[str, Any]:
        return {"datasets": store.list_datasets()}

    def _validate_scan_request(req: ScanRequest) -> tuple[str, Path, Path]:
        if req.review_threshold > req.auto_threshold:
            raise HTTPException(
                status_code=400,
                detail="review_threshold must be less than or equal to auto_threshold.",
            )
        try:
            safe_name = sanitize_dataset_name(req.dataset_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        raw_str = _clean_path_str(req.raw_dir)
        edited_str = _clean_path_str(req.edited_dir)
        if not raw_str:
            raise HTTPException(status_code=400, detail="원본 폴더 경로를 입력해 주세요.")
        if not edited_str:
            raise HTTPException(status_code=400, detail="보정후 폴더 경로를 입력해 주세요.")

        raw_path = Path(raw_str).expanduser()
        edited_path = Path(edited_str).expanduser()
        if not raw_path.exists() or not raw_path.is_dir():
            raise HTTPException(status_code=400, detail=f"원본 폴더를 찾을 수 없습니다: {raw_path}")
        if not edited_path.exists() or not edited_path.is_dir():
            raise HTTPException(status_code=400, detail=f"보정후 폴더를 찾을 수 없습니다: {edited_path}")
        return safe_name, raw_path, edited_path

    @app.post("/api/scan")
    def scan_dataset(req: ScanRequest) -> dict[str, Any]:
        safe_name, raw_path, edited_path = _validate_scan_request(req)
        dataset = match_folders(
            raw_dir=raw_path,
            edited_dir=edited_path,
            dataset_name=safe_name,
            profile=req.profile,
            auto_threshold=req.auto_threshold,
            review_threshold=req.review_threshold,
            recursive=req.recursive,
            full_visual_scan=req.full_visual_scan,
        )
        store.save(dataset)
        return dataset

    @app.post("/api/scan/start")
    def scan_start(req: ScanRequest) -> dict[str, Any]:
        safe_name, raw_path, edited_path = _validate_scan_request(req)
        try:
            job = scan_jobs.start(store, safe_name, raw_path, edited_path, req)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"job": job}

    @app.get("/api/scan/status")
    def scan_status(job_id: Optional[str] = Query(None)) -> dict[str, Any]:
        return {"job": scan_jobs.get(job_id)}

    @app.post("/api/scan/cancel")
    def scan_cancel(req: CancelScanRequest | None = None) -> dict[str, Any]:
        job_id = req.job_id if req is not None else None
        job = scan_jobs.cancel(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="진행 중인 스캔 작업을 찾을 수 없습니다.")
        return {"job": job}

    @app.post("/api/browse-folder")
    def browse_folder(request: Request, req: BrowseFolderRequest | None = None) -> dict[str, Any]:
        if not is_direct_loopback(request):
            raise HTTPException(
                status_code=403,
                detail="폴더 선택 대화상자는 로컬 PC(127.0.0.1)에서만 실행할 수 있습니다.",
            )
        if not browse_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="이미 폴더 선택 창이 열려 있습니다.")
        try:
            cfg = req if req is not None else BrowseFolderRequest()
            selected = _open_folder_dialog(
                title=cfg.title,
                initial_dir=_clean_path_str(cfg.initial_dir) if cfg.initial_dir else None,
            )
            return {"path": selected, "cancelled": selected is None}
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(status_code=504, detail="폴더 선택 시간이 초과되었습니다.") from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            browse_lock.release()

    @app.get("/api/datasets/{name}")
    def get_dataset(name: str) -> dict[str, Any]:
        try:
            return store.load(name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/api/datasets/{name}/items/{item_id}")
    def patch_item(name: str, item_id: str, req: PatchItemRequest) -> dict[str, Any]:
        raw_arg: Any = req.matched_raw_id if "matched_raw_id" in req.model_fields_set else ...
        try:
            item, summary = store.update_item(
                name,
                item_id,
                review_status=req.review_status,
                matched_raw_id=raw_arg,
                notes=req.notes,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"item": item, "summary": summary}

    @app.post("/api/datasets/{name}/bulk-confirm")
    def bulk_confirm(name: str, req: BulkConfirmRequest | None = None) -> dict[str, Any]:
        min_conf = req.min_confidence if req is not None else 0.76
        try:
            changed, summary = store.bulk_confirm(name, min_confidence=min_conf)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"changed": changed, "summary": summary}

    @app.post("/api/golden-verify")
    def golden_verify() -> dict[str, Any]:
        try:
            import torch  # noqa: F401
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail="PyTorch가 설치되지 않았습니다. Windows RTX 5070 Ti에서는 scripts/setup_win_rtx50.ps1을 실행해 주세요.",
            ) from exc
        from ..renderer.golden_verify import run_golden_verification

        try:
            return run_golden_verification()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/datasets/{name}/fit")
    def start_fit(name: str, req: FitRequest | None = None) -> dict[str, Any]:
        cfg = req if req is not None else FitRequest()
        try:
            import torch  # noqa: F401
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail="PyTorch가 설치되지 않았습니다. scripts/setup_win_rtx50.ps1을 실행해 주세요.",
            ) from exc

        try:
            ds = store.load(name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        confirmed = [
            it for it in ds.get("items", [])
            if it.get("review_status") == "confirmed" and it.get("matched_raw_path")
        ]
        if not confirmed:
            raise HTTPException(
                status_code=400,
                detail="확정된 원본↔보정본 쌍이 없습니다. Step 1에서 최소 1쌍 이상을 확정(A)해 주세요.",
            )

        job = fit_jobs.start(store, ds["name"], cfg, len(confirmed))
        return {"job": job}

    @app.get("/api/datasets/{name}/fit/status")
    def get_fit_status(
        name: str,
        profile: Literal["core13", "full40"] = Query(DEFAULT_PROFILE),
    ) -> dict[str, Any]:
        try:
            safe_name = sanitize_dataset_name(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        job = fit_jobs.get(safe_name, profile)
        fits_data: Optional[dict[str, Any]] = None
        try:
            from ..renderer.inverse_fit import load_fits

            fits_data = load_fits(store, safe_name, profile=profile)
        except FileNotFoundError:
            fits_data = None

        return {"job": job, "fits": fits_data}

    @app.get("/api/datasets/{name}/fit/preview")
    def get_fit_preview(
        name: str,
        item_id: str = Query(..., min_length=1),
        profile: Literal["core13", "full40"] = Query(DEFAULT_PROFILE),
        max_side: int = Query(480, ge=64, le=1200),
    ) -> Response:
        try:
            import torch
            from ..renderer.aperture_torch import ApertureTorchRenderer
            from ..renderer.inverse_fit import load_fits
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"PyTorch unavailable: {exc}") from exc

        try:
            ds = store.load(name)
            fits = load_fits(store, ds["name"], profile=profile)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        fit_item = next((x for x in fits.get("items", []) if x.get("item_id") == item_id), None)
        if fit_item is None:
            raise HTTPException(status_code=404, detail=f"Fitted item '{item_id}' not found.")

        raw_root = Path(ds["raw_dir"]).resolve()
        target = Path(fit_item["raw_path"]).resolve()
        if not _is_within(target, raw_root):
            raise HTTPException(status_code=403, detail="Access denied: raw path outside dataset directory.")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Raw image file not found.")

        st = target.stat()
        sliders = fit_item["sliders"]
        sliders_hash = hashlib.sha1(json.dumps(sliders, sort_keys=True).encode("utf-8")).hexdigest()[:12]
        cache_key = hashlib.sha1(
            f"fitprev|{target}|{st.st_mtime_ns}|{st.st_size}|{max_side}|{profile}|{sliders_hash}".encode("utf-8")
        ).hexdigest()
        cache_file = thumb_cache_dir / f"{cache_key}.jpg"

        if not cache_file.is_file():
            res = load_image_safe(target, max_side=max_side, prefer_embedded_preview=True)
            if not res.ok or res.image is None:
                raise HTTPException(status_code=422, detail=res.warning or "Failed to load raw image.")
            arr = np.asarray(res.image.convert("RGB"), dtype=np.float32) / 255.0
            x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            renderer = ApertureTorchRenderer(profile=profile)
            with torch.no_grad():
                out = renderer(x, sliders, exact_js=True, include_detail=True)
            out_u8 = np.clip(
                np.floor(out.squeeze(0).permute(1, 2, 0).numpy() * 255.0 + 0.5),
                0,
                255,
            ).astype(np.uint8)
            buf = io.BytesIO()
            Image.fromarray(out_u8, mode="RGB").save(buf, format="JPEG", quality=88, optimize=True)
            tmp_file = cache_file.with_suffix(".jpg.tmp")
            tmp_file.write_bytes(buf.getvalue())
            tmp_file.replace(cache_file)

        return Response(
            content=cache_file.read_bytes(),
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    # --- Step 3: Training, ONNX Export, A/B Evaluation & DPO Tuning ---

    @app.get("/api/exports")
    def list_exports() -> dict[str, Any]:
        from ..training.export_onnx import list_exported_styles

        return {"exports": list_exported_styles(exp_dir)}

    @app.post("/api/datasets/{name}/train")
    def start_train(name: str, req: TrainRequest) -> dict[str, Any]:
        try:
            import torch  # noqa: F401
            import onnx  # noqa: F401
            import onnxruntime  # noqa: F401
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail="PyTorch/ONNX 패키지가 설치되지 않았습니다. scripts/setup_win_rtx50.ps1을 실행해 주세요.",
            ) from exc

        try:
            ds = store.load(name)
            safe_style = sanitize_dataset_name(req.style_name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        from ..renderer.inverse_fit import load_fits

        try:
            fits = load_fits(store, ds["name"], profile=req.profile)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Step 2 역추정 결과(fits_{req.profile}.json)가 없습니다. 먼저 Step 2 역추정을 실행해 주세요.",
            ) from exc
        if not fits.get("items"):
            raise HTTPException(status_code=400, detail="역추정된 학습 샘플이 없습니다.")

        job = train_jobs.start(store, exp_dir, ds["name"], safe_style, req)
        return {"job": job}

    @app.get("/api/datasets/{name}/train/status")
    def get_train_status(
        name: str,
        style_name: str = Query(..., min_length=1),
        profile: Literal["core13", "full40"] = Query(DEFAULT_PROFILE),
    ) -> dict[str, Any]:
        try:
            safe_name = sanitize_dataset_name(name)
            safe_style = sanitize_dataset_name(style_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        from ..training.train import train_report_path

        job = train_jobs.get(safe_name, safe_style, profile)
        report_data: Optional[dict[str, Any]] = None
        rp = train_report_path(store, safe_name, safe_style)
        if rp.is_file():
            try:
                cand = json.loads(rp.read_text(encoding="utf-8"))
                if cand.get("profile") == profile:
                    report_data = cand
            except Exception:
                report_data = None
        return {"job": job, "report": report_data}

    @app.post("/api/datasets/{name}/ab/sample")
    def ab_sample(name: str, req: AbSampleRequest) -> dict[str, Any]:
        try:
            ds = store.load(name)
            safe_style = sanitize_dataset_name(req.style_name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        from ..training.model import load_checkpoint
        from ..training.preference import generate_ab_candidates
        from ..training.train import model_checkpoint_path

        ckpt = model_checkpoint_path(store, ds["name"], safe_style)
        if not ckpt.is_file():
            raise HTTPException(status_code=404, detail=f"학습된 체크포인트가 없습니다: {safe_style}")
        model, meta = load_checkpoint(ckpt, device="cpu")
        if model.profile != req.profile:
            raise HTTPException(
                status_code=400,
                detail=f"체크포인트 프로필({model.profile})과 요청 프로필({req.profile})이 다릅니다.",
            )

        raw_root = Path(ds["raw_dir"]).resolve()
        edited_root = Path(ds["edited_dir"]).resolve()
        raw_files = ds.get("raw_files", [])
        if not raw_files:
            raise HTTPException(status_code=400, detail="데이터셋에 원본 사진이 없습니다.")

        if req.photo_path:
            chosen_path = Path(req.photo_path).resolve()
            if not (_is_within(chosen_path, raw_root) or _is_within(chosen_path, edited_root)):
                raise HTTPException(status_code=403, detail="Access denied: path outside dataset directories.")
            photo_entry = next((r for r in raw_files if Path(r["path"]).resolve() == chosen_path), None)
            photo_id = photo_entry["id"] if photo_entry else hashlib.sha1(str(chosen_path).encode("utf-8")).hexdigest()[:10]
            photo_filename = chosen_path.name
        else:
            rng = np.random.default_rng(req.seed)
            pick = raw_files[int(rng.integers(0, len(raw_files)))]
            chosen_path = Path(pick["path"]).resolve()
            photo_id = pick["id"]
            photo_filename = pick["filename"]

        res = load_image_safe(chosen_path, max_side=512, prefer_embedded_preview=True)
        if not res.ok or res.image is None:
            raise HTTPException(status_code=422, detail=res.warning or "Failed to load image for A/B sample.")

        feat = extract_features_from_pil(res.image)
        cand_a, cand_b, b_label = generate_ab_candidates(model, feat, seed=req.seed)
        pref_rounds = int((meta.get("training_stats") or {}).get("preference_rounds", 0))
        return {
            "dataset_name": ds["name"],
            "style_name": safe_style,
            "profile": model.profile,
            "model_version": f"{safe_style}:r{pref_rounds}",
            "photo_id": photo_id,
            "photo_path": str(chosen_path),
            "photo_filename": photo_filename,
            "feature_68d": [round(float(v), 6) for v in feat.tolist()],
            "candidate_a": cand_a,
            "candidate_b": cand_b,
            "candidate_a_label": "model_current",
            "candidate_b_label": b_label,
        }

    @app.post("/api/datasets/{name}/ab/render")
    def ab_render(name: str, req: AbRenderRequest) -> Response:
        try:
            ds = store.load(name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        raw_root = Path(ds["raw_dir"]).resolve()
        edited_root = Path(ds["edited_dir"]).resolve()
        target = Path(req.photo_path).resolve()
        if not (_is_within(target, raw_root) or _is_within(target, edited_root)):
            raise HTTPException(status_code=403, detail="Access denied: path outside dataset directories.")
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Image file not found: {target.name}")

        import torch
        from ..renderer.aperture_torch import ApertureTorchRenderer

        res = load_image_safe(target, max_side=req.max_side, prefer_embedded_preview=True)
        if not res.ok or res.image is None:
            raise HTTPException(status_code=422, detail=res.warning or "Failed to load image.")

        arr = np.asarray(res.image.convert("RGB"), dtype=np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        renderer = ApertureTorchRenderer(profile=req.profile)
        with torch.no_grad():
            out = renderer(x, req.sliders, exact_js=True, include_detail=True)
        out_u8 = np.clip(
            np.floor(out.squeeze(0).permute(1, 2, 0).numpy() * 255.0 + 0.5),
            0,
            255,
        ).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(out_u8, mode="RGB").save(buf, format="JPEG", quality=92, optimize=True)
        return Response(content=buf.getvalue(), media_type="image/jpeg")

    @app.post("/api/datasets/{name}/feedback")
    def post_feedback(name: str, req: FeedbackRequest) -> dict[str, Any]:
        try:
            ds = store.load(name)
            safe_style = sanitize_dataset_name(req.style_name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        from ..training.preference import PreferenceFeedbackRecord, append_feedback, load_feedback, summarize_feedback

        rec = PreferenceFeedbackRecord(
            dataset_name=ds["name"],
            style_name=safe_style,
            profile=req.profile,
            model_version=req.model_version,
            photo_id=req.photo_id,
            photo_path=req.photo_path,
            feature_68d=req.feature_68d,
            candidate_a=req.candidate_a,
            candidate_b=req.candidate_b,
            candidate_a_label=req.candidate_a_label,
            candidate_b_label=req.candidate_b_label,
            winner=req.winner,
            manual_sliders=req.manual_sliders,
            tags=req.tags,
            notes=req.notes,
        )
        append_feedback(store, ds["name"], rec)
        summary = summarize_feedback(load_feedback(store, ds["name"], style_name=safe_style, profile=req.profile))
        auto_status = auto_dpo.on_vote_recorded(
            ds["name"], "style", safe_style, req.profile, winner=req.winner
        )
        return {"record_id": rec.id, "summary": summary, "auto_dpo": auto_status}

    @app.get("/api/datasets/{name}/feedback")
    def get_feedback(
        name: str,
        style_name: Optional[str] = Query(None),
        profile: Optional[Literal["core13", "full40"]] = Query(None),
    ) -> dict[str, Any]:
        try:
            safe_name = sanitize_dataset_name(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        from ..training.preference import load_feedback, summarize_feedback

        recs = load_feedback(store, safe_name, style_name=style_name, profile=profile)
        return summarize_feedback(recs)

    @app.post("/api/datasets/{name}/tune-dpo")
    def post_tune_dpo(name: str, req: TuneDpoRequest) -> dict[str, Any]:
        try:
            ds = store.load(name)
            safe_style = sanitize_dataset_name(req.style_name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        from ..training.preference import tune_model_with_preferences

        try:
            return tune_model_with_preferences(
                store,
                ds["name"],
                safe_style,
                profile=req.profile,
                steps=req.steps,
                lr=req.lr,
                beta=req.beta,
                sigma=req.sigma,
                device=req.device,
                exports_dir=exp_dir,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Step 4: Track 2 HD Quality Enhancement (2-A Policy + 2-B Pixel Fine-Tuner) ---

    @app.get("/api/hd/exports")
    def list_hd_exports() -> dict[str, Any]:
        from ..hd.pixel_export import list_exported_hd_pixel_models
        from ..hd.policy_export import list_exported_hd_policies

        return {
            "policies": list_exported_hd_policies(exp_dir),
            "pixel_models": list_exported_hd_pixel_models(exp_dir),
        }

    @app.post("/api/datasets/{name}/hd/policy/train")
    def start_hd_policy_train(name: str, req: HdPolicyTrainRequest) -> dict[str, Any]:
        try:
            ds = store.load(name)
            safe_pol = sanitize_dataset_name(req.policy_name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not ds.get("items"):
            raise HTTPException(status_code=400, detail="데이터셋에 학습 가능한 사진이 없습니다.")
        job = hd_policy_jobs.start(store, exp_dir, ds["name"], safe_pol, req)
        return {"job": job}

    @app.get("/api/datasets/{name}/hd/policy/status")
    def get_hd_policy_status(
        name: str,
        policy_name: str = Query(..., min_length=1),
        profile: Literal["hd_core9", "hd_full15"] = Query("hd_core9"),
    ) -> dict[str, Any]:
        try:
            safe_name = sanitize_dataset_name(name)
            safe_pol = sanitize_dataset_name(policy_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        from ..hd.policy_train import hd_policy_report_path

        job = hd_policy_jobs.get(safe_name, safe_pol, profile)
        report_data: Optional[dict[str, Any]] = None
        rp = hd_policy_report_path(store, safe_name, safe_pol)
        if rp.is_file():
            try:
                cand = json.loads(rp.read_text(encoding="utf-8"))
                if cand.get("profile") == profile:
                    report_data = cand
            except Exception:
                report_data = None
        return {"job": job, "report": report_data}

    @app.post("/api/datasets/{name}/hd/policy/ab/sample")
    def hd_policy_ab_sample(name: str, req: HdPolicyAbSampleRequest) -> dict[str, Any]:
        try:
            ds = store.load(name)
            safe_pol = sanitize_dataset_name(req.policy_name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        from ..hd.features import extract_hd_features_from_pil
        from ..hd.policy_model import load_hd_policy_checkpoint
        from ..hd.policy_train import generate_hd_ab_candidates, hd_policy_checkpoint_path

        ckpt = hd_policy_checkpoint_path(store, ds["name"], safe_pol)
        if not ckpt.is_file():
            raise HTTPException(status_code=404, detail=f"학습된 HD 정책 체크포인트가 없습니다: {safe_pol}")
        model, meta = load_hd_policy_checkpoint(ckpt, device="cpu")
        if model.profile != req.profile:
            raise HTTPException(status_code=400, detail=f"체크포인트 프로필({model.profile}) != 요청({req.profile})")

        raw_root = Path(ds["raw_dir"]).resolve()
        edited_root = Path(ds["edited_dir"]).resolve()
        pool_paths = [
            Path((it.get("edited") or {}).get("path") or it.get("edited_path", ""))
            for it in ds.get("items", [])
            if it.get("review_status") != "rejected"
        ]
        pool_paths = [p for p in pool_paths if p.is_file()]
        if not pool_paths:
            pool_paths = [Path(r["path"]) for r in ds.get("raw_files", [])]
        if not pool_paths:
            raise HTTPException(status_code=400, detail="데이터셋에 사진이 없습니다.")

        if req.photo_path:
            chosen = Path(req.photo_path).resolve()
            if not (_is_within(chosen, raw_root) or _is_within(chosen, edited_root)):
                raise HTTPException(status_code=403, detail="Access denied: path outside dataset directories.")
        else:
            rng = np.random.default_rng(req.seed)
            chosen = pool_paths[int(rng.integers(0, len(pool_paths)))].resolve()

        res = load_image_safe(chosen, max_side=768, prefer_embedded_preview=True)
        if not res.ok or res.image is None:
            raise HTTPException(status_code=422, detail=res.warning or "Failed to load image.")

        feat = extract_hd_features_from_pil(res.image)
        cand_a, cand_b, b_label = generate_hd_ab_candidates(model, feat, seed=req.seed)
        rounds = int((meta.get("training_stats") or {}).get("preference_rounds", 0))
        photo_id = hashlib.sha1(str(chosen).encode("utf-8")).hexdigest()[:10]
        return {
            "dataset_name": ds["name"],
            "policy_name": safe_pol,
            "profile": model.profile,
            "model_version": f"{safe_pol}:r{rounds}",
            "photo_id": photo_id,
            "photo_path": str(chosen),
            "photo_filename": chosen.name,
            "feature_36d": [round(float(v), 6) for v in feat.tolist()],
            "candidate_a": cand_a,
            "candidate_b": cand_b,
            "candidate_a_label": "policy_current",
            "candidate_b_label": b_label,
        }

    @app.post("/api/datasets/{name}/hd/policy/ab/render")
    def hd_policy_ab_render(name: str, req: HdPolicyAbRenderRequest) -> Response:
        try:
            ds = store.load(name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        raw_root = Path(ds["raw_dir"]).resolve()
        edited_root = Path(ds["edited_dir"]).resolve()
        target = Path(req.photo_path).resolve()
        if not (_is_within(target, raw_root) or _is_within(target, edited_root)):
            raise HTTPException(status_code=403, detail="Access denied: path outside dataset directories.")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Image not found.")

        from ..hd.policy_train import render_hd_policy_preview_u8

        res = load_image_safe(target, max_side=req.max_side, prefer_embedded_preview=True)
        if not res.ok or res.image is None:
            raise HTTPException(status_code=422, detail=res.warning or "Failed to load image.")
        rgb_u8 = np.asarray(res.image.convert("RGB"), dtype=np.uint8)
        out_u8 = render_hd_policy_preview_u8(rgb_u8, req.params)
        buf = io.BytesIO()
        Image.fromarray(out_u8, mode="RGB").save(buf, format="JPEG", quality=92, optimize=True)
        return Response(content=buf.getvalue(), media_type="image/jpeg")

    @app.post("/api/datasets/{name}/hd/policy/feedback")
    def post_hd_feedback(name: str, req: HdPolicyFeedbackRequest) -> dict[str, Any]:
        try:
            ds = store.load(name)
            safe_pol = sanitize_dataset_name(req.policy_name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        from ..hd.policy_train import (
            HdPreferenceFeedbackRecord,
            append_hd_feedback,
            load_hd_feedback,
            summarize_hd_feedback,
        )

        rec = HdPreferenceFeedbackRecord(
            dataset_name=ds["name"],
            policy_name=safe_pol,
            profile=req.profile,
            model_version=req.model_version,
            photo_id=req.photo_id,
            photo_path=req.photo_path,
            feature_36d=req.feature_36d,
            candidate_a=req.candidate_a,
            candidate_b=req.candidate_b,
            candidate_a_label=req.candidate_a_label,
            candidate_b_label=req.candidate_b_label,
            winner=req.winner,
            tags=req.tags,
            notes=req.notes,
        )
        append_hd_feedback(store, ds["name"], rec)
        recs = load_hd_feedback(store, ds["name"], policy_name=safe_pol, profile=req.profile)
        auto_status = auto_dpo.on_vote_recorded(
            ds["name"], "hd_policy", safe_pol, req.profile, winner=req.winner
        )
        return {"record_id": rec.id, "summary": summarize_hd_feedback(recs), "auto_dpo": auto_status}

    @app.get("/api/datasets/{name}/hd/policy/feedback")
    def get_hd_feedback(
        name: str,
        policy_name: Optional[str] = Query(None),
        profile: Optional[Literal["hd_core9", "hd_full15"]] = Query(None),
    ) -> dict[str, Any]:
        try:
            safe_name = sanitize_dataset_name(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        from ..hd.policy_train import load_hd_feedback, summarize_hd_feedback

        recs = load_hd_feedback(store, safe_name, policy_name=policy_name, profile=profile)
        return summarize_hd_feedback(recs)

    @app.post("/api/datasets/{name}/hd/policy/tune-dpo")
    def post_hd_tune_dpo(name: str, req: HdPolicyTuneDpoRequest) -> dict[str, Any]:
        try:
            ds = store.load(name)
            safe_pol = sanitize_dataset_name(req.policy_name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        from ..hd.policy_train import tune_hd_policy_with_preferences

        try:
            return tune_hd_policy_with_preferences(
                store,
                ds["name"],
                safe_pol,
                profile=req.profile,
                steps=req.steps,
                lr=req.lr,
                beta=req.beta,
                sigma=req.sigma,
                device=req.device,
                exports_dir=exp_dir,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/datasets/{name}/hd/pixel/gt-pool")
    def get_hd_gt_pool(
        name: str,
        min_dim: int = Query(512, ge=64, le=4096),
    ) -> dict[str, Any]:
        try:
            ds = store.load(name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        from ..hd.degradation import collect_gt_pool

        return collect_gt_pool(ds, min_dim=min_dim)

    @app.post("/api/datasets/{name}/hd/pixel/preview")
    def post_hd_pixel_preview(name: str, req: HdPixelPreviewRequest) -> dict[str, Any]:
        import base64

        try:
            ds = store.load(name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        raw_root = Path(ds["raw_dir"]).resolve()
        edited_root = Path(ds["edited_dir"]).resolve()
        if req.photo_path:
            target = Path(req.photo_path).resolve()
            if not (_is_within(target, raw_root) or _is_within(target, edited_root)):
                raise HTTPException(status_code=403, detail="Access denied: path outside dataset directories.")
        else:
            candidates = [
                Path((it.get("edited") or {}).get("path") or it.get("edited_path", ""))
                for it in ds.get("items", [])
                if it.get("review_status") != "rejected"
            ]
            candidates = [p for p in candidates if p.is_file()]
            if not candidates:
                raise HTTPException(status_code=400, detail="데이터셋에 GT 후보 사진이 없습니다.")
            target = candidates[0].resolve()

        res = load_image_safe(target, max_side=1024, prefer_embedded_preview=True)
        if not res.ok or res.image is None:
            raise HTTPException(status_code=422, detail=res.warning or "Failed to load image.")

        from ..hd.pixel_train import generate_hd_pixel_preview, hd_pixel_checkpoint_path

        ckpt = None
        if req.hd_model_name:
            cand_ckpt = hd_pixel_checkpoint_path(store, ds["name"], req.hd_model_name)
            if cand_ckpt.is_file():
                ckpt = cand_ckpt

        prev = generate_hd_pixel_preview(
            np.asarray(res.image.convert("RGB"), dtype=np.uint8),
            arch=req.arch,
            preset=req.preset,
            crop_size=req.crop_size,
            checkpoint_path=ckpt,
            seed=req.seed,
        )

        def _b64(arr: np.ndarray) -> str:
            b = io.BytesIO()
            Image.fromarray(arr, mode="RGB").save(b, format="JPEG", quality=92)
            return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode("ascii")

        return {
            "filename": target.name,
            "source": prev["source"],
            "scale": prev["scale"],
            "degraded_psnr_db": prev["degraded_psnr_db"],
            "restored_psnr_db": prev["restored_psnr_db"],
            "gt_data_url": _b64(prev["gt_u8"]),
            "degraded_data_url": _b64(prev["degraded_u8"]),
            "restored_data_url": _b64(prev["restored_u8"]),
        }

    @app.post("/api/datasets/{name}/hd/pixel/train")
    def start_hd_pixel_train(name: str, req: HdPixelTrainRequest) -> dict[str, Any]:
        try:
            ds = store.load(name)
            safe_model = sanitize_dataset_name(req.hd_model_name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not ds.get("items"):
            raise HTTPException(status_code=400, detail="데이터셋에 GT 사진이 없습니다.")
        job = hd_pixel_jobs.start(store, exp_dir, ds["name"], safe_model, req)
        return {"job": job}

    @app.get("/api/datasets/{name}/hd/pixel/status")
    def get_hd_pixel_status(
        name: str,
        hd_model_name: str = Query(..., min_length=1),
    ) -> dict[str, Any]:
        try:
            safe_name = sanitize_dataset_name(name)
            safe_model = sanitize_dataset_name(hd_model_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        from ..hd.pixel_train import hd_pixel_report_path

        job = hd_pixel_jobs.get(safe_name, safe_model)
        report_data: Optional[dict[str, Any]] = None
        rp = hd_pixel_report_path(store, safe_name, safe_model)
        if rp.is_file():
            try:
                report_data = json.loads(rp.read_text(encoding="utf-8"))
            except Exception:
                report_data = None
        return {"job": job, "report": report_data}

    @app.get("/api/thumb")
    def get_thumbnail(
        dataset: str = Query(..., min_length=1),
        path: str = Query(..., min_length=1),
        max_side: int = Query(360, ge=64, le=2048),
    ) -> Response:
        try:
            ds = store.load(dataset)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        raw_root = Path(ds["raw_dir"]).resolve()
        edited_root = Path(ds["edited_dir"]).resolve()
        target = Path(path).resolve()

        if not (_is_within(target, raw_root) or _is_within(target, edited_root)):
            raise HTTPException(
                status_code=403,
                detail="Access denied: thumbnail path is outside dataset directories.",
            )
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Image file not found: {target.name}")

        st = target.stat()
        cache_key = hashlib.sha1(
            f"{target}|{st.st_mtime_ns}|{st.st_size}|{max_side}".encode("utf-8")
        ).hexdigest()
        cache_file = thumb_cache_dir / f"{cache_key}.jpg"

        if not cache_file.is_file():
            res = load_image_safe(target, max_side=max_side, prefer_embedded_preview=True)
            if not res.ok or res.image is None:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "error_code": res.error_code or "decode_error",
                        "message": res.warning or f"Unable to render thumbnail for {target.name}",
                        "hint": res.hint,
                    },
                )
            tmp_file = cache_file.with_suffix(".jpg.tmp")
            res.image.save(tmp_file, format="JPEG", quality=85, optimize=True)
            tmp_file.replace(cache_file)

        return Response(
            content=cache_file.read_bytes(),
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    # --- Mobile One-Hand RLHF / Auto-DPO Endpoints ---

    def _discover_mobile_models() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        style_models: list[dict[str, Any]] = []
        hd_models: list[dict[str, Any]] = []
        for ds_info in store.list_datasets():
            ds_name = ds_info["name"]
            ds_dir = store._dataset_path(ds_name).parent

            models_dir = ds_dir / "models"
            if models_dir.is_dir():
                for child in sorted(models_dir.iterdir()):
                    ckpt = child / "model.pt"
                    if not ckpt.is_file():
                        continue
                    profile = DEFAULT_PROFILE
                    rp = child / "train_report.json"
                    if rp.is_file():
                        try:
                            rep = json.loads(rp.read_text(encoding="utf-8"))
                            profile = str(rep.get("profile") or DEFAULT_PROFILE)
                        except Exception:
                            pass
                    else:
                        try:
                            from ..training.model import load_checkpoint

                            mdl, _ = load_checkpoint(ckpt, device="cpu")
                            profile = mdl.profile
                        except Exception:
                            pass
                    st = auto_dpo.get_status(ds_name, "style", child.name, profile)
                    style_models.append(
                        {
                            "dataset_name": ds_name,
                            "track": "style",
                            "name": child.name,
                            "profile": profile,
                            "version": st["version"],
                            "version_label": st["version_label"],
                            "auto_dpo": st,
                        }
                    )

            hd_dir = ds_dir / "hd_policy"
            if hd_dir.is_dir():
                for child in sorted(hd_dir.iterdir()):
                    ckpt = child / "hd_policy.pt"
                    if not ckpt.is_file():
                        continue
                    profile = "hd_core9"
                    rp = child / "hd_policy_report.json"
                    if rp.is_file():
                        try:
                            rep = json.loads(rp.read_text(encoding="utf-8"))
                            profile = str(rep.get("profile") or "hd_core9")
                        except Exception:
                            pass
                    else:
                        try:
                            from ..hd.policy_model import load_hd_policy_checkpoint

                            mdl, _ = load_hd_policy_checkpoint(ckpt, device="cpu")
                            profile = mdl.profile
                        except Exception:
                            pass
                    st = auto_dpo.get_status(ds_name, "hd_policy", child.name, profile)
                    hd_models.append(
                        {
                            "dataset_name": ds_name,
                            "track": "hd_policy",
                            "name": child.name,
                            "profile": profile,
                            "version": st["version"],
                            "version_label": st["version_label"],
                            "auto_dpo": st,
                        }
                    )

        return style_models, hd_models

    @app.get("/api/mobile/context")
    def mobile_context() -> dict[str, Any]:
        datasets = store.list_datasets()
        style_models, hd_models = _discover_mobile_models()
        return {
            "datasets": datasets,
            "style_models": style_models,
            "hd_models": hd_models,
            "defaults": {
                "style": style_models[0] if style_models else None,
                "hd_policy": hd_models[0] if hd_models else None,
            },
        }

    @app.post("/api/mobile/pair")
    def mobile_pair(req: MobilePairRequest) -> dict[str, Any]:
        try:
            ds = store.load(req.dataset_name)
            safe_model = sanitize_dataset_name(req.model_name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        exclude_set = set(req.exclude_photo_ids or [])
        rng = np.random.default_rng(req.seed)

        if req.track == "style":
            from ..training.model import load_checkpoint
            from ..training.preference import generate_ab_candidates
            from ..training.train import model_checkpoint_path

            ckpt = model_checkpoint_path(store, ds["name"], safe_model)
            if not ckpt.is_file():
                raise HTTPException(status_code=404, detail=f"학습된 스타일 체크포인트가 없습니다: {safe_model}")
            model, meta = load_checkpoint(ckpt, device="cpu")
            if model.profile != req.profile:
                raise HTTPException(
                    status_code=400,
                    detail=f"체크포인트 프로필({model.profile}) != 요청({req.profile})",
                )
            raw_files = [r for r in ds.get("raw_files", []) if Path(r["path"]).is_file()]
            if not raw_files:
                raise HTTPException(status_code=400, detail="데이터셋에 원본 사진이 없습니다.")
            unseen = [r for r in raw_files if r["id"] not in exclude_set]
            pool = unseen if unseen else raw_files
            pick = pool[int(rng.integers(0, len(pool)))]
            chosen_path = Path(pick["path"]).resolve()
            photo_id = str(pick["id"])
            photo_filename = str(pick["filename"])

            res = load_image_safe(chosen_path, max_side=512, prefer_embedded_preview=True)
            if not res.ok or res.image is None:
                raise HTTPException(status_code=422, detail=res.warning or "Failed to load image.")

            feat = extract_features_from_pil(res.image)
            cand_a, cand_b, b_label = generate_ab_candidates(model, feat, seed=req.seed)
            rounds = int((meta.get("training_stats") or {}).get("preference_rounds", 0))
            a_label = "model_current"
            feature_vec = [round(float(v), 6) for v in feat.tolist()]
        else:
            from ..hd.features import extract_hd_features_from_pil
            from ..hd.policy_model import load_hd_policy_checkpoint
            from ..hd.policy_train import generate_hd_ab_candidates, hd_policy_checkpoint_path

            ckpt = hd_policy_checkpoint_path(store, ds["name"], safe_model)
            if not ckpt.is_file():
                raise HTTPException(status_code=404, detail=f"학습된 HD 정책 체크포인트가 없습니다: {safe_model}")
            model, meta = load_hd_policy_checkpoint(ckpt, device="cpu")
            if model.profile != req.profile:
                raise HTTPException(
                    status_code=400,
                    detail=f"체크포인트 프로필({model.profile}) != 요청({req.profile})",
                )
            pool_paths = [
                Path((it.get("edited") or {}).get("path") or it.get("edited_path", "")).resolve()
                for it in ds.get("items", [])
                if it.get("review_status") != "rejected"
            ]
            pool_paths = [p for p in pool_paths if p.is_file()]
            if not pool_paths:
                pool_paths = [Path(r["path"]).resolve() for r in ds.get("raw_files", []) if Path(r["path"]).is_file()]
            if not pool_paths:
                raise HTTPException(status_code=400, detail="데이터셋에 사진이 없습니다.")
            entries = [(hashlib.sha1(str(p).encode("utf-8")).hexdigest()[:10], p) for p in pool_paths]
            unseen = [e for e in entries if e[0] not in exclude_set]
            pool_e = unseen if unseen else entries
            photo_id, chosen_path = pool_e[int(rng.integers(0, len(pool_e)))]
            photo_filename = chosen_path.name

            res = load_image_safe(chosen_path, max_side=768, prefer_embedded_preview=True)
            if not res.ok or res.image is None:
                raise HTTPException(status_code=422, detail=res.warning or "Failed to load image.")

            feat = extract_hd_features_from_pil(res.image)
            cand_a, cand_b, b_label = generate_hd_ab_candidates(model, feat, seed=req.seed)
            rounds = int((meta.get("training_stats") or {}).get("preference_rounds", 0))
            a_label = "policy_current"
            feature_vec = [round(float(v), 6) for v in feat.tolist()]

        render_id = mobile_render_cache.put(
            {
                "dataset_name": ds["name"],
                "track": req.track,
                "profile": req.profile,
                "photo_path": str(chosen_path),
                "candidate_a": cand_a,
                "candidate_b": cand_b,
            }
        )
        auto_status = auto_dpo.get_status(ds["name"], req.track, safe_model, req.profile)
        return {
            "render_id": render_id,
            "dataset_name": ds["name"],
            "track": req.track,
            "model_name": safe_model,
            "profile": req.profile,
            "model_version": f"{safe_model}:v{auto_status['version']}:r{rounds}",
            "photo_id": photo_id,
            "photo_path": str(chosen_path),
            "photo_filename": photo_filename,
            "feature_vector": feature_vec,
            "candidate_a": cand_a,
            "candidate_b": cand_b,
            "candidate_a_label": a_label,
            "candidate_b_label": b_label,
            "orig_url": f"/api/mobile/render/{render_id}?variant=orig&max_side=720",
            "a_url": f"/api/mobile/render/{render_id}?variant=a&max_side=720",
            "b_url": f"/api/mobile/render/{render_id}?variant=b&max_side=720",
            "orig_zoom_url": f"/api/mobile/render/{render_id}?variant=orig&max_side=1440",
            "a_zoom_url": f"/api/mobile/render/{render_id}?variant=a&max_side=1440",
            "b_zoom_url": f"/api/mobile/render/{render_id}?variant=b&max_side=1440",
            "auto_dpo": auto_status,
        }

    @app.get("/api/mobile/render/{render_id}")
    def mobile_render(
        render_id: str,
        variant: Literal["orig", "a", "b"] = Query("a"),
        max_side: int = Query(720, ge=128, le=2048),
    ) -> Response:
        entry = mobile_render_cache.get(render_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Render token expired or not found.")

        try:
            ds = store.load(entry["dataset_name"])
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        raw_root = Path(ds["raw_dir"]).resolve()
        edited_root = Path(ds["edited_dir"]).resolve()
        target = Path(entry["photo_path"]).resolve()
        if not (_is_within(target, raw_root) or _is_within(target, edited_root)):
            raise HTTPException(status_code=403, detail="Access denied: path outside dataset directories.")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Image not found.")

        st = target.stat()
        track = entry["track"]
        profile = entry["profile"]
        if variant == "orig":
            raw_key = f"mob|orig|{target}|{st.st_mtime_ns}|{st.st_size}|{max_side}"
        else:
            params = entry["candidate_a"] if variant == "a" else entry["candidate_b"]
            p_hash = hashlib.sha1(json.dumps(params, sort_keys=True).encode("utf-8")).hexdigest()[:14]
            raw_key = f"mob|{track}|{profile}|{target}|{st.st_mtime_ns}|{st.st_size}|{max_side}|{p_hash}"

        cache_file = thumb_cache_dir / f"{hashlib.sha1(raw_key.encode('utf-8')).hexdigest()}.jpg"
        if not cache_file.is_file():
            res = load_image_safe(target, max_side=max_side, prefer_embedded_preview=True)
            if not res.ok or res.image is None:
                raise HTTPException(status_code=422, detail=res.warning or "Failed to load image.")

            rgb_pil = res.image.convert("RGB")
            if variant == "orig":
                out_img = rgb_pil
            elif track == "style":
                import torch
                from ..renderer.aperture_torch import ApertureTorchRenderer

                params = entry["candidate_a"] if variant == "a" else entry["candidate_b"]
                arr = np.asarray(rgb_pil, dtype=np.float32) / 255.0
                x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
                renderer = ApertureTorchRenderer(profile=profile)
                with torch.no_grad():
                    out = renderer(x, params, exact_js=True, include_detail=True)
                out_u8 = np.clip(
                    np.floor(out.squeeze(0).permute(1, 2, 0).numpy() * 255.0 + 0.5),
                    0,
                    255,
                ).astype(np.uint8)
                out_img = Image.fromarray(out_u8, mode="RGB")
            else:
                from ..hd.policy_train import render_hd_policy_preview_u8

                params = entry["candidate_a"] if variant == "a" else entry["candidate_b"]
                rgb_u8 = np.asarray(rgb_pil, dtype=np.uint8)
                out_u8 = render_hd_policy_preview_u8(rgb_u8, params)
                out_img = Image.fromarray(out_u8, mode="RGB")

            buf = io.BytesIO()
            out_img.save(buf, format="JPEG", quality=88, optimize=True)
            tmp_file = cache_file.with_suffix(".jpg.tmp")
            tmp_file.write_bytes(buf.getvalue())
            tmp_file.replace(cache_file)

        return Response(
            content=cache_file.read_bytes(),
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.post("/api/mobile/vote")
    def mobile_vote(req: MobileVoteRequest) -> dict[str, Any]:
        try:
            ds = store.load(req.dataset_name)
            safe_model = sanitize_dataset_name(req.model_name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if req.track == "style":
            if len(req.feature_vector) != 68:
                raise HTTPException(status_code=422, detail="Style vote requires a 68D feature_vector.")
            from ..training.preference import (
                PreferenceFeedbackRecord,
                append_feedback,
                load_feedback,
                summarize_feedback,
            )

            rec = PreferenceFeedbackRecord(
                dataset_name=ds["name"],
                style_name=safe_model,
                profile=req.profile,  # type: ignore[arg-type]
                model_version=req.model_version,
                photo_id=req.photo_id,
                photo_path=req.photo_path,
                feature_68d=req.feature_vector,
                candidate_a=req.candidate_a,
                candidate_b=req.candidate_b,
                candidate_a_label=req.candidate_a_label,
                candidate_b_label=req.candidate_b_label,
                winner=req.winner,
                tags=req.tags,
                notes=req.notes,
            )
            append_feedback(store, ds["name"], rec)
            summary = summarize_feedback(load_feedback(store, ds["name"], style_name=safe_model, profile=req.profile))
        else:
            if len(req.feature_vector) != 36:
                raise HTTPException(status_code=422, detail="HD policy vote requires a 36D feature_vector.")
            from ..hd.policy_train import (
                HdPreferenceFeedbackRecord,
                append_hd_feedback,
                load_hd_feedback,
                summarize_hd_feedback,
            )

            rec = HdPreferenceFeedbackRecord(
                dataset_name=ds["name"],
                policy_name=safe_model,
                profile=req.profile,  # type: ignore[arg-type]
                model_version=req.model_version,
                photo_id=req.photo_id,
                photo_path=req.photo_path,
                feature_36d=req.feature_vector,
                candidate_a=req.candidate_a,
                candidate_b=req.candidate_b,
                candidate_a_label=req.candidate_a_label,
                candidate_b_label=req.candidate_b_label,
                winner=req.winner,
                tags=req.tags,
                notes=req.notes,
            )
            append_hd_feedback(store, ds["name"], rec)
            summary = summarize_hd_feedback(
                load_hd_feedback(store, ds["name"], policy_name=safe_model, profile=req.profile)
            )

        auto_status = auto_dpo.on_vote_recorded(
            ds["name"], req.track, safe_model, req.profile, winner=req.winner
        )
        return {"record_id": rec.id, "summary": summary, "auto_dpo": auto_status}

    @app.get("/api/mobile/auto-dpo/status")
    def mobile_auto_dpo_status(
        dataset_name: str = Query(..., min_length=1),
        track: Literal["style", "hd_policy"] = Query("style"),
        model_name: str = Query(..., min_length=1),
        profile: str = Query(..., min_length=1),
    ) -> dict[str, Any]:
        try:
            return auto_dpo.get_status(dataset_name, track, model_name, profile)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/mobile/auto-dpo/config")
    def mobile_auto_dpo_config(req: AutoDpoConfigRequest) -> dict[str, Any]:
        try:
            return auto_dpo.update_config(
                req.dataset_name,
                req.track,
                req.model_name,
                req.profile,
                threshold=req.threshold,
                auto_enabled=req.auto_enabled,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/mobile/auto-dpo/trigger")
    def mobile_auto_dpo_trigger(req: AutoDpoTriggerRequest) -> dict[str, Any]:
        try:
            return auto_dpo.trigger_now(
                req.dataset_name,
                req.track,
                req.model_name,
                req.profile,
                steps=req.steps,
                device=req.device,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
