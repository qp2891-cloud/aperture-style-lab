"""FastAPI server for Step 1 dataset review and Step 2 golden verification & inverse fitting."""

from __future__ import annotations

import hashlib
import io
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

from ..config import DEFAULT_PROFILE, WORKSPACE_DIR, get_system_info
from ..dataset.matcher import match_folders
from ..dataset.store import DatasetStore, sanitize_dataset_name
from ..io.image_loader import load_image_safe

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ScanRequest(BaseModel):
    dataset_name: str = Field(..., min_length=1, max_length=80)
    raw_dir: str = Field(..., min_length=1)
    edited_dir: str = Field(..., min_length=1)
    profile: Literal["core13", "full40"] = DEFAULT_PROFILE
    auto_threshold: float = Field(0.76, ge=0.1, le=1.0)
    review_threshold: float = Field(0.54, ge=0.05, le=0.99)
    recursive: bool = True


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

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        return dict(state)


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def create_app(workspace_dir: Path | str | None = None) -> FastAPI:
    """Create a FastAPI app bound to the given workspace directory."""
    ws = Path(workspace_dir).resolve() if workspace_dir is not None else WORKSPACE_DIR.resolve()
    datasets_dir = ws / "datasets"
    thumb_cache_dir = ws / ".thumb_cache"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    thumb_cache_dir.mkdir(parents=True, exist_ok=True)

    store = DatasetStore(base_dir=datasets_dir)
    fit_jobs = FitJobManager()
    app = FastAPI(title="aperture-style-lab Studio", version="0.2.0")

    @app.get("/")
    def index() -> FileResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.is_file():
            raise HTTPException(status_code=500, detail="UI static file missing.")
        return FileResponse(html_path, media_type="text/html; charset=utf-8")

    @app.get("/api/system/info")
    def system_info() -> dict[str, Any]:
        return get_system_info()

    @app.get("/api/datasets")
    def list_datasets() -> dict[str, Any]:
        return {"datasets": store.list_datasets()}

    @app.post("/api/scan")
    def scan_dataset(req: ScanRequest) -> dict[str, Any]:
        if req.review_threshold > req.auto_threshold:
            raise HTTPException(
                status_code=400,
                detail="review_threshold must be less than or equal to auto_threshold.",
            )
        try:
            safe_name = sanitize_dataset_name(req.dataset_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        raw_path = Path(req.raw_dir).expanduser()
        edited_path = Path(req.edited_dir).expanduser()
        if not raw_path.exists() or not raw_path.is_dir():
            raise HTTPException(status_code=400, detail=f"원본 폴더를 찾을 수 없습니다: {raw_path}")
        if not edited_path.exists() or not edited_path.is_dir():
            raise HTTPException(status_code=400, detail=f"보정후 폴더를 찾을 수 없습니다: {edited_path}")

        dataset = match_folders(
            raw_dir=raw_path,
            edited_dir=edited_path,
            dataset_name=safe_name,
            profile=req.profile,
            auto_threshold=req.auto_threshold,
            review_threshold=req.review_threshold,
            recursive=req.recursive,
        )
        store.save(dataset)
        return dataset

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

    @app.get("/api/thumb")
    def get_thumbnail(
        dataset: str = Query(..., min_length=1),
        path: str = Query(..., min_length=1),
        max_side: int = Query(360, ge=64, le=1600),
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

    return app


app = create_app()
