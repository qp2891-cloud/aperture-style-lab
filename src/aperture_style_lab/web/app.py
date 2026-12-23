"""FastAPI server for Step 1 dataset auto-matching, review UI, and thumbnail cache."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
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
    app = FastAPI(title="aperture-style-lab Studio", version="0.1.0")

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
