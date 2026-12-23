"""Multi-format safe image loader supporting JPG/PNG/WebP, HEIC/HEIF, and camera RAW.

Optional decoders (`pillow-heif`, `rawpy`, `exifread`) are used when available;
without them, RAW files fall back to TIFF decode or largest embedded-JPEG preview
extraction, and missing codecs return structured warnings/errors instead of crashing.
"""

from __future__ import annotations

import io
import os
import threading
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageOps

STANDARD_EXTS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
)
HEIF_EXTS: frozenset[str] = frozenset({".heic", ".heif"})
RAW_EXTS: frozenset[str] = frozenset(
    {".arw", ".cr2", ".cr3", ".nef", ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw"}
)
ALL_IMAGE_EXTS: frozenset[str] = STANDARD_EXTS | HEIF_EXTS | RAW_EXTS

_SKIP_DIR_NAMES = frozenset({".git", ".thumbnails", "__MACOSX", "$RECYCLE.BIN"})
_MAX_RAW_SCAN_BYTES = 64 * 1024 * 1024  # 64 MB safety cap for embedded-JPEG scan
_MIN_EMBEDDED_JPEG_BYTES = 2048
_VALID_JPEG_START_MARKERS = frozenset(
    {0xE0, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xEB, 0xEC, 0xED, 0xEE, 0xEF, 0xDB, 0xC0, 0xC1, 0xC2, 0xC4, 0xFE}
)

# Optional plugin registration
_HAS_PILLOW_HEIF = False
try:
    import pillow_heif  # type: ignore[import-not-found]

    pillow_heif.register_heif_opener()
    _HAS_PILLOW_HEIF = True
except Exception:
    _HAS_PILLOW_HEIF = False

_HAS_RAWPY = False
try:
    import rawpy  # type: ignore[import-not-found]

    _HAS_RAWPY = True
except Exception:
    _HAS_RAWPY = False

_HAS_EXIFREAD = False
try:
    import exifread  # type: ignore[import-not-found]

    _HAS_EXIFREAD = True
except Exception:
    _HAS_EXIFREAD = False


class ScanCancelledError(Exception):
    """Raised when a folder scan or matching job is cancelled by the user."""


@dataclass
class ImageMetadata:
    width: int
    height: int
    exif_datetime: Optional[float] = None
    exif_datetime_str: Optional[str] = None
    exif_source: str = "none"
    format_family: str = "standard"
    camera_model: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LoadResult:
    ok: bool
    image: Optional[Image.Image] = None
    metadata: Optional[ImageMetadata] = None
    loader_used: str = "none"
    warning: Optional[str] = None
    error_code: Optional[str] = None
    hint: Optional[str] = None


def get_format_capabilities() -> dict[str, Any]:
    """Report installed codecs and fallback behavior for supported image families."""
    return {
        "pillow": True,
        "pillow_heif": _HAS_PILLOW_HEIF,
        "rawpy": _HAS_RAWPY,
        "exifread": _HAS_EXIFREAD,
        "extensions": {
            "standard": sorted(STANDARD_EXTS),
            "heif": sorted(HEIF_EXTS),
            "raw": sorted(RAW_EXTS),
        },
        "modes": {
            "standard": "native_pillow",
            "heif": "pillow_heif" if _HAS_PILLOW_HEIF else "system_codec_fallback",
            "raw": "rawpy_thumb_or_demosaic" if _HAS_RAWPY else "tiff_or_embedded_jpeg_fallback",
        },
    }


def classify_format_family(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in HEIF_EXTS:
        return "heif"
    if ext in RAW_EXTS:
        return "raw"
    return "standard"


def scan_image_files(
    folder: Path,
    recursive: bool = True,
    *,
    exclude_dirs: Optional[Iterable[Path | str]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> list[Path]:
    """Return deterministically sorted supported image paths inside folder."""
    root = Path(folder)
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Directory does not exist or is not a folder: {root}")

    root_norm = os.path.normcase(os.path.realpath(str(root)))
    excluded_norm_dirs: set[str] = set()
    if exclude_dirs:
        for d in exclude_dirs:
            norm = os.path.normcase(os.path.realpath(str(Path(d))))
            if norm != root_norm:
                excluded_norm_dirs.add(norm)

    results: list[Path] = []
    stack: list[Path] = [root]
    while stack:
        if cancel_event is not None and cancel_event.is_set():
            raise ScanCancelledError("Scan cancelled by user.")
        cur_dir = stack.pop()
        try:
            with os.scandir(cur_dir) as it:
                for entry in it:
                    if cancel_event is not None and cancel_event.is_set():
                        raise ScanCancelledError("Scan cancelled by user.")
                    name = entry.name
                    if name.startswith(".") or name.startswith("._") or name in _SKIP_DIR_NAMES:
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if recursive:
                                entry_norm = os.path.normcase(os.path.realpath(entry.path))
                                if entry_norm not in excluded_norm_dirs:
                                    stack.append(Path(entry.path))
                        elif entry.is_file():
                            if os.path.splitext(name)[1].lower() in ALL_IMAGE_EXTS:
                                results.append(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            continue

    results.sort(key=lambda item: str(item).lower())
    return results


def _parse_exif_datetime_str(raw_val: Any) -> tuple[Optional[float], Optional[str]]:
    if raw_val is None:
        return None, None
    if isinstance(raw_val, bytes):
        text = raw_val.decode("ascii", errors="ignore")
    else:
        text = str(raw_val)
    text = text.strip().rstrip("\x00").strip()
    if not text or text.startswith("0000:00:00"):
        return None, None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S.%f"):
        try:
            dt = datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            return dt.timestamp(), dt.strftime("%Y:%m:%d %H:%M:%S")
        except ValueError:
            continue
    return None, None


def _clean_exif_str(raw_val: Any) -> Optional[str]:
    if raw_val is None:
        return None
    text = raw_val.decode("utf-8", errors="ignore") if isinstance(raw_val, bytes) else str(raw_val)
    text = text.strip().rstrip("\x00").strip()
    return text or None


def _extract_exif_from_pil(img: Image.Image) -> tuple[Optional[float], Optional[str], Optional[str], str]:
    """Read DateTimeOriginal (SubIFD 0x8769) / DateTime and camera Model from PIL Image."""
    try:
        exif = img.getexif()
    except Exception:
        return None, None, None, "none"
    if not exif:
        return None, None, None, "none"

    model = _clean_exif_str(exif.get(272))  # Model tag
    sub_ifd: dict[int, Any] = {}
    try:
        ifd = exif.get_ifd(0x8769)
        if ifd:
            sub_ifd = dict(ifd)
    except Exception:
        sub_ifd = {}

    for tag_source, tag_id in (
        (sub_ifd, 36867),  # DateTimeOriginal
        (sub_ifd, 36868),  # DateTimeDigitized
        (exif, 36867),
        (exif, 306),       # DateTime
    ):
        ts, ts_str = _parse_exif_datetime_str(tag_source.get(tag_id))
        if ts is not None:
            return ts, ts_str, model, "pil_exif"

    return None, None, model, "none"


def _extract_exif_with_exifread(path: Path) -> tuple[Optional[float], Optional[str], Optional[str], str]:
    if not _HAS_EXIFREAD:
        return None, None, None, "none"
    try:
        import exifread  # type: ignore[import-not-found]

        with path.open("rb") as f:
            tags = exifread.process_file(f, details=False, stop_tag="EXIF DateTimeDigitized")
        model = _clean_exif_str(tags.get("Image Model"))
        for key in ("EXIF DateTimeOriginal", "EXIF DateTimeDigitized", "Image DateTime"):
            ts, ts_str = _parse_exif_datetime_str(tags.get(key))
            if ts is not None:
                return ts, ts_str, model, "exifread"
        return None, None, model, "none"
    except Exception:
        return None, None, None, "none"


def _decode_pil_with_exif(
    img: Image.Image,
    family: str,
) -> tuple[Image.Image, ImageMetadata]:
    ts, ts_str, model, exif_src = _extract_exif_from_pil(img)
    try:
        transposed = ImageOps.exif_transpose(img)
    except Exception:
        transposed = img
    orig_w, orig_h = transposed.size
    rgb = transposed.convert("RGB")
    meta = ImageMetadata(
        width=orig_w,
        height=orig_h,
        exif_datetime=ts,
        exif_datetime_str=ts_str,
        exif_source=exif_src,
        format_family=family,
        camera_model=model,
    )
    return rgb, meta


def _extract_largest_embedded_jpeg(
    path: Path,
    min_bytes: int = _MIN_EMBEDDED_JPEG_BYTES,
) -> Optional[tuple[Image.Image, ImageMetadata]]:
    """Scan a RAW binary for valid embedded JPEG previews and return the largest one."""
    try:
        with path.open("rb") as f:
            data = f.read(_MAX_RAW_SCAN_BYTES)
    except Exception:
        return None

    best_img: Optional[Image.Image] = None
    best_meta: Optional[ImageMetadata] = None
    best_score: tuple[int, int] = (-1, -1)  # (pixel_area, byte_len)

    n = len(data)
    pos = 0
    while pos < n - 4:
        soi = data.find(b"\xff\xd8\xff", pos)
        if soi < 0 or soi + 3 >= n:
            break
        marker = data[soi + 3]
        if marker not in _VALID_JPEG_START_MARKERS:
            pos = soi + 2
            continue

        # Search for matching EOI markers starting at least min_bytes after SOI.
        # Bound search window to avoid quadratic behavior on huge multi-preview files.
        eoi_search_start = soi + min_bytes
        found_for_soi = False
        eoi_pos = eoi_search_start
        while eoi_pos < n - 1:
            eoi = data.find(b"\xff\xd9", eoi_pos)
            if eoi < 0:
                break
            end = eoi + 2
            blob = data[soi:end]
            try:
                with Image.open(io.BytesIO(blob)) as cand:
                    if cand.format != "JPEG":
                        break
                    cw, ch = cand.size
                    if cw < 32 or ch < 32:
                        eoi_pos = eoi + 2
                        continue
                    cand.load()
                    rgb, meta = _decode_pil_with_exif(cand, "raw")
                    score = (meta.width * meta.height, len(blob))
                    if score > best_score:
                        best_score = score
                        best_img = rgb
                        best_meta = meta
                    found_for_soi = True
                    pos = end
                    break
            except Exception:
                # Could be a false 0xFFD9 inside EXIF/APP maker note; try the next EOI
                eoi_pos = eoi + 2
                if eoi_pos - soi > 20 * 1024 * 1024:
                    break
        if not found_for_soi:
            pos = soi + 3

    if best_img is None or best_meta is None:
        return None
    return best_img, best_meta


def _load_raw_safe(
    path: Path,
    max_side: Optional[int],
    prefer_embedded_preview: bool,
) -> LoadResult:
    # 1. Preferred: rawpy if installed
    if _HAS_RAWPY:
        try:
            import rawpy  # type: ignore[import-not-found]

            with rawpy.imread(str(path)) as raw:
                if prefer_embedded_preview:
                    try:
                        thumb = raw.extract_thumb()
                        if thumb.format == rawpy.ThumbFormat.JPEG:
                            with Image.open(io.BytesIO(thumb.data)) as img:
                                rgb, meta = _decode_pil_with_exif(img, "raw")
                            return LoadResult(
                                ok=True,
                                image=rgb,
                                metadata=meta,
                                loader_used="rawpy_embedded_jpeg",
                            )
                        if thumb.format == rawpy.ThumbFormat.BITMAP:
                            rgb = Image.fromarray(thumb.data).convert("RGB")
                            meta = ImageMetadata(
                                width=rgb.size[0],
                                height=rgb.size[1],
                                format_family="raw",
                            )
                            return LoadResult(
                                ok=True,
                                image=rgb,
                                metadata=meta,
                                loader_used="rawpy_embedded_bitmap",
                            )
                    except Exception:
                        pass

                arr = raw.postprocess(
                    use_camera_wb=True,
                    half_size=bool(max_side is not None),
                    output_bps=8,
                )
                rgb = Image.fromarray(arr).convert("RGB")
                meta = ImageMetadata(
                    width=rgb.size[0],
                    height=rgb.size[1],
                    format_family="raw",
                )
                return LoadResult(
                    ok=True,
                    image=rgb,
                    metadata=meta,
                    loader_used="rawpy_demosaic",
                )
        except Exception as exc:
            rawpy_err = str(exc)
        else:
            rawpy_err = None
    else:
        rawpy_err = None

    # 2. Fallback A: Pillow direct open (handles TIFF-based DNG and some RAW IFDs)
    pil_candidate: Optional[tuple[Image.Image, ImageMetadata]] = None
    try:
        with Image.open(path) as img:
            rgb, meta = _decode_pil_with_exif(img, "raw")
            pil_candidate = (rgb, meta)
            if min(meta.width, meta.height) >= 160:
                warn = (
                    "rawpy not installed; decoded via Pillow TIFF/RAW fallback."
                    if not _HAS_RAWPY
                    else f"rawpy failed ({rawpy_err}); decoded via Pillow fallback."
                )
                return LoadResult(
                    ok=True,
                    image=rgb,
                    metadata=meta,
                    loader_used="pillow_raw_fallback",
                    warning=warn,
                )
    except Exception:
        pass

    # 3. Fallback B: Extract largest embedded JPEG preview
    embedded = _extract_largest_embedded_jpeg(path)
    if embedded is not None:
        rgb, meta = embedded
        warn = (
            "rawpy not installed; extracted embedded JPEG preview."
            if not _HAS_RAWPY
            else f"rawpy failed ({rawpy_err}); extracted embedded JPEG preview."
        )
        return LoadResult(
            ok=True,
            image=rgb,
            metadata=meta,
            loader_used="embedded_jpeg_fallback",
            warning=warn,
        )

    # Return small Pillow image only if no better preview existed
    if pil_candidate is not None:
        rgb, meta = pil_candidate
        return LoadResult(
            ok=True,
            image=rgb,
            metadata=meta,
            loader_used="pillow_raw_small_fallback",
            warning="Low-resolution RAW fallback preview (<160px). Install rawpy for full decode.",
        )

    if not _HAS_RAWPY:
        return LoadResult(
            ok=False,
            error_code="missing_rawpy",
            hint="Install optional RAW decoder: pip install rawpy",
            warning=f"Cannot decode RAW file without rawpy or valid embedded JPEG: {path.name}",
        )
    return LoadResult(
        ok=False,
        error_code="raw_decode_error",
        hint="Verify the RAW file is not corrupted and supported by LibRaw/rawpy.",
        warning=f"Failed to decode RAW file {path.name}: {rawpy_err}",
    )


def load_image_safe(
    path: Path | str,
    max_side: Optional[int] = None,
    prefer_embedded_preview: bool = True,
) -> LoadResult:
    """Safely load an image with EXIF extraction, orientation transpose, and fallbacks."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return LoadResult(
            ok=False,
            error_code="file_not_found",
            hint="Check that the image path exists and is readable.",
            warning=f"File not found: {p}",
        )

    family = classify_format_family(p)
    result: LoadResult

    if family == "raw":
        result = _load_raw_safe(p, max_side=max_side, prefer_embedded_preview=prefer_embedded_preview)
    elif family == "heif":
        try:
            with Image.open(p) as img:
                rgb, meta = _decode_pil_with_exif(img, "heif")
            result = LoadResult(
                ok=True,
                image=rgb,
                metadata=meta,
                loader_used="pillow_heif" if _HAS_PILLOW_HEIF else "pillow_system_heif",
            )
        except Exception as exc:
            if not _HAS_PILLOW_HEIF:
                result = LoadResult(
                    ok=False,
                    error_code="missing_pillow_heif",
                    hint="Install optional HEIC/HEIF decoder: pip install pillow-heif",
                    warning=f"Cannot decode HEIF file without pillow-heif: {p.name}",
                )
            else:
                result = LoadResult(
                    ok=False,
                    error_code="heif_decode_error",
                    hint="Verify the HEIC/HEIF file is valid and not corrupted.",
                    warning=f"Failed to decode HEIF file {p.name}: {exc}",
                )
    else:
        try:
            with Image.open(p) as img:
                rgb, meta = _decode_pil_with_exif(img, "standard")
            result = LoadResult(
                ok=True,
                image=rgb,
                metadata=meta,
                loader_used="pillow",
            )
        except Exception as exc:
            result = LoadResult(
                ok=False,
                error_code="decode_error",
                hint="Verify the image file is valid and readable by Pillow.",
                warning=f"Failed to decode image {p.name}: {exc}",
            )

    if not result.ok or result.image is None or result.metadata is None:
        return result

    # EXIF fallback via exifread when DateTimeOriginal wasn't found via Pillow
    if result.metadata.exif_datetime is None and _HAS_EXIFREAD:
        ts, ts_str, model, src = _extract_exif_with_exifread(p)
        if ts is not None:
            result.metadata.exif_datetime = ts
            result.metadata.exif_datetime_str = ts_str
            result.metadata.exif_source = src
        if result.metadata.camera_model is None and model is not None:
            result.metadata.camera_model = model

    if max_side is not None and max_side > 0:
        w, h = result.image.size
        if max(w, h) > max_side:
            resized = result.image.copy()
            resized.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            result.image = resized

    return result
