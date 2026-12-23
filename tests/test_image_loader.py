"""Tests for safe multi-format image loader, EXIF SubIFD parsing, and RAW/HEIC fallbacks."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw

from aperture_style_lab.io.image_loader import (
    ScanCancelledError,
    get_format_capabilities,
    load_image_safe,
    scan_image_files,
)


def _make_sample_image(w: int = 320, h: int = 240, color: tuple[int, int, int] = (40, 80, 140)) -> Image.Image:
    img = Image.new("RGB", (w, h), color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, w - 40, h - 40], fill=(210, 160, 120))
    draw.ellipse([w // 3, h // 4, 2 * w // 3, 3 * h // 4], fill=(60, 180, 120))
    return img


def test_format_capabilities_structure() -> None:
    caps = get_format_capabilities()
    assert caps["pillow"] is True
    assert ".jpg" in caps["extensions"]["standard"]
    assert ".heic" in caps["extensions"]["heif"]
    assert ".arw" in caps["extensions"]["raw"]
    assert ".cr3" in caps["extensions"]["raw"]


def test_standard_formats_and_exif_subifd_and_orientation(tmp_path: Path) -> None:
    base = _make_sample_image(320, 200)

    # Save JPEG with SubIFD DateTimeOriginal and Orientation=6 (rotate 90 CW on display)
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 CW -> displayed dimensions should become 200x320
    sub_ifd = exif.get_ifd(0x8769)
    sub_ifd[36867] = "2026:12:01 14:30:05"
    jpg_path = tmp_path / "photo_exif.jpg"
    base.save(jpg_path, format="JPEG", quality=92, exif=exif.tobytes())

    res_jpg = load_image_safe(jpg_path)
    assert res_jpg.ok is True
    assert res_jpg.image is not None
    assert res_jpg.metadata is not None
    assert res_jpg.metadata.width == 200
    assert res_jpg.metadata.height == 320
    assert res_jpg.metadata.exif_datetime_str == "2026:12:01 14:30:05"
    assert res_jpg.metadata.exif_datetime is not None
    assert res_jpg.metadata.exif_source == "pil_exif"

    # PNG and WebP
    png_path = tmp_path / "sample.png"
    webp_path = tmp_path / "sample.webp"
    base.save(png_path, format="PNG")
    base.save(webp_path, format="WEBP", quality=90)

    for p in (png_path, webp_path):
        r = load_image_safe(p)
        assert r.ok is True
        assert r.image is not None
        assert r.image.size == (320, 200)
        assert r.image.mode == "RGB"


def test_synthetic_arw_embedded_jpeg_fallback(tmp_path: Path) -> None:
    img = _make_sample_image(480, 320)
    buf = io.BytesIO()
    exif = Image.Exif()
    sub_ifd = exif.get_ifd(0x8769)
    sub_ifd[36867] = "2026:11:15 09:12:33"
    img.save(buf, format="JPEG", quality=92, exif=exif.tobytes())
    jpeg_bytes = buf.getvalue()

    # Fake RAW wrapper containing random header bytes + embedded JPEG + trailer bytes
    arw_path = tmp_path / "DSC09999.ARW"
    arw_path.write_bytes(b"FAKEARW\x00" * 64 + jpeg_bytes + b"\x00\x01\x02\x03" * 32)

    res = load_image_safe(arw_path)
    assert res.ok is True
    assert res.image is not None
    assert res.metadata is not None
    assert res.metadata.format_family == "raw"
    assert res.image.size == (480, 320)
    assert res.metadata.exif_datetime_str == "2026:11:15 09:12:33"


def test_corrupt_heic_and_raw_fail_gracefully(tmp_path: Path) -> None:
    heic_path = tmp_path / "broken.heic"
    heic_path.write_bytes(b"not a real heic file")
    r_heic = load_image_safe(heic_path)
    assert r_heic.ok is False
    assert r_heic.error_code in ("missing_pillow_heif", "heif_decode_error")
    assert r_heic.hint

    cr3_path = tmp_path / "broken.cr3"
    cr3_path.write_bytes(b"garbage bytes with no jpeg preview" * 100)
    r_cr3 = load_image_safe(cr3_path)
    assert r_cr3.ok is False
    assert r_cr3.error_code in ("missing_rawpy", "raw_decode_error")
    assert r_cr3.hint


def test_scan_image_files_skips_hidden(tmp_path: Path) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    hidden = tmp_path / ".git"
    hidden.mkdir()
    _make_sample_image(64, 64).save(tmp_path / "a.jpg")
    _make_sample_image(64, 64).save(sub / "b.png")
    _make_sample_image(64, 64).save(tmp_path / "._ignored.jpg")
    _make_sample_image(64, 64).save(hidden / "ignored.jpg")
    (tmp_path / "notes.txt").write_text("not an image", encoding="utf-8")

    found = scan_image_files(tmp_path, recursive=True)
    names = [p.name for p in found]
    assert names == ["a.jpg", "b.png"]


def test_scan_image_files_exclude_dirs_and_cancel(tmp_path: Path) -> None:
    import threading
    import pytest

    raw = tmp_path / "raw"
    nested = raw / "보정후"
    raw.mkdir()
    nested.mkdir()
    _make_sample_image(64, 64).save(raw / "keep.jpg")
    _make_sample_image(64, 64).save(nested / "skip.jpg")

    found = scan_image_files(raw, recursive=True, exclude_dirs=[nested])
    assert [p.name for p in found] == ["keep.jpg"]

    ev = threading.Event()
    ev.set()
    with pytest.raises(ScanCancelledError):
        scan_image_files(raw, recursive=True, cancel_event=ev)
