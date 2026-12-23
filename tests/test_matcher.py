"""Tests for Step 1 color-invariant auto-matcher and DatasetStore."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from aperture_style_lab.dataset.matcher import (
    ScanCancelledError,
    match_folders,
    normalize_stem,
)
from aperture_style_lab.dataset.store import DatasetStore


def _make_scene(idx: int, size: tuple[int, int] = (320, 240)) -> Image.Image:
    """Create structurally distinct synthetic photo scenes for reliable matching tests."""
    w, h = size
    img = Image.new("RGB", (w, h), (30 + (idx * 23) % 60, 40 + (idx * 17) % 60, 55 + (idx * 29) % 60))
    draw = ImageDraw.Draw(img)

    if idx == 0:
        # Vertical stripes + large left circle
        for x in range(0, w, 36):
            draw.rectangle([x, 0, x + 16, h], fill=(180, 140, 110))
        draw.ellipse([20, 40, 150, 170], fill=(235, 195, 165))
    elif idx == 1:
        # Diagonal bands + bottom-right bright box
        for k in range(-h, w + h, 52):
            draw.polygon([(k, 0), (k + 22, 0), (k - h + 22, h), (k - h, h)], fill=(120, 175, 220))
        draw.rectangle([w - 130, h - 100, w - 20, h - 15], fill=(245, 210, 90))
    elif idx == 2:
        # Centered portrait-like silhouette + bright halo
        draw.ellipse([70, 20, 250, 220], fill=(220, 190, 165))
        draw.rectangle([100, 145, 220, 240], fill=(40, 60, 120))
        draw.ellipse([125, 60, 195, 140], fill=(240, 185, 150))
        draw.rectangle([10, 10, 65, 230], fill=(25, 28, 35))
    elif idx == 3:
        # Checkerboard top + horizontal horizon bars
        for gy in range(0, h // 2, 30):
            for gx in range(0, w, 40):
                if ((gx // 40) + (gy // 30)) % 2 == 0:
                    draw.rectangle([gx, gy, gx + 40, gy + 30], fill=(210, 215, 225))
        draw.rectangle([0, h // 2, w, h], fill=(60, 140, 80))
        draw.rectangle([40, h // 2 + 25, w - 40, h // 2 + 65], fill=(240, 120, 90))
    elif idx == 4:
        # Concentric rings off-center (used as unrelated reference_only)
        cx, cy = 220, 100
        for r in range(180, 10, -24):
            c = 230 if (r // 24) % 2 == 0 else 40
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(c, 150, 255 - c))
    elif idx == 5:
        # Grid of triangles (used as unrelated reference_only)
        for y in range(10, h, 60):
            for x in range(10, w, 64):
                draw.polygon([(x, y + 48), (x + 28, y), (x + 56, y + 48)], fill=(230, 110, 170))
    elif idx == 6:
        # Unused raw scene: thick cross
        draw.rectangle([130, 0, 190, h], fill=(240, 240, 240))
        draw.rectangle([0, 90, w, 150], fill=(240, 240, 240))
    else:
        # Unused raw scene: bottom staircase
        for i in range(6):
            draw.rectangle([i * 52, h - (i + 1) * 34, (i + 1) * 52, h], fill=(200, 160, 80))
    return img


def _apply_heavy_grade(img: Image.Image, shift_rgb: tuple[float, float, float], gain: float = 1.15) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    arr = arr * gain * np.array(shift_rgb, dtype=np.float32)[None, None, :]
    arr = np.clip(arr + 12.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _save_with_exif(img: Image.Image, path: Path, dt_str: str) -> None:
    exif = Image.Exif()
    exif.get_ifd(0x8769)[36867] = dt_str
    img.save(path, format="JPEG", quality=93, exif=exif.tobytes())


def test_normalize_stem_variants() -> None:
    assert normalize_stem("DSC01001_edit_final.jpg") == ("dsc01001", "dsc01001")
    assert normalize_stem("IMG_5678-보정 (1).png") == ("img_5678", "img5678")
    assert normalize_stem("my_shot_retouched_v2.webp") == ("my_shot", None)
    assert normalize_stem("DSC05841_edit.jpg") == ("dsc05841", "dsc05841")
    assert normalize_stem("IMG_1234-2.jpg") == ("img_1234", "img1234")
    assert normalize_stem("IMG_1234-Edit-2.jpg") == ("img_1234", "img1234")
    assert normalize_stem("IMG_001_ed.jpg") == ("img_001", None)
    assert normalize_stem("photo_retouch.jpg") == ("photo", None)
    assert normalize_stem("photo_보정본.jpg") == ("photo", None)


def test_color_invariant_matching_and_reference_only(tmp_path: Path) -> None:
    raw_dir = tmp_path / "촬영사진모음"
    edited_dir = tmp_path / "보정후"
    raw_dir.mkdir()
    edited_dir.mkdir()

    # 6 originals (indices 0,1,2,3 have edits; 6,7 are extra unedited originals)
    raw_specs = [
        (0, "DSC01001.jpg", "2026:12:01 10:00:01"),
        (1, "DSC01002.jpg", "2026:12:01 10:05:00"),
        (2, "DSC01003.jpg", "2026:12:01 10:10:00"),
        (3, "DSC01004.jpg", "2026:12:01 10:15:00"),
        (6, "DSC01005.jpg", "2026:12:01 10:20:00"),
        (7, "DSC01006.jpg", "2026:12:01 10:25:00"),
    ]
    for scene_idx, name, dt in raw_specs:
        _save_with_exif(_make_scene(scene_idx), raw_dir / name, dt)

    # 1) Renamed + heavily warm-graded + EXIF stripped edit of scene 0
    _apply_heavy_grade(_make_scene(0), (1.28, 1.02, 0.72), gain=1.18).save(
        edited_dir / "portfolio_warm_sns.jpg", format="JPEG", quality=90
    )
    # 2) Renamed + B&W edit of scene 1
    _make_scene(1).convert("L").convert("RGB").save(
        edited_dir / "monochrome_pick.png", format="PNG"
    )
    # 3) Mildly center-cropped (80%) + cool-graded edit of scene 2
    s2 = _make_scene(2)
    w, h = s2.size
    crop_box = (int(w * 0.1), int(h * 0.1), int(w * 0.9), int(h * 0.9))
    _apply_heavy_grade(s2.crop(crop_box).resize((w, h), Image.Resampling.BICUBIC), (0.82, 1.0, 1.25), gain=1.08).save(
        edited_dir / "cropped_portrait_final.webp", format="WEBP", quality=90
    )
    # 4) Same EXIF + _edit suffix of scene 3
    _save_with_exif(
        _apply_heavy_grade(_make_scene(3), (1.12, 1.05, 0.9), gain=0.95),
        edited_dir / "DSC01004_edit.jpg",
        "2026:12:01 10:15:01",
    )
    # 5) Two unrelated reference_only photos (even give one a misleading stem/EXIF!)
    _save_with_exif(_make_scene(4), edited_dir / "pinterest_ref_01.jpg", "2026:12:01 10:20:00")
    _make_scene(5).save(edited_dir / "DSC01006_edit.jpg", format="JPEG", quality=90)

    ds = match_folders(raw_dir, edited_dir, dataset_name="synthetic_test", full_visual_scan=True)
    items_by_name = {it["edited"]["filename"]: it for it in ds["items"]}

    expected_pairs = {
        "portfolio_warm_sns.jpg": "DSC01001.jpg",
        "monochrome_pick.png": "DSC01002.jpg",
        "cropped_portrait_final.webp": "DSC01003.jpg",
        "DSC01004_edit.jpg": "DSC01004.jpg",
    }
    matched_raws = set()
    for edit_name, expected_raw in expected_pairs.items():
        it = items_by_name[edit_name]
        assert it["matched_raw_filename"] == expected_raw, (
            f"{edit_name} expected {expected_raw}, got {it['matched_raw_filename']} (scores={it['scores']})"
        )
        assert it["auto_status"] in ("auto_matched", "needs_review")
        assert it["matched_raw_id"] not in matched_raws
        matched_raws.add(it["matched_raw_id"])

    # Unrelated photos (including misleading filename/EXIF!) must become reference_only
    for ref_name in ("pinterest_ref_01.jpg", "DSC01006_edit.jpg"):
        it = items_by_name[ref_name]
        assert it["auto_status"] == "reference_only", f"{ref_name} got {it['auto_status']} ({it['scores']})"
        assert it["review_status"] == "reference_only"
        assert it["matched_raw_id"] is None

    # Store save / load / bulk confirm / reassign roundtrip
    store = DatasetStore(base_dir=tmp_path / "datasets")
    saved_path = store.save(ds)
    assert saved_path.is_file()

    loaded = store.load("synthetic_test")
    assert loaded["summary"]["raw_count"] == 6
    assert loaded["summary"]["edited_count"] == 6
    assert loaded["summary"]["reference_only"] == 2

    changed, summary = store.bulk_confirm("synthetic_test", min_confidence=0.76)
    assert changed == loaded["summary"]["auto_matched"]
    assert summary["confirmed"] == changed


def test_fast_filename_first_skips_unrelated_raws(tmp_path: Path, monkeypatch) -> None:
    from aperture_style_lab.dataset import matcher as matcher_mod

    raw_dir = tmp_path / "raw"
    edited_dir = tmp_path / "edited"
    raw_dir.mkdir()
    edited_dir.mkdir()

    # Matching raw files
    _make_scene(0).save(raw_dir / "DSC05841.jpg", format="JPEG", quality=92)
    _make_scene(1).save(raw_dir / "IMG_1234.jpg", format="JPEG", quality=92)
    # Misleading filename raw (visually different)
    _make_scene(6).save(raw_dir / "DSC05842.jpg", format="JPEG", quality=92)
    # Unrelated raw files that must NEVER be opened in fast mode
    unrelated_names = [f"UNREL_{i:04d}.jpg" for i in range(1, 21)]
    for name in unrelated_names:
        _make_scene(7).save(raw_dir / name, format="JPEG", quality=85)

    # Edits
    _apply_heavy_grade(_make_scene(0), (1.18, 1.0, 0.82)).save(edited_dir / "DSC05841_edit.jpg", quality=92)
    _apply_heavy_grade(_make_scene(1), (0.9, 1.05, 1.15)).save(edited_dir / "IMG_1234-2.jpg", quality=92)
    # Misleading filename (visually unrelated scene 4) -> must become reference_only
    _make_scene(4).save(edited_dir / "DSC05842_retouch.jpg", quality=92)
    # Completely renamed photo of scene 0 -> becomes reference_only in fast mode
    _make_scene(5).save(edited_dir / "completely_renamed.jpg", quality=92)

    opened_paths: list[str] = []
    real_loader = matcher_mod.load_image_safe

    def _spy_loader(path, *args, **kwargs):
        opened_paths.append(Path(path).name)
        return real_loader(path, *args, **kwargs)

    monkeypatch.setattr(matcher_mod, "load_image_safe", _spy_loader)

    events: list[dict] = []
    ds = match_folders(raw_dir, edited_dir, dataset_name="fast_test", progress_cb=events.append)

    for unrel in unrelated_names:
        assert unrel not in opened_paths, f"Unrelated raw file should not be opened: {unrel}"

    assert ds["scan_stats"]["mode"] == "filename_first"
    assert ds["scan_stats"]["raw_discovered"] == 23
    assert ds["scan_stats"]["raw_loaded"] == 3
    assert ds["scan_stats"]["raw_skipped"] == 20
    assert any(ev["stage"] == "indexing" for ev in events)
    assert any(ev["stage"] == "loading_edited" for ev in events)
    assert any(ev["stage"] == "loading_raw" for ev in events)
    assert any(ev["stage"] == "matching" for ev in events)

    by_name = {it["edited"]["filename"]: it for it in ds["items"]}
    assert by_name["DSC05841_edit.jpg"]["matched_raw_filename"] == "DSC05841.jpg"
    assert by_name["IMG_1234-2.jpg"]["matched_raw_filename"] == "IMG_1234.jpg"
    assert by_name["DSC05842_retouch.jpg"]["auto_status"] == "reference_only"
    assert by_name["completely_renamed.jpg"]["auto_status"] == "reference_only"


def test_nested_edited_dir_auto_excluded(tmp_path: Path) -> None:
    raw_dir = tmp_path / "촬영사진모음"
    edited_dir = raw_dir / "보정후"
    raw_dir.mkdir()
    edited_dir.mkdir()

    _make_scene(0).save(raw_dir / "DSC01001.jpg", quality=92)
    _apply_heavy_grade(_make_scene(0), (1.15, 1.0, 0.85)).save(edited_dir / "DSC01001_edit.jpg", quality=92)

    ds = match_folders(raw_dir, edited_dir, dataset_name="nested_test")
    assert ds["scan_stats"]["excluded_nested_edited"] is True
    assert ds["scan_stats"]["raw_discovered"] == 1
    assert ds["scan_stats"]["edited_discovered"] == 1
    assert ds["items"][0]["matched_raw_filename"] == "DSC01001.jpg"


def test_scan_cancellation(tmp_path: Path) -> None:
    import threading
    import pytest

    raw_dir = tmp_path / "raw"
    edited_dir = tmp_path / "edited"
    raw_dir.mkdir()
    edited_dir.mkdir()
    _make_scene(0).save(raw_dir / "DSC01001.jpg", quality=92)
    _make_scene(0).save(edited_dir / "DSC01001_edit.jpg", quality=92)

    ev = threading.Event()
    ev.set()
    with pytest.raises(ScanCancelledError):
        match_folders(raw_dir, edited_dir, dataset_name="cancel_test", cancel_event=ev)
