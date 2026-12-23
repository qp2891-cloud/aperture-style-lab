"""Tests for Step 1 color-invariant auto-matcher and DatasetStore."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from aperture_style_lab.dataset.matcher import match_folders, normalize_stem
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

    ds = match_folders(raw_dir, edited_dir, dataset_name="synthetic_test")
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
