"""Regression tests for Step 4 (Track 2-A/2-B) web UI handlers and button interactions."""

from __future__ import annotations

import re
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from PIL import Image, ImageDraw

from aperture_style_lab.dataset.matcher import match_folders
from aperture_style_lab.dataset.store import DatasetStore
from aperture_style_lab.web.app import STATIC_DIR, create_app


def _make_sample_image(path: Path, bg: tuple[int, int, int], accent: tuple[int, int, int]) -> None:
    img = Image.new("RGB", (260, 260), bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 240, 240], outline=accent, width=6)
    draw.ellipse([70, 50, 190, 190], fill=accent)
    draw.ellipse([105, 100, 120, 115], fill=(25, 25, 30))
    draw.ellipse([140, 100, 155, 115], fill=(25, 25, 30))
    img.save(path, format="JPEG", quality=92)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_index_html_has_no_undefined_api_calls() -> None:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    # Ensure apiJson helper exists and zero bare api(...) calls remain anywhere in index.html
    assert "async function apiJson(" in html
    bare_api_calls = re.findall(r"(?<![A-Za-z0-9_$.])api\s*\(", html)
    assert bare_api_calls == [], f"Found undefined bare api(...) calls in index.html: {bare_api_calls}"
    # Verify key Step 4 endpoints are called via apiJson
    for endpoint in (
        "/hd/policy/status",
        "/hd/policy/train",
        "/hd/policy/feedback",
        "/hd/policy/ab/sample",
        "/hd/policy/tune-dpo",
        "/hd/pixel/gt-pool",
        "/hd/pixel/preview",
        "/hd/pixel/status",
        "/hd/pixel/train",
        "/api/hd/exports",
    ):
        assert endpoint in html


def test_step4_track2a_and_2b_buttons_playwright_e2e(tmp_path: Path) -> None:
    pw_mod = pytest.importorskip("playwright.sync_api")

    ws = tmp_path / "workspace"
    exports = tmp_path / "exports"
    raw_dir = tmp_path / "raw"
    edited_dir = tmp_path / "edited"
    raw_dir.mkdir()
    edited_dir.mkdir()

    _make_sample_image(raw_dir / "IMG_1001.jpg", (40, 44, 52), (195, 155, 130))
    _make_sample_image(edited_dir / "IMG_1001_edit.jpg", (48, 50, 56), (210, 165, 135))
    _make_sample_image(raw_dir / "IMG_1002.jpg", (34, 48, 44), (188, 150, 128))
    _make_sample_image(edited_dir / "IMG_1002_edit.jpg", (42, 54, 50), (205, 160, 132))

    store = DatasetStore(base_dir=ws / "datasets")
    ds = match_folders(raw_dir=raw_dir, edited_dir=edited_dir, dataset_name="step4_ui_ds", profile="core13")
    store.save(ds)
    store.bulk_confirm("step4_ui_ds", min_confidence=0.45)

    app = create_app(workspace_dir=ws, exports_dir=exports, pin="")
    port = _find_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    for _ in range(60):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.08)

    chrome_exe = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    launch_kwargs: dict[str, object] = {"headless": True}
    if chrome_exe.is_file():
        launch_kwargs["executable_path"] = str(chrome_exe)

    console_errors: list[str] = []
    page_errors: list[str] = []

    try:
        with pw_mod.sync_playwright() as p:
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": 1360, "height": 900})
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded")

            # Load dataset in Step 1, then open Step 4
            page.wait_for_function(
                "Array.from(document.getElementById('savedSelect').options).some(o => o.value === 'step4_ui_ds')",
                timeout=10000,
            )
            page.select_option("#savedSelect", "step4_ui_ds")
            page.wait_for_function("document.getElementById('dsNameIn').value === 'step4_ui_ds'", timeout=5000)

            page.click("#tabStep4")
            page.wait_for_function(
                "document.getElementById('hdDsBadge').textContent.includes('step4_ui_ds')",
                timeout=5000,
            )
            page.wait_for_function(
                "document.getElementById('hdBackendBadge').textContent.includes('Perceptual:')",
                timeout=5000,
            )

            # --- Track 2-A: Policy Train & ONNX Export button ---
            page.fill("#hdPolicyNameIn", "ui_hd_pol")
            page.fill("#hdPolicyEpochsIn", "12")
            page.click("#hdPolicyTrainBtn")

            page.wait_for_function(
                "document.getElementById('hdPolicyJobBadge').textContent.includes('completed')",
                timeout=30000,
            )
            page.wait_for_function(
                "document.getElementById('hdPolicyMetricsBox').textContent.includes('ONNX')",
                timeout=10000,
            )

            # --- Track 2-A: A/B Sample + Vote + HD DPO Tune ---
            page.click("#hdAbSampleBtn")
            page.wait_for_selector("#hdVoteBBtn", timeout=15000)
            page.wait_for_function(
                "document.querySelectorAll('#hdAbStageBox img').length === 2 && "
                "Array.from(document.querySelectorAll('#hdAbStageBox img')).every(im => im.complete && im.naturalWidth > 0)",
                timeout=15000,
            )
            page.click("#hdVoteBBtn")
            page.wait_for_function(
                "document.getElementById('hdFbBadge').textContent.includes('피드백 1건')",
                timeout=10000,
            )

            page.click("#hdDpoTuneBtn")
            page.wait_for_function(
                "document.getElementById('hdDpoResultBox').textContent.includes('HD DPO #1 완료')",
                timeout=20000,
            )

            # --- Track 2-B: GT Pool + 3-Split Preview + Pixel Fine-Tune + Exports ---
            page.click("#subTabHd2B")
            page.wait_for_function(
                "document.getElementById('hdGtPoolBadge').textContent.includes('GT 선별')",
                timeout=10000,
            )

            page.select_option("#hdPixelArchIn", "span_lite_2x")
            page.select_option("#hdPixelPresetIn", "light")
            page.fill("#hdPixelNameIn", "ui_hd_span2x")
            page.fill("#hdPixelStepsIn", "2")
            page.fill("#hdPixelPatchIn", "64")

            page.click("#hdPixelPreviewBtn")
            page.wait_for_function(
                "document.querySelectorAll('#hdPixelPreviewBox img').length === 3",
                timeout=20000,
            )

            page.click("#hdPixelTrainBtn")
            page.wait_for_function(
                "document.getElementById('hdPixelJobBadge').textContent.includes('completed')",
                timeout=60000,
            )
            page.wait_for_function(
                "document.getElementById('hdVerifyCard').textContent.includes('G4 Hann')",
                timeout=15000,
            )

            page.click("#hdRefreshExportsBtn")
            page.wait_for_function(
                "document.getElementById('hdExportsListBox').textContent.includes('ui_hd_pol') && "
                "document.getElementById('hdExportsListBox').textContent.includes('ui_hd_span2x')",
                timeout=10000,
            )

            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)

    real_console_errors = [e for e in console_errors if "favicon" not in e.lower() and "404" not in e]
    assert real_console_errors == [], f"Console errors: {real_console_errors}"
    assert page_errors == [], f"Page errors: {page_errors}"


def test_large_9420_raw_dataset_dropdown_cap_no_freeze(tmp_path: Path) -> None:
    """Loading a 9,420-raw-photo dataset must cap dropdown DOM options at 200 and never freeze the browser."""
    pw_mod = pytest.importorskip("playwright.sync_api")

    ws = tmp_path / "workspace"
    exports = tmp_path / "exports"
    raw_dir = tmp_path / "raw"
    edited_dir = tmp_path / "edited"
    raw_dir.mkdir()
    edited_dir.mkdir()

    sample_raw = raw_dir / "IMG_0000.jpg"
    sample_ed = edited_dir / "IMG_0000_edit.jpg"
    _make_sample_image(sample_raw, (40, 44, 52), (195, 155, 130))
    _make_sample_image(sample_ed, (48, 50, 56), (210, 165, 135))

    # Build a realistic 9,420-raw x 40-edited dataset (including >250 non-skipped loaded raws to stress the hard cap)
    raw_files = [
        {
            "id": f"raw_{i:05d}",
            "path": str(sample_raw),
            "filename": f"DSC{i:05d}.ARW",
            "loader_used": "rawpy" if i < 400 else "skipped_fast_scan",
        }
        for i in range(9420)
    ]
    items = [
        {
            "id": f"item_{j:03d}",
            "edited": {"path": str(sample_ed), "filename": f"DSC{j:05d}_edit.jpg"},
            "auto_status": "auto_matched",
            "review_status": "pending",
            "matched_raw_id": f"raw_{9000 + j:05d}",
            "matched_raw_filename": f"DSC{9000 + j:05d}.ARW",
            "matched_raw_path": str(sample_raw),
            "scores": {
                "confidence": 0.91,
                "visual_sim": 0.92,
                "phash_sim": 0.90,
                "edge_sim": 0.88,
                "exif_sim": 1.0,
                "stem_sim": 1.0,
            },
            "top_candidates": [
                {"raw_id": f"raw_{9000 + j:05d}", "filename": f"DSC{9000 + j:05d}.ARW", "scores": {"confidence": 0.91}},
                {"raw_id": f"raw_{j:05d}", "filename": f"DSC{j:05d}.ARW", "scores": {"confidence": 0.52}},
            ],
        }
        for j in range(40)
    ]
    ds_payload = {
        "name": "huge_9420_ds",
        "profile": "full40",
        "raw_dir": str(raw_dir),
        "edited_dir": str(edited_dir),
        "raw_files": raw_files,
        "items": items,
        "warnings": [],
        "scan_stats": {"mode": "filename_first", "raw_discovered": 9420, "raw_loaded": 400, "raw_skipped": 9020},
        "summary": {
            "raw_count": 9420,
            "edited_count": 40,
            "auto_matched": 40,
            "needs_review": 0,
            "confirmed": 0,
            "reference_only": 0,
            "rejected": 0,
        },
    }
    store = DatasetStore(base_dir=ws / "datasets")
    store.save(ds_payload)

    app = create_app(workspace_dir=ws, exports_dir=exports, pin="")
    port = _find_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    for _ in range(60):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.08)

    chrome_exe = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    launch_kwargs: dict[str, object] = {"headless": True}
    if chrome_exe.is_file():
        launch_kwargs["executable_path"] = str(chrome_exe)

    page_errors: list[str] = []
    try:
        with pw_mod.sync_playwright() as p:
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": 1360, "height": 900})
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded")
            page.wait_for_function(
                "Array.from(document.getElementById('savedSelect').options).some(o => o.value === 'huge_9420_ds')",
                timeout=10000,
            )

            t0 = time.perf_counter()
            page.select_option("#savedSelect", "huge_9420_ds")
            page.wait_for_function(
                "document.querySelectorAll('#gridContainer .pair-card').length === 40",
                timeout=10000,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert elapsed_ms < 4000.0, f"Loading 9,420-raw dataset took too long: {elapsed_ms:.1f}ms"

            stats = page.evaluate(
                """() => {
                    const selects = Array.from(document.querySelectorAll('#gridContainer select[data-action="reassign"]'));
                    let maxTotalOpts = 0;
                    let maxOtherOpts = 0;
                    let omittedShown = 0;
                    let matchedSelected = 0;
                    for (const sel of selects) {
                        maxTotalOpts = Math.max(maxTotalOpts, sel.options.length);
                        const grp = sel.querySelector('optgroup[label="후보/일부 원본"]');
                        if (grp) {
                            const enabled = Array.from(grp.children).filter(o => !o.disabled).length;
                            maxOtherOpts = Math.max(maxOtherOpts, enabled);
                            if (Array.from(grp.children).some(o => o.disabled && o.textContent.includes('생략'))) {
                                omittedShown += 1;
                            }
                        }
                        if (sel.value && sel.value.startsWith('raw_090')) matchedSelected += 1;
                    }
                    return { count: selects.length, maxTotalOpts, maxOtherOpts, omittedShown, matchedSelected };
                }"""
            )
            assert stats["count"] == 40
            assert stats["maxOtherOpts"] <= 200, f"Dropdown exceeded 200 cap: {stats}"
            assert stats["maxTotalOpts"] <= 206, f"Total option DOM nodes too high: {stats}"
            assert stats["omittedShown"] == 40
            assert stats["matchedSelected"] == 40

            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)

    assert page_errors == [], f"Page errors: {page_errors}"


def test_step3_and_step4_synced_zoom_1440px_resolution(tmp_path: Path) -> None:
    """Verify PC Step 3 & Step 4 A/B stages render >=1440px and keep A/B synced on buttons, wheel, and drag."""
    pw_mod = pytest.importorskip("playwright.sync_api")

    from aperture_style_lab.hd.policy_train import train_hd_policy_model
    from aperture_style_lab.renderer.inverse_fit import fit_dataset
    from aperture_style_lab.training.train import train_style_model

    ws = tmp_path / "workspace"
    exports = tmp_path / "exports"
    raw_dir = tmp_path / "raw"
    edited_dir = tmp_path / "edited"
    raw_dir.mkdir()
    edited_dir.mkdir()

    # Use 1600x1200 high-res portrait source so 1440px rendering produces exact 1440px width
    def _make_hi_res(path: Path, bg: tuple[int, int, int], skin: tuple[int, int, int]) -> None:
        img = Image.new("RGB", (1600, 1200), bg)
        draw = ImageDraw.Draw(img)
        draw.ellipse([540, 180, 1060, 820], fill=skin)
        draw.ellipse([660, 410, 725, 465], fill=(30, 26, 24))
        draw.ellipse([875, 410, 940, 465], fill=(30, 26, 24))
        draw.arc([710, 580, 890, 700], start=10, end=170, fill=(165, 85, 80), width=10)
        img.save(path, format="JPEG", quality=92)

    _make_hi_res(raw_dir / "IMG_HD01.jpg", (36, 42, 52), (195, 155, 130))
    _make_hi_res(edited_dir / "IMG_HD01_edit.jpg", (48, 50, 56), (212, 166, 135))

    store = DatasetStore(base_dir=ws / "datasets")
    ds = match_folders(raw_dir=raw_dir, edited_dir=edited_dir, dataset_name="zoom_ds", profile="core13")
    store.save(ds)
    store.bulk_confirm("zoom_ds", min_confidence=0.45)

    fit_dataset(store, "zoom_ds", profile="core13", steps=14, resolution=96, prior_weight=0.02, device="cpu")
    train_style_model(
        store,
        "zoom_ds",
        "zoom_style",
        profile="core13",
        epochs=12,
        e2e_epochs=1,
        e2e_resolution=64,
        device="cpu",
        exports_dir=exports,
    )
    train_hd_policy_model(
        store,
        "zoom_ds",
        "zoom_hd",
        profile="hd_core9",
        epochs=12,
        device="cpu",
        exports_dir=exports,
    )

    app = create_app(workspace_dir=ws, exports_dir=exports, pin="")
    port = _find_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    for _ in range(60):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.08)

    chrome_exe = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    launch_kwargs: dict[str, object] = {"headless": True}
    if chrome_exe.is_file():
        launch_kwargs["executable_path"] = str(chrome_exe)

    page_errors: list[str] = []

    def _verify_synced_stage(page, stage_id: str, prefix: str, img_ids: list[str]) -> None:
        # Check generous container height and >=1440px rendered resolution
        dims = page.evaluate(
            """([stageId, ids]) => {
                const vps = Array.from(document.querySelectorAll(`#${stageId} [data-sync-viewport]`));
                const imgs = ids.map(id => document.getElementById(id));
                return {
                    minHeight: Math.min(...vps.map(v => v.getBoundingClientRect().height)),
                    widths: imgs.map(im => im.naturalWidth),
                };
            }""",
            [stage_id, img_ids],
        )
        assert dims["minHeight"] >= 420, f"{stage_id} viewport height too small: {dims}"
        assert all(w >= 1440 for w in dims["widths"]), f"{stage_id} images not >=1440px: {dims}"

        # 2× and 4× preset buttons keep all synced images identical
        page.click(f"#{prefix}Zoom2Btn")
        st2 = page.evaluate(
            """([stageId, ids]) => ({
                zoom: document.getElementById(stageId).dataset.zoom,
                transforms: ids.map(id => document.getElementById(id).style.transform),
            })""",
            [stage_id, img_ids],
        )
        assert st2["zoom"] == "2.00"
        assert len(set(st2["transforms"])) == 1 and "scale(2)" in st2["transforms"][0]

        page.click(f"#{prefix}Zoom4Btn")
        st4 = page.evaluate(
            """([stageId, ids]) => ({
                zoom: document.getElementById(stageId).dataset.zoom,
                transforms: ids.map(id => document.getElementById(id).style.transform),
            })""",
            [stage_id, img_ids],
        )
        assert st4["zoom"] == "4.00"
        assert len(set(st4["transforms"])) == 1 and "scale(4)" in st4["transforms"][0]

        # Wheel zoom on viewport A syncs all viewports
        vp_a = page.locator(f"#{stage_id} [data-sync-viewport='a']")
        box = vp_a.bounding_box()
        assert box is not None
        cx = box["x"] + box["width"] * 0.6
        cy = box["y"] + box["height"] * 0.4
        vp_a.dispatch_event("wheel", {"deltaY": -120, "clientX": cx, "clientY": cy})
        st_wheel = page.evaluate(
            """([stageId, ids]) => ({
                zoom: Number(document.getElementById(stageId).dataset.zoom),
                transforms: ids.map(id => document.getElementById(id).style.transform),
            })""",
            [stage_id, img_ids],
        )
        assert st_wheel["zoom"] > 4.0
        assert len(set(st_wheel["transforms"])) == 1

        # Drag pan on viewport A syncs exact coordinates across all viewports
        before_pan = page.evaluate(
            f"() => [Number(document.getElementById('{stage_id}').dataset.panX), Number(document.getElementById('{stage_id}').dataset.panY)]"
        )
        vp_a.dispatch_event("pointerdown", {"button": 0, "clientX": cx, "clientY": cy, "pointerId": 9})
        vp_a.dispatch_event("pointermove", {"button": 0, "clientX": cx + 60, "clientY": cy - 45, "pointerId": 9})
        vp_a.dispatch_event("pointerup", {"button": 0, "clientX": cx + 60, "clientY": cy - 45, "pointerId": 9})
        after_pan = page.evaluate(
            """([stageId, ids]) => ({
                panX: Number(document.getElementById(stageId).dataset.panX),
                panY: Number(document.getElementById(stageId).dataset.panY),
                transforms: ids.map(id => document.getElementById(id).style.transform),
            })""",
            [stage_id, img_ids],
        )
        assert after_pan["panX"] != before_pan[0] or after_pan["panY"] != before_pan[1]
        assert len(set(after_pan["transforms"])) == 1

        # Reset button returns cleanly to 1× (0, 0)
        page.click(f"#{prefix}ZoomResetBtn")
        st_rst = page.evaluate(
            """([stageId, ids]) => ({
                zoom: document.getElementById(stageId).dataset.zoom,
                panX: document.getElementById(stageId).dataset.panX,
                panY: document.getElementById(stageId).dataset.panY,
                transforms: ids.map(id => document.getElementById(id).style.transform),
            })""",
            [stage_id, img_ids],
        )
        assert st_rst["zoom"] == "1.00" and st_rst["panX"] == "0.0" and st_rst["panY"] == "0.0"
        assert len(set(st_rst["transforms"])) == 1

    try:
        with pw_mod.sync_playwright() as p:
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": 1440, "height": 960})
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded")
            page.wait_for_function(
                "Array.from(document.getElementById('savedSelect').options).some(o => o.value === 'zoom_ds')",
                timeout=10000,
            )
            page.select_option("#savedSelect", "zoom_ds")
            page.wait_for_function("document.getElementById('dsNameIn').value === 'zoom_ds'", timeout=5000)

            # 1) Step 3 A/B Synced Zoom & Pan (Orig + A + B at 1440px)
            page.click("#tabStep3")
            page.fill("#styleNameIn", "zoom_style")
            page.select_option("#trainProfileIn", "core13")
            page.click("#abSampleBtn")
            page.wait_for_selector("#abSyncStage", timeout=20000)
            page.wait_for_function(
                "['abOrigImg','abImgA','abImgB'].every(id => { const el = document.getElementById(id); return el && el.complete && el.naturalWidth >= 1440; })",
                timeout=20000,
            )
            _verify_synced_stage(page, "abSyncStage", "ab", ["abOrigImg", "abImgA", "abImgB"])

            # 2) Step 4 HD A/B Synced Zoom & Pan (A + B at 1440px)
            page.click("#tabStep4")
            page.fill("#hdPolicyNameIn", "zoom_hd")
            page.select_option("#hdPolicyProfileIn", "hd_core9")
            page.click("#hdAbSampleBtn")
            page.wait_for_selector("#hdAbSyncStage", timeout=20000)
            page.wait_for_function(
                "['hdAbImgA','hdAbImgB'].every(id => { const el = document.getElementById(id); return el && el.complete && el.naturalWidth >= 1440; })",
                timeout=20000,
            )
            _verify_synced_stage(page, "hdAbSyncStage", "hdAb", ["hdAbImgA", "hdAbImgB"])

            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)

    assert page_errors == [], f"Page errors: {page_errors}"
