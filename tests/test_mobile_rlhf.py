"""Comprehensive tests for Mobile RLHF (/mobile), PIN auth, terminal QR, and Auto-DPO promotion/rollback."""

from __future__ import annotations

import hashlib
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import uvicorn
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from aperture_style_lab.dataset.matcher import match_folders
from aperture_style_lab.dataset.store import DatasetStore
from aperture_style_lab.hd.policy_train import (
    hd_policy_checkpoint_path,
    load_hd_feedback,
    train_hd_policy_model,
)
from aperture_style_lab.renderer.inverse_fit import fit_dataset
from aperture_style_lab.training.preference import load_feedback
from aperture_style_lab.training.train import model_checkpoint_path, train_style_model
from aperture_style_lab.web.app import create_app
from aperture_style_lab.web.auth import (
    SESSION_COOKIE_NAME,
    load_dotenv_into_dict,
    resolve_pin_config,
    validate_pin_format,
)
from aperture_style_lab.web.qr_terminal import (
    encode_qr_matrix,
    format_mobile_startup_banner,
    render_qr_terminal,
)


def _make_portrait_sample(path: Path, bg: tuple[int, int, int], skin: tuple[int, int, int], accent: tuple[int, int, int]) -> None:
    img = Image.new("RGB", (280, 340), bg)
    draw = ImageDraw.Draw(img)
    # Background gradient-like bands
    draw.rectangle([0, 0, 280, 110], fill=(max(0, bg[0] - 12), max(0, bg[1] - 8), min(255, bg[2] + 10)))
    # Shoulders
    draw.ellipse([45, 220, 235, 360], fill=accent)
    # Face oval + eyes + lips for realistic portrait proxy
    draw.ellipse([88, 72, 192, 206], fill=skin)
    draw.ellipse([112, 122, 126, 134], fill=(35, 30, 28))
    draw.ellipse([154, 122, 168, 134], fill=(35, 30, 28))
    draw.arc([120, 154, 160, 178], start=10, end=170, fill=(165, 85, 80), width=3)
    img.save(path, format="JPEG", quality=92)


def _setup_trained_workspace(tmp_path: Path) -> tuple[Path, Path, str]:
    """Create a mini dataset with 4 confirmed pairs and trained style + HD policy models."""
    ws = tmp_path / "workspace"
    exports = tmp_path / "exports"
    raw_dir = tmp_path / "raw"
    edited_dir = tmp_path / "edited"
    raw_dir.mkdir()
    edited_dir.mkdir()

    palettes = [
        ((38, 44, 56), (195, 155, 132), (70, 95, 130)),
        ((48, 42, 46), (204, 162, 138), (110, 75, 85)),
        ((32, 48, 52), (188, 148, 126), (60, 115, 100)),
        ((44, 46, 38), (198, 158, 134), (95, 90, 65)),
    ]
    for idx, (bg, skin, acc) in enumerate(palettes, start=1):
        _make_portrait_sample(raw_dir / f"IMG_000{idx}.jpg", bg, skin, acc)
        warm_bg = (min(255, bg[0] + 14), min(255, bg[1] + 10), max(0, bg[2] - 4))
        warm_skin = (min(255, skin[0] + 16), min(255, skin[1] + 10), max(0, skin[2] - 4))
        _make_portrait_sample(edited_dir / f"IMG_000{idx}_edit.jpg", warm_bg, warm_skin, acc)

    store = DatasetStore(base_dir=ws / "datasets")
    ds = match_folders(raw_dir=raw_dir, edited_dir=edited_dir, dataset_name="mob_ds", profile="core13")
    store.save(ds)
    store.bulk_confirm("mob_ds", min_confidence=0.45)

    fit_dataset(store, "mob_ds", profile="core13", steps=18, resolution=96, prior_weight=0.02, device="cpu")
    train_style_model(
        store,
        "mob_ds",
        "mob_style",
        profile="core13",
        epochs=18,
        e2e_epochs=1,
        e2e_resolution=64,
        device="cpu",
        exports_dir=exports,
    )
    train_hd_policy_model(
        store,
        "mob_ds",
        "mob_hd",
        profile="hd_core9",
        epochs=16,
        device="cpu",
        exports_dir=exports,
    )
    return ws, exports, "mob_ds"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_qr_terminal_encoder_and_banner() -> None:
    for url in ("http://192.168.0.42:8765/mobile", "https://demo-tunnel-abc123.trycloudflare.com/mobile"):
        mat = encode_qr_matrix(url)
        n = len(mat)
        assert n in (21, 25, 29, 33, 37, 41)
        assert all(len(row) == n for row in mat)
        ver = (n - 17) // 4
        # Finder pattern cores (3x3 dark) at TL, TR, BL
        for tr, tc in ((0, 0), (0, n - 7), (n - 7, 0)):
            for dr in range(2, 5):
                for dc in range(2, 5):
                    assert mat[tr + dr][tc + dc] is True
            assert mat[tr][tc] is True
            assert mat[tr + 1][tc + 1] is False
        # Timing patterns
        for i in range(8, n - 8):
            assert mat[6][i] is (i % 2 == 0)
            assert mat[i][6] is (i % 2 == 0)
        # Fixed dark module
        assert mat[4 * ver + 9][8] is True

    qr_art = render_qr_terminal("http://192.168.1.10:8765/mobile")
    lines = qr_art.splitlines()
    assert len(lines) >= 12
    assert len({len(line) for line in lines}) == 1
    assert any(ch in qr_art for ch in ("█", "▀", "▄"))

    banner = format_mobile_startup_banner(host="0.0.0.0", port=8765, pin_enabled=True, lan_ip="192.168.1.10")
    assert "http://192.168.1.10:8765/mobile" in banner
    assert "PIN" in banner


def test_pin_auth_dotenv_httponly_cookie_and_rate_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Format validation
    assert validate_pin_format("2468") == "2468"
    assert validate_pin_format("135790") == "135790"
    for bad in ("123", "1234567", "abcd", "12a4"):
        with pytest.raises(ValueError):
            validate_pin_format(bad)

    # .env loading
    env_file = tmp_path / ".env"
    env_file.write_text('# comment\nAPERTURE_MOBILE_PIN="4829"\nAPERTURE_PIN_BYPASS_LOCAL=true\n', encoding="utf-8")
    parsed = load_dotenv_into_dict(env_file)
    assert parsed["APERTURE_MOBILE_PIN"] == "4829"
    monkeypatch.delenv("APERTURE_MOBILE_PIN", raising=False)
    monkeypatch.delenv("APERTURE_PIN", raising=False)
    monkeypatch.delenv("APERTURE_PIN_BYPASS_LOCAL", raising=False)
    monkeypatch.delenv("APERTURE_PIN_REQUIRE_LOCAL", raising=False)
    eff_pin, eff_bypass = resolve_pin_config(tmp_path)
    assert eff_pin == "4829"
    assert eff_bypass is True

    # App with PIN + local bypass
    app = create_app(workspace_dir=tmp_path / "ws", exports_dir=tmp_path / "exp", pin="2468", pin_bypass_local=True)
    client = TestClient(app)

    # Local direct request bypasses PIN
    r_local_status = client.get("/api/auth/status")
    assert r_local_status.status_code == 200
    assert r_local_status.json()["local_bypass"] is True
    assert r_local_status.json()["authenticated"] is True
    assert client.get("/api/system/info").status_code == 200

    # Remote LAN or Cloudflare Tunnel request MUST require PIN
    remote_headers = {"X-Forwarded-For": "192.168.0.77"}
    cf_headers = {"CF-Connecting-IP": "203.0.113.55"}

    assert client.get("/mobile", headers=remote_headers).status_code == 200
    r_denied = client.get("/api/mobile/context", headers=remote_headers)
    assert r_denied.status_code == 401
    assert r_denied.json()["auth_required"] is True
    assert client.get("/api/datasets", headers=cf_headers).status_code == 401

    # Wrong PIN fails with 401
    r_bad = client.post("/api/auth/login", json={"pin": "0000"}, headers=remote_headers)
    assert r_bad.status_code == 401

    # Correct PIN sets HttpOnly cookie and unlocks remote API
    r_ok = client.post("/api/auth/login", json={"pin": "2468"}, headers=remote_headers)
    assert r_ok.status_code == 200
    set_cookie = r_ok.headers.get("set-cookie", "")
    assert SESSION_COOKIE_NAME in set_cookie
    assert "httponly" in set_cookie.lower()
    assert "samesite=lax" in set_cookie.lower()

    assert client.get("/api/mobile/context", headers=remote_headers).status_code == 200

    # Logout invalidates session
    assert client.post("/api/auth/logout", headers=remote_headers).status_code == 200
    assert client.get("/api/mobile/context", headers=remote_headers).status_code == 401

    # Rate limit after 10 failures from same IP -> 429
    brute_headers = {"X-Forwarded-For": "198.51.100.9"}
    for _ in range(10):
        assert client.post("/api/auth/login", json={"pin": "9999"}, headers=brute_headers).status_code == 401
    assert client.post("/api/auth/login", json={"pin": "2468"}, headers=brute_headers).status_code == 429


def test_auto_dpo_trigger_promotion_and_rollback_both_tracks(tmp_path: Path) -> None:
    ws, exports, ds_name = _setup_trained_workspace(tmp_path)
    app = create_app(
        workspace_dir=ws,
        exports_dir=exports,
        pin="",
        auto_dpo_default_threshold=3,
        auto_dpo_device="cpu",
        auto_dpo_steps=30,
    )
    client = TestClient(app)
    store = DatasetStore(base_dir=ws / "datasets")

    # Context discovery finds both style and HD policy models
    r_ctx = client.get("/api/mobile/context")
    assert r_ctx.status_code == 200
    ctx = r_ctx.json()
    assert any(m["name"] == "mob_style" for m in ctx["style_models"])
    assert any(m["name"] == "mob_hd" for m in ctx["hd_models"])

    # --- 1) Style Track Auto-DPO Promotion (v1 -> v2) ---
    style_ckpt = model_checkpoint_path(store, ds_name, "mob_style")
    style_onnx = exports / "mob_style" / "style_model.onnx"
    assert style_ckpt.is_file() and style_onnx.is_file()

    for i in range(3):
        r_pair = client.post(
            "/api/mobile/pair",
            json={
                "dataset_name": ds_name,
                "track": "style",
                "model_name": "mob_style",
                "profile": "core13",
                "seed": 100 + i,
            },
        )
        assert r_pair.status_code == 200
        pair = r_pair.json()
        # Verify render endpoints work for orig, a, b
        for url in (pair["orig_url"], pair["a_url"], pair["b_url"]):
            r_img = client.get(url)
            assert r_img.status_code == 200
            assert r_img.headers["content-type"] == "image/jpeg"
            assert len(r_img.content) > 400

        # Consistent user preference toward warmer/brighter candidate_b
        cand_a = dict(pair["candidate_a"])
        cand_b = dict(cand_a)
        cand_b["temp"] = min(100.0, cand_a["temp"] + 16.0)
        cand_b["exp"] = min(100.0, cand_a["exp"] + 10.0)
        cand_b["shad"] = min(100.0, cand_a["shad"] + 12.0)

        r_vote = client.post(
            "/api/mobile/vote",
            json={
                "dataset_name": ds_name,
                "track": "style",
                "model_name": "mob_style",
                "profile": "core13",
                "model_version": pair["model_version"],
                "photo_id": pair["photo_id"],
                "photo_path": pair["photo_path"],
                "feature_vector": pair["feature_vector"],
                "candidate_a": cand_a,
                "candidate_b": cand_b,
                "winner": "b",
                "tags": ["피부 자연", "색감 좋음"],
            },
        )
        assert r_vote.status_code == 200
        auto_st = r_vote.json()["auto_dpo"]
        if i < 2:
            assert auto_st["triggered"] is False
            assert auto_st["progress_current"] == i + 1
        else:
            assert auto_st["triggered"] is True

    assert app.state.auto_dpo.wait_idle(timeout=45.0)
    r_st = client.get(
        "/api/mobile/auto-dpo/status",
        params={"dataset_name": ds_name, "track": "style", "model_name": "mob_style", "profile": "core13"},
    )
    assert r_st.status_code == 200
    st = r_st.json()
    assert st["status"] == "upgraded", st
    assert st["version"] == 2
    assert st["version_label"] == "v2"
    assert st["status_message"] == "v2 업그레이드 완료!"
    assert st["last_run"]["promoted"] is True
    assert st["last_run"]["export"]["ort_max_abs_err"] < 1e-4
    assert style_ckpt.with_name("model.v1.pt.bak").is_file()

    # Tags persisted in feedback log
    style_recs = load_feedback(store, ds_name, style_name="mob_style", profile="core13")
    assert len(style_recs) == 3
    assert style_recs[0].tags == ["피부 자연", "색감 좋음"]

    # --- 2) Style Track Auto-Rollback on Regression (v2 preserved byte-for-byte) ---
    v2_ckpt_sha = _sha256_file(style_ckpt)
    v2_onnx_sha = _sha256_file(style_onnx)

    def _corrupt_candidate(model: torch.nn.Module) -> None:
        with torch.no_grad():
            for p in model.parameters():
                p.mul_(-10.0)

    app.state.auto_dpo.candidate_post_hook = _corrupt_candidate
    try:
        for i in range(3):
            r_pair = client.post(
                "/api/mobile/pair",
                json={
                    "dataset_name": ds_name,
                    "track": "style",
                    "model_name": "mob_style",
                    "profile": "core13",
                    "seed": 200 + i,
                },
            )
            pair = r_pair.json()
            cand_a = dict(pair["candidate_a"])
            cand_b = dict(cand_a)
            cand_b["temp"] = min(100.0, cand_a["temp"] + 14.0)
            client.post(
                "/api/mobile/vote",
                json={
                    "dataset_name": ds_name,
                    "track": "style",
                    "model_name": "mob_style",
                    "profile": "core13",
                    "model_version": pair["model_version"],
                    "photo_id": pair["photo_id"],
                    "photo_path": pair["photo_path"],
                    "feature_vector": pair["feature_vector"],
                    "candidate_a": cand_a,
                    "candidate_b": cand_b,
                    "winner": "b",
                },
            )
        assert app.state.auto_dpo.wait_idle(timeout=45.0)
    finally:
        app.state.auto_dpo.candidate_post_hook = None

    st_rb = client.get(
        "/api/mobile/auto-dpo/status",
        params={"dataset_name": ds_name, "track": "style", "model_name": "mob_style", "profile": "core13"},
    ).json()
    assert st_rb["status"] == "rolled_back", st_rb
    assert st_rb["version"] == 2
    assert "자동 롤백" in st_rb["status_message"]
    assert st_rb["last_run"]["promoted"] is False
    assert _sha256_file(style_ckpt) == v2_ckpt_sha
    assert _sha256_file(style_onnx) == v2_onnx_sha

    # --- 3) HD Policy Track Auto-DPO Promotion + Rollback ---
    hd_ckpt = hd_policy_checkpoint_path(store, ds_name, "mob_hd")
    hd_onnx = exports / "mob_hd" / "hd_policy_model.onnx"
    assert hd_ckpt.is_file() and hd_onnx.is_file()

    for i in range(3):
        pair = client.post(
            "/api/mobile/pair",
            json={
                "dataset_name": ds_name,
                "track": "hd_policy",
                "model_name": "mob_hd",
                "profile": "hd_core9",
                "seed": 300 + i,
            },
        ).json()
        r_hd_img = client.get(pair["b_url"])
        assert r_hd_img.status_code == 200
        assert r_hd_img.headers["content-type"] == "image/jpeg"

        cand_a = dict(pair["candidate_a"])
        cand_b = dict(cand_a)
        cand_b["hdStrength"] = min(100.0, cand_a["hdStrength"] + 18.0)
        cand_b["sharp"] = min(100.0, cand_a["sharp"] + 12.0)
        cand_b["nrStrength"] = min(100.0, cand_a["nrStrength"] + 15.0)

        r_v = client.post(
            "/api/mobile/vote",
            json={
                "dataset_name": ds_name,
                "track": "hd_policy",
                "model_name": "mob_hd",
                "profile": "hd_core9",
                "model_version": pair["model_version"],
                "photo_id": pair["photo_id"],
                "photo_path": pair["photo_path"],
                "feature_vector": pair["feature_vector"],
                "candidate_a": cand_a,
                "candidate_b": cand_b,
                "winner": "b",
                "tags": ["선명함", "노이즈 깔끔"],
            },
        )
        assert r_v.status_code == 200

    assert app.state.auto_dpo.wait_idle(timeout=45.0)
    hd_st = client.get(
        "/api/mobile/auto-dpo/status",
        params={"dataset_name": ds_name, "track": "hd_policy", "model_name": "mob_hd", "profile": "hd_core9"},
    ).json()
    assert hd_st["status"] == "upgraded", hd_st
    assert hd_st["version"] == 2
    assert hd_st["status_message"] == "v2 업그레이드 완료!"
    assert hd_st["last_run"]["export"]["ort_max_abs_err"] < 1e-4

    hd_recs = load_hd_feedback(store, ds_name, policy_name="mob_hd", profile="hd_core9")
    assert len(hd_recs) == 3
    assert hd_recs[0].tags == ["선명함", "노이즈 깔끔"]

    # HD rollback check
    hd_v2_ckpt_sha = _sha256_file(hd_ckpt)
    hd_v2_onnx_sha = _sha256_file(hd_onnx)
    app.state.auto_dpo.candidate_post_hook = _corrupt_candidate
    try:
        r_trig = client.post(
            "/api/mobile/auto-dpo/trigger",
            json={"dataset_name": ds_name, "track": "hd_policy", "model_name": "mob_hd", "profile": "hd_core9"},
        )
        assert r_trig.status_code == 200
        assert app.state.auto_dpo.wait_idle(timeout=45.0)
    finally:
        app.state.auto_dpo.candidate_post_hook = None

    hd_rb = client.get(
        "/api/mobile/auto-dpo/status",
        params={"dataset_name": ds_name, "track": "hd_policy", "model_name": "mob_hd", "profile": "hd_core9"},
    ).json()
    assert hd_rb["status"] == "rolled_back"
    assert hd_rb["version"] == 2
    assert _sha256_file(hd_ckpt) == hd_v2_ckpt_sha
    assert _sha256_file(hd_onnx) == hd_v2_onnx_sha


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_mobile_ui_playwright_390x844_e2e(tmp_path: Path) -> None:
    pw_mod = pytest.importorskip("playwright.sync_api")

    ws, exports, _ = _setup_trained_workspace(tmp_path)
    app = create_app(
        workspace_dir=ws,
        exports_dir=exports,
        pin="2468",
        pin_bypass_local=False,
        auto_dpo_default_threshold=2,
        auto_dpo_device="cpu",
        auto_dpo_steps=28,
    )

    port = _find_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait for server socket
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
            context = browser.new_context(
                viewport={"width": 390, "height": 844},
                device_scale_factor=2,
                is_mobile=True,
                has_touch=True,
            )
            page = context.new_page()
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(f"http://127.0.0.1:{port}/mobile", wait_until="domcontentloaded")

            # 1) PIN lock screen visible & enforces PIN
            page.wait_for_selector("#pinOverlay:not([hidden])", timeout=10000)
            for d in "0000":
                page.click(f'#pinPad button[data-digit="{d}"]')
            page.wait_for_function("document.getElementById('pinErr').textContent.includes('일치하지')", timeout=5000)

            # Unlock with correct PIN 2468 via keypad
            for d in "2468":
                page.click(f'#pinPad button[data-digit="{d}"]')
            page.wait_for_selector("#pinOverlay", state="hidden", timeout=10000)

            # HttpOnly cookie is not readable from JS
            js_cookie = page.evaluate("document.cookie")
            assert SESSION_COOKIE_NAME not in js_cookie

            # 2) Initial pair rendered + preload queue reaches 2 + zero horizontal overflow
            page.wait_for_selector("#stageOverlay", state="hidden", timeout=15000)
            page.wait_for_function(
                "document.getElementById('imgA').naturalWidth > 0 && document.getElementById('imgB').naturalWidth > 0",
                timeout=15000,
            )
            page.wait_for_function(
                "document.getElementById('preloadTag').textContent.includes('2')",
                timeout=15000,
            )
            scroll_w = page.evaluate("document.documentElement.scrollWidth")
            assert scroll_w <= 390, f"Horizontal overflow detected: {scroll_w}px > 390px"
            assert page.text_content("#versionBadge") == "v1"
            assert page.text_content("#gaugeText") == "0 / 2"

            # 3) Split view -> Fullscreen A<->B toggle view -> tap to flip A->B -> back to split
            assert page.get_attribute("#stageWrap", "data-view") == "split"
            page.click("#btnViewMode")
            assert page.get_attribute("#stageWrap", "data-view") == "toggle"
            assert page.get_attribute("#stageWrap", "data-active-side") == "a"
            page.locator("#slotA").dispatch_event("pointerdown", {"clientX": 180, "clientY": 350, "pointerId": 1})
            page.locator("#slotA").dispatch_event("pointerup", {"clientX": 180, "clientY": 350, "pointerId": 1})
            assert page.get_attribute("#stageWrap", "data-active-side") == "b"
            page.click("#btnViewMode")
            assert page.get_attribute("#stageWrap", "data-view") == "split"

            # 4) 1:1 Face/Detail Zoom toggle (1440px high-res)
            page.click("#btnZoom")
            assert "zoomed" in (page.get_attribute("#slotA", "class") or "")
            assert "max_side=1440" in (page.get_attribute("#imgA", "src") or "")
            page.click("#btnZoom")
            assert "zoomed" not in (page.get_attribute("#slotA", "class") or "")

            # 5) Hold-to-Compare Original
            page.locator("#btnHoldOrig").dispatch_event("pointerdown", {"pointerId": 2})
            assert "comparing-orig" in (page.get_attribute("#slotA", "class") or "")
            assert "variant=orig" in (page.get_attribute("#imgA", "src") or "")
            page.locator("#btnHoldOrig").dispatch_event("pointerup", {"pointerId": 2})
            assert "comparing-orig" not in (page.get_attribute("#slotA", "class") or "")
            assert "variant=a" in (page.get_attribute("#imgA", "src") or "")

            # 6) Reason chips + zero-delay vote transition + auto-DPO trigger (threshold=2)
            first_src = page.get_attribute("#imgA", "src")
            page.click('#reasonChips button[data-tag="피부 자연"]')
            page.click('#reasonChips button[data-tag="색감 좋음"]')
            assert "selected" in (page.get_attribute('#reasonChips button[data-tag="피부 자연"]', "class") or "")

            page.click("#btnPickB")
            # Immediate swap from preloaded queue without loading overlay
            second_src = page.get_attribute("#imgA", "src")
            assert second_src != first_src
            page.wait_for_function("document.getElementById('gaugeText').textContent === '1 / 2'", timeout=8000)

            # 2nd vote hits threshold=2 -> auto-DPO runs in background and finishes
            page.click("#btnPickB")
            assert app.state.auto_dpo.wait_idle(timeout=45.0)
            page.wait_for_function(
                "() => { const m = document.getElementById('statusMsg').textContent; return m.includes('업그레이드 완료') || m.includes('자동 롤백'); }",
                timeout=12000,
            )

            # 7) Switch track to HD 화질, verify 1×/2.5× synced zoom & pan at 1440px, and test settings sheet
            page.click("#trackHdBtn")
            page.wait_for_selector("#stageOverlay", state="hidden", timeout=15000)
            page.wait_for_function("document.getElementById('imgA').naturalWidth > 0", timeout=15000)
            assert page.text_content("#versionBadge") == "v1"
            assert "1× / 2.5×" in (page.text_content("#btnZoom") or "")

            page.click("#btnZoom")
            assert page.get_attribute("#stageWrap", "data-zoom") == "2.5"
            assert "max_side=1440" in (page.get_attribute("#imgA", "src") or "")
            assert "max_side=1440" in (page.get_attribute("#imgB", "src") or "")
            # Drag on slot A -> verify slot A and slot B pan identically in sync
            page.locator("#slotA").dispatch_event("pointerdown", {"clientX": 180, "clientY": 240, "pointerId": 5})
            page.locator("#slotA").dispatch_event("pointermove", {"clientX": 225, "clientY": 280, "pointerId": 5})
            page.locator("#slotA").dispatch_event("pointerup", {"clientX": 225, "clientY": 280, "pointerId": 5})
            sync_hd = page.evaluate(
                """() => ({
                    tA: document.getElementById('imgA').style.transform,
                    tB: document.getElementById('imgB').style.transform,
                    panX: Number(document.getElementById('stageWrap').dataset.panX),
                    panY: Number(document.getElementById('stageWrap').dataset.panY),
                })"""
            )
            assert sync_hd["tA"] == sync_hd["tB"]
            assert "scale(2.5)" in sync_hd["tA"]
            assert abs(sync_hd["panX"] - 45.0) < 2.0 and abs(sync_hd["panY"] - 40.0) < 2.0
            page.click("#btnZoom")
            assert page.get_attribute("#stageWrap", "data-zoom") == "1.0"

            page.click("#gaugeBtn")
            page.wait_for_selector("#settingsBackdrop:not([hidden])", timeout=5000)
            page.click('#thrPresets button[data-val="10"]')
            page.click("#btnSaveConfig")
            page.wait_for_function("document.getElementById('gaugeText').textContent === '0 / 10'", timeout=5000)

            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)

    # Filter expected 401 network log from intentional bad PIN test
    real_console_errors = [e for e in console_errors if "401" not in e]
    assert real_console_errors == [], f"Console errors: {real_console_errors}"
    assert page_errors == [], f"Page errors: {page_errors}"
