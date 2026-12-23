"""Integration tests for FastAPI review studio endpoints and thumbnail security."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from aperture_style_lab.web.app import create_app


def _make_img(path: Path, accent: tuple[int, int, int], pattern: str) -> None:
    img = Image.new("RGB", (240, 180), (30, 35, 45))
    draw = ImageDraw.Draw(img)
    if pattern == "bars":
        for x in range(0, 240, 40):
            draw.rectangle([x, 0, x + 18, 180], fill=accent)
    else:
        draw.ellipse([30, 20, 210, 160], fill=accent)
    img.save(path, format="JPEG", quality=92)


def test_web_api_end_to_end_and_thumb_security(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    raw_dir = tmp_path / "raw"
    edited_dir = tmp_path / "edited"
    outside_img = tmp_path / "secret.jpg"
    raw_dir.mkdir()
    edited_dir.mkdir()

    _make_img(raw_dir / "IMG_0001.jpg", (200, 160, 120), "bars")
    _make_img(edited_dir / "IMG_0001_edit.jpg", (230, 170, 95), "bars")
    _make_img(edited_dir / "ref_only.jpg", (80, 180, 230), "circle")
    _make_img(outside_img, (255, 0, 0), "circle")

    app = create_app(workspace_dir=ws, exports_dir=tmp_path / "exports")
    client = TestClient(app)

    # UI & System Info
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "aperture-style-lab" in r_home.text

    r_info = client.get("/api/system/info")
    assert r_info.status_code == 200
    info = r_info.json()
    assert info["default_profile"] == "core13"
    assert info["supported_profiles"]["full40"]["key_count"] == 40
    assert info["feature_spec"]["dim"] == 68

    # Scan
    r_scan = client.post(
        "/api/scan",
        json={
            "dataset_name": "api_demo",
            "raw_dir": str(raw_dir),
            "edited_dir": str(edited_dir),
            "profile": "core13",
        },
    )
    assert r_scan.status_code == 200
    ds = r_scan.json()
    assert ds["summary"]["raw_count"] == 1
    assert ds["summary"]["edited_count"] == 2
    assert (ws / "datasets" / "api_demo" / "dataset.json").is_file()

    # List datasets
    r_list = client.get("/api/datasets")
    assert r_list.status_code == 200
    assert any(d["name"] == "api_demo" for d in r_list.json()["datasets"])

    # Patch: reject / confirm / reassign / reference_only
    by_name = {it["edited"]["filename"]: it for it in ds["items"]}
    pair_item = by_name["IMG_0001_edit.jpg"]
    ref_item = by_name["ref_only.jpg"]
    assert pair_item["matched_raw_filename"] == "IMG_0001.jpg"
    assert ref_item["auto_status"] == "reference_only"

    r_patch = client.patch(
        f"/api/datasets/api_demo/items/{pair_item['id']}",
        json={"review_status": "confirmed"},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["item"]["review_status"] == "confirmed"
    assert r_patch.json()["summary"]["confirmed"] == 1

    # Switch pair to reference_only via explicit null matched_raw_id
    r_unlink = client.patch(
        f"/api/datasets/api_demo/items/{pair_item['id']}",
        json={"matched_raw_id": None},
    )
    assert r_unlink.status_code == 200
    assert r_unlink.json()["item"]["review_status"] == "reference_only"
    assert r_unlink.json()["item"]["matched_raw_id"] is None

    # Reassign back to raw_id
    raw_id = ds["raw_files"][0]["id"]
    r_reassign = client.patch(
        f"/api/datasets/api_demo/items/{pair_item['id']}",
        json={"matched_raw_id": raw_id},
    )
    assert r_reassign.status_code == 200
    assert r_reassign.json()["item"]["matched_raw_id"] == raw_id
    assert r_reassign.json()["item"]["review_status"] == "pending"

    # Bulk confirm
    r_bulk = client.post("/api/datasets/api_demo/bulk-confirm", json={"min_confidence": 0.5})
    assert r_bulk.status_code == 200
    assert r_bulk.json()["changed"] >= 1

    # Thumbnail allowed inside dataset dirs
    r_thumb = client.get(
        "/api/thumb",
        params={"dataset": "api_demo", "path": str(raw_dir / "IMG_0001.jpg"), "max_side": 200},
    )
    assert r_thumb.status_code == 200
    assert r_thumb.headers["content-type"] == "image/jpeg"
    assert len(r_thumb.content) > 500

    # Thumbnail forbidden outside dataset dirs
    r_deny = client.get(
        "/api/thumb",
        params={"dataset": "api_demo", "path": str(outside_img), "max_side": 200},
    )
    assert r_deny.status_code == 403

    # Step 2: Golden verification endpoint
    r_gv = client.post("/api/golden-verify")
    assert r_gv.status_code == 200
    gv = r_gv.json()
    assert gv["passed"] is True
    assert gv["max_feature_err"] < 1e-4

    # Step 2: Start inverse fit job (pair_item is confirmed from bulk_confirm above)
    r_fit = client.post(
        "/api/datasets/api_demo/fit",
        json={"profile": "core13", "steps": 25, "resolution": 128, "prior_weight": 0.05, "device": "cpu"},
    )
    assert r_fit.status_code == 200
    assert r_fit.json()["job"]["status"] in ("running", "completed")

    import time

    fits_payload = None
    for _ in range(80):
        r_st = client.get("/api/datasets/api_demo/fit/status", params={"profile": "core13"})
        assert r_st.status_code == 200
        body = r_st.json()
        job = body["job"]
        assert job["status"] != "failed", f"Fit job failed: {job}"
        if job["status"] == "completed" and body["fits"] is not None:
            fits_payload = body["fits"]
            break
        time.sleep(0.15)
    assert fits_payload is not None
    assert fits_payload["summary"]["fitted_count"] == 1

    # Step 2: Fitted preview JPEG render endpoint
    r_prev = client.get(
        "/api/datasets/api_demo/fit/preview",
        params={"item_id": pair_item["id"], "profile": "core13", "max_side": 160},
    )
    assert r_prev.status_code == 200
    assert r_prev.headers["content-type"] == "image/jpeg"
    assert len(r_prev.content) > 400

    # Step 3: Train & export ONNX package
    r_train = client.post(
        "/api/datasets/api_demo/train",
        json={
            "style_name": "api_style",
            "profile": "core13",
            "epochs": 20,
            "e2e_epochs": 2,
            "e2e_resolution": 96,
            "device": "cpu",
        },
    )
    assert r_train.status_code == 200
    train_report = None
    for _ in range(100):
        r_ts = client.get(
            "/api/datasets/api_demo/train/status",
            params={"style_name": "api_style", "profile": "core13"},
        )
        assert r_ts.status_code == 200
        tb = r_ts.json()
        assert tb["job"]["status"] != "failed", f"Train job failed: {tb['job']}"
        if tb["job"]["status"] == "completed" and tb["report"] is not None:
            train_report = tb["report"]
            break
        time.sleep(0.15)
    assert train_report is not None
    assert train_report["export"]["size_bytes"] < 102400

    # Exports listing
    r_ex = client.get("/api/exports")
    assert r_ex.status_code == 200
    assert any(e["style_name"] == "api_style" for e in r_ex.json()["exports"])

    # A/B candidate sampling & rendering
    r_ab = client.post(
        "/api/datasets/api_demo/ab/sample",
        json={"style_name": "api_style", "profile": "core13", "seed": 42},
    )
    assert r_ab.status_code == 200
    ab = r_ab.json()
    assert len(ab["feature_68d"]) == 68

    r_abr = client.post(
        "/api/datasets/api_demo/ab/render",
        json={
            "photo_path": ab["photo_path"],
            "profile": "core13",
            "sliders": ab["candidate_b"],
            "max_side": 160,
        },
    )
    assert r_abr.status_code == 200
    assert r_abr.headers["content-type"] == "image/jpeg"

    # A/B render security check (outside path -> 403)
    r_abr_deny = client.post(
        "/api/datasets/api_demo/ab/render",
        json={
            "photo_path": str(outside_img),
            "profile": "core13",
            "sliders": ab["candidate_a"],
            "max_side": 160,
        },
    )
    assert r_abr_deny.status_code == 403

    # Submit feedback & run DPO tune
    r_fb = client.post(
        "/api/datasets/api_demo/feedback",
        json={
            "style_name": "api_style",
            "profile": "core13",
            "model_version": ab["model_version"],
            "photo_id": ab["photo_id"],
            "photo_path": ab["photo_path"],
            "feature_68d": ab["feature_68d"],
            "candidate_a": ab["candidate_a"],
            "candidate_b": ab["candidate_b"],
            "candidate_b_label": ab["candidate_b_label"],
            "winner": "b",
        },
    )
    assert r_fb.status_code == 200
    assert r_fb.json()["summary"]["total"] == 1

    r_fb_get = client.get(
        "/api/datasets/api_demo/feedback",
        params={"style_name": "api_style", "profile": "core13"},
    )
    assert r_fb_get.status_code == 200
    assert r_fb_get.json()["b_wins"] == 1

    r_dpo = client.post(
        "/api/datasets/api_demo/tune-dpo",
        json={"style_name": "api_style", "profile": "core13", "steps": 15, "beta": 2.0, "device": "cpu"},
    )
    assert r_dpo.status_code == 200
    assert r_dpo.json()["preference_rounds"] == 1
    assert r_dpo.json()["export"]["size_bytes"] < 102400

    # --- Step 4: Track 2-A HD Policy API ---
    r_hdp = client.post(
        "/api/datasets/api_demo/hd/policy/train",
        json={"policy_name": "api_hd_pol", "profile": "hd_core9", "epochs": 12, "device": "cpu"},
    )
    assert r_hdp.status_code == 200
    hdp_report = None
    for _ in range(80):
        r_hs = client.get(
            "/api/datasets/api_demo/hd/policy/status",
            params={"policy_name": "api_hd_pol", "profile": "hd_core9"},
        )
        assert r_hs.status_code == 200
        hb = r_hs.json()
        assert hb["job"]["status"] != "failed", hb["job"]
        if hb["job"]["status"] == "completed" and hb["report"] is not None:
            hdp_report = hb["report"]
            break
        time.sleep(0.15)
    assert hdp_report is not None
    assert hdp_report["export"]["size_bytes"] < 102400

    r_hab = client.post(
        "/api/datasets/api_demo/hd/policy/ab/sample",
        json={"policy_name": "api_hd_pol", "profile": "hd_core9", "seed": 7},
    )
    assert r_hab.status_code == 200
    hab = r_hab.json()
    assert len(hab["feature_36d"]) == 36

    r_habr = client.post(
        "/api/datasets/api_demo/hd/policy/ab/render",
        json={"photo_path": hab["photo_path"], "params": hab["candidate_b"], "max_side": 160},
    )
    assert r_habr.status_code == 200
    assert r_habr.headers["content-type"] == "image/jpeg"

    r_hab_deny = client.post(
        "/api/datasets/api_demo/hd/policy/ab/render",
        json={"photo_path": str(outside_img), "params": hab["candidate_a"], "max_side": 160},
    )
    assert r_hab_deny.status_code == 403

    r_hfb = client.post(
        "/api/datasets/api_demo/hd/policy/feedback",
        json={
            "policy_name": "api_hd_pol",
            "profile": "hd_core9",
            "model_version": hab["model_version"],
            "photo_id": hab["photo_id"],
            "photo_path": hab["photo_path"],
            "feature_36d": hab["feature_36d"],
            "candidate_a": hab["candidate_a"],
            "candidate_b": hab["candidate_b"],
            "candidate_b_label": hab["candidate_b_label"],
            "winner": "b",
        },
    )
    assert r_hfb.status_code == 200
    assert r_hfb.json()["summary"]["b_wins"] == 1

    r_hdpo = client.post(
        "/api/datasets/api_demo/hd/policy/tune-dpo",
        json={"policy_name": "api_hd_pol", "profile": "hd_core9", "steps": 15, "device": "cpu"},
    )
    assert r_hdpo.status_code == 200
    assert r_hdpo.json()["preference_rounds"] == 1
    assert r_hdpo.json()["ort_max_abs_err"] < 1e-4

    # --- Step 4: Track 2-B HD Pixel API ---
    r_gt = client.get("/api/datasets/api_demo/hd/pixel/gt-pool", params={"min_dim": 64})
    assert r_gt.status_code == 200
    assert r_gt.json()["accepted_count"] >= 1

    r_pv = client.post(
        "/api/datasets/api_demo/hd/pixel/preview",
        json={"arch": "span_lite_2x", "preset": "light", "crop_size": 96},
    )
    assert r_pv.status_code == 200
    assert r_pv.json()["gt_data_url"].startswith("data:image/jpeg;base64,")

    r_pt = client.post(
        "/api/datasets/api_demo/hd/pixel/train",
        json={
            "hd_model_name": "api_span_smoke",
            "arch": "span_lite_2x",
            "preset": "light",
            "steps": 2,
            "batch_size": 1,
            "patch_size": 64,
            "channels": 16,
            "perceptual_mode": "builtin",
            "device": "cpu",
        },
    )
    assert r_pt.status_code == 200
    px_report = None
    for _ in range(120):
        r_ps = client.get(
            "/api/datasets/api_demo/hd/pixel/status",
            params={"hd_model_name": "api_span_smoke"},
        )
        assert r_ps.status_code == 200
        pb = r_ps.json()
        assert pb["job"]["status"] != "failed", pb["job"]
        if pb["job"]["status"] == "completed" and pb["report"] is not None:
            px_report = pb["report"]
            break
        time.sleep(0.2)
    assert px_report is not None
    assert px_report["verification"]["passed"] is True, px_report["verification"]

    r_hde = client.get("/api/hd/exports")
    assert r_hde.status_code == 200
    assert any(p["policy_name"] == "api_hd_pol" for p in r_hde.json()["policies"])
    assert any(m["hd_model_name"] == "api_span_smoke" for m in r_hde.json()["pixel_models"])


def test_async_scan_progress_cancel_and_browse_folder(tmp_path: Path, monkeypatch) -> None:
    import importlib
    import threading
    import time

    web_app_mod = importlib.import_module("aperture_style_lab.web.app")

    ws = tmp_path / "workspace"
    raw_dir = tmp_path / "raw"
    edited_dir = tmp_path / "edited"
    raw_dir.mkdir()
    edited_dir.mkdir()

    _make_img(raw_dir / "DSC05841.jpg", (200, 160, 120), "bars")
    for i in range(4):
        _make_img(raw_dir / f"UNREL_{i:04d}.jpg", (90, 120, 180), "circle")
    _make_img(edited_dir / "DSC05841_edit.jpg", (230, 170, 95), "bars")

    app = create_app(workspace_dir=ws, exports_dir=tmp_path / "exports")
    client = TestClient(app)

    # Home page default UI checks
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert '<option value="full40" selected>' in r_home.text
    assert "전체 원본 시각 탐색(느림)" in r_home.text
    assert "📁 선택" in r_home.text
    assert 'id="scanCancelBtn"' in r_home.text

    # Async scan start with surrounding quotes and default full40 + filename-first fast mode
    r_start = client.post(
        "/api/scan/start",
        json={
            "dataset_name": "async_fast_demo",
            "raw_dir": f'"{raw_dir}"',
            "edited_dir": f'  "{edited_dir}"  ',
        },
    )
    assert r_start.status_code == 200
    job = r_start.json()["job"]
    assert job["profile"] == "full40"
    assert job["full_visual_scan"] is False
    job_id = job["job_id"]

    final_job = None
    for _ in range(80):
        r_st = client.get("/api/scan/status", params={"job_id": job_id})
        assert r_st.status_code == 200
        cur = r_st.json()["job"]
        assert cur is not None
        assert cur["elapsed_sec"] >= 0.0
        if cur["status"] in ("completed", "failed", "cancelled"):
            final_job = cur
            break
        time.sleep(0.05)
    assert final_job is not None
    assert final_job["status"] == "completed", final_job
    assert final_job["scan_stats"]["raw_skipped"] == 4
    assert final_job["scan_stats"]["raw_loaded"] == 1
    assert final_job["percent"] == 100.0

    r_ds = client.get("/api/datasets/async_fast_demo")
    assert r_ds.status_code == 200
    assert r_ds.json()["profile"] == "full40"
    assert r_ds.json()["items"][0]["matched_raw_filename"] == "DSC05841.jpg"

    # Cancellation test
    started_gate = threading.Event()
    real_match = web_app_mod.match_folders

    def _slow_match(*args, cancel_event=None, **kwargs):
        started_gate.set()
        for _ in range(50):
            if cancel_event is not None and cancel_event.is_set():
                raise web_app_mod.ScanCancelledError("cancelled in test")
            time.sleep(0.05)
        return real_match(*args, cancel_event=cancel_event, **kwargs)

    monkeypatch.setattr(web_app_mod, "match_folders", _slow_match)
    r_cstart = client.post(
        "/api/scan/start",
        json={
            "dataset_name": "async_cancel_demo",
            "raw_dir": str(raw_dir),
            "edited_dir": str(edited_dir),
        },
    )
    assert r_cstart.status_code == 200
    cjob_id = r_cstart.json()["job"]["job_id"]
    assert started_gate.wait(timeout=3.0)

    r_cancel = client.post("/api/scan/cancel", json={"job_id": cjob_id})
    assert r_cancel.status_code == 200
    assert r_cancel.json()["job"]["status"] in ("cancelling", "cancelled")

    cancelled_final = None
    for _ in range(60):
        cur = client.get("/api/scan/status", params={"job_id": cjob_id}).json()["job"]
        if cur["status"] in ("cancelled", "completed", "failed"):
            cancelled_final = cur
            break
        time.sleep(0.05)
    assert cancelled_final is not None
    assert cancelled_final["status"] == "cancelled", cancelled_final

    # Browse folder endpoint (selected + cancelled)
    monkeypatch.setattr(web_app_mod, "_open_folder_dialog", lambda title, initial_dir=None: str(raw_dir))
    r_br = client.post("/api/browse-folder", json={"title": "원본 선택", "initial_dir": f'"{raw_dir}"'})
    assert r_br.status_code == 200
    assert r_br.json() == {"path": str(raw_dir), "cancelled": False}

    monkeypatch.setattr(web_app_mod, "_open_folder_dialog", lambda title, initial_dir=None: None)
    r_br_cancel = client.post("/api/browse-folder", json={"title": "취소 테스트"})
    assert r_br_cancel.status_code == 200
    assert r_br_cancel.json() == {"path": None, "cancelled": True}

