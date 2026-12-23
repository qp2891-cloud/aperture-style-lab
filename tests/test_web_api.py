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

    app = create_app(workspace_dir=ws)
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

