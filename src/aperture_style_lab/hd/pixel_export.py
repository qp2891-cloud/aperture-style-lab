"""FP16 ONNX exporter, R2 chunker, Hann tiled inference mirror, and 4-stage verification gate."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import torch
from pydantic import BaseModel, Field

from ..config import EXPORTS_DIR
from ..dataset.store import sanitize_dataset_name
from .pixel_models import NAFNetLite1x, SPANLite2x

CHUNK_LIMIT_BYTES = 20_971_520  # 20 MiB Cloudflare Pages/Workers cap
HD_PIXEL_SCHEMA_VERSION = "1.0.0"


class HdTensorSpec(BaseModel):
    name: str
    dtype: str = "float32"
    layout: str = "NCHW"
    range: list[float] = Field(default_factory=lambda: [0.0, 1.0])


class HdPixelManifest(BaseModel):
    """Compatible superset of aperture-world-portrait-hd/ai-models/nafnet-sidd-w32.manifest.json."""

    schema_version: str = HD_PIXEL_SCHEMA_VERSION
    modelName: str
    arch: Literal["nafnet_lite_1x", "span_lite_2x"]
    role: Literal["restore_1x", "sr2x"]
    scale: int
    alignTo: int
    dynamicHW: bool = True
    recommended_provider: str = "webgpu"
    internal_dtype: str = "float16"
    compatible_app: str = "aperture-world-portrait-hd"
    input: HdTensorSpec = Field(default_factory=lambda: HdTensorSpec(name="input"))
    output: HdTensorSpec = Field(default_factory=lambda: HdTensorSpec(name="output"))
    totalBytes: int = 0
    chunkLimitBytes: int = CHUNK_LIMIT_BYTES
    sha256: str = ""
    parts: list[str] = Field(default_factory=list)
    training_stats: dict[str, Any] = Field(default_factory=dict)
    verification: dict[str, Any] = Field(default_factory=dict)

    def write_json(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _inline_external_data_if_needed(onnx_path: Path) -> None:
    import onnx

    data_files = list(onnx_path.parent.glob(f"{onnx_path.name}.data*"))
    if not data_files:
        return
    proto = onnx.load(str(onnx_path), load_external_data=True)
    onnx.save_model(proto, str(onnx_path), save_as_external_data=False)
    for df in data_files:
        try:
            df.unlink()
        except OSError:
            pass


def mirror_idx(i: int, length: int) -> int:
    """Symmetric mirror reflection index matching tiling.js mirrorIdx."""
    if length <= 1:
        return 0
    v = i
    while v < 0 or v >= length:
        if v < 0:
            v = -v
        if v >= length:
            v = 2 * length - 2 - v
    return v


def create_hann_window_2d(
    tw: int,
    th: int,
    overlap_x: int,
    overlap_y: int,
    edge_flags: dict[str, bool],
) -> np.ndarray:
    """2D raised-cosine Hann ramp window matching tiling.js createHannWindow2D."""
    ox = max(0, min(tw // 2 - 1, int(round(overlap_x))))
    oy = max(0, min(th // 2 - 1, int(round(overlap_y))))
    eps = 1e-4
    pad_x = min(12, ox // 4) if ox >= 16 else 0
    pad_y = min(12, oy // 4) if oy >= 16 else 0
    ramp_x = max(1, ox - pad_x)
    ramp_y = max(1, oy - pad_y)

    wx = np.ones(tw, dtype=np.float32)
    for x in range(tw):
        w = 1.0
        if ox > 0:
            if not edge_flags.get("left", False) and x < ox:
                w = eps if x < pad_x else min(w, max(eps, 0.5 * (1.0 - math.cos(math.pi * ((x - pad_x + 0.5) / ramp_x)))))
            if not edge_flags.get("right", False) and x >= tw - ox:
                rx = tw - 1 - x
                w = eps if rx < pad_x else min(w, max(eps, 0.5 * (1.0 - math.cos(math.pi * ((rx - pad_x + 0.5) / ramp_x)))))
        wx[x] = w

    wy = np.ones(th, dtype=np.float32)
    for y in range(th):
        w = 1.0
        if oy > 0:
            if not edge_flags.get("top", False) and y < oy:
                w = eps if y < pad_y else min(w, max(eps, 0.5 * (1.0 - math.cos(math.pi * ((y - pad_y + 0.5) / ramp_y)))))
            if not edge_flags.get("bottom", False) and y >= th - oy:
                ry = th - 1 - y
                w = eps if ry < pad_y else min(w, max(eps, 0.5 * (1.0 - math.cos(math.pi * ((ry - pad_y + 0.5) / ramp_y)))))
        wy[y] = w

    return np.outer(wy, wx).astype(np.float32)


def run_tiled_onnx_inference(
    sess: Any,
    img_nchw: np.ndarray,
    *,
    scale: int,
    align_to: int,
    tile_size: int = 96,
    overlap: int = 32,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Mirror of tiling.js WeightedTileAccumulator over float32 NCHW [1, 3, H, W] in [0, 1]."""
    _, _, h, w = img_nchw.shape
    ts = max(align_to, (int(tile_size) // align_to) * align_to)
    ov = max(8, min(int(overlap), int(ts * 0.4)))
    stride = max(align_to, ts - ov)

    starts_x: list[int] = []
    if w <= ts:
        starts_x.append(0)
    else:
        x = 0
        while x + ts < w:
            starts_x.append(x)
            x += stride
        last_x = w - ts
        if starts_x[-1] != last_x:
            starts_x.append(last_x)

    starts_y: list[int] = []
    if h <= ts:
        starts_y.append(0)
    else:
        y = 0
        while y + ts < h:
            starts_y.append(y)
            y += stride
        last_y = h - ts
        if starts_y[-1] != last_y:
            starts_y.append(last_y)

    out_h = h * scale
    out_w = w * scale
    acc = np.zeros((3, out_h, out_w), dtype=np.float32)
    acc_w = np.zeros((out_h, out_w), dtype=np.float32)
    seam_boxes: list[tuple[int, int, int, int]] = []
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    for ry, y0 in enumerate(starts_y):
        is_top = ry == 0
        is_bottom = ry == len(starts_y) - 1
        for rx, x0 in enumerate(starts_x):
            is_left = rx == 0
            is_right = rx == len(starts_x) - 1
            valid_w = min(ts, w - x0)
            valid_h = min(ts, h - y0)

            tile = np.empty((1, 3, ts, ts), dtype=np.float32)
            idx_y = np.array([mirror_idx(y0 + i, h) for i in range(ts)], dtype=np.int64)
            idx_x = np.array([mirror_idx(x0 + j, w) for j in range(ts)], dtype=np.int64)
            tile[0] = img_nchw[0][:, idx_y[:, None], idx_x[None, :]]

            pred = sess.run([out_name], {in_name: tile})[0][0]
            pred = np.clip(np.where(np.isfinite(pred), pred, 0.0), 0.0, 1.0)

            vw_o = valid_w * scale
            vh_o = valid_h * scale
            ox_o = ov * scale
            oy_o = ov * scale
            ef = {"left": is_left, "right": is_right, "top": is_top, "bottom": is_bottom}
            win = create_hann_window_2d(vw_o, vh_o, ox_o, oy_o, ef)

            dst_x0 = x0 * scale
            dst_y0 = y0 * scale
            acc[:, dst_y0 : dst_y0 + vh_o, dst_x0 : dst_x0 + vw_o] += pred[:, :vh_o, :vw_o] * win[None, :, :]
            acc_w[dst_y0 : dst_y0 + vh_o, dst_x0 : dst_x0 + vw_o] += win

            if not is_left:
                seam_boxes.append((dst_x0, dst_y0, min(out_w, dst_x0 + ox_o), min(out_h, dst_y0 + vh_o)))
            if not is_top:
                seam_boxes.append((dst_x0, dst_y0, min(out_w, dst_x0 + vw_o), min(out_h, dst_y0 + oy_o)))

    out = acc / np.maximum(acc_w[None, :, :], 1e-6)
    return out[None, :, :, :], seam_boxes


def _psnr_01(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.9
    return float(10.0 * math.log10(1.0 / mse))


def verify_exported_hd_onnx(
    onnx_path: Path | str,
    pt_model: NAFNetLite1x | SPANLite2x,
    *,
    psnr_limit_db: float = 45.0,
    mae_limit_u8: float = 1.0,
    tiled_mae_limit_u8: float = 0.8,
    seam_mae_limit_u8: float = 1.0,
) -> dict[str, Any]:
    """Run 4-stage browser compatibility & numerical verification gate."""
    import onnx
    import onnxruntime as ort

    p = Path(onnx_path)
    proto = onnx.load(str(p))
    onnx.checker.check_model(proto)

    in_elem = int(proto.graph.input[0].type.tensor_type.elem_type)
    out_elem = int(proto.graph.output[0].type.tensor_type.elem_type)
    io_fp32_ok = (in_elem == onnx.TensorProto.FLOAT) and (out_elem == onnx.TensorProto.FLOAT)
    fp16_inits = sum(1 for init in proto.graph.initializer if init.data_type == onnx.TensorProto.FLOAT16)

    sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    scale = pt_model.scale
    align_to = pt_model.align_to

    # Gate 1: Dynamic H/W inference
    dyn_shapes_ok = True
    for (dh, dw) in [(64, 64), (80, 96)]:
        x = np.random.default_rng(1).uniform(0.0, 1.0, size=(1, 3, dh, dw)).astype(np.float32)
        y = sess.run([out_name], {in_name: x})[0]
        if y.shape != (1, 3, dh * scale, dw * scale) or y.dtype != np.float32:
            dyn_shapes_ok = False
    gate1_ok = bool(io_fp32_ok and fp16_inits > 0 and dyn_shapes_ok)

    # Gate 2: Extreme tile zero-NaN/Inf test
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:64, 0:64]
    checker = (((xx // 4 + yy // 4) % 2) == 0).astype(np.float32)
    extreme_cases = {
        "all_black": np.zeros((1, 3, 64, 64), dtype=np.float32),
        "all_white": np.ones((1, 3, 64, 64), dtype=np.float32),
        "high_contrast_checker": np.broadcast_to(checker[None, None, :, :], (1, 3, 64, 64)).copy(),
        "random_noise": rng.uniform(0.0, 1.0, size=(1, 3, 64, 64)).astype(np.float32),
    }
    nan_count = 0
    inf_count = 0
    for arr in extreme_cases.values():
        out = sess.run([out_name], {in_name: arr})[0]
        nan_count += int(np.isnan(out).sum())
        inf_count += int(np.isinf(out).sum())
    gate2_ok = nan_count == 0 and inf_count == 0

    # Gate 3: PyTorch FP32 <-> ORT FP16 parity
    pt_cpu = pt_model.to("cpu").eval()
    pt_cpu_flag = getattr(pt_cpu, "_fp16_conv", False)
    test_h, test_w = 128, 128
    xx_g, yy_g = np.meshgrid(np.linspace(0, 1, test_w), np.linspace(0, 1, test_h))
    grad = np.stack([xx_g, yy_g, 0.5 * (xx_g + yy_g)], axis=0)[None, :, :, :].astype(np.float32)
    grad = np.clip(grad + rng.normal(0.0, 0.04, size=grad.shape).astype(np.float32), 0.0, 1.0)
    with torch.no_grad():
        if pt_cpu_flag:
            pt_cpu._fp16_conv = False
        pt_out = pt_cpu(torch.from_numpy(grad)).numpy()
        pt_cpu._fp16_conv = pt_cpu_flag
    ort_out = sess.run([out_name], {in_name: grad})[0]
    parity_psnr = _psnr_01(pt_out, ort_out)
    parity_mae_u8 = float(np.mean(np.abs(pt_out - ort_out)) * 255.0)
    gate3_ok = (parity_psnr >= psnr_limit_db) and (parity_mae_u8 < mae_limit_u8)

    # Gate 4: Tiled Hann-blended vs full-image seam parity
    full_h, full_w = 160, 160
    full_in = np.clip(
        np.random.default_rng(99).uniform(0.1, 0.9, size=(1, 3, full_h, full_w)).astype(np.float32),
        0.0,
        1.0,
    )
    full_out = sess.run([out_name], {in_name: full_in})[0]
    tile_sz = 96 if scale == 1 else 80
    tiled_out, seam_boxes = run_tiled_onnx_inference(
        sess,
        full_in,
        scale=scale,
        align_to=align_to,
        tile_size=tile_sz,
        overlap=32,
    )
    tiled_mae_u8 = float(np.mean(np.abs(full_out - tiled_out)) * 255.0)
    if seam_boxes:
        seam_errs = []
        for (x0, y0, x1, y1) in seam_boxes:
            seam_errs.append(float(np.mean(np.abs(full_out[:, :, y0:y1, x0:x1] - tiled_out[:, :, y0:y1, x0:x1])) * 255.0))
        seam_mae_u8 = float(max(seam_errs))
    else:
        seam_mae_u8 = tiled_mae_u8
    gate4_ok = (tiled_mae_u8 < tiled_mae_limit_u8) and (seam_mae_u8 < seam_mae_limit_u8)

    return {
        "passed": bool(gate1_ok and gate2_ok and gate3_ok and gate4_ok),
        "gate1_onnx_io_fp32": {
            "passed": gate1_ok,
            "io_fp32_ok": io_fp32_ok,
            "fp16_initializer_count": fp16_inits,
            "dynamic_shapes_ok": dyn_shapes_ok,
        },
        "gate2_extreme_zero_nan": {
            "passed": gate2_ok,
            "nan_count": nan_count,
            "inf_count": inf_count,
        },
        "gate3_fp32_vs_ort_fp16": {
            "passed": gate3_ok,
            "psnr_db": round(parity_psnr, 2),
            "mae_u8": round(parity_mae_u8, 4),
            "limits": {"min_psnr_db": psnr_limit_db, "max_mae_u8": mae_limit_u8},
        },
        "gate4_tiled_hann_seam": {
            "passed": gate4_ok,
            "tile_size": tile_sz,
            "overlap": 32,
            "tiled_mae_u8": round(tiled_mae_u8, 4),
            "seam_band_mae_u8": round(seam_mae_u8, 4),
            "limits": {"max_tiled_mae_u8": tiled_mae_limit_u8, "max_seam_mae_u8": seam_mae_limit_u8},
        },
    }


def _chunk_file_if_needed(
    onnx_path: Path,
    chunk_limit_bytes: int = CHUNK_LIMIT_BYTES,
) -> tuple[list[str], int]:
    total_bytes = onnx_path.stat().st_size
    for old_part in onnx_path.parent.glob(f"{onnx_path.name}.part*"):
        try:
            old_part.unlink()
        except OSError:
            pass
    if total_bytes <= chunk_limit_bytes:
        return [], total_bytes
    parts: list[str] = []
    with onnx_path.open("rb") as f:
        idx = 0
        while True:
            chunk = f.read(chunk_limit_bytes)
            if not chunk:
                break
            part_name = f"{onnx_path.name}.part{idx:02d}"
            (onnx_path.parent / part_name).write_bytes(chunk)
            parts.append(part_name)
            idx += 1
    return parts, total_bytes


def export_hd_pixel_package(
    model: NAFNetLite1x | SPANLite2x,
    hd_model_name: str,
    *,
    out_root: Path | str | None = None,
    chunk_limit_bytes: int = CHUNK_LIMIT_BYTES,
    training_stats: Optional[dict[str, Any]] = None,
    opset: int = 17,
    verify: bool = True,
) -> dict[str, Any]:
    """Export Track 2-B pixel model as FP16-weight / FP32-IO ONNX + hd_manifest.json."""
    safe_name = sanitize_dataset_name(hd_model_name)
    root = Path(out_root) if out_root is not None else EXPORTS_DIR
    export_dir = root / safe_name
    export_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = export_dir / "model_fp16.onnx"
    manifest_path = export_dir / "hd_manifest.json"

    for df in export_dir.glob(f"{onnx_path.name}.data*"):
        try:
            df.unlink()
        except OSError:
            pass

    fp16_model = model.to_fp16_export_copy()
    dummy = torch.zeros((1, 3, 64, 64), dtype=torch.float32)

    exported_legacy = False
    try:
        torch.onnx.export(
            fp16_model,
            dummy,
            str(onnx_path),
            opset_version=opset,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {2: "height", 3: "width"},
                "output": {2: "out_height", 3: "out_width"},
            },
            do_constant_folding=True,
            dynamo=False,
        )
        exported_legacy = True
    except Exception:
        torch.onnx.export(
            fp16_model,
            dummy,
            str(onnx_path),
            opset_version=opset,
            input_names=["input"],
            output_names=["output"],
            dynamic_shapes={
                "input": {
                    2: torch.export.Dim("height", min=16, max=2048),
                    3: torch.export.Dim("width", min=16, max=2048),
                }
            },
            dynamo=True,
            external_data=False,
        )

    _inline_external_data_if_needed(onnx_path)
    sidecars = list(export_dir.glob(f"{onnx_path.name}.data*"))
    if sidecars:
        raise RuntimeError(f"Unexpected external ONNX data sidecar remained: {sidecars}")

    sha256 = _sha256_file(onnx_path)
    parts, total_bytes = _chunk_file_if_needed(onnx_path, chunk_limit_bytes=chunk_limit_bytes)

    verification: dict[str, Any] = {}
    if verify:
        verification = verify_exported_hd_onnx(onnx_path, model)

    manifest = HdPixelManifest(
        schema_version=HD_PIXEL_SCHEMA_VERSION,
        modelName=safe_name,
        arch=model.arch,  # type: ignore[arg-type]
        role=model.role,  # type: ignore[arg-type]
        scale=model.scale,
        alignTo=model.align_to,
        dynamicHW=True,
        recommended_provider="webgpu",
        internal_dtype="float16",
        totalBytes=total_bytes,
        chunkLimitBytes=chunk_limit_bytes,
        sha256=sha256,
        parts=parts,
        training_stats=training_stats or {},
        verification=verification,
    )
    manifest.write_json(manifest_path)

    return {
        "track": "hd_pixel",
        "hd_model_name": safe_name,
        "arch": model.arch,
        "role": model.role,
        "scale": model.scale,
        "align_to": model.align_to,
        "export_dir": str(export_dir),
        "onnx_path": str(onnx_path),
        "manifest_path": str(manifest_path),
        "total_bytes": total_bytes,
        "size_mb": round(total_bytes / (1024.0 * 1024.0), 3),
        "sha256": sha256,
        "parts": parts,
        "exporter": "legacy" if exported_legacy else "dynamo",
        "verification": verification,
        "manifest": manifest.model_dump(),
    }


def list_exported_hd_pixel_models(out_root: Path | str | None = None) -> list[dict[str, Any]]:
    root = Path(out_root) if out_root is not None else EXPORTS_DIR
    if not root.exists():
        return []
    out: list[dict[str, Any]] = []
    for mp in sorted(root.glob("*/hd_manifest.json")):
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
            out.append(
                {
                    "track": "hd_pixel",
                    "hd_model_name": data.get("modelName", mp.parent.name),
                    "arch": data.get("arch", "nafnet_lite_1x"),
                    "role": data.get("role", "restore_1x"),
                    "scale": int(data.get("scale", 1)),
                    "align_to": int(data.get("alignTo", 16)),
                    "export_dir": str(mp.parent),
                    "manifest_path": str(mp),
                    "onnx_path": str(mp.parent / "model_fp16.onnx"),
                    "total_bytes": int(data.get("totalBytes", 0)),
                    "size_mb": round(int(data.get("totalBytes", 0)) / (1024.0 * 1024.0), 3),
                    "sha256": data.get("sha256", ""),
                    "parts": data.get("parts", []),
                    "verification": data.get("verification", {}),
                }
            )
        except Exception:
            continue
    return out
