"""Single-file FP32 Opset 17 ONNX exporter, verifier, and manifest for Track 2-A HD Policy."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import torch
from pydantic import BaseModel, Field

from ..config import EXPORTS_DIR, load_hd_contract
from ..dataset.store import sanitize_dataset_name
from .policy_model import HdPolicyMLP

MAX_HD_POLICY_SIZE_BYTES = 102_400  # < 100 KB target
HD_POLICY_SCHEMA_VERSION = "1.0.0"


class HdPolicyModelMeta(BaseModel):
    file: str = "hd_policy_model.onnx"
    opset: int = 17
    dtype: str = "float32"
    size_bytes: int = 0
    sha256: str = ""


class HdPolicyInputMeta(BaseModel):
    name: str = "hd_features"
    feature_spec: str = "aw_hd_diag_v1"
    shape: list[int] = Field(default_factory=lambda: [1, 36])
    normalization_embedded: bool = True
    feature_names: list[str]


class HdPolicyOutputMeta(BaseModel):
    name: str = "hd_params"
    shape: list[int]
    keys: list[str]
    ranges: dict[str, list[float]]
    aperture_targets: dict[str, str]
    safety_guards: dict[str, Any] = Field(default_factory=dict)


class HdPolicyTrainingStats(BaseModel):
    paired_count: int = 0
    prior_count: int = 0
    val_mae: float = 0.0
    golden_hd_feature_max_err: float = 0.0
    preference_rounds: int = 0


class HdPolicyManifest(BaseModel):
    schema_version: str = HD_POLICY_SCHEMA_VERSION
    track: str = "hd_policy"
    policy_name: str
    profile: Literal["hd_core9", "hd_full15"] = "hd_core9"
    compatible_app: str = "aperture-world-portrait-hd"
    model: HdPolicyModelMeta
    input: HdPolicyInputMeta
    output: HdPolicyOutputMeta
    training_stats: HdPolicyTrainingStats = Field(default_factory=HdPolicyTrainingStats)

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


def build_hd_policy_manifest(
    policy_name: str,
    profile: Literal["hd_core9", "hd_full15"],
    contract: dict[str, Any],
    model_meta: HdPolicyModelMeta,
    training_stats: Optional[HdPolicyTrainingStats] = None,
) -> HdPolicyManifest:
    keys: list[str] = list(contract["profiles"][profile])
    specs = contract["param_specs"]
    feat_spec = contract["feature_spec"]
    return HdPolicyManifest(
        schema_version=HD_POLICY_SCHEMA_VERSION,
        track="hd_policy",
        policy_name=policy_name,
        profile=profile,
        compatible_app=str(contract["compatible_app"]),
        model=model_meta,
        input=HdPolicyInputMeta(
            name="hd_features",
            feature_spec=str(feat_spec["name"]),
            shape=[1, int(feat_spec["dim"])],
            normalization_embedded=True,
            feature_names=list(feat_spec["feature_names"]),
        ),
        output=HdPolicyOutputMeta(
            name="hd_params",
            shape=[1, len(keys)],
            keys=keys,
            ranges={k: [float(specs[k]["min"]), float(specs[k]["max"])] for k in keys},
            aperture_targets={k: str(specs[k]["aperture_target"]) for k in keys},
            safety_guards=dict(contract.get("safety_guards", {})),
        ),
        training_stats=training_stats or HdPolicyTrainingStats(),
    )


def validate_hd_policy_manifest(data: dict[str, Any]) -> HdPolicyManifest:
    return HdPolicyManifest.model_validate(data)


def export_hd_policy_package(
    model: HdPolicyMLP,
    policy_name: str,
    *,
    out_root: Path | str | None = None,
    training_stats: Optional[HdPolicyTrainingStats] = None,
    opset: int = 17,
    verify: bool = True,
    max_size_bytes: int = MAX_HD_POLICY_SIZE_BYTES,
) -> dict[str, Any]:
    """Export HdPolicyMLP to exports/<policy_name>/{hd_policy_model.onnx, hd_policy_manifest.json}."""
    import onnx
    import onnxruntime as ort

    safe_name = sanitize_dataset_name(policy_name)
    root = Path(out_root) if out_root is not None else EXPORTS_DIR
    export_dir = root / safe_name
    export_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = export_dir / "hd_policy_model.onnx"
    manifest_path = export_dir / "hd_policy_manifest.json"

    for df in export_dir.glob(f"{onnx_path.name}.data*"):
        try:
            df.unlink()
        except OSError:
            pass

    cpu_model = copy.deepcopy(model).to("cpu").eval()
    dummy = torch.zeros((1, cpu_model.in_dim), dtype=torch.float32)

    exported_legacy = False
    try:
        torch.onnx.export(
            cpu_model,
            dummy,
            str(onnx_path),
            opset_version=opset,
            input_names=["hd_features"],
            output_names=["hd_params"],
            dynamic_axes={"hd_features": {0: "batch"}, "hd_params": {0: "batch"}},
            do_constant_folding=True,
            dynamo=False,
        )
        exported_legacy = True
    except Exception:
        torch.onnx.export(
            cpu_model,
            dummy,
            str(onnx_path),
            opset_version=opset,
            input_names=["hd_features"],
            output_names=["hd_params"],
            dynamic_shapes={"hd_features": {0: torch.export.Dim("batch", min=1, max=256)}},
            dynamo=True,
            external_data=False,
        )

    _inline_external_data_if_needed(onnx_path)
    sidecars = list(export_dir.glob(f"{onnx_path.name}.data*"))
    if sidecars:
        raise RuntimeError(f"Unexpected external data sidecar remained: {sidecars}")

    size_bytes = onnx_path.stat().st_size
    sha256 = _sha256_file(onnx_path)
    ort_max_abs_err = 0.0

    if verify:
        proto = onnx.load(str(onnx_path))
        onnx.checker.check_model(proto)
        if size_bytes >= max_size_bytes:
            raise ValueError(
                f"Exported HD policy ONNX size {size_bytes} bytes exceeds limit {max_size_bytes} bytes."
            )

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        contract = load_hd_contract()
        specs = contract["param_specs"]
        lo = np.array([float(specs[k]["min"]) for k in cpu_model.keys], dtype=np.float32)
        hi = np.array([float(specs[k]["max"]) for k in cpu_model.keys], dtype=np.float32)

        rng = np.random.default_rng(77)
        batches = [
            np.zeros((1, cpu_model.in_dim), dtype=np.float32),
            rng.uniform(0.0, 1.0, size=(1, cpu_model.in_dim)).astype(np.float32),
            rng.normal(0.5, 0.8, size=(4, cpu_model.in_dim)).astype(np.float32),
            rng.uniform(-0.5, 2.0, size=(4, cpu_model.in_dim)).astype(np.float32),
        ]
        for batch in batches:
            with torch.no_grad():
                pt_out = cpu_model(torch.from_numpy(batch)).numpy()
            ort_out = sess.run([out_name], {in_name: batch})[0]
            err = float(np.max(np.abs(pt_out - ort_out)))
            ort_max_abs_err = max(ort_max_abs_err, err)
            if err >= 1e-4:
                raise AssertionError(
                    f"HD policy ORT parity error {err:.3e} >= 1e-4 (profile={cpu_model.profile})."
                )
            if np.any(ort_out < lo - 1e-3) or np.any(ort_out > hi + 1e-3):
                raise AssertionError(
                    f"HD policy ORT output outside contract bounds (profile={cpu_model.profile})."
                )

    contract = load_hd_contract()
    manifest = build_hd_policy_manifest(
        policy_name=safe_name,
        profile=cpu_model.profile,  # type: ignore[arg-type]
        contract=contract,
        model_meta=HdPolicyModelMeta(
            file="hd_policy_model.onnx",
            opset=opset,
            dtype="float32",
            size_bytes=size_bytes,
            sha256=sha256,
        ),
        training_stats=training_stats or HdPolicyTrainingStats(),
    )
    validate_hd_policy_manifest(manifest.model_dump())
    manifest.write_json(manifest_path)

    return {
        "track": "hd_policy",
        "policy_name": safe_name,
        "profile": cpu_model.profile,
        "export_dir": str(export_dir),
        "onnx_path": str(onnx_path),
        "manifest_path": str(manifest_path),
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024.0, 2),
        "sha256": sha256,
        "opset": opset,
        "exporter": "legacy" if exported_legacy else "dynamo",
        "ort_max_abs_err": ort_max_abs_err,
        "manifest": manifest.model_dump(),
    }


def list_exported_hd_policies(out_root: Path | str | None = None) -> list[dict[str, Any]]:
    root = Path(out_root) if out_root is not None else EXPORTS_DIR
    if not root.exists():
        return []
    out: list[dict[str, Any]] = []
    for mp in sorted(root.glob("*/hd_policy_manifest.json")):
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
            out.append(
                {
                    "track": "hd_policy",
                    "policy_name": data.get("policy_name", mp.parent.name),
                    "profile": data.get("profile", "hd_core9"),
                    "export_dir": str(mp.parent),
                    "manifest_path": str(mp),
                    "onnx_path": str(mp.parent / data.get("model", {}).get("file", "hd_policy_model.onnx")),
                    "size_bytes": int(data.get("model", {}).get("size_bytes", 0)),
                    "size_kb": round(int(data.get("model", {}).get("size_bytes", 0)) / 1024.0, 2),
                    "sha256": data.get("model", {}).get("sha256", ""),
                    "training_stats": data.get("training_stats", {}),
                }
            )
        except Exception:
            continue
    return out
