"""style_manifest.json schema definition and validator for Step 3 ONNX exports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0.0"


class ModelMeta(BaseModel):
    file: str = "style_model.onnx"
    opset: int = 17
    dtype: str = "float32"
    size_bytes: int = 0
    sha256: str = ""


class ResizeMeta(BaseModel):
    width: int = 160
    height: int = 120
    mode: str = "stretch_bilinear"


class InputMeta(BaseModel):
    name: str = "features"
    feature_spec: str = "aw_160x120_v1"
    resize: ResizeMeta = Field(default_factory=ResizeMeta)
    shape: list[int] = Field(default_factory=lambda: [1, 68])
    normalization_embedded: bool = True
    feature_names: list[str]


class OutputMeta(BaseModel):
    name: str = "sliders"
    mode: Literal["direct", "residual_over_heuristic"] = "direct"
    shape: list[int]
    keys: list[str]
    ranges: dict[str, list[float]]
    vig_sign_convention: str = "negative_darkens_positive_brightens"


class TrainingStats(BaseModel):
    paired_count: int = 0
    reference_only_count: int = 0
    golden_feature_max_err: float = 0.0
    golden_parity_mae_u8: float = 0.0
    val_slider_mae: float = 0.0
    val_render_psnr_db: float = 0.0
    preference_rounds: int = 0


class StyleManifest(BaseModel):
    schema_version: str = SCHEMA_VERSION
    style_name: str
    profile: Literal["core13", "full40"] = "core13"
    compatible_app: str = "aperture-world-portrait-hd"
    model: ModelMeta
    input: InputMeta
    output: OutputMeta
    training_stats: TrainingStats = Field(default_factory=TrainingStats)

    def write_json(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path


def build_style_manifest(
    style_name: str,
    profile: Literal["core13", "full40"],
    contract: dict[str, Any],
    model_meta: ModelMeta,
    training_stats: TrainingStats | None = None,
    output_mode: Literal["direct", "residual_over_heuristic"] = "direct",
) -> StyleManifest:
    """Build a contract-verified StyleManifest for export."""
    keys: list[str] = list(contract["profiles"][profile])
    specs = contract["slider_specs"]
    ranges = {k: [float(specs[k]["min"]), float(specs[k]["max"])] for k in keys}
    feat_spec = contract["feature_spec"]
    return StyleManifest(
        schema_version=SCHEMA_VERSION,
        style_name=style_name,
        profile=profile,
        compatible_app=contract["compatible_app"],
        model=model_meta,
        input=InputMeta(
            name="features",
            feature_spec=feat_spec["name"],
            resize=ResizeMeta(
                width=int(feat_spec["width"]),
                height=int(feat_spec["height"]),
                mode=str(feat_spec["resize_mode"]),
            ),
            shape=[1, int(feat_spec["dim"])],
            normalization_embedded=True,
            feature_names=list(feat_spec["feature_names"]),
        ),
        output=OutputMeta(
            name="sliders",
            mode=output_mode,
            shape=[1, len(keys)],
            keys=keys,
            ranges=ranges,
            vig_sign_convention=str(contract["vig_sign_convention"]),
        ),
        training_stats=training_stats or TrainingStats(),
    )


def validate_style_manifest(data: dict[str, Any]) -> StyleManifest:
    """Validate an existing manifest dict against the StyleManifest schema."""
    return StyleManifest.model_validate(data)
