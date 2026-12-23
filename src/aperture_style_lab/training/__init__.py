"""Step 3 style predictor model, training, ONNX export, and DPO preference tuning."""

from .export_onnx import MAX_MODEL_SIZE_BYTES, export_style_package, list_exported_styles
from .model import StylePredictorMLP, load_checkpoint, save_checkpoint
from .preference import (
    PreferenceFeedbackRecord,
    append_feedback,
    feedback_log_path,
    generate_ab_candidates,
    load_feedback,
    summarize_feedback,
    tune_model_with_preferences,
)
from .train import model_checkpoint_path, train_style_model

__all__ = [
    "MAX_MODEL_SIZE_BYTES",
    "export_style_package",
    "list_exported_styles",
    "StylePredictorMLP",
    "load_checkpoint",
    "save_checkpoint",
    "PreferenceFeedbackRecord",
    "append_feedback",
    "feedback_log_path",
    "generate_ab_candidates",
    "load_feedback",
    "summarize_feedback",
    "tune_model_with_preferences",
    "model_checkpoint_path",
    "train_style_model",
]
