"""Step 2 differentiable Aperture renderer, golden verifier, and inverse fitting."""

from .aperture_torch import (
    ApertureTorchRenderer,
    render_aperture_torch,
    sliders_dict_to_tensor,
    sliders_tensor_to_dict,
)
from .golden_verify import generate_golden_samples, run_golden_verification
from .inverse_fit import (
    StylePrior,
    build_style_prior,
    check_pair_alignment,
    fit_dataset,
    fit_single_pair,
    load_fits,
    rgb_to_lab_torch,
    soft_histogram_torch,
    ssim_loss_torch,
    style_prior_loss,
)

__all__ = [
    "ApertureTorchRenderer",
    "render_aperture_torch",
    "sliders_dict_to_tensor",
    "sliders_tensor_to_dict",
    "generate_golden_samples",
    "run_golden_verification",
    "StylePrior",
    "build_style_prior",
    "check_pair_alignment",
    "fit_dataset",
    "fit_single_pair",
    "load_fits",
    "rgb_to_lab_torch",
    "soft_histogram_torch",
    "ssim_loss_torch",
    "style_prior_loss",
]
