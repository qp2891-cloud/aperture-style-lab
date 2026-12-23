"""Hybrid restoration losses: Charbonnier + Multi-Scale Scharr Edge + Perceptual + Skin Texture."""

from __future__ import annotations

import importlib.util
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def detect_perceptual_backend() -> dict[str, Any]:
    """Detect optional lpips/torchvision perceptual loss availability without downloads."""
    has_lpips = importlib.util.find_spec("lpips") is not None
    has_tv = importlib.util.find_spec("torchvision") is not None
    if has_lpips:
        active = "lpips"
    elif has_tv:
        active = "torchvision_vgg16"
    else:
        active = "builtin_freq_ssim"
    return {
        "active": active,
        "lpips_installed": has_lpips,
        "torchvision_installed": has_tv,
        "fallback": "builtin_freq_ssim",
    }


def _to_luma(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def _ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_p = F.avg_pool2d(pred, kernel_size=7, stride=1, padding=3)
    mu_t = F.avg_pool2d(target, kernel_size=7, stride=1, padding=3)
    sig_p = (F.avg_pool2d(pred * pred, kernel_size=7, stride=1, padding=3) - mu_p * mu_p).clamp_min(0.0)
    sig_t = (F.avg_pool2d(target * target, kernel_size=7, stride=1, padding=3) - mu_t * mu_t).clamp_min(0.0)
    sig_pt = F.avg_pool2d(pred * target, kernel_size=7, stride=1, padding=3) - mu_p * mu_t
    ssim_map = ((2.0 * mu_p * mu_t + c1) * (2.0 * sig_pt + c2)) / (
        (mu_p * mu_p + mu_t * mu_t + c1) * (sig_p + sig_t + c2) + 1e-8
    )
    return (1.0 - ssim_map).clamp(0.0, 2.0).mean()


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps_sq = eps * eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((pred - target) ** 2 + self.eps_sq).mean()


class MultiScaleScharrEdgeLoss(nn.Module):
    """Multi-scale Scharr gradient L1 preserving eyelashes, iris, and hair strand crispness."""

    def __init__(self) -> None:
        super().__init__()
        kx = torch.tensor([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]], dtype=torch.float32) / 16.0
        ky = kx.t().contiguous()
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))

    def _edge_mag(self, y: torch.Tensor) -> torch.Tensor:
        yp = F.pad(y, (1, 1, 1, 1), mode="reflect")
        gx = F.conv2d(yp, self.kx)
        gy = F.conv2d(yp, self.ky)
        return torch.sqrt(gx * gx + gy * gy + 1e-8)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        yp = _to_luma(pred.to(torch.float32))
        yt = _to_luma(target.to(torch.float32))
        l1 = F.l1_loss(self._edge_mag(yp), self._edge_mag(yt))
        if yp.shape[-1] >= 16 and yp.shape[-2] >= 16:
            yp2 = F.avg_pool2d(yp, 2)
            yt2 = F.avg_pool2d(yt, 2)
            l2 = F.l1_loss(self._edge_mag(yp2), self._edge_mag(yt2))
            return 0.65 * l1 + 0.35 * l2
        return l1


class BuiltinFrequencySSIMPerceptualLoss(nn.Module):
    """Zero-download perceptual fallback: 2-scale SSIM + 2D FFT log-mag + Laplacian pyramid."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.to(torch.float32)
        t = target.to(torch.float32)
        s1 = _ssim_loss(p, t)
        if p.shape[-1] >= 32 and p.shape[-2] >= 32:
            s2 = _ssim_loss(F.avg_pool2d(p, 2), F.avg_pool2d(t, 2))
            ssim_term = 0.65 * s1 + 0.35 * s2
        else:
            ssim_term = s1

        # 2D FFT log-magnitude L1
        fp = torch.log1p(torch.abs(torch.fft.rfft2(p, norm="ortho")))
        ft = torch.log1p(torch.abs(torch.fft.rfft2(t, norm="ortho")))
        fft_term = F.l1_loss(fp, ft)

        # 3-level Laplacian pyramid L1
        lap_loss = torch.zeros((), device=p.device, dtype=torch.float32)
        cur_p, cur_t = p, t
        for _ in range(3):
            if cur_p.shape[-1] < 8 or cur_p.shape[-2] < 8:
                break
            down_p = F.avg_pool2d(cur_p, 2)
            down_t = F.avg_pool2d(cur_t, 2)
            up_p = F.interpolate(down_p, size=cur_p.shape[-2:], mode="bilinear", align_corners=False)
            up_t = F.interpolate(down_t, size=cur_t.shape[-2:], mode="bilinear", align_corners=False)
            lap_loss = lap_loss + F.l1_loss(cur_p - up_p, cur_t - up_t)
            cur_p, cur_t = down_p, down_t

        return 0.50 * ssim_term + 0.25 * fft_term + 0.25 * (lap_loss / 3.0)


class HybridPerceptualLoss(nn.Module):
    """Auto-uses lpips / torchvision VGG16 when installed & loadable; else built-in freq+SSIM."""

    def __init__(self, mode: str = "auto") -> None:
        super().__init__()
        self.fallback = BuiltinFrequencySSIMPerceptualLoss()
        self.backend_name = "builtin_freq_ssim"
        self.ext_net: nn.Module | None = None

        if mode in ("auto", "lpips") and importlib.util.find_spec("lpips") is not None:
            try:
                import lpips  # type: ignore[import-not-found]

                net = lpips.LPIPS(net="alex").eval()
                for p in net.parameters():
                    p.requires_grad_(False)
                self.ext_net = net
                self.backend_name = "lpips"
                return
            except Exception:
                pass

        if mode in ("auto", "torchvision") and importlib.util.find_spec("torchvision") is not None:
            try:
                from torchvision.models import VGG16_Weights, vgg16  # type: ignore[import-not-found]

                feats = vgg16(weights=VGG16_Weights.DEFAULT).features[:16].eval()
                for p in feats.parameters():
                    p.requires_grad_(False)
                self.ext_net = feats
                self.backend_name = "torchvision_vgg16"
                return
            except Exception:
                pass

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.ext_net is not None and self.backend_name == "lpips":
            p = pred.to(torch.float32) * 2.0 - 1.0
            t = target.to(torch.float32) * 2.0 - 1.0
            return self.ext_net(p, t).mean()
        if self.ext_net is not None and self.backend_name == "torchvision_vgg16":
            mean = pred.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = pred.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            fp = self.ext_net((pred.to(torch.float32) - mean) / std)
            ft = self.ext_net((target.to(torch.float32) - mean) / std)
            return F.l1_loss(fp, ft)
        return self.fallback(pred, target)


class SkinMicroTextureLoss(nn.Module):
    """Asymmetric anti-plastic skin loss matching YCbCr skin locus from diagnostics.js."""

    def __init__(self) -> None:
        super().__init__()
        lap = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]], dtype=torch.float32)
        self.register_buffer("lap", lap.view(1, 1, 3, 3))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.to(torch.float32) * 255.0
        t = target.to(torch.float32) * 255.0
        yt = 0.299 * t[:, 0:1] + 0.587 * t[:, 1:2] + 0.114 * t[:, 2:3]
        cb = -0.1687 * t[:, 0:1] - 0.3313 * t[:, 1:2] + 0.5 * t[:, 2:3]
        cr = 0.5 * t[:, 0:1] - 0.4187 * t[:, 1:2] - 0.0813 * t[:, 2:3]
        # Soft skin locus mask matching diagnostics.js: cb in [-51, -1], cr in [5, 45], y in (55, 230)
        mask = (
            torch.sigmoid((cb + 51.0) * 0.4)
            * torch.sigmoid((-1.0 - cb) * 0.4)
            * torch.sigmoid((cr - 5.0) * 0.4)
            * torch.sigmoid((45.0 - cr) * 0.4)
            * torch.sigmoid((yt - 55.0) * 0.25)
            * torch.sigmoid((230.0 - yt) * 0.25)
        )
        mass = mask.sum()
        if float(mass.detach().item()) < 8.0:
            return torch.zeros((), device=pred.device, dtype=torch.float32)

        yp = _to_luma(pred.to(torch.float32))
        yt_n = _to_luma(target.to(torch.float32))
        lp = torch.abs(F.conv2d(F.pad(yp, (1, 1, 1, 1), mode="reflect"), self.lap))
        lt = torch.abs(F.conv2d(F.pad(yt_n, (1, 1, 1, 1), mode="reflect"), self.lap))

        # Asymmetric penalty: penalize over-smoothing (lt > lp) 2x stronger than slight extra grain
        under_tex = F.relu(lt - lp)
        over_tex = F.relu(lp - lt)
        loss_map = (2.0 * under_tex + 0.5 * over_tex) * mask
        return loss_map.sum() / (mass + 1e-6)


class HdRestorationLoss(nn.Module):
    """Combined Track 2-B loss."""

    def __init__(
        self,
        *,
        w_char: float = 1.0,
        w_edge: float = 0.20,
        w_perc: float = 0.10,
        w_skin: float = 0.15,
        perceptual_mode: str = "auto",
    ) -> None:
        super().__init__()
        self.w_char = w_char
        self.w_edge = w_edge
        self.w_perc = w_perc
        self.w_skin = w_skin
        self.char_loss = CharbonnierLoss()
        self.edge_loss = MultiScaleScharrEdgeLoss()
        self.perc_loss = HybridPerceptualLoss(mode=perceptual_mode)
        self.skin_loss = SkinMicroTextureLoss()

    @property
    def perceptual_backend(self) -> str:
        return self.perc_loss.backend_name

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        lc = self.char_loss(pred, target)
        le = self.edge_loss(pred, target)
        lp = self.perc_loss(pred, target)
        ls = self.skin_loss(pred, target)
        total = self.w_char * lc + self.w_edge * le + self.w_perc * lp + self.w_skin * ls
        return total, {
            "total": float(total.detach().item()),
            "char": float(lc.detach().item()),
            "edge": float(le.detach().item()),
            "perc": float(lp.detach().item()),
            "skin": float(ls.detach().item()),
        }
