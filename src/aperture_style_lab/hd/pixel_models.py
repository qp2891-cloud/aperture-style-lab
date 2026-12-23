"""WebGPU-FP16-safe lightweight HD pixel models (NAFNet-Lite 1x & SPAN-Lite 2x).

Design safeguards addressing aperture-world-portrait-hd/engine/models.js & ai-worker.js:
  1. ONNX graph I/O ALWAYS stays float32 NCHW [1, 3, H, W] in [0, 1].
  2. ChannelNorm2d, AvgPool2d, and residual skip arithmetic ALWAYS execute in float32
     to prevent the WebGPU FP16 NaN/overflow artifacts observed in legacy NAFNet-GoPro-w32.
  3. SimpleGate clamps each half to [-128, 128] before multiplication so FP16 products
     never exceed 65504.
  4. Local AvgPool2d(5, stride=1, padding=2) replaces global AdaptiveAvgPool2d(1) in SCA
     so Hann-weighted tiled inference matches full-image inference with minimal seam error.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

HdArch = Literal["nafnet_lite_1x", "span_lite_2x"]


class ChannelNorm2d(nn.Module):
    """Per-pixel channel LayerNorm computed strictly in FP32 for WebGPU-FP16 stability."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.to(torch.float32)
        mu = xf.mean(dim=1, keepdim=True)
        var = ((xf - mu) ** 2).mean(dim=1, keepdim=True)
        y = (xf - mu) * torch.rsqrt(var + self.eps) * self.weight + self.bias
        return y.to(orig_dtype)


class SimpleGate(nn.Module):
    """Bounded SimpleGate preventing FP16 product overflow (max 128*128 = 16384 < 65504)."""

    def __init__(self, clamp_val: float = 128.0) -> None:
        super().__init__()
        self.clamp_val = clamp_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        x1 = x1.clamp(-self.clamp_val, self.clamp_val)
        x2 = x2.clamp(-self.clamp_val, self.clamp_val)
        return x1 * x2


class LocalNAFBlock(nn.Module):
    """Lightweight NAFNet block with local spatial SCA (no global avg pool tile drift)."""

    def __init__(self, channels: int, dw_expand: int = 2, ffn_expand: int = 2, sca_kernel: int = 5) -> None:
        super().__init__()
        dw_ch = channels * dw_expand
        ffn_ch = channels * ffn_expand

        self.norm1 = ChannelNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(
            dw_ch,
            dw_ch,
            kernel_size=3,
            padding=1,
            padding_mode="reflect",
            groups=dw_ch,
            bias=True,
        )
        self.sg1 = SimpleGate(clamp_val=128.0)
        self.sca_pool = nn.AvgPool2d(kernel_size=sca_kernel, stride=1, padding=sca_kernel // 2)
        self.sca_conv = nn.Conv2d(dw_ch // 2, dw_ch // 2, kernel_size=1, bias=True)
        self.conv3 = nn.Conv2d(dw_ch // 2, channels, kernel_size=1, bias=True)

        self.norm2 = ChannelNorm2d(channels)
        self.conv4 = nn.Conv2d(channels, ffn_ch, kernel_size=1, bias=True)
        self.sg2 = SimpleGate(clamp_val=128.0)
        self.conv5 = nn.Conv2d(ffn_ch // 2, channels, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1, dtype=torch.float32))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1, dtype=torch.float32))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg1(x)
        s = self.sca_pool(x.to(torch.float32)).to(x.dtype)
        s = self.sca_conv(s)
        x = x * torch.sigmoid(s.to(torch.float32)).to(x.dtype)
        x = self.conv3(x)
        y = (inp.to(torch.float32) + x.to(torch.float32) * self.beta).to(inp.dtype)

        z = self.norm2(y)
        z = self.conv4(z)
        z = self.sg2(z)
        z = self.conv5(z)
        return (y.to(torch.float32) + z.to(torch.float32) * self.gamma).to(inp.dtype)


class NAFNetLite1x(nn.Module):
    """Compact 3-stage NAFNet 1x restoration model (~1.9-2.2 MB FP16 ONNX at width=24)."""

    arch: str = "nafnet_lite_1x"
    role: str = "restore_1x"
    scale: int = 1
    align_to: int = 16

    def __init__(
        self,
        width: int = 24,
        enc_blks: tuple[int, ...] = (1, 1, 2),
        mid_blks: int = 2,
        dec_blks: tuple[int, ...] = (1, 1, 1),
    ) -> None:
        super().__init__()
        self.width = width
        self.enc_blks = tuple(int(v) for v in enc_blks)
        self.mid_blks = int(mid_blks)
        self.dec_blks = tuple(int(v) for v in dec_blks)
        self._fp16_conv = False

        self.intro = nn.Conv2d(3, width, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        chan = width
        for n_blk in self.enc_blks:
            self.encoders.append(nn.Sequential(*[LocalNAFBlock(chan) for _ in range(n_blk)]))
            self.downs.append(nn.Conv2d(chan, chan * 2, kernel_size=2, stride=2, bias=True))
            chan *= 2

        self.middle = nn.Sequential(*[LocalNAFBlock(chan) for _ in range(self.mid_blks)])

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for n_blk in self.dec_blks:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            chan //= 2
            self.decoders.append(nn.Sequential(*[LocalNAFBlock(chan) for _ in range(n_blk)]))

        self.ending = nn.Conv2d(width, 3, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        nn.init.normal_(self.ending.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.ending.bias)

    def get_config(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "width": self.width,
            "enc_blks": list(self.enc_blks),
            "mid_blks": self.mid_blks,
            "dec_blks": list(self.dec_blks),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.to(torch.float32)
        h = self.intro(x_f32.to(torch.float16) if self._fp16_conv else x_f32)
        skips: list[torch.Tensor] = []
        for enc, down in zip(self.encoders, self.downs):
            h = enc(h)
            skips.append(h)
            h = down(h)
        h = self.middle(h)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            h = up(h)
            h = h + skip
            h = dec(h)
        delta = self.ending(h).to(torch.float32)
        return (x_f32 + delta).clamp(0.0, 1.0)

    def to_fp16_export_copy(self) -> "NAFNetLite1x":
        """Clone with FP16 Conv2d weights and FP32 I/O + norms + AvgPool + residual skip."""
        m = copy.deepcopy(self).to("cpu").eval()
        for mod in m.modules():
            if isinstance(mod, nn.Conv2d):
                mod.half()
        m._fp16_conv = True
        return m


class SPABLite(nn.Module):
    """Lightweight Swift Parameter-free Attention Block for SPAN-Lite 2x SR."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        self.c2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        self.c3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode="reflect", bias=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out1 = F.silu(self.c1(x))
        out2 = F.silu(self.c2(out1))
        out3 = self.c3(out2)
        gate = torch.sigmoid(out3.to(torch.float32)).to(x.dtype) - 0.5
        out = (x + out3) * (1.0 + gate)
        return out, out1


class SPANLite2x(nn.Module):
    """Compact 2x portrait super-resolution model (~0.8-1.2 MB FP16 ONNX at channels=40)."""

    arch: str = "span_lite_2x"
    role: str = "sr2x"
    scale: int = 2
    align_to: int = 8

    def __init__(self, channels: int = 40, num_blocks: int = 4) -> None:
        super().__init__()
        self.channels = int(channels)
        self.num_blocks = int(num_blocks)
        self._fp16_conv = False

        self.conv_in = nn.Conv2d(3, self.channels, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        self.blocks = nn.ModuleList([SPABLite(self.channels) for _ in range(self.num_blocks)])
        self.conv_mid = nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        self.conv_fuse = nn.Conv2d(self.channels * 3, self.channels, kernel_size=1, bias=True)
        self.up_conv = nn.Conv2d(self.channels, 3 * 4, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        self.ps = nn.PixelShuffle(2)

        nn.init.normal_(self.up_conv.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.up_conv.bias)

    def get_config(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "channels": self.channels,
            "num_blocks": self.num_blocks,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.to(torch.float32)
        feat0 = self.conv_in(x_f32.to(torch.float16) if self._fp16_conv else x_f32)
        h = feat0
        first_mid = feat0
        for idx, blk in enumerate(self.blocks):
            h, out1 = blk(h)
            if idx == 0:
                first_mid = out1
        h_mid = self.conv_mid(h)
        fused = self.conv_fuse(torch.cat([feat0, first_mid, h_mid], dim=1))
        delta = self.ps(self.up_conv(fused)).to(torch.float32)
        base = F.interpolate(x_f32, scale_factor=2.0, mode="bilinear", align_corners=False)
        return (base + delta).clamp(0.0, 1.0)

    def to_fp16_export_copy(self) -> "SPANLite2x":
        m = copy.deepcopy(self).to("cpu").eval()
        for mod in m.modules():
            if isinstance(mod, nn.Conv2d):
                mod.half()
        m._fp16_conv = True
        return m


def build_hd_pixel_model(arch: str = "nafnet_lite_1x", **kwargs: Any) -> NAFNetLite1x | SPANLite2x:
    if arch == "nafnet_lite_1x":
        return NAFNetLite1x(
            width=int(kwargs.get("width", 24)),
            enc_blks=tuple(kwargs.get("enc_blks", (1, 1, 2))),
            mid_blks=int(kwargs.get("mid_blks", 2)),
            dec_blks=tuple(kwargs.get("dec_blks", (1, 1, 1))),
        )
    if arch == "span_lite_2x":
        return SPANLite2x(
            channels=int(kwargs.get("channels", 40)),
            num_blocks=int(kwargs.get("num_blocks", 4)),
        )
    raise ValueError(f"Unsupported HD pixel architecture '{arch}'. Expected 'nafnet_lite_1x' or 'span_lite_2x'.")


def save_hd_pixel_checkpoint(
    model: NAFNetLite1x | SPANLite2x,
    path: Path | str,
    meta: Optional[dict[str, Any]] = None,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0.0",
        "arch": model.get_config(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": meta or {},
    }
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    return out_path


def load_hd_pixel_checkpoint(
    path: Path | str,
    device: str | torch.device = "cpu",
) -> tuple[NAFNetLite1x | SPANLite2x, dict[str, Any]]:
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"HD pixel checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(payload, dict) and "arch" in payload and "state_dict" in payload:
        cfg = dict(payload["arch"])
        arch = cfg.pop("arch")
        model = build_hd_pixel_model(arch, **cfg)
        model.load_state_dict(payload["state_dict"], strict=True)
        meta = dict(payload.get("meta", {}))
    else:
        raise ValueError("Unsupported checkpoint format; expected dict with 'arch' and 'state_dict'.")
    model.to(device)
    model.eval()
    return model, meta
