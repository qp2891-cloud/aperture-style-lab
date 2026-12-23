"""PyTorch differentiable 1:1 renderer for Aperture World Portrait HD.

Mirrors contracts/reference_tone_renderer.js and aperture-world-portrait-hd
(applyTonePassToCtx + ColorTools 8-band HSL/parametric curve + applyDetailDenoise).

Modes:
  - exact_js=True:  exact discrete LUT rounding / boolean guards for golden verification.
  - exact_js=False: smooth, NaN-free differentiable path for GPU inverse fitting & training.
"""

from __future__ import annotations

import math
from typing import Mapping, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import DEFAULT_PROFILE, get_profile_keys, load_contract

TONE_KEYS = ("exp", "con", "high", "shad", "white", "black", "sat", "vib", "temp", "tint")
HSL_BAND_IDS = ("red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta")
HSL_CENTERS_VAL = (0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 275.0, 320.0)
CURVE_KEYS = ("curve_hl", "curve_lt", "curve_dk")
EPS = 1e-4


def _round_half_up_torch(x: torch.Tensor) -> torch.Tensor:
    return torch.floor(x + 0.5)


def _round_half_up_int(x: float) -> int:
    return int(math.floor(x + 0.5))


def sliders_dict_to_tensor(
    sliders: Mapping[str, float],
    profile: str = DEFAULT_PROFILE,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Pack a slider dict into a (1, D) tensor ordered by the contract profile."""
    keys = get_profile_keys(profile)
    contract = load_contract()
    specs = contract["slider_specs"]
    vals = []
    for k in keys:
        lo = float(specs[k]["min"])
        hi = float(specs[k]["max"])
        v = float(sliders.get(k, 0.0))
        vals.append(max(lo, min(hi, v)))
    return torch.tensor([vals], device=device, dtype=dtype)


def sliders_tensor_to_dict(
    tensor: torch.Tensor,
    profile: str = DEFAULT_PROFILE,
    round_values: bool = False,
) -> dict[str, float]:
    """Unpack a (D,) or (1, D) tensor into a contract-clamped slider dict."""
    keys = get_profile_keys(profile)
    contract = load_contract()
    specs = contract["slider_specs"]
    flat = tensor.detach().cpu().reshape(-1)
    if flat.numel() != len(keys):
        raise ValueError(f"Expected {len(keys)} sliders for profile '{profile}', got {flat.numel()}.")
    out: dict[str, float] = {}
    for k, val in zip(keys, flat.tolist()):
        lo = float(specs[k]["min"])
        hi = float(specs[k]["max"])
        clamped = max(lo, min(hi, float(val)))
        out[k] = float(round(clamped, 2)) if round_values else clamped
    return out


def _soft_protect_highlights(
    r: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    trigger: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    k = 0.80
    h = 0.175
    mx = torch.maximum(torch.maximum(r, g), b)
    over = (mx - k).clamp_min(0.0)
    soft_mx = k + h * (over / (over + h))
    sc = soft_mx / mx.clamp_min(1e-6)
    nr = r * sc
    ng = g * sc
    nb = b * sc
    desat = ((over - 0.10) / 0.85).clamp(0.0, 0.48)
    nr = nr + (soft_mx - nr) * desat
    ng = ng + (soft_mx - ng) * desat
    nb = nb + (soft_mx - nb) * desat
    active = mx > trigger
    return (
        torch.where(active, nr, r),
        torch.where(active, ng, g),
        torch.where(active, nb, b),
    )


def _hue_to_rgb(p: torch.Tensor, q: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    tw = torch.remainder(t, 1.0)
    c1 = p + (q - p) * 6.0 * tw
    c2 = q
    c3 = p + (q - p) * (2.0 / 3.0 - tw) * 6.0
    out = torch.where(tw < 2.0 / 3.0, c3, p)
    out = torch.where(tw < 0.5, c2, out)
    out = torch.where(tw < 1.0 / 6.0, c1, out)
    return out


def _bell_torch(u: torch.Tensor, center: float, radius: float) -> torch.Tensor:
    d = torch.abs(u - center)
    return torch.where(
        d >= radius,
        torch.zeros_like(u),
        0.5 * (1.0 + torch.cos(math.pi * d / radius)),
    )


class ApertureTorchRenderer(nn.Module):
    """Differentiable PyTorch renderer mirroring Aperture World Portrait HD."""

    def __init__(self, profile: str = DEFAULT_PROFILE) -> None:
        super().__init__()
        self.profile = profile
        self.keys = get_profile_keys(profile)
        self.key_to_idx = {k: i for i, k in enumerate(self.keys)}
        self.register_buffer("hsl_centers", torch.tensor(HSL_CENTERS_VAL, dtype=torch.float32))
        self._vig_cache: dict[tuple[int, int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_vig_ramps(
        self,
        h: int,
        w: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cache_key = (h, w, str(device), dtype)
        cached = self._vig_cache.get(cache_key)
        if cached is not None:
            return cached
        cy = h * 0.5
        cx = w * 0.5
        r_out = math.hypot(cx, cy)
        r_in = r_out * 0.28
        r_span = max(1e-6, r_out * 1.04 - r_in)

        ys = (torch.arange(h, device=device, dtype=dtype) + 0.5 - cy)[:, None]
        xs = (torch.arange(w, device=device, dtype=dtype) + 0.5 - cx)[None, :]
        dist = torch.sqrt(xs * xs + ys * ys + 1e-12)
        t = ((dist - r_in) / r_span).clamp(0.0, 1.0)

        ramp_dark = torch.where(
            t <= 0.65,
            (t / 0.65) * 0.32,
            0.32 + ((t - 0.65) / 0.35) * 0.68,
        )[None, None, :, :]
        ramp_bright = torch.where(
            t <= 0.70,
            (t / 0.70) * 0.28,
            0.28 + ((t - 0.70) / 0.30) * 0.72,
        )[None, None, :, :]
        if len(self._vig_cache) >= 16:
            self._vig_cache.clear()
        self._vig_cache[cache_key] = (ramp_dark, ramp_bright)
        return ramp_dark, ramp_bright

    def _col(self, s_mat: torch.Tensor, key: str, bsz: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        idx = self.key_to_idx.get(key)
        if idx is None:
            return torch.zeros((bsz, 1, 1), device=device, dtype=dtype)
        return s_mat[:, idx].view(bsz, 1, 1)

    def _coerce_sliders(
        self,
        sliders: Union[torch.Tensor, Mapping[str, float]],
        bsz: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if isinstance(sliders, Mapping):
            t = sliders_dict_to_tensor(sliders, profile=self.profile, device=device, dtype=dtype)
            if t.shape[0] == 1 and bsz > 1:
                t = t.expand(bsz, -1)
            return t
        if sliders.ndim == 1:
            t = sliders.unsqueeze(0)
        else:
            t = sliders
        if t.shape[0] == 1 and bsz > 1:
            t = t.expand(bsz, -1)
        if t.shape[1] != len(self.keys):
            raise ValueError(f"Expected {len(self.keys)} sliders for profile '{self.profile}', got {t.shape[1]}.")
        return t.to(device=device, dtype=dtype)

    def _apply_hsl_batch(
        self,
        r: torch.Tensor,
        g: torch.Tensor,
        b: torch.Tensor,
        s_mat: torch.Tensor,
        exact_js: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, h, w = r.shape
        device, dtype = r.device, r.dtype

        hsl_h = torch.stack(
            [self._col(s_mat, f"hsl_h_{bid}", bsz, device, dtype).view(bsz) for bid in HSL_BAND_IDS], dim=1
        )
        hsl_s = torch.stack(
            [self._col(s_mat, f"hsl_s_{bid}", bsz, device, dtype).view(bsz) for bid in HSL_BAND_IDS], dim=1
        )
        hsl_l = torch.stack(
            [self._col(s_mat, f"hsl_l_{bid}", bsz, device, dtype).view(bsz) for bid in HSL_BAND_IDS], dim=1
        )

        mx = torch.maximum(torch.maximum(r, g), b)
        mn = torch.minimum(torch.minimum(r, g), b)
        d = mx - mn
        l = (mx + mn) * 0.5
        denom = torch.where(l > 0.5, 2.0 - mx - mn, mx + mn)
        safe_d = d.clamp_min(1e-6)
        safe_denom = denom.clamp_min(1e-6)
        s = torch.where(d <= 1e-6, torch.zeros_like(d), d / safe_denom)

        h_r = (g - b) / safe_d + torch.where(g < b, 6.0, 0.0)
        h_g = (b - r) / safe_d + 2.0
        h_b = (r - g) / safe_d + 4.0
        h_seg = torch.where(mx == r, h_r, torch.where(mx == g, h_g, h_b))
        h_deg = torch.remainder(h_seg * 60.0 + 360.0, 360.0)
        s_tap = (s / 0.08).clamp(0.0, 1.0)

        centers = self.hsl_centers.to(device=device, dtype=dtype)
        last_c = centers[-1]
        wrap_span = 360.0 - last_c + centers[0]

        i_a = torch.full_like(h_deg, 7, dtype=torch.long)
        i_b = torch.zeros_like(h_deg, dtype=torch.long)
        span = torch.full_like(h_deg, float(wrap_span.item()))
        dist = torch.where(h_deg >= last_c, h_deg - last_c, h_deg + (360.0 - last_c))

        for bi in range(7):
            c0 = centers[bi]
            c1 = centers[bi + 1]
            in_seg = (h_deg >= c0) & (h_deg < c1)
            i_a = torch.where(in_seg, torch.full_like(i_a, bi), i_a)
            i_b = torch.where(in_seg, torch.full_like(i_b, bi + 1), i_b)
            span = torch.where(in_seg, (c1 - c0).expand_as(span), span)
            dist = torch.where(in_seg, h_deg - c0, dist)

        t = (dist / span.clamp_min(1e-6)).clamp(0.0, 1.0)
        w_b = 0.5 * (1.0 - torch.cos(math.pi * t))
        w_a = 1.0 - w_b

        ia_flat = i_a.reshape(bsz, -1)
        ib_flat = i_b.reshape(bsz, -1)
        wa_flat = w_a.reshape(bsz, -1)
        wb_flat = w_b.reshape(bsz, -1)

        dh = (wa_flat * torch.gather(hsl_h, 1, ia_flat) + wb_flat * torch.gather(hsl_h, 1, ib_flat)).view(bsz, h, w) * 0.30
        ds = (wa_flat * torch.gather(hsl_s, 1, ia_flat) + wb_flat * torch.gather(hsl_s, 1, ib_flat)).view(bsz, h, w) / 100.0
        dl = (wa_flat * torch.gather(hsl_l, 1, ia_flat) + wb_flat * torch.gather(hsl_l, 1, ib_flat)).view(bsz, h, w) / 100.0

        h2 = torch.remainder(h_deg + dh + 360.0, 360.0)
        s2_pos = s + (1.0 - s) * ds * 0.85 * s_tap
        s2_neg = s * (1.0 + ds)
        s2 = torch.where(ds >= 0.0, s2_pos, s2_neg).clamp(0.0, 1.0)
        l2 = (l + dl * 0.42 * (1.0 - torch.abs(2.0 * l - 1.0) * 0.65) * s_tap).clamp(0.0, 1.0)

        q = torch.where(l2 < 0.5, l2 * (1.0 + s2), l2 + s2 - l2 * s2)
        p = 2.0 * l2 - q
        hn = h2 / 360.0
        out_r = torch.where(s2 <= 1e-6, l2, _hue_to_rgb(p, q, hn + 1.0 / 3.0).clamp(0.0, 1.0))
        out_g = torch.where(s2 <= 1e-6, l2, _hue_to_rgb(p, q, hn).clamp(0.0, 1.0))
        out_b = torch.where(s2 <= 1e-6, l2, _hue_to_rgb(p, q, hn - 1.0 / 3.0).clamp(0.0, 1.0))

        if exact_js:
            shift_active = (torch.abs(dh) > EPS) | (torch.abs(ds) > EPS) | (torch.abs(dl) > EPS)
            valid = (s >= 0.006) & (d > 1e-6) & shift_active
        else:
            valid = (s >= 0.006) & (d > 1e-6)

        return (
            torch.where(valid, out_r, r),
            torch.where(valid, out_g, g),
            torch.where(valid, out_b, b),
        )

    def forward(
        self,
        img: torch.Tensor,
        sliders: Union[torch.Tensor, Mapping[str, float]],
        exact_js: bool = False,
        include_detail: bool = True,
    ) -> torch.Tensor:
        """Render img (B,3,H,W) in [0,1] with contract sliders."""
        if img.ndim != 4 or img.shape[1] != 3:
            raise ValueError(f"Expected image tensor (B, 3, H, W), got {tuple(img.shape)}.")
        bsz, _, h, w = img.shape
        device, dtype = img.device, img.dtype
        s_mat = self._coerce_sliders(sliders, bsz, device, dtype)

        r = img[:, 0, :, :]
        g = img[:, 1, :, :]
        b = img[:, 2, :, :]

        exp = self._col(s_mat, "exp", bsz, device, dtype)
        con = self._col(s_mat, "con", bsz, device, dtype)
        high = self._col(s_mat, "high", bsz, device, dtype) / 100.0
        shad = self._col(s_mat, "shad", bsz, device, dtype) / 100.0
        white = self._col(s_mat, "white", bsz, device, dtype) / 100.0
        black = self._col(s_mat, "black", bsz, device, dtype) / 100.0
        sat = self._col(s_mat, "sat", bsz, device, dtype) / 100.0
        vib = self._col(s_mat, "vib", bsz, device, dtype) / 100.0
        tmp = self._col(s_mat, "temp", bsz, device, dtype) / 100.0
        tnt = self._col(s_mat, "tint", bsz, device, dtype) / 100.0

        # Determine hasTone per batch element (used for exact_js pass gating)
        tone_stack = torch.stack([self._col(s_mat, k, bsz, device, dtype).view(bsz) for k in TONE_KEYS], dim=1)
        has_tone_b = (tone_stack != 0.0).any(dim=1).view(bsz, 1, 1)

        # Save original in case hasTone is false for exact_js
        r0, g0, b0 = r, g, b

        # 1. Exposure
        exp_mul = torch.pow(2.0, exp / 65.0)
        r = r * exp_mul
        g = g * exp_mul
        b = b * exp_mul

        # 2. White / Black
        w_pt = 1.0 - white * 0.18
        b_pt = -black * 0.14
        wb_span = (w_pt - b_pt).clamp_min(0.25)
        r = (r - b_pt) / wb_span
        g = (g - b_pt) / wb_span
        b = (b - b_pt) / wb_span

        # 3. Highlight / Shadow (asymmetric exponents matching index.html:18340)
        lum = r * 0.299 + g * 0.587 + b * 0.114
        if exact_js:
            u = torch.floor(lum.clamp(0.0, 1.0) * 255.0) / 255.0
            sh_pos = shad * torch.pow((1.0 - u).clamp_min(0.0), 2.35) * 0.41
            sh_neg = shad * torch.pow((1.0 - u).clamp_min(0.0), 1.85) * 0.36
            hi_c = high * torch.pow(u.clamp_min(0.0), 1.75) * 0.36
        else:
            u = lum.clamp(0.0, 1.0)
            one_minus_u = (1.0 - u).clamp_min(1e-6)
            u_safe = u.clamp_min(1e-6)
            sh_pos = shad * torch.pow(one_minus_u, 2.35) * 0.41
            sh_neg = shad * torch.pow(one_minus_u, 1.85) * 0.36
            hi_c = high * torch.pow(u_safe, 1.75) * 0.36
        sh_c = torch.where(shad > 0.0, sh_pos, sh_neg)
        d_l = sh_c + hi_c
        r = r + d_l
        g = g + d_l
        b = b + d_l

        # 4. Contrast
        con_mul = 1.0 + con / 100.0
        r = (r - 0.5) * con_mul + 0.5
        g = (g - 0.5) * con_mul + 0.5
        b = (b - 0.5) * con_mul + 0.5

        # 5. Temp / Tint
        r = r + tmp * 0.11 + tnt * 0.06
        g = g - tnt * 0.07
        b = b - tmp * 0.11 + tnt * 0.06

        # 6. Vibrance (with skin tone protection)
        mx_v = torch.maximum(torch.maximum(r, g), b)
        mn_v = torch.minimum(torch.minimum(r, g), b)
        c_sat = (mx_v - mn_v).clamp(0.0, 1.0)
        l0 = r * 0.299 + g * 0.587 + b * 0.114
        if exact_js:
            is_skin = torch.where(
                (r > g) & (g > b) & ((r - b) > 0.06) & ((r - b) < 0.45),
                torch.full_like(r, 0.55),
                torch.ones_like(r),
            )
        else:
            s_rg = torch.sigmoid(60.0 * (r - g))
            s_gb = torch.sigmoid(60.0 * (g - b))
            s_lo = torch.sigmoid(60.0 * ((r - b) - 0.06))
            s_hi = torch.sigmoid(60.0 * (0.45 - (r - b)))
            is_skin = 1.0 - 0.45 * (s_rg * s_gb * s_lo * s_hi)
        v_mul = 1.0 + vib * (1.0 - c_sat) * is_skin * 0.78
        r = l0 + (r - l0) * v_mul
        g = l0 + (g - l0) * v_mul
        b = l0 + (b - l0) * v_mul

        # 7. Saturation
        sat_mul = 1.0 + sat
        ls = r * 0.299 + g * 0.587 + b * 0.114
        r = ls + (r - ls) * sat_mul
        g = ls + (g - ls) * sat_mul
        b = ls + (b - ls) * sat_mul

        # 8. First highlight protection pass (> 0.80)
        r, g, b = _soft_protect_highlights(r, g, b, trigger=0.80)

        # In exact_js mode, skip tone pass completely if all 10 tone keys are 0
        if exact_js:
            r = torch.where(has_tone_b, r, r0)
            g = torch.where(has_tone_b, g, g0)
            b = torch.where(has_tone_b, b, b0)

        r = r.clamp(0.0, 1.0)
        g = g.clamp(0.0, 1.0)
        b = b.clamp(0.0, 1.0)

        # 9. Optional 8-band HSL (full40)
        if any(f"hsl_h_{bid}" in self.key_to_idx for bid in HSL_BAND_IDS):
            has_hsl = False
            if exact_js:
                hsl_vals = torch.stack(
                    [self._col(s_mat, f"hsl_{ch}_{bid}", bsz, device, dtype).view(bsz)
                     for ch in ("h", "s", "l") for bid in HSL_BAND_IDS],
                    dim=1,
                )
                has_hsl = bool((hsl_vals.abs() > EPS).any().item())
            else:
                has_hsl = True
            if has_hsl:
                r, g, b = self._apply_hsl_batch(r, g, b, s_mat, exact_js=exact_js)

        # 10. Optional Parametric Tone Curve (full40)
        if any(k in self.key_to_idx for k in CURVE_KEYS):
            c_hl = self._col(s_mat, "curve_hl", bsz, device, dtype) / 100.0
            c_lt = self._col(s_mat, "curve_lt", bsz, device, dtype) / 100.0
            c_dk = self._col(s_mat, "curve_dk", bsz, device, dtype) / 100.0
            run_curve = True
            if exact_js:
                run_curve = bool(((c_hl.abs() > EPS / 100.0) | (c_lt.abs() > EPS / 100.0) | (c_dk.abs() > EPS / 100.0)).any().item())
            if run_curve:
                def _apply_curve_ch(ch: torch.Tensor) -> torch.Tensor:
                    u = _round_half_up_torch((ch * 255.0).clamp(0.0, 255.0)) / 255.0 if exact_js else ch.clamp(0.0, 1.0)
                    y = (
                        u
                        + c_hl * 0.22 * _bell_torch(u, 0.82, 0.28)
                        + c_lt * 0.20 * _bell_torch(u, 0.62, 0.30)
                        + c_dk * 0.22 * _bell_torch(u, 0.26, 0.28)
                    ).clamp(0.0, 1.0)
                    return _round_half_up_torch(y * 255.0) / 255.0 if exact_js else y

                r = _apply_curve_ch(r)
                g = _apply_curve_ch(g)
                b = _apply_curve_ch(b)

        # 11. Second highlight protection pass (> 0.86, matches index.html:18394)
        r2, g2, b2 = _soft_protect_highlights(r, g, b, trigger=0.86)
        if exact_js:
            r = torch.where(has_tone_b, r2, r)
            g = torch.where(has_tone_b, g2, g)
            b = torch.where(has_tone_b, b2, b)
        else:
            r, g, b = r2, g2, b2

        out = torch.stack([r, g, b], dim=1).clamp(0.0, 1.0)
        if exact_js:
            out = _round_half_up_torch(out * 255.0) / 255.0

        if not include_detail:
            return out

        # 12. Clarity (1/10 bilinear low-pass midtone local contrast)
        clarity = self._col(s_mat, "clarity", bsz, device, dtype).view(bsz, 1, 1, 1) / 100.0
        run_clarity = (not exact_js) or bool((clarity.abs() > 0.0).any().item())
        if run_clarity:
            bw = max(4, _round_half_up_int(w / 10.0))
            bh = max(4, _round_half_up_int(h / 10.0))
            down = F.interpolate(out, size=(bh, bw), mode="bilinear", align_corners=False)
            up = F.interpolate(down, size=(h, w), mode="bilinear", align_corners=False)
            y0 = out[:, 0:1] * 0.299 + out[:, 1:2] * 0.587 + out[:, 2:3] * 0.114
            yb = up[:, 0:1] * 0.299 + up[:, 1:2] * 0.587 + up[:, 2:3] * 0.114
            mt = 4.0 * y0 * (1.0 - y0)
            delta = (y0 - yb) * (clarity * 0.58) * mt
            out = (out + delta).clamp(0.0, 1.0)
            if exact_js:
                out = _round_half_up_torch(out * 255.0) / 255.0

        # 13. Sharpness (4-neighbor Laplacian USM, sharp in [0, 100])
        sharp = self._col(s_mat, "sharp", bsz, device, dtype).view(bsz, 1, 1, 1).clamp(0.0, 100.0) / 100.0
        run_sharp = (h >= 3 and w >= 3) and ((not exact_js) or bool((sharp > 0.0).any().item()))
        if run_sharp:
            orig255 = out * 255.0
            y_all = orig255[:, 0:1] * 0.299 + orig255[:, 1:2] * 0.587 + orig255[:, 2:3] * 0.114
            yc = y_all[:, :, 1:-1, 1:-1]
            y_l = y_all[:, :, 1:-1, :-2]
            y_r = y_all[:, :, 1:-1, 2:]
            y_u = y_all[:, :, :-2, 1:-1]
            y_d = y_all[:, :, 2:, 1:-1]
            diff = yc - 0.25 * (y_l + y_r + y_u + y_d)
            abs_d = torch.abs(diff)
            thr = 5.5
            excess = F.relu(abs_d - thr)
            soft_edge = excess / (excess + 3.2)

            mx_nb = torch.maximum(
                torch.maximum(torch.maximum(yc, y_l), torch.maximum(y_r, y_u)),
                y_d,
            )
            mn_nb = torch.minimum(
                torch.minimum(torch.minimum(yc, y_l), torch.minimum(y_r, y_u)),
                y_d,
            )
            span_nb = mx_nb - mn_nb
            flat_mask = ((span_nb - 7.0) / 10.0).clamp(0.0, 1.0)
            if exact_js:
                flat_mask = torch.where((abs_d >= thr) & (flat_mask > 0.01), flat_mask, torch.zeros_like(flat_mask))

            mx_rgb = orig255[:, :, 1:-1, 1:-1].amax(dim=1, keepdim=True)
            hl_guard = torch.where(
                mx_rgb > 225.0,
                ((252.0 - mx_rgb) / 27.0).clamp(0.15, 1.0),
                torch.ones_like(mx_rgb),
            )
            delta255 = (diff * (sharp * 1.35) * soft_edge * flat_mask * hl_guard).clamp(-42.0, 42.0)
            delta_pad = F.pad(delta255, (1, 1, 1, 1), mode="constant", value=0.0)
            out = ((orig255 + delta_pad) / 255.0).clamp(0.0, 1.0)
            if exact_js:
                out = _round_half_up_torch(out * 255.0) / 255.0

        # 14. Vignette (negative darkens corners, positive brightens corners)
        vig = self._col(s_mat, "vig", bsz, device, dtype).view(bsz, 1, 1, 1) / 100.0
        run_vig = (not exact_js) or bool((vig.abs() > 0.0).any().item())
        if run_vig:
            ramp_dark, ramp_bright = self._get_vig_ramps(h, w, device, dtype)
            a_dark = (-vig * 0.72).clamp(0.0, 0.75) * ramp_dark
            a_bright = (vig * 0.52).clamp(0.0, 0.55) * ramp_bright
            dark_out = out * (1.0 - a_dark)
            bright_out = out * (1.0 - a_bright) + a_bright
            out = torch.where(vig < 0.0, dark_out, bright_out).clamp(0.0, 1.0)
            if exact_js:
                out = _round_half_up_torch(out * 255.0) / 255.0

        return out


def render_aperture_torch(
    img: torch.Tensor,
    sliders: Union[torch.Tensor, Mapping[str, float]],
    profile: str = DEFAULT_PROFILE,
    exact_js: bool = False,
    include_detail: bool = True,
) -> torch.Tensor:
    """Functional wrapper around ApertureTorchRenderer."""
    renderer = ApertureTorchRenderer(profile=profile).to(device=img.device, dtype=img.dtype)
    return renderer(img, sliders, exact_js=exact_js, include_detail=include_detail)
