/* Aperture Style Lab — Reference JS Tone / Color / Detail Renderer
 * Pure UMD module mirroring aperture-world-portrait-hd (index.html + engine/color-tools.js)
 * for Node.js golden-sample verification (JS <-> PyTorch Train-Serve Skew gate).
 *
 * Exact execution order (matches index.html:18325-18398 & 18093-18252):
 *   1. Tone pass (sRGB [0,1]): exp -> white/black -> shad/high (256-entry LUT) ->
 *      con -> temp/tint -> vib (skin guard) -> sat -> 1st softProtectHighlights (>0.80) -> clamp[0,1]
 *   2. Optional 8-band HSL (ColorTools.applyHslPixel, raised-cosine feather)
 *   3. Optional Parametric Tone Curve (ColorTools master RGB curve LUT: hl, lt, dk bells)
 *   4. 2nd softProtectHighlights (>0.86, when hasTone) -> uint8 round
 *   5. Detail & Vignette pass (applyDetailDenoise): clarity -> sharp -> vig (vig<0 darkens, vig>0 brightens)
 */
(function (root, factory) {
  'use strict';
  const api = factory();
  root.AWStyleRenderer = api;
  if (typeof module === 'object' && module && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self, function () {
  'use strict';

  const TONE_KEYS = ['exp', 'con', 'high', 'shad', 'white', 'black', 'sat', 'vib', 'temp', 'tint'];
  const HSL_BAND_IDS = ['red', 'orange', 'yellow', 'green', 'aqua', 'blue', 'purple', 'magenta'];
  const HSL_CENTERS = [0, 30, 60, 120, 180, 240, 275, 320];
  const EPS = 1e-4;

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function roundHalfUp(x) {
    return Math.floor(x + 0.5);
  }

  function softProtectHighlights(r, gr, b, out3) {
    const K = 0.80;
    const H = 0.175;
    const mx = r > gr ? (r > b ? r : b) : (gr > b ? gr : b);
    if (mx <= K) {
      out3[0] = r;
      out3[1] = gr;
      out3[2] = b;
      return out3;
    }
    const over = mx - K;
    const softMx = K + H * (over / (over + H));
    const sc = softMx / mx;
    let nr = r * sc;
    let ng = gr * sc;
    let nb = b * sc;
    if (over > 0.10) {
      const desat = Math.min(0.48, (over - 0.10) / 0.85);
      nr += (softMx - nr) * desat;
      ng += (softMx - ng) * desat;
      nb += (softMx - nb) * desat;
    }
    out3[0] = nr;
    out3[1] = ng;
    out3[2] = nb;
    return out3;
  }

  function hueToRgb(p, q, t) {
    if (t < 0) t += 1;
    if (t > 1) t -= 1;
    if (t < 1 / 6) return p + (q - p) * 6 * t;
    if (t < 1 / 2) return q;
    if (t < 2 / 3) return p + (q - p) * (2 / 3 - t) * 6;
    return p;
  }

  function extractHslObj(sliders) {
    const h = new Array(8).fill(0);
    const s = new Array(8).fill(0);
    const l = new Array(8).fill(0);
    let active = false;
    for (let i = 0; i < 8; i++) {
      const id = HSL_BAND_IDS[i];
      h[i] = clamp(Number(sliders['hsl_h_' + id] || 0), -100, 100);
      s[i] = clamp(Number(sliders['hsl_s_' + id] || 0), -100, 100);
      l[i] = clamp(Number(sliders['hsl_l_' + id] || 0), -100, 100);
      if (Math.abs(h[i]) > EPS || Math.abs(s[i]) > EPS || Math.abs(l[i]) > EPS) active = true;
    }
    return { active, h, s, l };
  }

  function applyHslPixel(r, g, b, hsl, out3) {
    const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
    const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
    const d = mx - mn;
    const l = (mx + mn) * 0.5;
    const s = d <= 1e-6 ? 0 : (l > 0.5 ? d / (2 - mx - mn) : d / (mx + mn));
    if (s < 0.006 || d <= 1e-6) {
      out3[0] = r; out3[1] = g; out3[2] = b;
      return out3;
    }
    let hSeg;
    if (mx === r) hSeg = (g - b) / d + (g < b ? 6 : 0);
    else if (mx === g) hSeg = (b - r) / d + 2;
    else hSeg = (r - g) / d + 4;
    const hDeg = (hSeg * 60 + 360) % 360;
    const sTap = s >= 0.08 ? 1 : s / 0.08;

    const n = HSL_CENTERS.length;
    let iA = n - 1;
    let iB = 0;
    let span = 360 - HSL_CENTERS[n - 1] + HSL_CENTERS[0];
    let dist = hDeg >= HSL_CENTERS[n - 1] ? hDeg - HSL_CENTERS[n - 1] : hDeg + (360 - HSL_CENTERS[n - 1]);
    for (let i = 0; i < n - 1; i++) {
      const c0 = HSL_CENTERS[i];
      const c1 = HSL_CENTERS[i + 1];
      if (hDeg >= c0 && hDeg < c1) {
        iA = i; iB = i + 1;
        span = c1 - c0;
        dist = hDeg - c0;
        break;
      }
    }
    const t = span > 0 ? clamp(dist / span, 0, 1) : 0;
    const wB = 0.5 * (1 - Math.cos(Math.PI * t));
    const wA = 1 - wB;

    const dh = (wA * hsl.h[iA] + wB * hsl.h[iB]) * 0.30;
    const ds = (wA * hsl.s[iA] + wB * hsl.s[iB]) / 100;
    const dl = (wA * hsl.l[iA] + wB * hsl.l[iB]) / 100;
    if (Math.abs(dh) <= EPS && Math.abs(ds) <= EPS && Math.abs(dl) <= EPS) {
      out3[0] = r; out3[1] = g; out3[2] = b;
      return out3;
    }
    const h2 = (hDeg + dh + 360) % 360;
    const s2 = clamp(ds >= 0 ? s + (1 - s) * ds * 0.85 * sTap : s * (1 + ds), 0, 1);
    const l2 = clamp(l + dl * 0.42 * (1 - Math.abs(2 * l - 1) * 0.65) * sTap, 0, 1);
    if (s2 <= 1e-6) {
      out3[0] = l2; out3[1] = l2; out3[2] = l2;
      return out3;
    }
    const q = l2 < 0.5 ? l2 * (1 + s2) : l2 + s2 - l2 * s2;
    const p = 2 * l2 - q;
    const hn = h2 / 360;
    out3[0] = clamp(hueToRgb(p, q, hn + 1 / 3), 0, 1);
    out3[1] = clamp(hueToRgb(p, q, hn), 0, 1);
    out3[2] = clamp(hueToRgb(p, q, hn - 1 / 3), 0, 1);
    return out3;
  }

  function bell(u, center, radius) {
    const d = Math.abs(u - center);
    return d >= radius ? 0 : 0.5 * (1 + Math.cos(Math.PI * d / radius));
  }

  function buildParamCurveLut(hl, lt, dk) {
    const lut = new Uint8Array(256);
    for (let i = 0; i < 256; i++) {
      const u = i / 255;
      let y = u;
      y += (hl / 100) * 0.22 * bell(u, 0.82, 0.28);
      y += (lt / 100) * 0.20 * bell(u, 0.62, 0.30);
      y += (dk / 100) * 0.22 * bell(u, 0.26, 0.28);
      lut[i] = clamp(Math.round(clamp(y, 0, 1) * 255), 0, 255);
    }
    return lut;
  }

  /**
   * Apply Aperture World Stage 2 tone + HSL + parametric curve pass.
   * Returns a new Uint8Array (RGBA length w*h*4).
   */
  function applyTonePass(rgbaIn, w, h, sliders) {
    const s = sliders || {};
    const out = new Uint8Array(rgbaIn);
    const hasTone = TONE_KEYS.some((k) => Number(s[k] || 0) !== 0);
    const hsl = extractHslObj(s);
    const curveHl = clamp(Number(s.curve_hl || 0), -100, 100);
    const curveLt = clamp(Number(s.curve_lt || 0), -100, 100);
    const curveDk = clamp(Number(s.curve_dk || 0), -100, 100);
    const hasCurve = Math.abs(curveHl) > EPS || Math.abs(curveLt) > EPS || Math.abs(curveDk) > EPS;

    if (!hasTone && !hsl.active && !hasCurve) {
      return out;
    }

    const expMul = Math.pow(2, Number(s.exp || 0) / 65);
    const conMul = 1 + Number(s.con || 0) / 100;
    const hi = Number(s.high || 0) / 100;
    const sh = Number(s.shad || 0) / 100;
    const wh = Number(s.white || 0) / 100;
    const bl = Number(s.black || 0) / 100;
    const satVal = Number(s.sat || 0);
    const satMul = 1 + satVal / 100;
    const vib = Number(s.vib || 0) / 100;
    const tmp = Number(s.temp || 0) / 100;
    const tnt = Number(s.tint || 0) / 100;
    const wPt = 1 - wh * 0.18;
    const bPt = -bl * 0.14;
    const wbSpan = Math.max(0.25, wPt - bPt);

    let toneDL = null;
    if (hi !== 0 || sh !== 0) {
      toneDL = new Float32Array(256);
      for (let k = 0; k < 256; k++) {
        const u = k / 255;
        const shC = sh > 0 ? sh * Math.pow(1 - u, 2.35) * 0.41 : sh * Math.pow(1 - u, 1.85) * 0.36;
        toneDL[k] = shC + hi * Math.pow(u, 1.75) * 0.36;
      }
    }

    const curveLut = hasCurve ? buildParamCurveLut(curveHl, curveLt, curveDk) : null;
    const hlBuf = new Float32Array(3);
    const hslBuf = new Float32Array(3);

    for (let i = 0; i < out.length; i += 4) {
      let r = out[i] / 255;
      let gr = out[i + 1] / 255;
      let b = out[i + 2] / 255;

      if (hasTone) {
        r *= expMul; gr *= expMul; b *= expMul;
        if (wh !== 0 || bl !== 0) {
          r = (r - bPt) / wbSpan;
          gr = (gr - bPt) / wbSpan;
          b = (b - bPt) / wbSpan;
        }
        if (toneDL !== null) {
          const lum = r * 0.299 + gr * 0.587 + b * 0.114;
          const li = lum <= 0 ? 0 : lum >= 1 ? 255 : (lum * 255) | 0;
          const dL = toneDL[li];
          r += dL; gr += dL; b += dL;
        }
        r = (r - 0.5) * conMul + 0.5;
        gr = (gr - 0.5) * conMul + 0.5;
        b = (b - 0.5) * conMul + 0.5;
        r += tmp * 0.11 + tnt * 0.06;
        gr -= tnt * 0.07;
        b -= tmp * 0.11 - tnt * 0.06;

        if (vib !== 0) {
          const mx = Math.max(r, gr, b);
          const mn = Math.min(r, gr, b);
          const cSat = mx - mn;
          const l0 = r * 0.299 + gr * 0.587 + b * 0.114;
          const isSkin = (r > gr && gr > b && r - b > 0.06 && r - b < 0.45) ? 0.55 : 1;
          const vMul = 1 + vib * (1 - Math.min(1, cSat)) * isSkin * 0.78;
          r = l0 + (r - l0) * vMul;
          gr = l0 + (gr - l0) * vMul;
          b = l0 + (b - l0) * vMul;
        }
        if (satVal !== 0) {
          const l = r * 0.299 + gr * 0.587 + b * 0.114;
          r = l + (r - l) * satMul;
          gr = l + (gr - l) * satMul;
          b = l + (b - l) * satMul;
        }
        if (r > 0.80 || gr > 0.80 || b > 0.80) {
          softProtectHighlights(r, gr, b, hlBuf);
          r = hlBuf[0]; gr = hlBuf[1]; b = hlBuf[2];
        }
      }

      r = r < 0 ? 0 : r > 1 ? 1 : r;
      gr = gr < 0 ? 0 : gr > 1 ? 1 : gr;
      b = b < 0 ? 0 : b > 1 ? 1 : b;

      if (hsl.active) {
        applyHslPixel(r, gr, b, hsl, hslBuf);
        r = hslBuf[0]; gr = hslBuf[1]; b = hslBuf[2];
      }

      if (curveLut !== null) {
        const ri = clamp(Math.round(r * 255), 0, 255);
        const gi = clamp(Math.round(gr * 255), 0, 255);
        const bi = clamp(Math.round(b * 255), 0, 255);
        r = curveLut[ri] / 255;
        gr = curveLut[gi] / 255;
        b = curveLut[bi] / 255;
      }

      // Exact second highlight protection pass (index.html:18394)
      if (hasTone && (r > 0.86 || gr > 0.86 || b > 0.86)) {
        softProtectHighlights(r, gr, b, hlBuf);
        r = hlBuf[0]; gr = hlBuf[1]; b = hlBuf[2];
      }

      out[i] = clamp(roundHalfUp(r * 255), 0, 255);
      out[i + 1] = clamp(roundHalfUp(gr * 255), 0, 255);
      out[i + 2] = clamp(roundHalfUp(b * 255), 0, 255);
    }

    return out;
  }

  function resizeBilinearRgbFloat(srcRgb, sw, sh, dw, dh) {
    const dst = new Float32Array(dw * dh * 3);
    const scaleX = sw / dw;
    const scaleY = sh / dh;
    for (let y = 0; y < dh; y++) {
      const sy = (y + 0.5) * scaleY - 0.5;
      const y0 = clamp(Math.floor(sy), 0, sh - 1);
      const y1 = clamp(y0 + 1, 0, sh - 1);
      const fy = clamp(sy - y0, 0, 1);
      const wy0 = 1 - fy;
      const wy1 = fy;
      for (let x = 0; x < dw; x++) {
        const sx = (x + 0.5) * scaleX - 0.5;
        const x0 = clamp(Math.floor(sx), 0, sw - 1);
        const x1 = clamp(x0 + 1, 0, sw - 1);
        const fx = clamp(sx - x0, 0, 1);
        const wx0 = 1 - fx;
        const wx1 = fx;

        const i00 = (y0 * sw + x0) * 3;
        const i10 = (y0 * sw + x1) * 3;
        const i01 = (y1 * sw + x0) * 3;
        const i11 = (y1 * sw + x1) * 3;
        const o = (y * dw + x) * 3;

        for (let c = 0; c < 3; c++) {
          const top = srcRgb[i00 + c] * wx0 + srcRgb[i10 + c] * wx1;
          const bot = srcRgb[i01 + c] * wx0 + srcRgb[i11 + c] * wx1;
          dst[o + c] = top * wy0 + bot * wy1;
        }
      }
    }
    return dst;
  }

  function applyDetailAndVignette(rgbaIn, w, h, sliders) {
    const s = sliders || {};
    const sd = new Uint8Array(rgbaIn);
    const clarity = Number(s.clarity || 0) / 100;
    const sharp = Math.max(0, Number(s.sharp || 0)) / 100;
    const vig = Number(s.vig || 0) / 100;

    if (clarity !== 0) {
      const bw = Math.max(4, Math.floor(w / 10 + 0.5));
      const bh = Math.max(4, Math.floor(h / 10 + 0.5));
      const srcRgb = new Float32Array(w * h * 3);
      for (let p = 0; p < w * h; p++) {
        srcRgb[p * 3] = sd[p * 4];
        srcRgb[p * 3 + 1] = sd[p * 4 + 1];
        srcRgb[p * 3 + 2] = sd[p * 4 + 2];
      }
      const down = resizeBilinearRgbFloat(srcRgb, w, h, bw, bh);
      const up = resizeBilinearRgbFloat(down, bw, bh, w, h);
      const cAmt = clarity * 0.58;
      for (let p = 0; p < w * h; p++) {
        const z = p * 4;
        const uo = p * 3;
        const y0 = 0.299 * sd[z] + 0.587 * sd[z + 1] + 0.114 * sd[z + 2];
        const yb = 0.299 * up[uo] + 0.587 * up[uo + 1] + 0.114 * up[uo + 2];
        const ln = y0 / 255;
        const mt = 4 * ln * (1 - ln);
        const delta = (y0 - yb) * cAmt * mt;
        sd[z] = clamp(roundHalfUp(sd[z] + delta), 0, 255);
        sd[z + 1] = clamp(roundHalfUp(sd[z + 1] + delta), 0, 255);
        sd[z + 2] = clamp(roundHalfUp(sd[z + 2] + delta), 0, 255);
      }
    }

    if (sharp > 0) {
      const orig = new Uint8Array(sd);
      const sAmt = sharp * 1.35;
      const thr = 5.5;
      for (let y = 1; y < h - 1; y++) {
        const row = y * w;
        for (let x = 1; x < w - 1; x++) {
          const z = (row + x) * 4;
          const zL = (row + x - 1) * 4;
          const zR = (row + x + 1) * 4;
          const zU = (row - w + x) * 4;
          const zD = (row + w + x) * 4;
          const y0 = 0.299 * orig[z] + 0.587 * orig[z + 1] + 0.114 * orig[z + 2];
          const yL = 0.299 * orig[zL] + 0.587 * orig[zL + 1] + 0.114 * orig[zL + 2];
          const yR = 0.299 * orig[zR] + 0.587 * orig[zR + 1] + 0.114 * orig[zR + 2];
          const yU = 0.299 * orig[zU] + 0.587 * orig[zU + 1] + 0.114 * orig[zU + 2];
          const yD = 0.299 * orig[zD] + 0.587 * orig[zD + 1] + 0.114 * orig[zD + 2];
          const diff = y0 - (yL + yR + yU + yD) * 0.25;
          const absD = Math.abs(diff);
          if (absD < thr) continue;
          const span = Math.max(y0, yL, yR, yU, yD) - Math.min(y0, yL, yR, yU, yD);
          const flatMask = clamp((span - 7) / 10, 0, 1);
          if (flatMask <= 0.01) continue;
          const softEdge = (absD - thr) / (absD - thr + 3.2);
          const mx = Math.max(orig[z], orig[z + 1], orig[z + 2]);
          const hlGuard = mx > 225 ? clamp((252 - mx) / 27, 0.15, 1) : 1;
          const delta = clamp(diff * sAmt * softEdge * flatMask * hlGuard, -42, 42);
          sd[z] = clamp(roundHalfUp(orig[z] + delta), 0, 255);
          sd[z + 1] = clamp(roundHalfUp(orig[z + 1] + delta), 0, 255);
          sd[z + 2] = clamp(roundHalfUp(orig[z + 2] + delta), 0, 255);
        }
      }
    }

    if (vig !== 0) {
      const cx = w * 0.5;
      const cy = h * 0.5;
      const rOut = Math.hypot(cx, cy);
      const rIn = rOut * 0.28;
      const rSpan = Math.max(1e-6, rOut * 1.04 - rIn);
      const isDark = vig < 0;
      const a = isDark ? clamp(-vig * 0.72, 0, 0.75) : clamp(vig * 0.52, 0, 0.55);
      const midStop = isDark ? 0.65 : 0.70;
      const midRatio = isDark ? 0.32 : 0.28;

      for (let y = 0; y < h; y++) {
        const dy = y + 0.5 - cy;
        for (let x = 0; x < w; x++) {
          const dx = x + 0.5 - cx;
          const dist = Math.hypot(dx, dy);
          const t = clamp((dist - rIn) / rSpan, 0, 1);
          const ramp = t <= midStop
            ? (t / midStop) * midRatio
            : midRatio + ((t - midStop) / (1 - midStop)) * (1 - midRatio);
          const alpha = a * ramp;
          const z = (y * w + x) * 4;
          const keep = 1 - alpha;
          if (isDark) {
            sd[z] = clamp(roundHalfUp(sd[z] * keep), 0, 255);
            sd[z + 1] = clamp(roundHalfUp(sd[z + 1] * keep), 0, 255);
            sd[z + 2] = clamp(roundHalfUp(sd[z + 2] * keep), 0, 255);
          } else {
            const add = 255 * alpha;
            sd[z] = clamp(roundHalfUp(sd[z] * keep + add), 0, 255);
            sd[z + 1] = clamp(roundHalfUp(sd[z + 1] * keep + add), 0, 255);
            sd[z + 2] = clamp(roundHalfUp(sd[z + 2] * keep + add), 0, 255);
          }
        }
      }
    }

    return sd;
  }

  function renderFull(rgbaIn, w, h, sliders, includeDetail = true) {
    const toned = applyTonePass(rgbaIn, w, h, sliders);
    return includeDetail ? applyDetailAndVignette(toned, w, h, sliders) : toned;
  }

  return {
    TONE_KEYS,
    HSL_BAND_IDS,
    HSL_CENTERS,
    softProtectHighlights,
    applyHslPixel,
    buildParamCurveLut,
    applyTonePass,
    applyDetailAndVignette,
    renderFull,
  };
});
