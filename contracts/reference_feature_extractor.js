/* Aperture Style Lab — Reference 68D Feature Extractor (aw_160x120_v1)
 * Pure UMD module for Node parity verification & Aperture World Portrait HD plugin integration.
 * Matches src/aperture_style_lab/features/extractor.py bit-for-bit (< 1e-6 float32 parity).
 *
 * Uses Math.floor(x + 0.5) for all integer rounding to eliminate banker's rounding skew.
 */
(function (root, factory) {
  'use strict';
  const api = factory();
  root.AWStyleFeatures = api;
  if (typeof module === 'object' && module && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self, function () {
  'use strict';

  const FEATURE_SPEC_NAME = 'aw_160x120_v1';
  const DEFAULT_WIDTH = 160;
  const DEFAULT_HEIGHT = 120;
  const FEATURE_DIM = 68;
  const HSL_CENTERS = [0, 30, 60, 120, 180, 240, 275, 320];

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function roundHalfUp(x) {
    return Math.floor(x + 0.5);
  }

  function percentileFromHist(hist, total, q) {
    const thr = total * q;
    let acc = 0;
    for (let v = 0; v < 256; v++) {
      acc += hist[v];
      if (acc >= thr) return v;
    }
    return 128;
  }

  /**
   * Extract deterministic 68D Float32Array features from RGBA byte buffer.
   * @param {Uint8Array|Uint8ClampedArray} rgba Length w * h * 4
   * @param {number} [w=160]
   * @param {number} [h=120]
   * @returns {Float32Array} Length 68
   */
  function extractFeaturesFromRGBA(rgba, w, h) {
    const width = w || DEFAULT_WIDTH;
    const height = h || DEFAULT_HEIGHT;
    const nPx = width * height;
    const out = new Float32Array(FEATURE_DIM);
    if (!rgba || rgba.length < nPx * 4) {
      throw new Error(`RGBA buffer too short: expected ${nPx * 4}, got ${rgba ? rgba.length : 0}`);
    }

    const histY = new Uint32Array(256);
    const hist16 = new Uint32Array(16);
    const histSat = new Uint32Array(256);
    const yFloatGrid = new Float64Array(nPx);
    const validGrid = new Uint8Array(nPx);

    let total = 0;
    let darkCnt = 0;
    let brightCnt = 0;
    let midCnt = 0;
    let midSumR = 0;
    let midSumG = 0;
    let midSumB = 0;
    let sumSat = 0;
    let sumYFloat = 0;
    let sumY2Float = 0;

    // 3-zone color cast stats: [0]=shadow (y<64), [1]=mid (64<=y<192), [2]=high (y>=192)
    const zCnt = [0, 0, 0];
    const zR = [0, 0, 0];
    const zG = [0, 0, 0];
    const zB = [0, 0, 0];

    // Skin proxy
    let skinCnt = 0;
    let skinSumY = 0;
    let skinSumR = 0;
    let skinSumG = 0;
    let skinSumB = 0;
    let skinSumSat = 0;

    // 8-hue-band HSL distribution
    const bandWeight = new Float64Array(8);
    const bandSatSum = new Float64Array(8);

    // Spatial center vs edge stats
    let centerCnt = 0;
    let centerSumY = 0;
    let centerSumSat = 0;
    let edgeCnt = 0;
    let edgeSumY = 0;
    let edgeSumSat = 0;
    const cx = width * 0.5;
    const cy = height * 0.5;

    // Block grid for local contrast (10x10 pixel cells -> 16x12 on 160x120)
    const blockW = Math.ceil(width / 10);
    const blockH = Math.ceil(height / 10);
    const blockCount = blockW * blockH;
    const blockSumY = new Float64Array(blockCount);
    const blockCnt = new Uint32Array(blockCount);

    const nBands = HSL_CENTERS.length;
    const lastCenter = HSL_CENTERS[nBands - 1];
    const firstCenter = HSL_CENTERS[0];
    const wrapSpan = 360 - lastCenter + firstCenter;

    for (let py = 0; py < height; py++) {
      const by = Math.floor(py / 10);
      const ny = (py + 0.5 - cy) / cy;
      for (let px = 0; px < width; px++) {
        const idx = py * width + px;
        const off = idx * 4;
        if (rgba[off + 3] < 128) continue;

        const r = rgba[off];
        const g = rgba[off + 1];
        const b = rgba[off + 2];

        const yF = 0.299 * r + 0.587 * g + 0.114 * b;
        const yU8 = clamp(roundHalfUp(yF), 0, 255);
        yFloatGrid[idx] = yF;
        validGrid[idx] = 1;

        histY[yU8]++;
        hist16[yU8 >> 4]++;
        total++;
        sumYFloat += yF;
        sumY2Float += yF * yF;

        if (yU8 < 16) darkCnt++;
        if (yU8 > 242) brightCnt++;
        if (yU8 > 28 && yU8 < 228) {
          midSumR += r;
          midSumG += g;
          midSumB += b;
          midCnt++;
        }

        const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
        const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
        const satHsv = mx > 0 ? (mx - mn) / mx : 0;
        sumSat += satHsv;
        const satIdx = clamp(roundHalfUp(satHsv * 255), 0, 255);
        histSat[satIdx]++;

        // 3-zone stats
        const z = yU8 < 64 ? 0 : (yU8 < 192 ? 1 : 2);
        zCnt[z]++;
        zR[z] += r;
        zG[z] += g;
        zB[z] += b;

        // Skin proxy on [0, 1] RGB (matches aperture vibrance skin guard)
        const rn = r / 255;
        const gn = g / 255;
        const bn = b / 255;
        const rbDiff = rn - bn;
        if (rn > gn && gn > bn && rbDiff > 0.06 && rbDiff < 0.45) {
          skinCnt++;
          skinSumY += yF;
          skinSumR += r;
          skinSumG += g;
          skinSumB += b;
          skinSumSat += satHsv;
        }

        // 8-hue-band HSL distribution (matches ColorTools.applyHslPixel)
        const mxn = mx / 255;
        const mnn = mn / 255;
        const dn = mxn - mnn;
        if (dn > 1e-6) {
          const lHsl = (mxn + mnn) * 0.5;
          const sHsl = lHsl > 0.5 ? dn / (2 - mxn - mnn) : dn / (mxn + mnn);
          if (sHsl >= 0.08) {
            let hSeg;
            if (mx === r) hSeg = (gn - bn) / dn + (gn < bn ? 6 : 0);
            else if (mx === g) hSeg = (bn - rn) / dn + 2;
            else hSeg = (rn - gn) / dn + 4;
            const hDeg = (hSeg * 60 + 360) % 360;

            let iA = nBands - 1;
            let iB = 0;
            let span = wrapSpan;
            let dist = hDeg >= lastCenter ? hDeg - lastCenter : hDeg + (360 - lastCenter);
            for (let i = 0; i < nBands - 1; i++) {
              const c0 = HSL_CENTERS[i];
              const c1 = HSL_CENTERS[i + 1];
              if (hDeg >= c0 && hDeg < c1) {
                iA = i;
                iB = i + 1;
                span = c1 - c0;
                dist = hDeg - c0;
                break;
              }
            }
            const t = span > 0 ? clamp(dist / span, 0, 1) : 0;
            const wB = 0.5 * (1 - Math.cos(Math.PI * t));
            const wA = 1 - wB;
            bandWeight[iA] += wA;
            bandWeight[iB] += wB;
            bandSatSum[iA] += wA * sHsl;
            bandSatSum[iB] += wB * sHsl;
          }
        }

        // Spatial center vs edge
        const nx = (px + 0.5 - cx) / cx;
        const dNorm = Math.hypot(nx, ny);
        if (dNorm <= 0.55) {
          centerCnt++;
          centerSumY += yF;
          centerSumSat += satHsv;
        } else if (dNorm >= 0.85) {
          edgeCnt++;
          edgeSumY += yF;
          edgeSumSat += satHsv;
        }

        // 10x10 block accumulator
        const bx = Math.floor(px / 10);
        const bIdx = by * blockW + bx;
        blockSumY[bIdx] += yF;
        blockCnt[bIdx]++;
      }
    }

    if (total === 0) {
      return out;
    }

    // Block 1: Core 9 (_analyzePhotoForAiStyle)
    const p5U8 = percentileFromHist(histY, total, 0.05);
    const p50U8 = percentileFromHist(histY, total, 0.50);
    const p95U8 = percentileFromHist(histY, total, 0.95);
    let rbBias = 0;
    let gmBias = 0;
    if (midCnt > 40) {
      const mR = midSumR / midCnt;
      const mG = midSumG / midCnt;
      const mB = midSumB / midCnt;
      const mY = Math.max(32, (mR + mG + mB) / 3);
      rbBias = clamp((mR - mB) / mY, -1, 1);
      gmBias = clamp((mG - (mR + mB) * 0.5) / mY, -1, 1);
    }

    let k = 0;
    out[k++] = p5U8 / 255;
    out[k++] = p50U8 / 255;
    out[k++] = p95U8 / 255;
    out[k++] = (p95U8 - p5U8) / 255;
    out[k++] = darkCnt / total;
    out[k++] = brightCnt / total;
    out[k++] = sumSat / total;
    out[k++] = rbBias;
    out[k++] = gmBias;

    // Block 2: Extended Luma 7
    const meanYRaw = sumYFloat / total;
    const variance = Math.max(0, sumY2Float / total - meanYRaw * meanYRaw);
    out[k++] = percentileFromHist(histY, total, 0.01) / 255;
    out[k++] = percentileFromHist(histY, total, 0.10) / 255;
    out[k++] = percentileFromHist(histY, total, 0.25) / 255;
    out[k++] = percentileFromHist(histY, total, 0.75) / 255;
    out[k++] = percentileFromHist(histY, total, 0.90) / 255;
    out[k++] = meanYRaw / 255;
    out[k++] = clamp(Math.sqrt(variance) / 128, 0, 2);

    // Block 3: 16-bin luma histogram
    for (let i = 0; i < 16; i++) {
      out[k++] = hist16[i] / total;
    }

    // Block 4: 3-zone color cast (9)
    for (let z = 0; z < 3; z++) {
      const cnt = zCnt[z];
      out[k++] = cnt / total;
      if (cnt >= 16) {
        const mr = zR[z] / cnt;
        const mg = zG[z] / cnt;
        const mb = zB[z] / cnt;
        const my = Math.max(16, (mr + mg + mb) / 3);
        out[k++] = clamp((mr - mb) / my, -1, 1);
        out[k++] = clamp((mg - 0.5 * (mr + mb)) / my, -1, 1);
      } else {
        out[k++] = 0;
        out[k++] = 0;
      }
    }

    // Block 5: Saturation quantiles & skin proxy (7)
    out[k++] = percentileFromHist(histSat, total, 0.25) / 255;
    out[k++] = percentileFromHist(histSat, total, 0.50) / 255;
    out[k++] = percentileFromHist(histSat, total, 0.90) / 255;
    out[k++] = skinCnt / total;
    if (skinCnt >= 16) {
      const sr = skinSumR / skinCnt;
      const sg = skinSumG / skinCnt;
      const sb = skinSumB / skinCnt;
      const sy = Math.max(16, (sr + sg + sb) / 3);
      out[k++] = (skinSumY / skinCnt) / 255;
      out[k++] = clamp((sr - sb) / sy, -1, 1);
      out[k++] = skinSumSat / skinCnt;
    } else {
      out[k++] = 0;
      out[k++] = 0;
      out[k++] = 0;
    }

    // Block 6: 8-hue-band share & mean HSL saturation (16)
    for (let i = 0; i < 8; i++) {
      out[k++] = bandWeight[i] / total;
    }
    for (let i = 0; i < 8; i++) {
      out[k++] = bandWeight[i] >= 1.0 ? bandSatSum[i] / bandWeight[i] : 0;
    }

    // Block 7: Spatial & detail stats (4)
    let edgeCenterLumaRatio = 0;
    let edgeCenterSatRatio = 0;
    if (centerCnt > 0 && edgeCnt > 0) {
      const meanYC = centerSumY / centerCnt;
      const meanYE = edgeSumY / edgeCnt;
      const meanSC = centerSumSat / centerCnt;
      const meanSE = edgeSumSat / edgeCnt;
      edgeCenterLumaRatio = clamp((meanYE + 1) / (meanYC + 1) - 1, -1, 1);
      edgeCenterSatRatio = clamp((meanSE + 0.05) / (meanSC + 0.05) - 1, -1, 1);
    }
    out[k++] = edgeCenterLumaRatio;
    out[k++] = edgeCenterSatRatio;

    // Local contrast across 10x10 blocks
    const blockMean = new Float64Array(blockCount);
    for (let bi = 0; bi < blockCount; bi++) {
      if (blockCnt[bi] > 0) blockMean[bi] = blockSumY[bi] / blockCnt[bi];
    }
    let lcSum = 0;
    for (let py = 0; py < height; py++) {
      const by = Math.floor(py / 10);
      for (let px = 0; px < width; px++) {
        const idx = py * width + px;
        if (!validGrid[idx]) continue;
        const bIdx = by * blockW + Math.floor(px / 10);
        lcSum += Math.abs(yFloatGrid[idx] - blockMean[bIdx]);
      }
    }
    out[k++] = clamp((lcSum / total / 255) * 4.0, 0, 1);

    // 4-neighbor Laplacian edge energy over interior pixels
    let edgeSum = 0;
    let edgePxCnt = 0;
    for (let py = 1; py < height - 1; py++) {
      for (let px = 1; px < width - 1; px++) {
        const idx = py * width + px;
        if (
          !validGrid[idx] ||
          !validGrid[idx - 1] ||
          !validGrid[idx + 1] ||
          !validGrid[idx - width] ||
          !validGrid[idx + width]
        ) {
          continue;
        }
        const y0 = yFloatGrid[idx];
        const avg = 0.25 * (
          yFloatGrid[idx - 1] +
          yFloatGrid[idx + 1] +
          yFloatGrid[idx - width] +
          yFloatGrid[idx + width]
        );
        edgeSum += Math.abs(y0 - avg);
        edgePxCnt++;
      }
    }
    out[k++] = edgePxCnt > 0 ? clamp((edgeSum / edgePxCnt / 255) * 4.0, 0, 1) : 0;

    return out;
  }

  /**
   * Exact mirror of _analyzePhotoForAiStyle(p) from aperture-world-portrait-hd/index.html:14152.
   */
  function computeHeuristicBase(rgba, w, h) {
    const width = w || DEFAULT_WIDTH;
    const height = h || DEFAULT_HEIGHT;
    const nPx = width * height;
    const base = {
      exp: 0, con: 0, high: 0, shad: 0, white: 0, black: 0,
      temp: 0, tint: 0, vib: 0, sat: 0, clarity: 0, sharp: 0, vig: 0
    };
    const hist = new Uint32Array(256);
    let total = 0;
    let darkCnt = 0;
    let brightCnt = 0;
    let midCnt = 0;
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    let sumSat = 0;
    for (let i = 0; i < nPx * 4; i += 4) {
      if (rgba[i + 3] < 128) continue;
      const r = rgba[i], g = rgba[i + 1], b = rgba[i + 2];
      const y = clamp(roundHalfUp(0.299 * r + 0.587 * g + 0.114 * b), 0, 255);
      hist[y]++;
      total++;
      if (y < 16) darkCnt++;
      if (y > 242) brightCnt++;
      if (y > 28 && y < 228) {
        sumR += r;
        sumG += g;
        sumB += b;
        midCnt++;
      }
      const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
      const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
      if (mx > 0) sumSat += (mx - mn) / mx;
    }
    if (!total) return base;
    const p5 = percentileFromHist(hist, total, 0.05);
    const p50 = percentileFromHist(hist, total, 0.50);
    const p95 = percentileFromHist(hist, total, 0.95);
    const darkPct = (darkCnt * 100) / total;
    const brightPct = (brightCnt * 100) / total;
    const dr = p95 - p5;
    const avgSat = sumSat / total;

    base.exp = clamp(roundHalfUp((124 - p50) * 0.48), -28, 32);
    if (brightPct > 1.5 || p95 > 236) {
      base.high = clamp(-roundHalfUp(12 + brightPct * 3.2 + (p95 - 232) * 0.6), -46, -10);
    }
    if (darkPct > 2.5 || p5 < 22) {
      base.shad = clamp(roundHalfUp(10 + darkPct * 2.4 + (22 - p5) * 0.5), 10, 38);
    }
    if (dr < 145) base.con = clamp(roundHalfUp((145 - dr) * 0.22), 6, 20);
    else if (dr > 228) base.con = -6;
    if (midCnt > 40) {
      const mR = sumR / midCnt;
      const mG = sumG / midCnt;
      const mB = sumB / midCnt;
      const mY = Math.max(32, (mR + mG + mB) / 3);
      const rbBias = (mR - mB) / mY;
      const gmBias = (mG - (mR + mB) * 0.5) / mY;
      base.temp = clamp(roundHalfUp(-rbBias * 52), -30, 30);
      base.tint = clamp(roundHalfUp(-gmBias * 42), -16, 16);
    }
    if (avgSat < 0.22) base.vib = clamp(roundHalfUp((0.24 - avgSat) * 90), 6, 18);
    else if (avgSat > 0.48) base.vib = -6;
    return base;
  }

  return {
    FEATURE_SPEC_NAME,
    DEFAULT_WIDTH,
    DEFAULT_HEIGHT,
    FEATURE_DIM,
    HSL_CENTERS,
    extractFeaturesFromRGBA,
    computeHeuristicBase
  };
});
