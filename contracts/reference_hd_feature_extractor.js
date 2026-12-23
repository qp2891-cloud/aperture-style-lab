/* Reference 36D HD Diagnostics Feature Extractor & Baseline Policy
 * Mirrors aperture-world-portrait-hd/engine/diagnostics.js multi-patch logic
 * and deterministic P0-1 / P0-4 / P0-6 routing safety rails.
 * Used as the JS ground-truth oracle for Golden Verification Gate 3.
 */
(function (root) {
  'use strict';

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function jsRound(v) {
    return Math.floor(v + 0.5);
  }

  function pctSorted(arr, q) {
    if (!arr.length) return 0;
    arr.sort(function (a, b) { return a - b; });
    return arr[Math.min(arr.length - 1, Math.floor(arr.length * q))];
  }

  function analyzePatchRGBA(rgba, w, h, opts) {
    const o = opts || {};
    const rawW = o.rawW || w;
    const rawH = o.rawH || h;
    const iso = Math.max(0, Number(o.iso) || 0);
    const faceBox = Array.isArray(o.faceBox) && o.faceBox.length === 4 ? o.faceBox : null;
    const faceWidthPx = faceBox ? Math.max(0, Number(faceBox[2]) - Number(faceBox[0])) : (Number(o.faceWidthPx) || 0);
    const faceHeightPx = faceBox ? Math.max(0, Number(faceBox[3]) - Number(faceBox[1])) : 0;
    const n = w * h;

    const Y = new Float32Array(n);
    const Cb = new Float32Array(n);
    const Cr = new Float32Array(n);
    const lumHist = new Uint32Array(256);

    let ySum = 0;
    let ySqSum = 0;
    let satSum = 0;
    let hiClipCnt = 0;
    let loClipCnt = 0;

    for (let i = 0, z = 0; i < n; i++, z += 4) {
      const r = rgba[z];
      const g = rgba[z + 1];
      const b = rgba[z + 2];
      const y = 0.299 * r + 0.587 * g + 0.114 * b;
      Y[i] = y;
      Cb[i] = -0.1687 * r - 0.3313 * g + 0.5 * b;
      Cr[i] = 0.5 * r - 0.4187 * g - 0.0813 * b;
      const yf = Y[i];
      ySum += yf;
      ySqSum += yf * yf;
      if (yf > 246) hiClipCnt++;
      if (yf < 10) loClipCnt++;
      const mx = Math.max(r, g, b);
      const mn = Math.min(r, g, b);
      satSum += (mx - mn) / Math.max(1, mx);
      lumHist[clamp(jsRound(yf), 0, 255)]++;
    }

    const lumaMean = n ? ySum / n : 0;
    const lumaStd = n ? Math.sqrt(Math.max(0, ySqSum / n - lumaMean * lumaMean)) : 0;
    const satMean = n ? satSum / n : 0;
    const highlightClipPct = n ? (hiClipCnt / n) : 0;
    const shadowClipPct = n ? (loClipCnt / n) : 0;

    // 1. Resolution score
    const maxDim = Math.max(rawW, rawH);
    const minDim = Math.min(rawW, rawH);
    let resolutionScore = 0;
    if (maxDim < 720) resolutionScore = 95;
    else if (maxDim < 1080) resolutionScore = clamp(jsRound(90 - ((maxDim - 720) / 360) * 30), 60, 90);
    else if (maxDim < 1600) resolutionScore = clamp(jsRound(58 - ((maxDim - 1080) / 520) * 33), 25, 58);
    else if (maxDim < 2400) resolutionScore = clamp(jsRound(24 - ((maxDim - 1600) / 800) * 18), 6, 24);
    else resolutionScore = 4;
    if (faceWidthPx > 0 && faceWidthPx < 140) {
      resolutionScore = Math.max(resolutionScore, clamp(jsRound(88 - (faceWidthPx / 140) * 40), 45, 88));
    }

    // 2-5. Noise, defocus, directional anisotropy, oversharpening, skin micro-texture
    const lumFlat = [];
    const chrFlat = [];
    let lapSum = 0;
    let lapSqSum = 0;
    let lapCnt = 0;
    const dirBins = new Float64Array(8);
    let tenengradSum = 0;
    let strongEdgeCnt = 0;
    let overshootCnt = 0;
    let edgeDensityCnt = 0;
    let skinMidEnergy = 0;
    let skinFlatCnt = 0;
    let darkNoiseSum = 0;
    let darkNoiseCnt = 0;

    for (let y = 2; y < h - 2; y += 2) {
      const row = y * w;
      for (let x = 2; x < w - 2; x += 2) {
        const i = row + x;
        const y0 = Y[i];
        const gx = Y[i + 1] - Y[i - 1];
        const gy = Y[i + w] - Y[i - w];
        const agx = Math.abs(gx);
        const agy = Math.abs(gy);
        const gMag = Math.hypot(gx, gy);

        const lap9 =
          Y[i - w - 1] - 2 * Y[i - w] + Y[i - w + 1] -
          2 * Y[i - 1] + 4 * y0 - 2 * Y[i + 1] +
          Y[i + w - 1] - 2 * Y[i + w] + Y[i + w + 1];
        const lap4 = 4 * y0 - Y[i - 1] - Y[i + 1] - Y[i - w] - Y[i + w];

        lapSum += lap4;
        lapSqSum += lap4 * lap4;
        lapCnt++;
        tenengradSum += gx * gx + gy * gy;
        if (gMag > 20) edgeDensityCnt++;

        if (agx + agy < 32 && y0 >= 10 && y0 <= 246) {
          const al = Math.abs(lap9);
          lumFlat.push(al);
          const dcb = Math.abs(Cb[i] - 0.25 * (Cb[i - 1] + Cb[i + 1] + Cb[i - w] + Cb[i + w]));
          const dcr = Math.abs(Cr[i] - 0.25 * (Cr[i - 1] + Cr[i + 1] + Cr[i - w] + Cr[i + w]));
          chrFlat.push(dcb + dcr);
          if (y0 < 64) {
            darkNoiseSum += al;
            darkNoiseCnt++;
          }
        }

        const cb = Cb[i];
        const cr = Cr[i];
        if (cb >= -51 && cb <= -1 && cr >= 5 && cr <= 45 && y0 > 55 && y0 < 230) {
          skinMidEnergy += Math.abs(lap4);
          skinFlatCnt++;
        }

        if (gMag > 14) {
          let ang = Math.atan2(gy, gx);
          if (ang < 0) ang += Math.PI;
          const bin = Math.min(7, Math.floor((ang / Math.PI) * 8));
          dirBins[bin] += gMag;
        }

        if (agx > 26 && agx > agy * 1.4 && x >= 3 && x < w - 3) {
          const p0 = Y[i - 3], p1 = Y[i - 1], p2 = Y[i + 1], p3 = Y[i + 3];
          const loSide = Math.min(p0, p3);
          const hiSide = Math.max(p0, p3);
          const over = Math.max(p1 - hiSide, p2 - hiSide, loSide - p1, loSide - p2);
          strongEdgeCnt++;
          if (over > 8.5) overshootCnt++;
        } else if (agy > 26 && agy > agx * 1.4 && y >= 3 && y < h - 3) {
          const p0 = Y[i - 3 * w], p1 = Y[i - w], p2 = Y[i + w], p3 = Y[i + 3 * w];
          const loSide = Math.min(p0, p3);
          const hiSide = Math.max(p0, p3);
          const over = Math.max(p1 - hiSide, p2 - hiSide, loSide - p1, loSide - p2);
          strongEdgeCnt++;
          if (over > 8.5) overshootCnt++;
        }
      }
    }

    const sigL = pctSorted(lumFlat, 0.55) / 4.2;
    const sigC = pctSorted(chrFlat, 0.65) * 1.55;
    const isoBoost = iso >= 6400 ? 24 : iso >= 3200 ? 18 : iso >= 1600 ? 12 : iso >= 800 ? 6 : 0;
    const noiseLumScore = clamp(jsRound(sigL * 11 + isoBoost * 1.0), 0, 100);
    const noiseChromaScore = clamp(jsRound(sigC * 14 + isoBoost * 1.1), 0, 100);
    const noiseScore = clamp(jsRound(noiseLumScore * 0.55 + noiseChromaScore * 0.45), 0, 100);

    const lapMean = lapCnt ? lapSum / lapCnt : 0;
    const lapVar = lapCnt ? Math.max(0, lapSqSum / lapCnt - lapMean * lapMean) : 0;
    const tenengrad = lapCnt ? tenengradSum / lapCnt : 0;
    const edgeDensity = lapCnt ? edgeDensityCnt / lapCnt : 0;

    const noiseLapPenalty = sigL * sigL * 14;
    const effLapVar = Math.max(0, lapVar - noiseLapPenalty);
    let defocusScore = 0;
    if (effLapVar < 120) defocusScore = clamp(jsRound(92 - (effLapVar / 120) * 35), 55, 92);
    else if (effLapVar < 420) defocusScore = clamp(jsRound(55 - ((effLapVar - 120) / 300) * 35), 20, 55);
    else defocusScore = clamp(jsRound(20 - Math.min(20, ((effLapVar - 420) / 800) * 20)), 0, 20);
    if (tenengrad < 320) defocusScore = Math.max(defocusScore, clamp(jsRound((1 - tenengrad / 320) * 65), 10, 68));

    // 4-directional 2nd-derivative variances
    let d0Sum = 0, d0Sq = 0, d90Sum = 0, d90Sq = 0, d45Sum = 0, d45Sq = 0, d135Sum = 0, d135Sq = 0, dCnt = 0;
    for (let y = 1; y < h - 1; y++) {
      const row = y * w;
      for (let x = 1; x < w - 1; x++) {
        const i = row + x;
        const c2 = 2 * Y[i];
        const v0 = Y[i + 1] - c2 + Y[i - 1];
        const v90 = Y[i + w] - c2 + Y[i - w];
        const v45 = Y[i + w + 1] - c2 + Y[i - w - 1];
        const v135 = Y[i + w - 1] - c2 + Y[i - w + 1];
        d0Sum += v0; d0Sq += v0 * v0;
        d90Sum += v90; d90Sq += v90 * v90;
        d45Sum += v45; d45Sq += v45 * v45;
        d135Sum += v135; d135Sq += v135 * v135;
        dCnt++;
      }
    }
    const _v = function (s, sq) { return dCnt ? Math.max(0.01, sq / dCnt - (s / dCnt) * (s / dCnt)) : 1; };
    const d0Var = _v(d0Sum, d0Sq), d90Var = _v(d90Sum, d90Sq), d45Var = _v(d45Sum, d45Sq), d135Var = _v(d135Sum, d135Sq);
    const d2Min = Math.min(d0Var, d90Var, d45Var, d135Var);
    const d2Max = Math.max(d0Var, d90Var, d45Var, d135Var);
    const d2Ratio = d2Max / Math.max(0.01, d2Min);

    let dirMin = Infinity, dirMax = 0, dirSum = 0;
    for (let b = 0; b < 8; b++) {
      const v = dirBins[b];
      dirSum += v;
      if (v > dirMax) dirMax = v;
      if (v < dirMin) dirMin = v;
    }
    const anisoRatio = dirSum > 10 ? (dirMax / Math.max(1e-3, dirMin)) : 1.0;

    // 6. JPEG 8x8 blockiness ratio
    let bDiff = 0, bCnt = 0, iDiff = 0, iCnt = 0;
    for (let y = 1; y < h - 1; y++) {
      const row = y * w;
      const isBy = (y & 7) === 7;
      for (let x = 1; x < w - 1; x++) {
        const isBx = (x & 7) === 7;
        const dx = Math.abs(Y[row + x + 1] - Y[row + x]);
        const dy = Math.abs(Y[row + x + w] - Y[row + x]);
        if (isBx) { bDiff += dx; bCnt++; } else { iDiff += dx; iCnt++; }
        if (isBy) { bDiff += dy; bCnt++; } else { iDiff += dy; iCnt++; }
      }
    }
    const blockRatio = (bCnt && iCnt) ? (bDiff / bCnt) / Math.max(0.4, iDiff / iCnt) : 1.0;
    const jpegBlockScore =
      blockRatio > 1.02
        ? clamp(jsRound(((blockRatio - 1.02) / 0.34) * 95), 0, 100)
        : 0;

    const isBlurred = defocusScore >= 65 && tenengrad < 220 && jpegBlockScore < 30;
    const notCollapsedDefocus = effLapVar >= 10;
    const isStronglyDirectional = d2Ratio >= 5.2 || anisoRatio >= 5.2;
    const motionBlurScore = (isBlurred && notCollapsedDefocus && isStronglyDirectional)
      ? clamp(jsRound(52 + Math.min(43, (Math.max(d2Ratio, anisoRatio) - 4.5) * 10)), 52, 95)
      : clamp(jsRound(Math.max(0, Math.min(d2Ratio, anisoRatio) - 4.2) * 8), 0, 32);

    const overshootRatio = strongEdgeCnt >= 15 ? overshootCnt / strongEdgeCnt : 0;
    const oversharpenScore =
      overshootRatio > 0.08
        ? clamp(jsRound(((overshootRatio - 0.08) / 0.32) * 95), 0, 100)
        : 0;

    const skinPixelRatio = lapCnt ? skinFlatCnt / lapCnt : 0;
    const meanSkinLap = skinFlatCnt > 60 ? skinMidEnergy / skinFlatCnt : 5.0;
    const skinTextureLossScore =
      skinFlatCnt > 60
        ? clamp(jsRound((1 - clamp((meanSkinLap - 1.0) / 5.5, 0, 1)) * 80), 0, 85)
        : 0;

    // 9. Low-light & shadow detail loss (exact luminance histogram percentile loop)
    let acc = 0;
    let p10 = 128, p25 = 128, p50 = 128;
    for (let b = 0; b < 256; b++) {
      acc += lumHist[b];
      if (acc >= n * 0.10 && p10 === 128 && b < 128) p10 = b;
      if (acc >= n * 0.25 && p25 === 128 && b < 128) p25 = b;
      if (acc >= n * 0.50) { p50 = b; break; }
    }
    const darkAvgNoise = darkNoiseCnt > 20 ? darkNoiseSum / darkNoiseCnt / 4.2 : 0;
    const lowLightScore = clamp(
      jsRound(clamp((105 - p25) / 85, 0, 1) * 75 + clamp((darkAvgNoise - 1.0) / 4.5, 0, 1) * 25),
      0,
      100
    );

    const faceWidthRatio = maxDim > 0 && faceWidthPx > 0 ? clamp(faceWidthPx / maxDim, 0, 1) : 0;
    const faceAreaRatio = (rawW > 0 && rawH > 0 && faceWidthPx > 0 && faceHeightPx > 0)
      ? clamp((faceWidthPx * faceHeightPx) / (rawW * rawH), 0, 1)
      : 0;

    return {
      axes: {
        resolution: resolutionScore,
        defocus: defocusScore,
        motionBlur: motionBlurScore,
        jpegBlock: jpegBlockScore,
        noiseLum: noiseLumScore,
        noiseChroma: noiseChromaScore,
        noise: noiseScore,
        oversharpen: oversharpenScore,
        skinTextureLoss: skinTextureLossScore,
        lowLight: lowLightScore
      },
      metrics: {
        rawW,
        rawH,
        maxDim,
        minDim,
        iso,
        sigL,
        sigC,
        effLapVar,
        tenengrad,
        anisoRatio,
        d2Ratio,
        blockRatio,
        overshootRatio,
        meanSkinLap,
        skinPixelRatio,
        highlightClipPct,
        shadowClipPct,
        faceWidthRatio,
        faceAreaRatio,
        hasFace: faceBox ? 1 : 0,
        p10,
        p25,
        p50,
        lumaStd,
        satMean,
        edgeDensity
      }
    };
  }

  function cropPatchRGBA(rgba, iw, ih, sx, sy, cw, ch) {
    const out = new Uint8Array(cw * ch * 4);
    for (let y = 0; y < ch; y++) {
      const srcRow = ((sy + y) * iw + sx) * 4;
      const dstRow = y * cw * 4;
      out.set(rgba.subarray(srcRow, srcRow + cw * 4), dstRow);
    }
    return out;
  }

  function analyzeImageRGBA(rgba, iw, ih, opts) {
    const o = opts || {};
    const iso = Math.max(0, Number(o.iso) || 0);
    const faceBox = Array.isArray(o.faceBox) && o.faceBox.length === 4 ? o.faceBox : null;

    if (Math.max(iw, ih) <= 640) {
      const sw = Math.min(iw, 512);
      const sh = Math.min(ih, 512);
      const sx = Math.floor(Math.max(0, (iw - sw) * 0.5) / 8) * 8;
      const sy = Math.floor(Math.max(0, (ih - sh) * 0.4) / 8) * 8;
      const patch = (sw === iw && sh === ih && sx === 0 && sy === 0)
        ? rgba
        : cropPatchRGBA(rgba, iw, ih, sx, sy, sw, sh);
      return analyzePatchRGBA(patch, sw, sh, { rawW: iw, rawH: ih, iso, faceBox });
    }

    const ps = 256;
    const coords = [];
    if (faceBox) {
      const cx = (Number(faceBox[0]) + Number(faceBox[2])) * 0.5;
      const cy = (Number(faceBox[1]) + Number(faceBox[3])) * 0.5;
      coords.push([
        clamp(Math.floor((cx - ps / 2) / 8) * 8, 0, Math.max(0, iw - ps)),
        clamp(Math.floor((cy - ps / 2) / 8) * 8, 0, Math.max(0, ih - ps))
      ]);
    }
    coords.push([Math.floor(Math.max(0, (iw - ps) * 0.5) / 8) * 8, Math.floor(Math.max(0, (ih - ps) * 0.25) / 8) * 8]);
    coords.push([Math.floor(Math.max(0, (iw - ps) * 0.5) / 8) * 8, Math.floor(Math.max(0, (ih - ps) * 0.5) / 8) * 8]);
    coords.push([Math.floor(Math.max(0, (iw - ps) * 0.4) / 8) * 8, Math.floor(Math.max(0, (ih - ps) * 0.65) / 8) * 8]);

    let bestDiag = null;
    let maxNoise = -1;
    let maxJpeg = -1;
    const pw = Math.min(ps, iw);
    const ph = Math.min(ps, ih);
    const count = Math.min(4, coords.length);

    for (let k = 0; k < count; k++) {
      const sx = coords[k][0];
      const sy = coords[k][1];
      const patch = cropPatchRGBA(rgba, iw, ih, sx, sy, pw, ph);
      const d = analyzePatchRGBA(patch, pw, ph, { rawW: iw, rawH: ih, iso, faceBox });
      if (!bestDiag) bestDiag = d;
      if (d.axes.noise > maxNoise) {
        maxNoise = d.axes.noise;
        bestDiag.axes.noise = d.axes.noise;
        bestDiag.axes.noiseLum = Math.max(bestDiag.axes.noiseLum, d.axes.noiseLum);
        bestDiag.axes.noiseChroma = Math.max(bestDiag.axes.noiseChroma, d.axes.noiseChroma);
        bestDiag.metrics.sigL = Math.max(bestDiag.metrics.sigL, d.metrics.sigL);
        bestDiag.metrics.sigC = Math.max(bestDiag.metrics.sigC, d.metrics.sigC);
      }
      if (d.axes.jpegBlock > maxJpeg) {
        maxJpeg = d.axes.jpegBlock;
        bestDiag.axes.jpegBlock = d.axes.jpegBlock;
        bestDiag.metrics.blockRatio = Math.max(bestDiag.metrics.blockRatio, d.metrics.blockRatio);
      }
      if (d.axes.motionBlur > bestDiag.axes.motionBlur) {
        bestDiag.axes.motionBlur = d.axes.motionBlur;
      }
      if (d.axes.defocus > bestDiag.axes.defocus && k === 0) {
        bestDiag.axes.defocus = d.axes.defocus;
      }
    }
    return bestDiag;
  }

  function diagToFeatures36(diag) {
    const a = diag.axes;
    const m = diag.metrics;
    const f = new Float32Array(36);
    f[0] = a.noiseLum / 100;
    f[1] = a.noiseChroma / 100;
    f[2] = a.noise / 100;
    f[3] = clamp(m.sigL / 10, 0, 2);
    f[4] = clamp(m.sigC / 10, 0, 2);
    f[5] = clamp(m.sigC / Math.max(0.1, m.sigL + m.sigC), 0, 1);
    f[6] = a.lowLight / 100;
    f[7] = m.p10 / 255;
    f[8] = m.p25 / 255;
    f[9] = m.p50 / 255;
    f[10] = a.defocus / 100;
    f[11] = a.motionBlur / 100;
    f[12] = clamp(Math.log1p(Math.max(0, m.effLapVar)) / 8.0, 0, 2);
    f[13] = clamp(Math.log1p(Math.max(0, m.tenengrad)) / 10.0, 0, 2);
    f[14] = clamp(Math.log1p(Math.max(0, m.d2Ratio)) / 4.0, 0, 2);
    f[15] = clamp(Math.log1p(Math.max(0, m.anisoRatio)) / 4.0, 0, 2);
    f[16] = a.jpegBlock / 100;
    f[17] = clamp((m.blockRatio - 1.0) / 0.5, -1, 2);
    f[18] = a.oversharpen / 100;
    f[19] = clamp(m.overshootRatio, 0, 1);
    f[20] = a.skinTextureLoss / 100;
    f[21] = clamp(m.skinPixelRatio, 0, 1);
    f[22] = clamp(Math.log1p(Math.max(0, m.meanSkinLap)) / 4.0, 0, 2);
    f[23] = clamp(m.highlightClipPct, 0, 1);
    f[24] = clamp(m.shadowClipPct, 0, 1);
    f[25] = clamp(m.faceWidthRatio, 0, 1);
    f[26] = clamp(m.faceAreaRatio, 0, 1);
    f[27] = m.hasFace ? 1.0 : 0.0;
    f[28] = clamp(Math.log1p(Math.max(0, m.maxDim)) / 10.0, 0, 2);
    f[29] = clamp(Math.log1p(Math.max(0, m.minDim)) / 10.0, 0, 2);
    f[30] = m.iso > 0 ? clamp(Math.log1p(m.iso) / 11.0, 0, 2) : 0.0;
    f[31] = m.iso > 0 ? 1.0 : 0.0;
    f[32] = clamp((m.rawW / Math.max(1, m.rawH)) / 2.5, 0, 2);
    f[33] = clamp(m.lumaStd / 128.0, 0, 2);
    f[34] = clamp(m.satMean, 0, 1);
    f[35] = clamp(m.edgeDensity, 0, 1);
    return f;
  }

  function extractHdFeaturesFromRGBA(rgba, iw, ih, opts) {
    return diagToFeatures36(analyzeImageRGBA(rgba, iw, ih, opts));
  }

  function computeBaselineHdPolicyFromDiag(diag) {
    const a = diag.axes;
    const m = diag.metrics;
    const maxDim = m.maxDim || 0;
    const runNr = maxDim >= 256 ? (a.noise >= 30 || a.noiseChroma >= 38) : (a.noise >= 55);
    const nrStrength = runNr ? clamp(jsRound(35 + a.noise * 0.65), 35, 96) : 0;
    const fgRatio = runNr ? (a.noise >= 55 ? 86 : a.noise >= 42 ? 72 : 55) : 50;
    const sharpenAtten = a.oversharpen >= 30 ? clamp(1.0 - (a.oversharpen - 20) / 100, 0.35, 0.9) : 1.0;
    const isTrueMotionBlur = a.motionBlur >= 48 && a.motionBlur >= a.defocus * 0.90;

    let hdStrength = 0;
    if (runNr && a.noise >= 42 && maxDim >= 400) {
      // P0-1 guard: avoid amplifying high-ISO noise
      hdStrength = 0;
    } else if (isTrueMotionBlur) {
      hdStrength = 85;
    } else if (a.resolution >= 60 && maxDim < 400) {
      hdStrength = clamp(jsRound((68 + a.defocus * 0.16) * sharpenAtten), 42, 92);
    } else if (a.resolution >= 60) {
      hdStrength = clamp(jsRound((60 + a.defocus * 0.14) * sharpenAtten), 38, 86);
    } else if (a.jpegBlock >= 32 || (a.defocus >= 36 && !runNr) || a.resolution >= 28) {
      hdStrength = clamp(jsRound((52 + Math.max(a.defocus, a.jpegBlock) * 0.28) * sharpenAtten), 30, 82);
    } else {
      hdStrength = a.oversharpen >= 45 ? 0 : 32;
    }

    const skinHlfFactor = a.skinTextureLoss >= 45 ? 1.15 : a.noise >= 55 ? 0.85 : 1.0;
    const skinHlf = clamp(jsRound(skinHlfFactor * 75), 40, 100);
    const skinProt = clamp(jsRound(58 + a.skinTextureLoss * 0.25 - a.noise * 0.08), 40, 88);
    const eye = clamp(jsRound((68 + a.defocus * 0.28) * sharpenAtten), 28, 92);
    const hair = clamp(jsRound((66 + a.defocus * 0.26) * sharpenAtten), 28, 90);
    const eyebrow = clamp(jsRound((52 + a.defocus * 0.24) * sharpenAtten), 22, 82);
    const lip = clamp(jsRound((28 + a.defocus * 0.12) * sharpenAtten), 12, 55);
    const irisLift = clamp(jsRound(50 + a.lowLight * 0.15 - a.oversharpen * 0.12), 25, 78);
    const bgCalm = clamp(jsRound(54 + a.noise * 0.25), 40, 88);
    const isoBoost = m.iso >= 6400 ? 24 : m.iso >= 3200 ? 18 : m.iso >= 1600 ? 12 : m.iso >= 800 ? 6 : 0;
    const nrCol = clamp(jsRound(m.sigC * 14 + isoBoost * 1.2), 20, 92);
    const nrLum = clamp(jsRound(m.sigL * 11 + isoBoost * 1.1), 16, 85);
    const sharp = clamp(jsRound((a.noiseLum * 0.28 + Math.max(0, a.defocus - 25) * 0.18) * sharpenAtten), 0, 32);
    const clarity = a.oversharpen >= 45
      ? clamp(jsRound(-10 - (a.oversharpen - 45) * 0.25), -28, 0)
      : clamp(jsRound(a.defocus * 0.12 - a.noise * 0.10), -18, 18);

    return {
      nrStrength,
      fgRatio,
      hdStrength,
      skinProt,
      skinHlf,
      eye,
      hair,
      sharp,
      clarity,
      eyebrow,
      lip,
      irisLift,
      bgCalm,
      nrCol,
      nrLum
    };
  }

  function computeBaselineHdPolicy(rgba, iw, ih, opts) {
    return computeBaselineHdPolicyFromDiag(analyzeImageRGBA(rgba, iw, ih, opts));
  }

  const API = {
    analyzePatchRGBA,
    analyzeImageRGBA,
    diagToFeatures36,
    extractHdFeaturesFromRGBA,
    computeBaselineHdPolicyFromDiag,
    computeBaselineHdPolicy
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = API;
  }
  root.AWHdReference = API;
})(typeof globalThis !== 'undefined' ? globalThis : self);
