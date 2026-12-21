// Live 5-fold cross-validated Ridge regression evaluating:
//   Model A: Raw AOD only -> surface PM2.5
//   Model B: Physics-corrected AOD (AOD / max(PBLH_km, 0.15)) -> surface PM2.5
//   Model C: Full physics + meteorology + trace gases -> surface PM2.5
// Uses Gaussian elimination with partial pivoting — zero external dependencies.

function solveLinear(A, b) {
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-12) continue;
    [M[col], M[pivot]] = [M[pivot], M[col]];

    const div = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= div;

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let j = col; j <= n; j++) M[r][j] -= factor * M[col][j];
    }
  }
  return M.map(row => row[n]);
}

function fitRidge(X, y, lambda = 1e-2) {
  const n = X.length;
  const p = X[0].length;

  // Standardize features (except intercept)
  const means = new Array(p).fill(0);
  const stds = new Array(p).fill(1);
  for (let j = 0; j < p; j++) {
    means[j] = X.reduce((s, r) => s + r[j], 0) / n;
    const variance = X.reduce((s, r) => s + (r[j] - means[j]) ** 2, 0) / n;
    stds[j] = Math.sqrt(variance) || 1;
  }

  const yMean = y.reduce((s, v) => s + v, 0) / n;
  const Xs = X.map(r => r.map((v, j) => (v - means[j]) / stds[j]));

  const XtX = Array.from({ length: p }, () => new Array(p).fill(0));
  const Xty = new Array(p).fill(0);
  for (let i = 0; i < n; i++) {
    const yc = y[i] - yMean;
    for (let j = 0; j < p; j++) {
      Xty[j] += Xs[i][j] * yc;
      for (let k = j; k < p; k++) {
        XtX[j][k] += Xs[i][j] * Xs[i][k];
      }
    }
  }
  for (let j = 0; j < p; j++) {
    XtX[j][j] += lambda;
    for (let k = 0; k < j; k++) XtX[j][k] = XtX[k][j];
  }

  const w = solveLinear(XtX, Xty);

  return {
    means,
    stds,
    yMean,
    w,
    predict(row) {
      let sum = yMean;
      for (let j = 0; j < p; j++) sum += w[j] * ((row[j] - means[j]) / stds[j]);
      return Math.max(0, sum);
    },
  };
}

function calcMetrics(yTrue, yPred) {
  const n = yTrue.length;
  const meanY = yTrue.reduce((s, v) => s + v, 0) / n;
  let sse = 0;
  let sst = 0;
  let sae = 0;
  for (let i = 0; i < n; i++) {
    const err = yTrue[i] - yPred[i];
    sse += err * err;
    sst += (yTrue[i] - meanY) ** 2;
    sae += Math.abs(err);
  }
  const rmse = Math.sqrt(sse / n);
  const mae = sae / n;
  const r2 = sst > 0 ? 1 - sse / sst : 0;

  // Pearson correlation R
  const meanP = yPred.reduce((s, v) => s + v, 0) / n;
  let num = 0, denY = 0, denP = 0;
  for (let i = 0; i < n; i++) {
    const dy = yTrue[i] - meanY;
    const dp = yPred[i] - meanP;
    num += dy * dp;
    denY += dy * dy;
    denP += dp * dp;
  }
  const r = denY > 0 && denP > 0 ? num / Math.sqrt(denY * denP) : 0;

  return {
    r: Number(r.toFixed(3)),
    r2: Number(r2.toFixed(3)),
    rmse: Number(rmse.toFixed(2)),
    mae: Number(mae.toFixed(2)),
    n,
  };
}

function crossValidate(samples, featureFn, k = 5, lambda = 1.0) {
  const n = samples.length;
  if (n < 15) return null;

  // Deterministic shuffled index order so results are reproducible
  const indices = Array.from({ length: n }, (_, i) => i);
  const ordered = [];
  const step = 7;
  for (let offset = 0; offset < step; offset++) {
    for (let i = offset; i < n; i += step) ordered.push(indices[i]);
  }

  const yTrue = [];
  const yPred = [];
  for (let fold = 0; fold < k; fold++) {
    const Xtr = [], ytr = [], Xte = [], yte = [];
    for (let pos = 0; pos < ordered.length; pos++) {
      const s = samples[ordered[pos]];
      const feat = featureFn(s);
      if (pos % k === fold) {
        Xte.push(feat);
        yte.push(s.pm2_5);
      } else {
        Xtr.push(feat);
        ytr.push(s.pm2_5);
      }
    }
    if (!Xtr.length || !Xte.length) continue;
    const model = fitRidge(Xtr, ytr, lambda);
    for (let i = 0; i < Xte.length; i++) {
      yTrue.push(yte[i]);
      yPred.push(model.predict(Xte[i]));
    }
  }

  return calcMetrics(yTrue, yPred);
}

/**
 * Evaluate raw AOD vs PBLH-corrected AOD vs full multivariate model on real samples.
 * Each sample: { pm2_5, aod, pblh_m, pblh_corrected_aod, no2, co_mg_m3, temp_c, rh_pct, wind_speed_ms, hcho, pressure_hpa }
 */
export function evaluateLiveModels(rawSamples) {
  const samples = rawSamples.filter(
    s =>
      Number.isFinite(s.pm2_5) &&
      Number.isFinite(s.aod) &&
      Number.isFinite(s.pblh_m) &&
      s.pm2_5 >= 0 &&
      s.aod >= 0
  );

  if (samples.length < 20) {
    return {
      available: false,
      sampleCount: samples.length,
      reason: 'Insufficient paired live observations for 5-fold cross-validation.',
    };
  }

  const rawAod = crossValidate(samples, s => [s.aod], 5, 0.5);
  const pblhAod = crossValidate(samples, s => [s.pblh_corrected_aod], 5, 0.5);
  const fullFeatures = [
    { name: 'AOD (raw)', fn: s => s.aod },
    { name: 'PBLH-corrected AOD', fn: s => s.pblh_corrected_aod },
    { name: 'PBLH (m)', fn: s => s.pblh_m },
    { name: 'HCHO (µg/m³)', fn: s => s.hcho ?? 0 },
    { name: 'CO (mg/m³)', fn: s => s.co_mg_m3 ?? 0 },
    { name: 'NO₂ (µg/m³)', fn: s => s.no2 ?? 0 },
    { name: 'Temp (°C)', fn: s => s.temp_c ?? 0 },
    { name: 'Humidity (%)', fn: s => s.rh_pct ?? 0 },
    { name: 'Wind Speed (m/s)', fn: s => s.wind_speed_ms ?? 0 },
    { name: 'Precip (mm)', fn: s => s.precip_mm ?? 0 },
    { name: 'Cloud Cover (%)', fn: s => s.cloud_cover_pct ?? 0 },
  ];
  const multiModel = crossValidate(
    samples,
    s => fullFeatures.map(f => f.fn(s)),
    5,
    2.0
  );

  // Fit full model once to inspect standardized coefficient magnitudes (feature importance)
  const fullFit = fitRidge(
    samples.map(s => fullFeatures.map(f => f.fn(s))),
    samples.map(s => s.pm2_5),
    2.0
  );
  const absSum = fullFit.w.reduce((s, v) => s + Math.abs(v), 0) || 1;
  const featureImportance = fullFeatures
    .map((f, i) => ({
      feature: f.name,
      weight: Number(fullFit.w[i].toFixed(2)),
      importance: Number(((Math.abs(fullFit.w[i]) / absSum) * 100).toFixed(1)),
    }))
    .sort((a, b) => b.importance - a.importance);

  const rmseReductionVsRawPct =
    rawAod && pblhAod && rawAod.rmse > 0
      ? Number((((rawAod.rmse - pblhAod.rmse) / rawAod.rmse) * 100).toFixed(1))
      : 0;
  const multiReductionVsRawPct =
    rawAod && multiModel && rawAod.rmse > 0
      ? Number((((rawAod.rmse - multiModel.rmse) / rawAod.rmse) * 100).toFixed(1))
      : 0;

  return {
    available: true,
    method: '5-Fold Cross-Validated Ridge Regression (live paired grid × hourly observations)',
    target: 'Surface PM₂.₅ (µg/m³)',
    sampleCount: samples.length,
    models: {
      rawAod,
      pblhCorrectedAod: pblhAod,
      fullMultivariate: multiModel,
    },
    rmseDeltaPblhVsRawPct: rmseReductionVsRawPct,
    rmseDeltaFullVsRawPct: multiReductionVsRawPct,
    featureImportance,
  };
}
