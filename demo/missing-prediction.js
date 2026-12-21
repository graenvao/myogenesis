"use strict";
/* MyoGenesis demo — missing-prediction handling (pure, testable).
   Invariant: a missing / null / NaN / non-finite prediction is an
   explicit missing state (null here), never ground truth, never 0,
   and never scored. A real predicted 0 is finite and IS scored, so
   a genuine perfect prediction still reports a true 0 error.
   Loaded before app.js in the browser (window.MyoMissing) and
   require()-able from Node for tests/test_demo_missing_prediction.py. */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  if (root) root.MyoMissing = api;
})(typeof window !== "undefined" ? window : null, function () {
  const FINGERS = ["thumb", "index", "middle", "ring", "pinky"];

  function isFiniteNumber(v) {
    return typeof v === "number" && Number.isFinite(v);
  }
  /* One angle value: finite numbers pass (scaled), everything else
     (null, undefined, NaN, +/-Infinity, strings, objects) is missing. */
  function sanitiseValue(v, scale) {
    return isFiniteNumber(v) ? v * (scale == null ? 1 : scale) : null;
  }
  function nullRow(width) {
    return new Array(Math.max(0, width | 0)).fill(null);
  }
  function sanitiseRow(row, width, scale) {
    const out = nullRow(width);
    if (!Array.isArray(row)) return out;
    for (let i = 0; i < width; i++) out[i] = sanitiseValue(row[i], scale);
    return out;
  }
  /* Rows for exactly `frames` frames. Absent/short/non-array input
     pads with all-null (missing) rows — it is NEVER backfilled from
     measured angles or from another model. Extra rows are dropped. */
  function sanitiseRows(rows, frames, width, scale) {
    const out = [];
    for (let f = 0; f < frames; f++)
      out.push(sanitiseRow(Array.isArray(rows) ? rows[f] : null, width, scale));
    return out;
  }
  /* Interpolate one row at fractional pos. If either endpoint of a
     column is missing, the result is missing too (no interpolation
     across a gap, no coercion of null to 0), except exactly at the
     finite endpoint itself. */
  function interpRow(rows, pos, width) {
    const w = width != null ? width
      : (Array.isArray(rows) && Array.isArray(rows[0]) ? rows[0].length : 0);
    if (!Array.isArray(rows) || !rows.length) return nullRow(w);
    const clamped = Math.min(rows.length - 1, Math.max(0, pos));
    const i = Math.floor(clamped);
    const j = Math.min(rows.length - 1, i + 1);
    const t = Math.min(1, Math.max(0, clamped - i));
    const a = sanitiseRow(rows[i], w);
    const b = sanitiseRow(rows[j], w);
    return a.map((v, k) => {
      if (t === 0) return v;
      if (t === 1) return b[k];
      if (v === null || b[k] === null) return null;
      return v + (b[k] - v) * t;
    });
  }
  function errorOrNull(measured, predicted) {
    return isFiniteNumber(measured) && isFiniteNumber(predicted)
      ? Math.abs(measured - predicted) : null;
  }
  /* Per-frame stats over the primary joints. Missing measured or
     predicted values are excluded from the mean and counted; when
     nothing is scorable, mean/worst are null (displayed as missing),
     never 0. */
  function primaryErrorStats(measuredRow, predictedRow, primaryCols) {
    const errors = primaryCols.map((col) =>
      errorOrNull(measuredRow && measuredRow[col], predictedRow && predictedRow[col]));
    let sum = 0, count = 0, worst = null, worstIndex = -1;
    errors.forEach((e, k) => {
      if (e === null) return;
      sum += e; count++;
      if (worst === null || e > worst) { worst = e; worstIndex = k; }
    });
    return {
      errors, count, missing: primaryCols.length - count,
      mean: count ? sum / count : null, worst, worstIndex,
    };
  }
  /* Whole-trial MAE over primary joints. predCols maps primary index
     -> column in predRows (null/omitted = same index, e.g. GRU 8-wide
     rows). predRows may be null (model absent for this trial): every
     value is then missing. Denominator is scored values only. */
  function trialPrimaryMAE(measuredRows, predRows, primaryCols, predCols) {
    let sum = 0, count = 0;
    const frames = Array.isArray(measuredRows) ? measuredRows.length : 0;
    for (let f = 0; f < frames; f++)
      for (let k = 0; k < primaryCols.length; k++) {
        const e = errorOrNull(
          measuredRows[f] && measuredRows[f][primaryCols[k]],
          Array.isArray(predRows) && predRows[f]
            ? predRows[f][predCols ? predCols[k] : k] : null);
        if (e !== null) { sum += e; count++; }
      }
    const total = frames * primaryCols.length;
    return { mae: count ? sum / count : null, count, missing: total - count, total };
  }
  /* Per-joint trial MAE + per-frame mean-error series (null where a
     frame has no scorable primary joint, so timelines show a gap
     instead of a false dip to 0). */
  function jointStats(measuredRows, predRows, primaryCols, predCols) {
    const frames = Array.isArray(measuredRows) ? measuredRows.length : 0;
    const sums = primaryCols.map(() => 0);
    const counts = primaryCols.map(() => 0);
    const series = new Array(frames).fill(null);
    let worstFrame = -1, worstMean = null, missing = 0;
    for (let f = 0; f < frames; f++) {
      let frameSum = 0, frameCount = 0;
      for (let k = 0; k < primaryCols.length; k++) {
        const e = errorOrNull(
          measuredRows[f] && measuredRows[f][primaryCols[k]],
          Array.isArray(predRows) && predRows[f]
            ? predRows[f][predCols ? predCols[k] : k] : null);
        if (e === null) { missing++; continue; }
        sums[k] += e; counts[k]++; frameSum += e; frameCount++;
      }
      if (frameCount) {
        series[f] = frameSum / frameCount;
        if (worstMean === null || series[f] > worstMean) {
          worstMean = series[f]; worstFrame = f;
        }
      }
    }
    return {
      jointMAE: sums.map((s, k) => (counts[k] ? s / counts[k] : null)),
      jointCounts: counts,
      jointMissing: counts.map((c) => frames - c),
      series, worstFrame, worstMean, missing,
      count: counts.reduce((a, b) => a + b, 0),
    };
  }
  /* GRU composite: primary joints come from the GRU row ONLY. A
     missing GRU value overwrites the borrowed ridge row with null —
     ridge (or measured) must never stand in for a GRU prediction.
     Thumb/wrist/palm are borrowed from ridge-7 as labelled; DIP is
     derived from PIP and is missing when PIP is. primaryRow may be
     null (GRU absent for this trial) -> all primary joints missing. */
  function compositeGruRow(borrowedRow, primaryRow, primaryCols) {
    const width = Math.max(
      Array.isArray(borrowedRow) ? borrowedRow.length : 0,
      primaryCols.length ? Math.max.apply(null, primaryCols) + 1 : 0, 15);
    const row = sanitiseRow(borrowedRow, width);
    primaryCols.forEach((col, k) => {
      row[col] = primaryRow ? sanitiseValue(primaryRow[k]) : null;
    });
    // DIP columns (5, 8, 11, 14) derived from PIP (4, 7, 10, 13).
    [[5, 4], [8, 7], [11, 10], [14, 13]].forEach(([dip, pip]) => {
      if (dip < width) row[dip] = isFiniteNumber(row[pip]) ? 0.67 * row[pip] : null;
    });
    return row;
  }
  /* Map an angle row to [5 fingers][3 joints]; missing stays null.
     Unmapped/missing joints are NOT neighbour-filled or zero-filled:
     the caller hides that finger and labels the prediction missing. */
  function angleRowToFingers(row, jointNames) {
    const out = FINGERS.map(() => [null, null, null]);
    const assigned = FINGERS.map(() => [false, false, false]);
    let mapped = 0;
    if (Array.isArray(jointNames)) {
      jointNames.forEach((name, idx) => {
        const s = String(name).toLowerCase();
        const fi = FINGERS.findIndex((f) =>
          s.includes(f) || (f === "pinky" && s.includes("little")));
        if (fi < 0) return;
        let ji = -1;
        if (s.includes("cmc")) ji = 0;
        else if (s.includes("mcp")) ji = fi === 0 ? 1 : 0;
        else if (s.includes("pip")) ji = 1;
        else if (s.includes("dip")) ji = 2;
        else if (s.includes("ip")) ji = 2;
        else { const m = s.match(/([123])\s*$/); if (m) ji = +m[1] - 1; }
        if (ji >= 0 && !assigned[fi][ji]) {
          assigned[fi][ji] = true; mapped++;
          out[fi][ji] = sanitiseValue(Array.isArray(row) ? row[idx] : null);
        }
      });
    }
    if (mapped >= 10) return out;
    if (Array.isArray(row) && row.length >= 15) {
      for (let i = 0; i < 5; i++)
        for (let j = 0; j < 3; j++) out[i][j] = sanitiseValue(row[i * 3 + j]);
      return out;
    }
    // Short rows: first five are per-finger total curl; missing total
    // means the whole finger is missing.
    const frac = [0.45, 0.34, 0.21];
    for (let i = 0; i < 5; i++) {
      const total = sanitiseValue(Array.isArray(row) ? row[i] : null);
      for (let j = 0; j < 3; j++)
        out[i][j] = total === null ? null : total * frac[j] * 2.1;
    }
    return out;
  }
  function missingPrimaryNames(predictedRow, primaryCols, primaryNames) {
    const names = [];
    primaryCols.forEach((col, k) => {
      if (!isFiniteNumber(predictedRow && predictedRow[col])) names.push(primaryNames[k]);
    });
    return names;
  }
  function formatAngle(v, digits) {
    return isFiniteNumber(v) ? v.toFixed(digits == null ? 0 : digits) + "°" : "missing";
  }
  /* Trial-MAE readout: "missing" when nothing was scored, value plus
     an explicit missing count when only part of the trial scored. */
  function formatMaeStats(stats, digits) {
    if (!stats || stats.mae === null || !isFiniteNumber(stats.mae)) return "missing";
    const base = stats.mae.toFixed(digits == null ? 1 : digits) + "°";
    return stats.missing ? `${base} (${stats.missing} missing)` : base;
  }
  return {
    FINGERS, isFiniteNumber, sanitiseValue, sanitiseRow, sanitiseRows,
    nullRow, interpRow, errorOrNull, primaryErrorStats, trialPrimaryMAE,
    jointStats, compositeGruRow, angleRowToFingers, missingPrimaryNames,
    formatAngle, formatMaeStats,
  };
});
