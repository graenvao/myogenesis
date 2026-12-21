"use strict";
/* MyoGenesis demo — recorded EMG playback instrument.
   Data: data/demo.json (ridge 3/7) + data/v2-gru7.json (v2 GRU 7ch,
   primary 8 joints only, composited over ridge-7 for thumb/wrist/palm
   and labelled as such). See README.md. Falls back to a clearly
   labelled synthetic placeholder so the UI works standalone, and to
   the launch video if WebGL itself is unavailable. Boot is staged and
   reversible: a slow connection shows progress (and, past a generous
   deadline, the video) without killing the load — when the data or
   graphics arrive, the interactive demo replaces the fallback. */

const $ = (id) => document.getElementById(id);
const DEG = Math.PI / 180;
const FINGERS = ["thumb", "index", "middle", "ring", "pinky"];
const DEFAULT_JOINT_NAMES = [
  "thumb_cmc", "thumb_mcp", "thumb_ip",
  "index_mcp", "index_pip", "index_dip",
  "middle_mcp", "middle_pip", "middle_dip",
  "ring_mcp", "ring_pip", "ring_dip",
  "pinky_mcp", "pinky_pip", "pinky_dip",
  "wrist_flexion", "wrist_deviation", "palm_arch",
];
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
/* Demo-row columns of the 8 primary joints (index..pinky MCP/PIP), the
   headline metric in the README and the only joints the v2 GRU predicts. */
const PRIMARY_COLS = [3, 4, 6, 7, 9, 10, 12, 13];
const PRIMARY_NAMES = ["index MCP", "index PIP", "middle MCP", "middle PIP",
  "ring MCP", "ring PIP", "pinky MCP", "pinky PIP"];
const lerp = (a, b, t) => a + (b - a) * t;
/* Missing-prediction helpers (demo/missing-prediction.js, loaded
   before this file): missing/null/NaN predictions stay explicit
   nulls — never ground truth, never 0, never scored. */
const MP = window.MyoMissing;

/* ---------------- boot reliability ----------------
   QA overrides (clamped): ?bootDeadlineMs=2500&fetchIdleMs=5000
   &contextRestoreMs=2500 — used by the headless reliability checks. */
const bootParams = new URLSearchParams(location.search);
const clampParam = (name, fallback, lo, hi) => {
  const v = parseInt(bootParams.get(name) || "", 10);
  return Number.isFinite(v) ? clamp(v, lo, hi) : fallback;
};
/* Soft deadline: past this the fallback video appears, but boot keeps
   running and hideFallback() swaps the demo back in when it is ready.
   55 s, not 12: demo.json is ~840 KB, which a slow link legitimately
   needs longer than 12 s for. */
const BOOT_DEADLINE_MS = clampParam("bootDeadlineMs", 55000, 2000, 90000);
const FETCH_IDLE_MS = clampParam("fetchIdleMs", 20000, 1000, 60000);
const CONTEXT_RESTORE_MS = clampParam("contextRestoreMs", 8000, 1000, 30000);
let bootReady = false;        // true once the interactive demo is live
let bootInProgress = false;
let fallbackVisible = false;
let fallbackKind = null;      // "pending" | "fatal" | "context"
let savedSourceLabel = null;
let retryHandler = () => location.reload();
let retryWired = false;
let loadingStage = "";
function setLoadingStage(text, sub) {
  loadingStage = text;
  const el = $("loadingText");
  if (el && el.textContent !== text) el.textContent = text;
  if (sub !== undefined) {
    const subEl = $("loadingSub");
    if (subEl && subEl.textContent !== sub) subEl.textContent = sub;
  }
}
function ensureRetryWired() {
  if (retryWired) return;
  const retry = $("fallbackRetry");
  if (!retry) return;
  retryWired = true;
  retry.addEventListener("click", () => retryHandler());
}
/* Show the fallback video. Never terminal: boot, a context restore, or
   the retry button can hide it again via hideFallback(). */
function showFallback(reason, kind) {
  kind = kind || "fatal";
  ensureRetryWired();
  if (!fallbackVisible) {
    const label = $("sourceLabel");
    if (label) savedSourceLabel = {
      text: label.textContent, title: label.title,
      synthetic: label.classList.contains("is-synthetic"),
    };
  }
  fallbackVisible = true;
  fallbackKind = kind;
  document.body.classList.remove("is-loading");
  document.body.classList.add("is-fallback");
  const loading = $("loading");
  if (loading) loading.hidden = true;
  const fb = $("fallback");
  if (fb) fb.hidden = false;
  const gl = $("gl");
  if (gl) gl.style.display = "none";
  const title = $("fallbackTitle");
  if (title) title.textContent = kind === "pending"
    ? "Still loading the interactive demo…"
    : "The interactive demo could not start in this browser.";
  const reasonEl = $("fallbackReason");
  if (reasonEl && reason) reasonEl.textContent = kind === "pending"
    ? `Still loading (${reason}). Here is the corrected launch video ` +
      "meanwhile — the interactive demo will replace it automatically " +
      "when it is ready, no need to reload."
    : `The interactive demo could not start (${reason}). Here is the corrected ` +
      "launch video instead (recorded dev-participant EMG playback, not the held-out test set).";
  const label = $("sourceLabel");
  if (label) {
    label.textContent = kind === "pending"
      ? "Still loading — fallback video meanwhile"
      : "Interactive demo unavailable — fallback video";
    label.classList.add("is-synthetic");
  }
  if (window.console) console.warn("MyoGenesis fallback:", reason);
}
function hideFallback() {
  if (!fallbackVisible) return;
  fallbackVisible = false;
  fallbackKind = null;
  document.body.classList.remove("is-fallback");
  document.body.classList.toggle("is-loading", !bootReady);
  const fb = $("fallback");
  if (fb) fb.hidden = true;
  const gl = $("gl");
  if (gl) gl.style.display = "";
  const loading = $("loading");
  if (loading) loading.hidden = bootReady;
  const label = $("sourceLabel");
  if (label && savedSourceLabel) {
    label.textContent = savedSourceLabel.text;
    label.title = savedSourceLabel.title;
    label.classList.toggle("is-synthetic", savedSourceLabel.synthetic);
  }
  savedSourceLabel = null;
  if (bootReady && typeof resizeGL === "function") { resizeGL(); renderFrame(); }
}
/* Narrow error handling: only an uncaught error from our own scripts,
   before boot completes, may raise the (reversible) fallback. Errors
   from extensions, embeds or other page scripts, and anything after
   boot, are logged and ignored — boot's own try/catch and the soft
   deadline cover real failures. */
const OWN_SCRIPT = /(^|\/)(app\.js|three\.min\.js)(\?|#|$)/;
window.addEventListener("error", (e) => {
  if (bootReady || fallbackVisible) return;
  if (!OWN_SCRIPT.test(e.filename || "")) {
    if (window.console) console.warn("MyoGenesis: ignoring unrelated error", e.message);
    return;
  }
  showFallback(e.message || "script error");
});
window.addEventListener("unhandledrejection", (e) => {
  if (bootReady || fallbackVisible) return;
  const stack = (e.reason && e.reason.stack) || "";
  if (!OWN_SCRIPT.test(stack)) return;
  showFallback((e.reason && e.reason.message) || "unhandled rejection");
});
/* Fetch JSON with an AbortController: abort when no bytes arrive for
   idleMs (a stalled connection) or totalMs overall (a trickle that
   would never finish), never merely for being slow while progressing.
   onProgress(received, total) fires per chunk for staged loading. */
async function fetchJson(url, { idleMs, totalMs, onProgress, label }) {
  const controller = new AbortController();
  let abortReason = "";
  const abort = (why) => { abortReason = why; controller.abort(); };
  const totalTimer = setTimeout(
    () => abort(`no complete response within ${Math.round(totalMs / 1000)} s`), totalMs);
  let idleTimer = setTimeout(
    () => abort(`connection stalled for ${Math.round(idleMs / 1000)} s`), idleMs);
  const pokeIdle = () => {
    clearTimeout(idleTimer);
    idleTimer = setTimeout(
      () => abort(`connection stalled for ${Math.round(idleMs / 1000)} s`), idleMs);
  };
  try {
    const res = await fetch(url, { signal: controller.signal });
    if (!res.ok) {
      const err = new Error(`${label} HTTP ${res.status}`);
      err.httpStatus = res.status;
      throw err;
    }
    pokeIdle();
    let text;
    if (res.body && typeof res.body.getReader === "function") {
      const total = parseInt(res.headers.get("content-length") || "", 10) || 0;
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let received = 0;
      text = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        pokeIdle();
        received += value.byteLength;
        text += decoder.decode(value, { stream: true });
        if (onProgress) onProgress(received, total);
      }
      text += decoder.decode();
    } else {
      text = await res.text();
    }
    try {
      return JSON.parse(text);
    } catch (parseErr) {
      const err = new Error(`${label} was not valid JSON`);
      err.parseError = true;
      throw err;
    }
  } catch (err) {
    if (controller.signal.aborted) {
      const timeout = new Error(`${label} timed out (${abortReason || "aborted"})`);
      timeout.timedOut = true;
      throw timeout;
    }
    throw err;
  } finally {
    clearTimeout(totalTimer);
    clearTimeout(idleTimer);
  }
}

/* ---------------- synthetic placeholder ---------------- */
function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const MAX_FLEX = [ // per finger, per joint, degrees at full curl
  [52, 46, 42], [76, 96, 58], [80, 100, 60], [78, 96, 58], [84, 92, 56],
];
function smoothPulse(p, cycles, phase) {
  return 0.5 - 0.5 * Math.cos(2 * Math.PI * (cycles * p + phase));
}
function syntheticTrial(id, activity, seed, curlFn) {
  const fps = 30, frames = 270, rnd = mulberry32(seed);
  const measured = [];
  for (let f = 0; f < frames; f++) {
    const p = f / frames, curls = curlFn(p);
    const row = [];
    for (let i = 0; i < 5; i++)
      for (let j = 0; j < 3; j++)
        row.push(Math.max(0, curls[i] * MAX_FLEX[i][j] + (rnd() - 0.5) * 1.6));
    const mean = curls.reduce((a, b) => a + b, 0) / 5;
    row.push(14 * Math.sin(2 * Math.PI * 2 * p), 6 * Math.sin(2 * Math.PI * p), mean * 18);
    measured.push(row);
  }
  const lag = (src, n) => src.map((_, f) => src[Math.max(0, f - n)]);
  const pred7 = lag(measured, 2).map((row) =>
    row.map((v, i) => v * 0.97 + (rnd() - 0.5) * (i < 3 ? 7 : 4.4)));
  const pred3raw = lag(measured, 7).map((row) => {
    const r = row.slice();
    // 3 sensors cannot separate neighbours: ring/pinky merge, middle
    // is pulled toward index, thumb and pinky are under-read.
    for (let j = 0; j < 3; j++) {
      const merged = (row[9 + j] + row[12 + j]) / 2;
      r[9 + j] = merged * 0.94; r[12 + j] = merged * 0.68;
      r[6 + j] = row[6 + j] * 0.6 + row[3 + j] * 0.4;
      r[j] = row[j] * 0.6;
    }
    return r.map((v) => Math.min(v, 80) + (rnd() - 0.5) * 11);
  });
  // EMG: envelope follows finger velocity + effort, bipolar noise on top.
  const emg = [];
  const weights = [
    [1, .3, .1, 0, 0], [.8, .7, .2, 0, 0], [.2, 1, .5, .1, 0],
    [0, .4, 1, .5, .1], [0, .1, .5, 1, .5], [0, 0, .1, .7, 1],
    [.5, .5, .5, .5, .5],
  ];
  let prevEnv = new Array(7).fill(0);
  for (let f = 0; f < frames; f++) {
    const vel = FINGERS.map((_, i) => {
      const a = measured[f][i * 3], b = measured[Math.max(0, f - 1)][i * 3];
      return Math.abs(a - b) / 4;
    });
    const row = weights.map((w, c) => {
      let env = 0.015;
      for (let i = 0; i < 5; i++) env += w[i] * (vel[i] * 1.15 + measured[f][i * 3] / 420);
      env = Math.pow(clamp(env * 1.7, 0, 1), 1.5);
      prevEnv[c] = prevEnv[c] * 0.55 + env * 0.45;
      return prevEnv[c] * (rnd() * 2 - 1) * (0.45 + 0.55 * rnd());
    });
    emg.push(row);
  }
  return {
    id, participant: "Synthetic placeholder", activity, fps,
    angles_measured: measured, angles_pred7: pred7, angles_pred3: pred3raw,
    emg, joint_names: DEFAULT_JOINT_NAMES.slice(), synthetic: true,
  };
}
function syntheticData() {
  return {
    selected_channels_3: [0, 2, 4],
    trials: [
      syntheticTrial("syn-01", "Open → fist", 11, (p) => {
        const c = smoothPulse(p, 2, 0);
        return [c * 0.85, c, c, c * 0.97, c * 0.94];
      }),
      syntheticTrial("syn-02", "Pinch and release", 23, (p) => {
        const c = smoothPulse(p, 3, 0.08);
        return [0.25 + c * 0.7, 0.2 + c * 0.75, 0.45 + c * 0.18, 0.62, 0.7 - c * 0.1];
      }),
      syntheticTrial("syn-03", "Finger wave", 37, (p) =>
        FINGERS.map((_, i) => {
          const d = Math.abs(((p * 2 - i * 0.13) % 1 + 1) % 1 - 0.5);
          return clamp(1.15 - d * 2.6, 0.04, 1);
        })),
    ],
  };
}

/* ---------------- data loading / normalisation ---------------- */
function normaliseData(raw) {
  if (!raw || !Array.isArray(raw.trials) || !raw.trials.length) return null;
  const trials = [];
  for (const t of raw.trials) {
    if (!Array.isArray(t.angles_measured) || !t.angles_measured.length ||
        !Array.isArray(t.angles_measured[0])) continue;
    const n = t.angles_measured[0].length;
    /* Frame count comes from measured (and EMG) only. A short or
       absent prediction array pads with explicit missing rows; it
       must never truncate the trial or be backfilled with measured
       angles, which would fabricate a false 0 error. */
    const len = Array.isArray(t.emg) && t.emg.length
      ? Math.min(t.angles_measured.length, t.emg.length)
      : t.angles_measured.length;
    // Unit heuristic: values that never exceed ~3.5 are radians.
    // Non-finite values are missing and ignored here, not coerced.
    let maxAbs = 0;
    for (let f = 0; f < len; f += 7)
      if (Array.isArray(t.angles_measured[f]))
        for (const v of t.angles_measured[f])
          if (MP.isFiniteNumber(v)) maxAbs = Math.max(maxAbs, Math.abs(v));
    const scale = maxAbs <= 3.5 ? 180 / Math.PI : 1;
    const conv = (rows) => MP.sanitiseRows(rows, len, n, scale);
    trials.push({
      id: t.id || `trial-${trials.length + 1}`,
      participant: t.participant || "—",
      activity: t.activity || "Trial",
      fps: t.fps || 30,
      angles_measured: conv(t.angles_measured),
      /* Absent predictions stay absent (all-null rows). Falling back
         to measured or to the other model would invent predictions
         and, for measured, a false 0 error. */
      angles_pred7: conv(t.angles_pred7),
      angles_pred3: conv(t.angles_pred3),
      emg: Array.from({ length: len }, (_, f) =>
        Array.from({ length: 7 }, (_, i) => {
          const v = Array.isArray(t.emg) && Array.isArray(t.emg[f]) ? t.emg[f][i] : null;
          return MP.isFiniteNumber(v) ? v : 0;
        })),
      joint_names: t.joint_names && t.joint_names.length === n
        ? t.joint_names : (n === 18 ? DEFAULT_JOINT_NAMES.slice()
          : Array.from({ length: n }, (_, i) => `joint_${i + 1}`)),
      selected_channels_3: t.selected_channels_3 || raw.selected_channels_3 || [0, 2, 4],
      synthetic: !!t.synthetic,
      frames: len,
    });
  }
  return trials.length ? { trials } : null;
}
async function loadData() {
  const urls = ["data/demo.json", "../data/demo.json"];
  let sawTransientFailure = false;
  // Two paths, then one retry of the primary if the failure looked
  // transient (stall, timeout, network) rather than a definitive 404
  // or bad payload. Boot's soft deadline may show the fallback video
  // while this continues; success still swaps the demo back in.
  for (let attempt = 0; attempt < 3; attempt++) {
    if (attempt === 2 && !sawTransientFailure) break;
    if (attempt === 2) await new Promise((r) => setTimeout(r, 800));
    const url = urls[attempt === 2 ? 0 : attempt];
    setLoadingStage(
      attempt === 0 ? "Loading recorded trials" : "Retrying recorded trials…",
      "Recorded EMG and joint angles, decoded in your browser. Nothing is uploaded.");
    let lastPct = -1;
    try {
      const raw = await fetchJson(url, {
        idleMs: FETCH_IDLE_MS, totalMs: 90000, label: "recorded data",
        onProgress: (received, total) => {
          if (!total) return;
          const pct = Math.floor((received / total) * 100);
          if (pct < lastPct + 10 && pct < 100) return;
          lastPct = pct;
          setLoadingStage(`Loading recorded trials — ${pct}%`);
        },
      });
      const data = normaliseData(raw);
      if (data) return { data, source: url };
      if (window.console) console.warn("MyoGenesis: unusable data at", url);
    } catch (e) {
      if (window.console) console.warn("MyoGenesis: data load failed", url, e.message);
      if (e.timedOut || (!e.httpStatus && !e.parseError)) sawTransientFailure = true;
      /* file://, absent or stalled — try the next path / retry */
    }
  }
  return { data: normaliseData(syntheticData()), source: null };
}

/* Map an angle row (8 or 18 floats, degrees) to [5 fingers][3 joints].
   Missing joints stay null (no neighbour/zero fill) — see
   missing-prediction.js; renderFrame hides and labels them. */
const angleRowToFingers = MP.angleRowToFingers;

/* ---------------- 3D hand ---------------- */
const SEG_LEN = [
  [0.78, 0.62, 0.5], [0.92, 0.64, 0.48], [1.04, 0.74, 0.52],
  [0.94, 0.68, 0.48], [0.72, 0.5, 0.4],
];
const SEG_R = [0.185, 0.16, 0.135];
const KNUCKLE = [ // x, y, spread (rad about z)
  [-0.74, -0.12, 0.6], [-0.56, 0.96, 0.06], [-0.19, 1.08, 0.01],
  [0.19, 1.0, -0.05], [0.54, 0.83, -0.11],
];
let _ringTexture = null;
function errorRingTexture() {
  if (_ringTexture) return _ringTexture;
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const ctx = c.getContext("2d");
  ctx.strokeStyle = "#e8a33d";
  ctx.lineWidth = 9;
  ctx.beginPath(); ctx.arc(64, 64, 52, 0, Math.PI * 2); ctx.stroke();
  _ringTexture = new THREE.CanvasTexture(c);
  return _ringTexture;
}
function buildHand(material, jointMaterial, withMarkers) {
  const hand = new THREE.Group();
  // Palm: rounded trapezoid, extruded.
  const s = new THREE.Shape();
  s.moveTo(-0.58, -1.18);
  s.quadraticCurveTo(-0.74, -1.18, -0.76, -0.66);
  s.lineTo(-0.77, 0.6);
  s.quadraticCurveTo(-0.77, 1.04, -0.4, 1.06);
  s.lineTo(0.4, 1.06);
  s.quadraticCurveTo(0.74, 1.04, 0.72, 0.58);
  s.lineTo(0.66, -0.7);
  s.quadraticCurveTo(0.64, -1.18, 0.36, -1.18);
  s.closePath();
  const palmGeo = new THREE.ExtrudeGeometry(s, {
    depth: 0.34, bevelEnabled: true, bevelThickness: 0.13,
    bevelSize: 0.12, bevelSegments: 3, curveSegments: 12,
  });
  const palm = new THREE.Mesh(palmGeo, material);
  palm.position.z = -0.17;
  hand.add(palm);
  const forearm = new THREE.Mesh(
    new THREE.CylinderGeometry(0.52, 0.63, 1.45, 28), material);
  forearm.position.set(0, -1.85, -0.02); forearm.scale.set(0.94, 1, 0.64);
  hand.add(forearm);

  const flexJoints = [], markers = [], fingerBases = [];
  for (let i = 0; i < 5; i++) {
    const base = new THREE.Group();
    base.position.set(KNUCKLE[i][0], KNUCKLE[i][1], 0.02);
    base.rotation.z = KNUCKLE[i][2];
    if (i === 0) { base.rotation.order = "YXZ"; base.rotation.y = -0.55; }
    hand.add(base);
    fingerBases.push(base);
    let parent = base;
    const fingerJoints = [];
    for (let j = 0; j < 3; j++) {
      const joint = new THREE.Group();
      if (j > 0) joint.position.y = SEG_LEN[i][j - 1];
      parent.add(joint);
      const r = SEG_R[j] * (i === 0 ? 1.12 : i === 4 ? 0.88 : 1);
      const ball = new THREE.Mesh(new THREE.SphereGeometry(r * 1.04, 20, 16), jointMaterial);
      joint.add(ball);
      const seg = new THREE.Mesh(
        new THREE.CapsuleGeometry(r, Math.max(0.05, SEG_LEN[i][j] - r * 1.1), 6, 16),
        material);
      seg.position.y = SEG_LEN[i][j] / 2;
      joint.add(seg);
      if (withMarkers && !(i > 0 && j === 2)) {
        // DIP joints are derived (0.67 * PIP), not predicted: no marker.
        // The ring is a sprite so it always faces the camera and, with
        // depthTest off, can never hide inside the palm or a finger.
        const ring = new THREE.Sprite(new THREE.SpriteMaterial({
          map: errorRingTexture(), transparent: true, opacity: 0,
          depthTest: false, depthWrite: false,
        }));
        ring.renderOrder = 10;
        const core = new THREE.Mesh(
          new THREE.SphereGeometry(r * 1.18, 18, 14),
          new THREE.MeshBasicMaterial({ color: 0xf0aa3e, transparent: true, opacity: 0, depthTest: false, depthWrite: false }));
        core.renderOrder = 9;
        joint.add(ring, core);
        markers.push({ finger: i, joint: j, ring, core, baseR: r });
      }
      fingerJoints.push(joint);
      parent = joint;
    }
    flexJoints.push(fingerJoints);
  }
  return { group: hand, flexJoints, markers, fingerBases };
}
const REST = [4, 7, 5];
function poseHand(hand, fingersDeg, wristDeg) {
  for (let i = 0; i < 5; i++) {
    /* A finger with any missing joint is hidden outright rather than
       posed from invented angles; the missing label explains why. */
    const complete = fingersDeg[i].every((v) => MP.isFiniteNumber(v));
    if (hand.fingerBases) hand.fingerBases[i].visible = complete;
    for (let j = 0; j < 3; j++)
      hand.flexJoints[i][j].rotation.x = MP.isFiniteNumber(fingersDeg[i][j])
        ? clamp(fingersDeg[i][j] + REST[j], -12, 118) * DEG
        : REST[j] * DEG;
  }
  hand.group.rotation.x = MP.isFiniteNumber(wristDeg)
    ? clamp(wristDeg, -40, 40) * DEG * 0.45 : 0;
}

/* ---------------- app state ---------------- */
const state = {
  data: null, trial: null, model: "ridge3", channels: 3,
  pos: 0, playing: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  scrubbing: false, emgLo: new Array(7).fill(0), emgHi: new Array(7).fill(1),
  maeRidge3: null, maeRidge7: null, maeGru7: null, maeStats: {},
  currentMissing: [], endHoldUntil: 0,
  speed: 1, ghost: false, stageVisible: true, jointTrialMAE: null,
  errorSeries: null, emgEnv: null, lastDomText: {},
};
/* v2 GRU predictions, lazy-loaded (data/v2-gru7.json): trial id -> rows
   of 8 primary-joint angles, frame-aligned with demo.json. */
const gru = { byId: null, promise: null, failed: false };
function loadGru() {
  if (gru.byId) return Promise.resolve(gru.byId);
  if (gru.promise) return gru.promise;
  gru.failed = false;
  gru.promise = fetchJson("data/v2-gru7.json", {
      idleMs: Math.min(FETCH_IDLE_MS, 15000), totalMs: 45000, label: "v2 GRU data",
    })
    .then((raw) => {
      if (!raw || !Array.isArray(raw.trials)) throw new Error("v2 data malformed");
      gru.byId = {};
      for (const t of raw.trials)
        gru.byId[t.id] = Array.isArray(t.angles_primary8)
          ? t.angles_primary8.map((r) => MP.sanitiseRow(r, PRIMARY_COLS.length))
          : null;
      return gru.byId;
    })
    .catch((err) => { gru.failed = true; gru.promise = null; throw err; });
  return gru.promise;
}
let renderer, scene, camera, handMeasured, handPredicted, handGhost;
let contextLost = false;
let contextWatchdog = 0;
let contextRebuilds = 0;
let rendererInfo = null;

/* Renderer retry ladder. No throwaway probe context: creating the real
   renderer is the test, so no context is wasted (browsers cap live
   WebGL contexts, and a probe on its own canvas can evict or mask the
   real one). Each rung relaxes a requirement that makes some drivers
   refuse a context — notably failIfMajorPerformanceCaveat stays false
   so software rendering (SwiftShader/llvmpipe) is accepted rather than
   rejected — and degrades pixel ratio instead of failing outright. */
function createRenderer() {
  const narrow = window.innerWidth < 700;
  const rungs = [
    { antialias: true, alpha: true, powerPreference: "high-performance",
      pixelRatio: Math.min(window.devicePixelRatio || 1, narrow ? 1.5 : 2) },
    { antialias: false, alpha: true, powerPreference: "default",
      pixelRatio: Math.min(window.devicePixelRatio || 1, 1.5) },
    { antialias: false, alpha: false, powerPreference: "low-power",
      stencil: false, pixelRatio: 1 },
  ];
  let lastError = null;
  for (let i = 0; i < rungs.length; i++) {
    const rung = rungs[i];
    try {
      const candidate = new THREE.WebGLRenderer({
        antialias: rung.antialias, alpha: rung.alpha,
        powerPreference: rung.powerPreference,
        stencil: rung.stencil !== false,
        failIfMajorPerformanceCaveat: false,
      });
      const gl = candidate.getContext();
      if (!gl || gl.isContextLost()) throw new Error("WebGL context lost on creation");
      let pixelRatio = rung.pixelRatio;
      let rendererName = "";
      try {
        const ext = gl.getExtension("WEBGL_debug_renderer_info");
        if (ext) rendererName = String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || "");
      } catch (e) { /* name is diagnostic only */ }
      const software = /swiftshader|llvmpipe|software|angle \(google/i.test(rendererName);
      if (software) pixelRatio = Math.min(pixelRatio, 1);
      if (!rung.alpha) candidate.setClearColor(0x0a0a0b, 1);
      candidate.setPixelRatio(pixelRatio);
      rendererInfo = { rung: i + 1, antialias: rung.antialias, alpha: rung.alpha,
        pixelRatio, software, rendererName };
      return candidate;
    } catch (err) {
      lastError = err;
      if (window.console)
        console.warn(`MyoGenesis: renderer rung ${i + 1} failed`, err && err.message);
    }
  }
  throw new Error("WebGL unavailable" +
    (lastError && lastError.message ? ` (${lastError.message})` : ""));
}
function attachRenderer() {
  const el = $("gl");
  const next = createRenderer();
  if (renderer) {
    const oldCanvas = renderer.domElement;
    try { renderer.dispose(); } catch (e) { /* already gone */ }
    try {
      const ext = oldCanvas.getContext("webgl2") || oldCanvas.getContext("webgl");
      const lose = ext && ext.getExtension("WEBGL_lose_context");
      if (lose) lose.loseContext();
    } catch (e) { /* freeing the old context is best-effort */ }
    if (oldCanvas.parentNode) oldCanvas.parentNode.removeChild(oldCanvas);
  }
  renderer = next;
  contextLost = false;
  el.appendChild(renderer.domElement);
  renderer.domElement.addEventListener("webglcontextlost", onContextLost);
  renderer.domElement.addEventListener("webglcontextrestored", onContextRestored);
  renderer.domElement.addEventListener("webglcontextcreationerror", (e) => {
    if (window.console) console.warn("MyoGenesis: context creation error", e.statusMessage);
  });
}
/* Context loss is transient, not fatal: preventDefault lets the
   browser restore the same context (Three re-initialises on restore),
   rendering pauses meanwhile, and if restore does not arrive in time
   a fresh renderer/canvas is built under the existing scene. Only a
   failed rebuild raises the fallback — which stays reversible. */
function onContextLost(e) {
  if (!renderer || e.target !== renderer.domElement) return;
  e.preventDefault();
  contextLost = true;
  if (window.console) console.warn("MyoGenesis: WebGL context lost, awaiting restore");
  if (!fallbackVisible) {
    setLoadingStage("Graphics context lost — restoring…",
      "The browser reclaimed the GPU context. Playback resumes automatically.");
    const loading = $("loading");
    if (loading) loading.hidden = false;
  }
  clearTimeout(contextWatchdog);
  contextWatchdog = setTimeout(rebuildRenderer, CONTEXT_RESTORE_MS);
}
function onContextRestored(e) {
  if (!renderer || e.target !== renderer.domElement) return;
  clearTimeout(contextWatchdog);
  contextLost = false;
  const loading = $("loading");
  if (loading && bootReady) loading.hidden = true;
  if (fallbackVisible && fallbackKind === "context") hideFallback();
  resizeGL();
  renderFrame();
  announce("Graphics restored.");
}
function rebuildRenderer() {
  if (!contextLost) return;
  if (contextRebuilds >= 4) {
    showFallback("WebGL context kept being lost", "context");
    return;
  }
  contextRebuilds++;
  try {
    attachRenderer();
  } catch (err) {
    showFallback(err && err.message ? err.message : "WebGL unavailable", "context");
    return;
  }
  const loading = $("loading");
  if (loading && bootReady) loading.hidden = true;
  if (fallbackVisible && fallbackKind === "context") hideFallback();
  resizeGL();
  renderFrame();
  announce("Graphics restored.");
}
function initGL() {
  attachRenderer();
  if (scene) { resizeGL(); return; }
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(34, 2, 0.1, 60);
  camera.position.set(0, 0.45, 12.3);
  camera.lookAt(0, 0.1, 0);
  scene.add(new THREE.AmbientLight(0xffffff, 0.62));
  const key = new THREE.DirectionalLight(0xfff4e2, 1.75);
  key.position.set(4, 7, 8); scene.add(key);
  const fill = new THREE.DirectionalLight(0xbfd9e2, 0.55);
  fill.position.set(-7, 2, 5); scene.add(fill);
  const rim = new THREE.DirectionalLight(0xffffff, 0.4);
  rim.position.set(0, 4, -7); scene.add(rim);

  const ivory = new THREE.MeshStandardMaterial({ color: 0xe9e1d2, roughness: 0.52, metalness: 0.02 });
  const ivoryJoint = new THREE.MeshStandardMaterial({ color: 0xd9cfba, roughness: 0.58, metalness: 0.02 });
  const cyan = new THREE.MeshStandardMaterial({
    color: 0x379db2, roughness: 0.44, metalness: 0.05, emissive: 0x07272e,
  });
  const cyanJoint = new THREE.MeshStandardMaterial({
    color: 0x55b3c4, roughness: 0.46, metalness: 0.05, emissive: 0x07272e,
  });
  handMeasured = buildHand(ivory, ivoryJoint, false);
  handPredicted = buildHand(cyan, cyanJoint, true);
  handMeasured.group.position.set(-2.3, -0.05, 0);
  handPredicted.group.position.set(2.3, -0.05, 0);
  handMeasured.group.scale.setScalar(1.16); handPredicted.group.scale.setScalar(1.16);
  handMeasured.group.rotation.y = 0.16;
  handPredicted.group.rotation.y = -0.16;
  // Measured ghost: ivory wireframe posed from ground truth, drawn over
  // the predicted hand on demand so the miss is visible in place.
  const ghostMat = new THREE.MeshBasicMaterial({
    color: 0xece7dd, wireframe: true, transparent: true, opacity: 0.32,
    depthWrite: false });
  handGhost = buildHand(ghostMat, ghostMat, false);
  handGhost.group.position.copy(handPredicted.group.position);
  handGhost.group.rotation.y = -0.16;
  handGhost.group.visible = false;
  handGhost.group.traverse((o) => { o.renderOrder = 5; });
  scene.add(handMeasured.group, handPredicted.group, handGhost.group);
  // Faint floor rings under each hand.
  for (const x of [-2.3, 2.3]) {
    const pts = [];
    for (let a = 0; a <= 64; a++) {
      const t = (a / 64) * Math.PI * 2;
      pts.push(new THREE.Vector3(x + Math.cos(t) * 1.55, -2.82, Math.sin(t) * 0.62));
    }
    const ring = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: 0x2c2c2e, transparent: true, opacity: 0.9 }));
    scene.add(ring);
  }
  resizeGL();
}
function resizeGL() {
  if (!renderer || !camera || !handMeasured || !handPredicted) return;
  const el = $("gl");
  const w = el.clientWidth, h = el.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  // Keep both hands framed on narrow screens: pull back and draw the
  // hands toward the centre line rather than shrinking them away.
  const narrow = camera.aspect < 1.3;
  camera.position.z = narrow ? 12.3 / Math.max(0.52, camera.aspect / 1.3) : 12.3;
  const spread = clamp(camera.aspect * 1.72, 1.86, 2.3);
  handMeasured.group.position.x = -spread;
  handPredicted.group.position.x = spread;
  const handScale = narrow ? 1.05 : 1.16;
  handMeasured.group.scale.setScalar(handScale);
  handPredicted.group.scale.setScalar(handScale);
  if (handGhost) {
    handGhost.group.position.x = spread;
    handGhost.group.scale.setScalar(handScale);
  }
  camera.updateProjectionMatrix();
}

/* ---------------- playback ---------------- */
/* Missing-aware interpolation: a column with a missing endpoint is
   missing between frames, never coerced toward 0. */
function interpRow(rows, pos, width) {
  return MP.interpRow(rows, pos, width);
}
/* Whole-trial MAE over the 8 primary joints — comparable across models
   and identical in definition to the README headline metric, except
   missing values are excluded from numerator AND denominator and an
   all-missing trial reports mae:null ("missing"), never 0. */
function trialPrimaryMAE(trial, predRows, cols) {
  return MP.trialPrimaryMAE(trial.angles_measured, predRows, PRIMARY_COLS, cols);
}
/* Exact frame alignment only: a GRU trial that is absent or the wrong
   length is missing for this trial (null), not silently replaced by
   ridge predictions under a GRU label. */
function gruRows(trial) {
  const rows = gru.byId && gru.byId[trial.id];
  return Array.isArray(rows) && rows.length === trial.frames ? rows : null;
}
function setTrial(trial) {
  state.trial = trial;
  state.pos = 0;
  state.endHoldUntil = 0;
  state.maeStats = {
    ridge3: trialPrimaryMAE(trial, trial.angles_pred3, PRIMARY_COLS),
    ridge7: trialPrimaryMAE(trial, trial.angles_pred7, PRIMARY_COLS),
    gru7: trialPrimaryMAE(trial, gruRows(trial), null),
  };
  state.maeRidge3 = state.maeStats.ridge3.mae;
  state.maeRidge7 = state.maeStats.ridge7.mae;
  state.maeGru7 = state.maeStats.gru7.mae;
  $("maeRidge3").textContent = MP.formatMaeStats(state.maeStats.ridge3);
  $("maeRidge7").textContent = MP.formatMaeStats(state.maeStats.ridge7);
  /* "—" only while the GRU payload has not loaded; once loaded, an
     absent/all-missing GRU trial reads "missing", not a number. */
  $("maeGru7").textContent = gru.byId
    ? MP.formatMaeStats(state.maeStats.gru7) : "—";
  const idx = state.data.trials.indexOf(trial);
  $("trialLabel").textContent = `Trial ${idx + 1} of ${state.data.trials.length}`;
  // EMG display scaling: each channel's own 5th-95th percentile range of
  // log signal magnitude, so the envelope variation is actually visible.
  for (let c = 0; c < 7; c++) {
    const vals = trial.emg.map((r) => Math.log10(Math.abs(r[c]) + 1e-5)).sort((a, b) => a - b);
    state.emgLo[c] = vals[Math.floor(vals.length * 0.05)] || 0;
    state.emgHi[c] = Math.max(state.emgLo[c] + 1e-6,
      vals[Math.floor(vals.length * 0.95)] || 1);
  }
  $("footerData").textContent =
    `${trial.participant} · ${trial.activity} · ${(trial.frames / trial.fps).toFixed(1)} s · ${trial.fps} fps`;
  // Cache the log-magnitude envelope once per trial; drawEMG then does
  // no per-frame allocation-heavy smoothing.
  state.emgEnv = trial.emg.map((row, f) => row.map((_, c) => {
    let v = 0, n = 0;
    for (let g = Math.max(0, f - 1); g <= Math.min(trial.frames - 1, f + 1); g++) {
      v += Math.abs(trial.emg[g][c]); n++;
    }
    return Math.log10(v / n + 1e-5);
  }));
  state.jointTrialMAE = null; state.errorSeries = null;
  refreshJointStats();
  syncParticipantUI();
}
/* Predicted angle row for the active model. GRU mode composites the
   GRU's 8 primary joints (DIP derived) over the ridge-7 row, which
   supplies thumb, wrist and palm — labelled in the model note. */
function predictedRow(trial, pos) {
  if (state.model === "gru7") {
    const rows = gruRows(trial);
    /* Borrowed thumb/wrist/palm come from ridge-7 (labelled), but the
       8 primary joints come from the GRU only: when the GRU is absent
       or a value is missing they stay null — ridge or measured angles
       must never stand in for a GRU prediction. */
    return MP.compositeGruRow(
      interpRow(trial.angles_pred7, pos),
      rows ? interpRow(rows, pos, PRIMARY_COLS.length) : null,
      PRIMARY_COLS);
  }
  return interpRow(trial[state.model === "ridge3" ? "angles_pred3" : "angles_pred7"], pos);
}

function renderFrame() {
  const t = state.trial;
  if (!t || !renderer || contextLost) return;
  const measured = interpRow(t.angles_measured, state.pos);
  const predicted = predictedRow(t, state.pos);
  const mF = angleRowToFingers(measured, t.joint_names);
  const pF = angleRowToFingers(predicted, t.joint_names);
  poseHand(handMeasured, mF, measured.length > 15 ? measured[15] : null);
  poseHand(handPredicted, pF, predicted.length > 15 ? predicted[15] : null);
  if (handGhost) {
    handGhost.group.visible = state.ghost;
    if (state.ghost) {
      poseHand(handGhost, mF, measured.length > 15 ? measured[15] : null);
      /* Never let the measured ghost fill in a finger whose
         prediction is missing — that would put ground truth where
         the predicted hand should be. */
      for (let i = 0; i < 5; i++)
        if (!pF[i].every((v) => MP.isFiniteNumber(v)) && handGhost.fingerBases)
          handGhost.fingerBases[i].visible = false;
    }
  }
  // Amber rings where the predicted joint is wrong: fade in from 8° of
  // error, full size and opacity by 30°. A missing prediction (or
  // missing ground truth) gets NO ring — missing is not 0 error and
  // not a large error either; the missing label states it instead.
  for (const m of handPredicted.markers) {
    const err = MP.errorOrNull(mF[m.finger][m.joint], pF[m.finger][m.joint]);
    const k = err === null ? 0 : clamp((err - 8) / 22, 0, 1);
    m.core.material.opacity = k * 0.55;
    m.ring.material.opacity = k * 0.95;
    const d = m.baseR * (2.3 + k * 1.6);
    m.ring.scale.set(d, d, 1);
  }
  // Headline metric: mean error over the scorable primary joints,
  // this frame. Missing joints are excluded and named, never 0.
  const stats = MP.primaryErrorStats(measured, predicted, PRIMARY_COLS);
  const missingNames = MP.missingPrimaryNames(predicted, PRIMARY_COLS, PRIMARY_NAMES);
  state.currentMissing = missingNames;
  const missingEl = $("predMissing");
  if (missingEl) {
    /* Also name fingers hidden for a non-primary gap (thumb, DIP,
       wrist) so a vanished finger is never unexplained. */
    const extra = [];
    pF.forEach((joints, i) => {
      if (joints.some((v) => !MP.isFiniteNumber(v)) &&
          !missingNames.some((n) => n.startsWith(FINGERS[i])))
        extra.push(FINGERS[i]);
    });
    if (predicted.length > 15 && !MP.isFiniteNumber(predicted[15])) extra.push("wrist");
    const allMissing = missingNames.concat(extra);
    const label = missingNames.length === PRIMARY_COLS.length
      ? "Prediction missing — no error scored"
      : allMissing.length
        ? `Prediction missing: ${allMissing.join(", ")} — excluded, no error ring`
        : "";
    if (state.lastDomText.predMissing !== label) {
      state.lastDomText.predMissing = label;
      missingEl.textContent = label;
      missingEl.hidden = !label;
    }
  }
  setText("maeValue", stats.mean === null ? "—" : stats.mean.toFixed(1));
  const caption = stats.mean === null
    ? (missingNames.length === PRIMARY_COLS.length
        ? "prediction missing this frame — no error scored"
        : "no scorable joints this frame — missing values excluded")
    : stats.missing
      ? `mean error, ${stats.count} of 8 primary joints scored · ` +
        `${stats.missing} missing excluded · worst ` +
        `<strong>${PRIMARY_NAMES[stats.worstIndex]} ${stats.worst.toFixed(0)}°</strong>`
      : `mean error, 8 primary joints, this frame · worst ` +
        `<strong>${PRIMARY_NAMES[stats.worstIndex]} ${stats.worst.toFixed(0)}°</strong>`;
  if (state.lastDomText.caption !== caption) {
    state.lastDomText.caption = caption;
    $("maeCaption").innerHTML = caption;
  }
  updateJointLedger(measured, predicted);
  setText("clock",
    `${(state.pos / t.fps).toFixed(2)} / ${((t.frames - 1) / t.fps).toFixed(2)} s`);
  setText("frameReadout",
    `Frame ${Math.round(state.pos) + 1} / ${t.frames} · ${t.participant.replace(" (dev, LOSO)", "")} · ${t.activity}`);
  if (!state.scrubbing)
    $("scrub").value = Math.round((state.pos / Math.max(1, t.frames - 1)) * 1000);
  const scrubText = `${(state.pos / t.fps).toFixed(1)} of ${((t.frames - 1) / t.fps).toFixed(1)} seconds`;
  if (state.lastDomText.scrub !== scrubText) {
    state.lastDomText.scrub = scrubText;
    $("scrub").setAttribute("aria-valuetext", scrubText);
  }
  renderer.render(scene, camera);
  drawEMG();
  drawErrorTimeline();
}

/* ---------------- joint ledger (honesty panel) ---------------- */
function setText(id, text) {
  if (state.lastDomText[id] === text) return;
  state.lastDomText[id] = text;
  const el = $(id); if (el) el.textContent = text;
}
const ledgerRows = [];
function buildJointLedger() {
  const body = $("jointLedgerBody");
  if (!body || ledgerRows.length) return;
  PRIMARY_NAMES.forEach((name) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td class="joint-name">${name}</td><td class="m">—</td>` +
      `<td class="p">—</td><td><span class="err-now">—</span>` +
      `<span class="err-bar" aria-hidden="true"><i></i></span></td><td class="trial">—</td>`;
    body.appendChild(tr);
    ledgerRows.push({ tr, m: tr.querySelector(".m"), p: tr.querySelector(".p"),
      err: tr.querySelector(".err-now"), bar: tr.querySelector(".err-bar i"),
      trial: tr.querySelector(".trial"), last: "" });
  });
}
/* Per-joint whole-trial MAE + per-frame mean error series for the
   active model. GRU rows are 8-wide; ridge rows are 18-wide. */
function refreshJointStats() {
  const t = state.trial;
  if (!t) return;
  /* GRU absent for this trial -> predRows null -> every joint missing.
     Ridge rows are 18-wide (PRIMARY_COLS); GRU rows are 8-wide. */
  const isGru = state.model === "gru7";
  const predRows = isGru ? gruRows(t)
    : t[state.model === "ridge3" ? "angles_pred3" : "angles_pred7"];
  const stats = MP.jointStats(
    t.angles_measured, predRows, PRIMARY_COLS, isGru ? null : PRIMARY_COLS);
  state.jointTrialMAE = stats.jointMAE;
  state.jointTrialMissing = stats.jointMissing;
  state.errorSeries = stats.series;
  state.errorMissing = stats.missing;
  state.errorWorst = { frame: stats.worstFrame, mean: stats.worstMean };
  ledgerRows.forEach((row, k) => {
    row.trial.textContent = MP.formatMaeStats({
      mae: stats.jointMAE[k], missing: stats.jointMissing[k],
    });
    row.tr.classList.toggle("is-missing", stats.jointMAE[k] === null);
  });
  setText("timelineWorst", stats.worstMean === null
    ? `no scored joints · ${stats.missing} missing excluded`
    : `worst ${stats.worstMean.toFixed(1)}° at ${(stats.worstFrame / t.fps).toFixed(1)} s` +
      (stats.missing ? ` · ${stats.missing} missing excluded` : ""));
}
let lastLedgerKey = "";
function updateJointLedger(measured, predicted) {
  if (!ledgerRows.length) return;
  const stats = MP.primaryErrorStats(measured, predicted, PRIMARY_COLS);
  const key = PRIMARY_COLS.map((c) =>
    `${measured[c] == null ? "x" : Math.round(measured[c])}/` +
    `${predicted[c] == null ? "x" : Math.round(predicted[c])}`).join(",");
  if (key === lastLedgerKey) return;
  lastLedgerKey = key;
  stats.errors.forEach((e, k) => {
    const row = ledgerRows[k], col = PRIMARY_COLS[k];
    row.m.textContent = MP.formatAngle(measured[col]);
    row.p.textContent = MP.formatAngle(predicted[col]);
    row.err.textContent = e === null ? "missing" : e.toFixed(1) + "°";
    row.bar.style.width = e === null ? "0%"
      : clamp((e / 45) * 100, 0, 100).toFixed(1) + "%";
    row.tr.classList.toggle("is-worst",
      e !== null && e === stats.worst && e >= 10);
    row.tr.classList.toggle("is-missing", e === null);
  });
}

/* ---------------- error timeline ---------------- */
function drawErrorTimeline() {
  const canvas = $("errorCanvas"), t = state.trial, series = state.errorSeries;
  if (!canvas || !t || !series) return;
  const dpr = Math.min(window.devicePixelRatio, 2);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  if (canvas.width !== Math.round(w * dpr)) { canvas.width = w * dpr; canvas.height = h * dpr; }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const worstMean = state.errorWorst ? state.errorWorst.mean : null;
  const maxY = Math.max(20, worstMean === null ? 20 : Math.ceil(worstMean / 10) * 10);
  const x = (f) => (f / Math.max(1, t.frames - 1)) * (w - 8) + 4;
  const y = (v) => h - 6 - (clamp(v, 0, maxY) / maxY) * (h - 16);
  ctx.strokeStyle = "#242426"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(4, y(0)); ctx.lineTo(w - 4, y(0)); ctx.stroke();
  ctx.fillStyle = "#8a867b"; ctx.font = "11px -apple-system, Helvetica, Arial, sans-serif";
  ctx.fillText(maxY + "°", 4, 11);
  /* Draw scored segments only: a missing frame breaks the line (a
     visible gap), it never dips to a false 0. */
  let segStart = -1;
  const drawSegment = (from, to) => {
    if (from < 0 || to < from) return;
    ctx.beginPath();
    for (let f = from; f <= to; f++)
      if (f === from) ctx.moveTo(x(f), y(series[f])); else ctx.lineTo(x(f), y(series[f]));
    ctx.strokeStyle = "rgba(79,200,220,0.9)"; ctx.lineWidth = 1.4; ctx.stroke();
    ctx.lineTo(x(to), y(0)); ctx.lineTo(x(from), y(0)); ctx.closePath();
    ctx.fillStyle = "rgba(79,200,220,0.08)"; ctx.fill();
  };
  series.forEach((v, f) => {
    if (v === null) { drawSegment(segStart, f - 1); segStart = -1; }
    else if (segStart < 0) segStart = f;
  });
  drawSegment(segStart, series.length - 1);
  // Worst moment (only when something was scored) + playhead.
  if (worstMean !== null && state.errorWorst.frame >= 0) {
    ctx.fillStyle = "#e8a33d";
    ctx.beginPath();
    ctx.arc(x(state.errorWorst.frame), y(worstMean), 3, 0, Math.PI * 2);
    ctx.fill();
  }
  const px = x(state.pos);
  ctx.strokeStyle = "rgba(236,231,221,0.6)"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(px, 2); ctx.lineTo(px, h - 4); ctx.stroke();
}

/* ---------------- participant selector ---------------- */
function participantName(trial) {
  return trial.participant.replace(" (dev, LOSO)", "");
}
function buildParticipantList() {
  const host = $("participantList");
  if (!host || !state.data) return;
  host.innerHTML = "";
  state.data.trials.forEach((t, i) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "participant-btn";
    btn.textContent = participantName(t);
    btn.setAttribute("aria-label",
      `Participant ${participantName(t)}, ${t.activity}, ${(t.frames / t.fps).toFixed(1)} seconds`);
    btn.addEventListener("click", () => {
      $("trialSelect").value = i;
      setTrial(state.data.trials[i]);
      refreshModelUI();
      announce(`${participantName(t)}, ${t.activity} loaded.`);
      renderFrame();
    });
    host.appendChild(btn);
  });
  syncParticipantUI();
}
function syncParticipantUI() {
  const host = $("participantList");
  if (!host || !state.data || !state.trial) return;
  const idx = state.data.trials.indexOf(state.trial);
  [...host.children].forEach((btn, i) => {
    btn.classList.toggle("is-active", i === idx);
    btn.setAttribute("aria-pressed", i === idx);
  });
}
function announce(text) { setText("announcer", text); }

/* ---------------- EMG traces ---------------- */
function drawEMG() {
  const canvas = $("emgCanvas"), t = state.trial;
  if (!t) return;
  const dpr = Math.min(window.devicePixelRatio, 2);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  if (canvas.width !== Math.round(w * dpr)) { canvas.width = w * dpr; canvas.height = h * dpr; }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const labelW = 40, plotW = w - labelW - 6;
  const rowH = h / 7;
  const duration = t.frames / t.fps;
  const win = Math.min(duration, 6);
  const now = state.pos / t.fps;
  const start = clamp(now - win * 0.35, 0, Math.max(0, duration - win));
  const used = state.channels === 7
    ? [0, 1, 2, 3, 4, 5, 6] : (t.selected_channels_3 || [0, 2, 4]);
  ctx.font = "11px -apple-system, Helvetica, Arial, sans-serif";
  const f0 = Math.floor(start * t.fps);
  const f1 = Math.min(t.frames - 1, Math.ceil((start + win) * t.fps));
  const step = Math.max(1, Math.floor((f1 - f0) / plotW));
  for (let c = 0; c < 7; c++) {
    const baseY = rowH * (c + 1) - 3;
    const topY = rowH * c + 3;
    const isUsed = used.includes(c);
    ctx.fillStyle = isUsed ? "#4fc8dc" : "#55534c";
    ctx.fillText("CH" + (c + 1), 0, baseY - 2);
    ctx.strokeStyle = "#1d1d1f"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(labelW, baseY); ctx.lineTo(labelW + plotW, baseY); ctx.stroke();
    // Signal-magnitude envelope (3-frame mean), scaled to the channel's
    // own 5th-95th percentile range for this trial.
    const lo = state.emgLo[c], span = state.emgHi[c] - lo;
    const points = [];
    for (let f = f0; f <= f1; f += step) {
      const env = state.emgEnv ? state.emgEnv[f][c]
        : Math.log10(Math.abs(t.emg[f][c]) + 1e-5);
      const k = clamp((env - lo) / span, 0, 1);
      points.push([labelW + ((f / t.fps - start) / win) * plotW,
                   baseY - k * (baseY - topY)]);
    }
    if (points.length > 1) {
      ctx.beginPath();
      ctx.moveTo(points[0][0], baseY);
      for (const [x, y] of points) ctx.lineTo(x, y);
      ctx.lineTo(points[points.length - 1][0], baseY);
      ctx.closePath();
      ctx.fillStyle = isUsed ? "rgba(79,200,220,0.10)" : "rgba(155,151,141,0.05)";
      ctx.fill();
      ctx.beginPath();
      points.forEach(([x, y], i) => { if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
      ctx.strokeStyle = isUsed ? "rgba(79,200,220,0.95)" : "rgba(155,151,141,0.28)";
      ctx.lineWidth = isUsed ? 1.4 : 1;
      ctx.stroke();
    }
  }
  // Playhead.
  const px = labelW + ((now - start) / win) * plotW;
  ctx.strokeStyle = "rgba(236,231,221,0.55)"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(px, 2); ctx.lineTo(px, h - 2); ctx.stroke();
  ctx.fillStyle = "#ece7dd";
  ctx.beginPath(); ctx.arc(px, 4, 2.4, 0, Math.PI * 2); ctx.fill();
}

/* ---------------- controls ---------------- */
function setPlaying(playing) {
  state.playing = playing;
  $("playBtn").setAttribute("aria-label", playing ? "Pause" : "Play");
  $("iconBarL").style.display = playing ? "" : "none";
  $("iconBarR").style.display = playing ? "" : "none";
  $("iconTri").style.display = playing ? "none" : "";
}
const MODELS = {
  ridge3: { channels: 3, label: "Predicted · Ridge, 3 channels", sub: "from EMG only" },
  ridge7: { channels: 7, label: "Predicted · Ridge, 7 channels", sub: "from EMG only" },
  gru7: { channels: 7, label: "Predicted · GRU v2, 7 channels", sub: "primary joints from EMG" },
};
function modelNote(model) {
  const used = state.trial ? (state.trial.selected_channels_3 || [0, 2, 4]) : [2, 3, 6];
  const ch = used.map((c) => "CH" + (c + 1)).join(", ");
  if (model === "ridge3")
    return `Ridge regression on ${ch} only — the best 3 of 35 triplets on development LOSO ` +
      `(16.86° macro primary MAE vs 16.67° for all 7). Bright traces are the channels in use.`;
  if (model === "ridge7")
    return "Ridge regression on all 7 channels. Development LOSO macro primary MAE 16.67°; " +
      "the held-out test result was 17.08° (3 ch: 17.34°).";
  return "V2 GRU, 7 channels, development LOSO only (15.49° macro primary MAE vs ridge " +
    "16.67°; no held-out test claim). It predicts the 8 primary joints only: thumb, wrist " +
    "and palm here come from ridge-7, DIP derived. On these six median-ridge-error trials " +
    "it is not always the better model — see the trial errors. The clean V2 3-channel " +
    "result (15.72° dev LOSO, 3 seeds) is in the README; this demo shows GRU 7-channel only.";
}
function refreshModelUI() {
  const m = MODELS[state.model];
  state.channels = m.channels;
  for (const [id, key] of [["btnRidge3", "ridge3"], ["btnRidge7", "ridge7"], ["btnGru7", "gru7"]]) {
    $(id).classList.toggle("is-active", state.model === key);
    $(id).setAttribute("aria-pressed", state.model === key);
  }
  $("predLabel").textContent = m.label;
  $("predSub").textContent = m.sub;
  const used = state.trial ? (state.trial.selected_channels_3 || [0, 2, 4]) : [2, 3, 6];
  $("emgNote").textContent = m.channels === 3
    ? `using CH${used.map((c) => c + 1).join(", CH")} of 7 recorded · bright = used · each trace scaled to its own range`
    : "all 7 recorded channels in use · each trace scaled to its own range";
  $("modelNote").textContent = modelNote(state.model);
  const prov = {
    ridge3: ["8 primary joints + thumb, wrist, palm (3 ch)", "DIP derived (0.67 × PIP)"],
    ridge7: ["8 primary joints + thumb, wrist, palm (7 ch)", "DIP derived (0.67 × PIP)"],
    gru7: ["8 primary joints only (7 ch)", "Thumb, wrist, palm from ridge-7 · DIP derived"],
  }[state.model];
  setText("provDecoded", prov[0]);
  setText("provBorrowed", prov[1]);
  $("maeRidge3").parentElement.classList.toggle("is-current", state.model === "ridge3");
  $("maeRidge7").parentElement.classList.toggle("is-current", state.model === "ridge7");
  $("maeGru7").parentElement.classList.toggle("is-current", state.model === "gru7");
}
let modelRequestSeq = 0;
async function setModel(model) {
  if (!MODELS[model]) return;
  const seq = ++modelRequestSeq;
  if (model === "gru7" && !gru.byId) {
    const btn = $("btnGru7");
    btn.classList.add("is-loading-model");
    btn.textContent = "GRU v2 · loading…";
    try {
      await loadGru();
      if (state.trial) setTrialKeepPos(state.trial);
      // The user picked another model while GRU loaded: fill in its
      // readouts, but do not yank the selection away from them.
      if (seq !== modelRequestSeq) { refreshModelUI(); renderFrame(); return; }
    } catch (e) {
      if (seq === modelRequestSeq) {
        btn.textContent = "GRU v2 · unavailable";
        $("modelNote").textContent =
          "The v2 GRU predictions (data/v2-gru7.json) could not be loaded, so ridge stays selected. " +
          "Select GRU again to retry.";
      }
      return;
    } finally {
      btn.classList.remove("is-loading-model");
      if (btn.textContent.includes("loading")) btn.textContent = "GRU v2 · 7";
    }
  }
  state.model = model;
  refreshModelUI();
  refreshJointStats();
  announce(MODELS[model].label + " selected.");
  renderFrame();
}
/* Refresh trial readouts (e.g. GRU MAE once loaded) without rewinding. */
function setTrialKeepPos(trial) {
  const pos = state.pos;
  setTrial(trial);
  state.pos = pos;
}
function setChannels(n) { return setModel(n === 7 ? "ridge7" : "ridge3"); }
function stepTrial(delta) {
  const trials = state.data.trials;
  const idx = (trials.indexOf(state.trial) + delta + trials.length) % trials.length;
  $("trialSelect").value = idx;
  setTrial(trials[idx]);
  refreshModelUI();
  announce(`${participantName(trials[idx])}, ${trials[idx].activity} loaded.`);
  renderFrame();
}
function setGhost(on) {
  state.ghost = on;
  if (handGhost) handGhost.group.visible = on;
  const btn = $("ghostBtn");
  btn.classList.toggle("is-active", on);
  btn.setAttribute("aria-pressed", on);
  announce(on ? "Measured ghost overlay on." : "Measured ghost overlay off.");
  renderFrame();
}
function seekTo(pos) {
  if (!state.trial) return;
  state.pos = clamp(pos, 0, state.trial.frames - 1);
  state.endHoldUntil = 0;
  renderFrame();
}
let controlsWired = false;
function wireControls() {
  if (controlsWired) return;
  controlsWired = true;
  $("playBtn").addEventListener("click", () => setPlaying(!state.playing));
  const scrub = $("scrub");
  scrub.addEventListener("pointerdown", () => { state.scrubbing = true; });
  window.addEventListener("pointerup", () => { state.scrubbing = false; });
  scrub.addEventListener("input", () => {
    if (!state.trial) return;
    seekTo((scrub.value / 1000) * (state.trial.frames - 1));
  });
  $("btnRidge3").addEventListener("click", () => setModel("ridge3"));
  $("btnRidge7").addEventListener("click", () => setModel("ridge7"));
  $("btnGru7").addEventListener("click", () => setModel("gru7"));
  $("ghostBtn").addEventListener("click", () => setGhost(!state.ghost));
  document.querySelectorAll(".speed-seg").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.speed = parseFloat(btn.dataset.speed) || 1;
      document.querySelectorAll(".speed-seg").forEach((b) => {
        b.classList.toggle("is-active", b === btn);
        b.setAttribute("aria-pressed", b === btn);
      });
      announce(`Playback speed ${state.speed} times.`);
    });
  });
  $("trialPrev").addEventListener("click", () => stepTrial(-1));
  $("trialNext").addEventListener("click", () => stepTrial(1));
  $("trialSelect").addEventListener("change", (e) => {
    setTrial(state.data.trials[+e.target.value]);
    refreshModelUI();
    announce(`${participantName(state.trial)}, ${state.trial.activity} loaded.`);
    renderFrame();
  });
  const errorCanvas = $("errorCanvas");
  if (errorCanvas) errorCanvas.addEventListener("pointerdown", (e) => {
    if (!state.trial) return;
    const rect = errorCanvas.getBoundingClientRect();
    seekTo(clamp((e.clientX - rect.left - 4) / Math.max(1, rect.width - 8), 0, 1) *
      (state.trial.frames - 1));
  });
  ensureRetryWired();
  window.addEventListener("keydown", (e) => {
    const tag = document.activeElement && document.activeElement.tagName;
    if (/SELECT|TEXTAREA/.test(tag)) return;
    if (tag === "INPUT" && e.code !== "Space") return; // range handles its own arrows
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const t = state.trial;
    switch (e.code) {
      case "Space": e.preventDefault(); setPlaying(!state.playing); break;
      case "ArrowRight": if (t) seekTo(state.pos + t.fps * (e.shiftKey ? 0.1 : 1)); break;
      case "ArrowLeft": if (t) seekTo(state.pos - t.fps * (e.shiftKey ? 0.1 : 1)); break;
      case "Period": seekTo(state.pos + 1); break;
      case "Comma": seekTo(state.pos - 1); break;
      case "KeyL": if (t) seekTo(state.pos + t.fps * 5); break;
      case "KeyJ": if (t) seekTo(state.pos - t.fps * 5); break;
      case "Home": seekTo(0); break;
      case "End": if (t) seekTo(t.frames - 1); break;
      case "Digit1": setModel("ridge3"); break;
      case "Digit2": setModel("ridge7"); break;
      case "Digit3": setModel("gru7"); break;
      case "KeyG": setGhost(!state.ghost); break;
      case "BracketLeft": stepTrial(-1); break;
      case "BracketRight": stepTrial(1); break;
      case "Slash": if (e.shiftKey) { const d = $("keysDetails"); if (d) d.open = !d.open; } break;
    }
  });
  let resizeTimer = 0;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { resizeGL(); renderFrame(); }, 80);
  });
  // Stop burning frames when the stage is off-screen or tab hidden.
  if ("IntersectionObserver" in window) {
    new IntersectionObserver((entries) => {
      state.stageVisible = entries[0].isIntersecting;
    }, { threshold: 0.02 }).observe($("gl"));
  }
  const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  const applyMotion = () => {
    const note = $("reducedMotionNote");
    if (note) note.hidden = !motionQuery.matches;
    if (motionQuery.matches) setPlaying(false);
  };
  if (motionQuery.addEventListener) motionQuery.addEventListener("change", applyMotion);
  applyMotion();
}

/* ---------------- boot ----------------
   Staged and reversible. Ridge (data/demo.json) is the readiness path;
   a GRU deep link switches model after first paint instead of blocking
   it. The soft deadline only swaps in the fallback video while boot
   continues — hideFallback() swaps the demo back when it lands. */
let bootDeadlineTimer = 0;
let bootSlowTimer = 0;
let loopStarted = false;
function startLoop() {
  if (loopStarted) return;
  loopStarted = true;
  let last = performance.now();
  (function loop(now) {
    requestAnimationFrame(loop);
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    if (state.playing && state.trial && !state.scrubbing && bootReady &&
        !fallbackVisible && !contextLost &&
        state.stageVisible && !document.hidden) {
      if (state.endHoldUntil) {
        if (now >= state.endHoldUntil) { state.endHoldUntil = 0; state.pos = 0; renderFrame(); }
      } else {
        state.pos += dt * state.trial.fps * state.speed;
        if (state.pos >= state.trial.frames - 1) {
          state.pos = state.trial.frames - 1;
          state.endHoldUntil = now + 700; // brief hold on the final pose
        }
        renderFrame();
      }
    }
  })(last);
}
async function boot() {
  if (bootInProgress) return;
  bootInProgress = true;
  ensureRetryWired();
  const bootStartedAt = performance.now();
  clearTimeout(bootDeadlineTimer);
  clearInterval(bootSlowTimer);
  bootDeadlineTimer = setTimeout(() => {
    if (!bootReady) showFallback(
      `still loading after ${Math.round(BOOT_DEADLINE_MS / 1000)} s`, "pending");
  }, BOOT_DEADLINE_MS);
  bootSlowTimer = setInterval(() => {
    if (bootReady || fallbackVisible) return;
    const elapsed = performance.now() - bootStartedAt;
    if (elapsed > 8000)
      setLoadingStage(loadingStage || "Loading recorded trials",
        "Slow connection — still loading. The demo starts as soon as the data arrives; " +
        "nothing is uploaded.");
  }, 1000);
  try {
    if (typeof THREE === "undefined") throw new Error("Three.js failed to load");
    if (!MP) throw new Error("missing-prediction helper failed to load");
    setLoadingStage("Starting graphics",
      "Recorded EMG and joint angles, decoded in your browser. Nothing is uploaded.");
    // No probe canvas: the renderer ladder is the WebGL test.
    if (!renderer || contextLost) initGL(); else resizeGL();
    wireControls();
    buildJointLedger();
    const { data, source } = await loadData();
    if (!data || !data.trials || !data.trials.length)
      throw new Error("recorded data failed to load");
    setLoadingStage("Preparing trials");
    state.data = data;
    const synthetic = !source;
    const label = $("sourceLabel");
    label.textContent = synthetic
      ? "Synthetic placeholder — no recorded data loaded"
      : "Recorded dev trials · LOSO predictions";
    label.title = synthetic ? "" :
      "KIN-MUS UJI development participants, leave-one-subject-out predictions; " +
      "median-error trial selection; not the held-out test set (" + source + ")";
    label.classList.toggle("is-synthetic", synthetic);
    // If the pending fallback is up, its saved label must restore to
    // this real one, not the pre-boot "loading" text.
    if (savedSourceLabel) savedSourceLabel = {
      text: label.textContent, title: label.title, synthetic,
    };
    $("footerHonest").textContent = synthetic
      ? "Synthetic placeholder. Not recorded data. Not mind-reading. No clinical claim."
      : "Recorded dev-participant EMG playback (LOSO, not the held-out test set). DIP joints derived. Not mind-reading. No clinical claim.";
    if (synthetic) {
      $("footerData").textContent = "placeholder motion · drop recorded trials at demo/data/demo.json";
      $("btnGru7").disabled = true;
      $("btnGru7").textContent = "GRU v2 · n/a";
    }
    const select = $("trialSelect");
    if (!select.children.length) {
      data.trials.forEach((t, i) => {
        const opt = document.createElement("option");
        opt.value = i;
        opt.textContent = t.synthetic
          ? `${String(i + 1).padStart(2, "0")} · ${t.activity} (synthetic)`
          : `${String(i + 1).padStart(2, "0")} · ${t.participant.replace(" (dev, LOSO)", "")} · ${t.activity} · ${(t.frames / t.fps).toFixed(1)} s`;
        select.appendChild(opt);
      });
    }
    // Optional URL params for QA / deep links:
    // ?trial=1&model=gru7&frame=90   (legacy: &channels=7)
    const q = bootParams;
    const trialIdx = clamp(parseInt(q.get("trial") || "0", 10) || 0, 0, data.trials.length - 1);
    select.value = trialIdx;
    setTrial(data.trials[trialIdx]);
    buildParticipantList();
    const wanted = q.get("model") ||
      (q.get("channels") === "7" ? "ridge7" : "ridge3");
    // Ridge first, always: readiness never waits on the GRU payload.
    await setModel(wanted === "ridge7" ? "ridge7" : "ridge3");
    if (q.get("ghost") === "1") setGhost(true);
    if (q.has("frame")) {
      state.pos = clamp(parseFloat(q.get("frame")) || 0, 0, state.trial.frames - 1);
      state.playing = false;
    }
    setPlaying(state.playing);
    bootReady = true;
    clearTimeout(bootDeadlineTimer);
    clearInterval(bootSlowTimer);
    hideFallback();
    document.body.classList.remove("is-loading");
    $("loading").hidden = true;
    renderFrame();
    startLoop();
    // QA / integration hook: deterministic frame, model and channel control.
    window.__myogenesis = {
      setFrame(f) { setPlaying(false); state.pos = f; renderFrame(); },
      setGhost, seekTo,
      setModel, setChannels, setPlaying,
      get state() {
        return { pos: state.pos, model: state.model, channels: state.channels,
          maeRidge3: state.maeRidge3, maeRidge7: state.maeRidge7,
          maeGru7: state.maeGru7, maeStats: state.maeStats,
          currentMissing: state.currentMissing.slice(), synthetic,
          bootReady, fallbackVisible, contextLost, contextRebuilds,
          gruLoaded: !!gru.byId, rendererInfo };
      },
    };
    if (!synthetic && wanted === "gru7") {
      // Deep link honoured after first paint; ridge stays on screen
      // (and the page stays usable) until the GRU payload lands.
      setModel("gru7");
    } else if (!synthetic) {
      // Warm the GRU predictions in idle time so its trial error readout
      // fills in and switching models is instant; never blocks first paint.
      const warm = () => loadGru()
        .then(() => { if (state.trial) { setTrialKeepPos(state.trial); refreshModelUI(); renderFrame(); } })
        .catch(() => { /* GRU button reports unavailability on click */ });
      if ("requestIdleCallback" in window) requestIdleCallback(warm, { timeout: 4000 });
      else setTimeout(warm, 1200);
    }
  } catch (err) {
    clearTimeout(bootDeadlineTimer);
    clearInterval(bootSlowTimer);
    showFallback(err && err.message ? err.message : String(err));
  } finally {
    bootInProgress = false;
  }
}
/* Retry without a reload where possible: rebuild graphics if the demo
   was live, re-run boot if it never got there, reload only if a boot
   attempt is still in flight (user explicitly asking to start over). */
retryHandler = () => {
  if (bootInProgress) { location.reload(); return; }
  if (bootReady && (contextLost || fallbackKind === "context")) {
    contextLost = true; // rebuildRenderer keys off this
    contextRebuilds = 0; // a manual retry earns a fresh ladder
    rebuildRenderer();
    return;
  }
  if (bootReady) { hideFallback(); return; }
  boot();
};
boot();
