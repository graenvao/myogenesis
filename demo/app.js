"use strict";
/* MyoGenesis demo — recorded EMG playback instrument.
   Data: data/demo.json (see README.md). Falls back to a clearly
   labelled synthetic placeholder so the UI works standalone. */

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
const lerp = (a, b, t) => a + (b - a) * t;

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
    if (!Array.isArray(t.angles_measured) || !t.angles_measured.length) continue;
    const n = t.angles_measured[0].length;
    const len = Math.min(
      t.angles_measured.length,
      (t.angles_pred7 || t.angles_measured).length,
      (t.angles_pred3 || t.angles_measured).length,
      (t.emg || t.angles_measured).length,
    );
    // Unit heuristic: values that never exceed ~3.5 are radians.
    let maxAbs = 0;
    for (let f = 0; f < len; f += 7)
      for (const v of t.angles_measured[f]) maxAbs = Math.max(maxAbs, Math.abs(v));
    const scale = maxAbs <= 3.5 ? 180 / Math.PI : 1;
    const conv = (rows) => rows.slice(0, len).map((r) => r.map((v) => v * scale));
    trials.push({
      id: t.id || `trial-${trials.length + 1}`,
      participant: t.participant || "—",
      activity: t.activity || "Trial",
      fps: t.fps || 30,
      angles_measured: conv(t.angles_measured),
      angles_pred7: conv(t.angles_pred7 || t.angles_measured),
      angles_pred3: conv(t.angles_pred3 || t.angles_pred7 || t.angles_measured),
      emg: (t.emg || Array.from({ length: len }, () => [0, 0, 0, 0, 0, 0, 0]))
        .slice(0, len).map((r) => Array.from({ length: 7 }, (_, i) => r[i] || 0)),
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
  for (const url of ["data/demo.json", "../data/demo.json"]) {
    try {
      const res = await fetch(url, { cache: "no-store" });
      if (!res.ok) continue;
      const data = normaliseData(await res.json());
      if (data) return { data, source: url };
    } catch (e) { /* file:// or absent — fall through */ }
  }
  return { data: normaliseData(syntheticData()), source: null };
}

/* Map an angle row (8 or 18 floats, degrees) to [5 fingers][3 joints]. */
function angleRowToFingers(row, jointNames) {
  const out = FINGERS.map(() => [null, null, null]);
  let mapped = 0;
  if (jointNames) {
    jointNames.forEach((name, idx) => {
      const s = String(name).toLowerCase();
      const fi = FINGERS.findIndex((f) => s.includes(f) || (f === "pinky" && s.includes("little")));
      if (fi < 0) return;
      let ji = -1;
      if (s.includes("cmc") || s.includes("mcp") && fi === 0) ji = fi === 0 ? (s.includes("cmc") ? 0 : 1) : 0;
      else if (s.includes("pip")) ji = 1;
      else if (s.includes("dip")) ji = 2;
      else if (s.includes("ip")) ji = 2;
      else { const m = s.match(/([123])\s*$/); if (m) ji = +m[1] - 1; }
      if (ji >= 0 && out[fi][ji] === null) { out[fi][ji] = row[idx]; mapped++; }
    });
  }
  if (mapped >= 10) {
    for (let i = 0; i < 5; i++)
      for (let j = 0; j < 3; j++)
        if (out[i][j] === null) out[i][j] = (out[i][j - 1] ?? out[i][j + 1] ?? 0) * 0.7;
    return out;
  }
  if (row.length >= 15) {
    for (let i = 0; i < 5; i++)
      for (let j = 0; j < 3; j++) out[i][j] = row[i * 3 + j];
    return out;
  }
  // 8-float (or short) rows: first five are per-finger total curl.
  const frac = [0.45, 0.34, 0.21];
  for (let i = 0; i < 5; i++) {
    const total = row[i] ?? 0;
    for (let j = 0; j < 3; j++) out[i][j] = total * frac[j] * 2.1;
  }
  return out;
}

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

  const flexJoints = [], markers = [];
  for (let i = 0; i < 5; i++) {
    const base = new THREE.Group();
    base.position.set(KNUCKLE[i][0], KNUCKLE[i][1], 0.02);
    base.rotation.z = KNUCKLE[i][2];
    if (i === 0) { base.rotation.order = "YXZ"; base.rotation.y = -0.55; }
    hand.add(base);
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
      if (withMarkers) {
        const halo = new THREE.Mesh(
          new THREE.SphereGeometry(r * 1.9, 18, 14),
          new THREE.MeshBasicMaterial({ color: 0xe8a33d, transparent: true, opacity: 0, depthWrite: false }));
        const core = new THREE.Mesh(
          new THREE.SphereGeometry(r * 1.22, 18, 14),
          new THREE.MeshBasicMaterial({ color: 0xf0aa3e, transparent: true, opacity: 0, depthWrite: false }));
        joint.add(halo, core);
        markers.push({ finger: i, joint: j, halo, core });
      }
      fingerJoints.push(joint);
      parent = joint;
    }
    flexJoints.push(fingerJoints);
  }
  return { group: hand, flexJoints, markers };
}
const REST = [4, 7, 5];
function poseHand(hand, fingersDeg, wristDeg) {
  for (let i = 0; i < 5; i++)
    for (let j = 0; j < 3; j++)
      hand.flexJoints[i][j].rotation.x =
        clamp(fingersDeg[i][j] + REST[j], -12, 118) * DEG;
  hand.group.rotation.x = clamp(wristDeg || 0, -40, 40) * DEG * 0.45;
}

/* ---------------- app state ---------------- */
const state = {
  data: null, trial: null, channels: 3,
  pos: 0, playing: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  scrubbing: false, emgScale: new Array(7).fill(1),
  mae3: 0, mae7: 0,
};
let renderer, scene, camera, handMeasured, handPredicted;

function initGL() {
  const el = $("gl");
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  el.appendChild(renderer.domElement);
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(34, 2, 0.1, 60);
  camera.position.set(0, 0.45, 13.1);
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
  handMeasured.group.position.set(-2.25, -0.02, 0);
  handPredicted.group.position.set(2.25, -0.02, 0);
  handMeasured.group.scale.setScalar(1.07); handPredicted.group.scale.setScalar(1.07);
  handMeasured.group.rotation.y = 0.16;
  handPredicted.group.rotation.y = -0.16;
  scene.add(handMeasured.group, handPredicted.group);
  // Faint floor rings under each hand.
  for (const x of [-2.25, 2.25]) {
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
  const el = $("gl");
  const w = el.clientWidth, h = el.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  // Keep both hands framed on narrow screens.
  camera.position.z = camera.aspect < 1.15 ? 13.1 / Math.max(0.55, camera.aspect / 1.15) : 13.1;
  camera.updateProjectionMatrix();
}

/* ---------------- playback ---------------- */
function interpRow(rows, pos) {
  const i = clamp(Math.floor(pos), 0, rows.length - 1);
  const j = Math.min(rows.length - 1, i + 1);
  const t = clamp(pos - i, 0, 1);
  return rows[i].map((v, k) => lerp(v, rows[j][k], t));
}
function trialMAE(trial, key) {
  let sum = 0, count = 0;
  for (let f = 0; f < trial.frames; f++)
    for (let k = 0; k < trial.angles_measured[f].length; k++) {
      sum += Math.abs(trial.angles_measured[f][k] - trial[key][f][k]); count++;
    }
  return sum / count;
}
function setTrial(trial) {
  state.trial = trial;
  state.pos = 0;
  state.mae3 = trialMAE(trial, "angles_pred3");
  state.mae7 = trialMAE(trial, "angles_pred7");
  $("mae3").textContent = state.mae3.toFixed(1) + "°";
  $("mae7").textContent = state.mae7.toFixed(1) + "°";
  state.emgScale = Array.from({ length: 7 }, (_, c) => {
    const vals = trial.emg.map((r) => Math.abs(r[c])).sort((a, b) => a - b);
    return Math.max(1e-6, vals[Math.floor(vals.length * 0.98)] || 1);
  });
  $("footerData").textContent =
    `${trial.participant} · ${trial.activity} · ${trial.fps} fps · ${trial.frames} frames`;
}
function currentPredKey() { return state.channels === 3 ? "angles_pred3" : "angles_pred7"; }

function renderFrame() {
  const t = state.trial;
  if (!t) return;
  const measured = interpRow(t.angles_measured, state.pos);
  const predicted = interpRow(t[currentPredKey()], state.pos);
  const mF = angleRowToFingers(measured, t.joint_names);
  const pF = angleRowToFingers(predicted, t.joint_names);
  poseHand(handMeasured, mF, measured.length > 15 ? measured[15] : 0);
  poseHand(handPredicted, pF, predicted.length > 15 ? predicted[15] : 0);
  // Amber markers where the predicted joint is wrong.
  for (const m of handPredicted.markers) {
    const err = Math.abs(mF[m.finger][m.joint] - pF[m.finger][m.joint]);
    const k = clamp((err - 7) / 26, 0, 1);
    m.core.material.opacity = k * 0.92;
    m.halo.material.opacity = k * 0.22;
    const sc = 0.75 + k * 0.55;
    m.core.scale.setScalar(sc); m.halo.scale.setScalar(sc);
  }
  // Metrics.
  let sum = 0, worst = 0, worstName = "";
  for (let k = 0; k < measured.length; k++) {
    const e = Math.abs(measured[k] - predicted[k]);
    sum += e;
    if (e > worst) { worst = e; worstName = t.joint_names[k] || ""; }
  }
  $("maeValue").textContent = (sum / measured.length).toFixed(1);
  $("maeCaption").textContent =
    `mean error over ${measured.length} rendered joints (incl. derived DIP), this frame · worst ${worstName.replace(/_/g, " ")} ${worst.toFixed(0)}°`;
  $("clock").textContent = (state.pos / t.fps).toFixed(2) + " s";
  if (!state.scrubbing)
    $("scrub").value = Math.round((state.pos / Math.max(1, t.frames - 1)) * 1000);
  renderer.render(scene, camera);
  drawEMG();
}

/* ---------------- EMG traces ---------------- */
function drawEMG() {
  const canvas = $("emgCanvas"), t = state.trial;
  if (!t) return;
  const dpr = Math.min(window.devicePixelRatio, 2);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== w * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const labelW = 38, plotW = w - labelW - 6;
  const rowH = h / 7;
  const duration = t.frames / t.fps;
  const win = Math.min(duration, 6);
  const now = state.pos / t.fps;
  const start = clamp(now - win * 0.35, 0, Math.max(0, duration - win));
  const used = state.channels === 7
    ? [0, 1, 2, 3, 4, 5, 6] : (t.selected_channels_3 || [0, 2, 4]);
  ctx.font = "10px ui-monospace, Menlo, monospace";
  for (let c = 0; c < 7; c++) {
    const midY = rowH * c + rowH / 2;
    const isUsed = used.includes(c);
    ctx.fillStyle = isUsed ? "#4fc8dc" : "#4a4842";
    ctx.fillText("CH" + (c + 1), 0, midY + 3);
    ctx.strokeStyle = "#1d1d1f"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(labelW, midY); ctx.lineTo(labelW + plotW, midY); ctx.stroke();
    ctx.strokeStyle = isUsed ? "rgba(79,200,220,0.92)" : "rgba(155,151,141,0.16)";
    ctx.lineWidth = isUsed ? 1.3 : 1;
    ctx.beginPath();
    const f0 = Math.floor(start * t.fps), f1 = Math.min(t.frames - 1, Math.ceil((start + win) * t.fps));
    const step = Math.max(1, Math.floor((f1 - f0) / plotW));
    for (let f = f0; f <= f1; f += step) {
      const x = labelW + ((f / t.fps - start) / win) * plotW;
      const y = midY - clamp(t.emg[f][c] / state.emgScale[c], -1, 1) * (rowH / 2 - 3);
      if (f === f0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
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
function setChannels(n) {
  state.channels = n;
  $("btn3").classList.toggle("is-active", n === 3);
  $("btn7").classList.toggle("is-active", n === 7);
  $("btn3").setAttribute("aria-pressed", n === 3);
  $("btn7").setAttribute("aria-pressed", n === 7);
  $("predLabel").textContent = `Predicted · ${n} channel${n === 1 ? "" : "s"}`;
  const used = state.trial ? (state.trial.selected_channels_3 || [0, 2, 4]) : [0, 2, 4];
  $("emgNote").textContent = n === 3
    ? `using CH${used.map((c) => c + 1).join(", CH")} of 7 recorded · bright = used`
    : "all 7 recorded channels in use";
  renderFrame();
}
function wireControls() {
  $("playBtn").addEventListener("click", () => setPlaying(!state.playing));
  const scrub = $("scrub");
  scrub.addEventListener("pointerdown", () => { state.scrubbing = true; });
  window.addEventListener("pointerup", () => { state.scrubbing = false; });
  scrub.addEventListener("input", () => {
    if (!state.trial) return;
    state.pos = (scrub.value / 1000) * (state.trial.frames - 1);
    renderFrame();
  });
  $("btn3").addEventListener("click", () => setChannels(3));
  $("btn7").addEventListener("click", () => setChannels(7));
  $("trialSelect").addEventListener("change", (e) => {
    setTrial(state.data.trials[+e.target.value]);
    setChannels(state.channels);
  });
  window.addEventListener("keydown", (e) => {
    if (/SELECT|INPUT|TEXTAREA/.test(document.activeElement.tagName)) return;
    if (e.code === "Space") { e.preventDefault(); setPlaying(!state.playing); }
    if (e.code === "ArrowRight" && state.trial) {
      state.pos = clamp(state.pos + state.trial.fps, 0, state.trial.frames - 1); renderFrame();
    }
    if (e.code === "ArrowLeft" && state.trial) {
      state.pos = clamp(state.pos - state.trial.fps, 0, state.trial.frames - 1); renderFrame();
    }
  });
  window.addEventListener("resize", () => { resizeGL(); renderFrame(); });
}

/* ---------------- boot ---------------- */
let bootReady = false;
function showFallback(reason) {
  if (bootReady) return;
  const fb = $("fallback");
  if (fb) fb.hidden = false;
  const gl = $("gl");
  if (gl) gl.style.display = "none";
  const label = $("sourceLabel");
  if (label) {
    label.textContent = "Interactive demo unavailable — showing fallback video";
    label.classList.add("is-synthetic");
  }
  if (window.console) console.warn("MyoGenesis fallback:", reason);
}
// Never sit on "Loading data…" forever (audit 2026-12-20).
setTimeout(() => { if (!bootReady) showFallback("boot timeout"); }, 10000);
window.addEventListener("error", (e) => { if (!bootReady) showFallback(e.message || "script error"); });

(async function boot() {
  try {
  if (typeof THREE === "undefined") throw new Error("Three.js failed to load");
  // Probe WebGL before building the scene.
  const probe = document.createElement("canvas");
  if (!(probe.getContext("webgl2") || probe.getContext("webgl")))
    throw new Error("WebGL unavailable");
  initGL();
  wireControls();
  const { data, source } = await loadData();
  if (!data || !data.trials || !data.trials.length)
    throw new Error("recorded data failed to load");
  state.data = data;
  const synthetic = !source;
  const label = $("sourceLabel");
  label.textContent = synthetic
    ? "Synthetic placeholder — no recorded data loaded"
    : "Recorded data · " + source;
  label.classList.toggle("is-synthetic", synthetic);
  $("footerHonest").textContent = synthetic
    ? "Synthetic placeholder. Not recorded data. Not mind-reading. No clinical claim."
    : "Recorded dev-participant EMG playback (LOSO predictions, not the held-out test set). DIP joints derived. Not mind-reading. No clinical claim.";
  if (synthetic)
    $("footerData").textContent = "placeholder motion · drop recorded trials at demo/data/demo.json";
  const select = $("trialSelect");
  data.trials.forEach((t, i) => {
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = `${String(i + 1).padStart(2, "0")} · ${t.activity}` +
      (t.synthetic ? " (synthetic)" : ` — ${t.participant}`);
    select.appendChild(opt);
  });
  // Optional URL params for QA / deep links: ?trial=1&channels=7&frame=90
  const q = new URLSearchParams(location.search);
  const trialIdx = clamp(parseInt(q.get("trial") || "0", 10) || 0, 0, data.trials.length - 1);
  select.value = trialIdx;
  setTrial(data.trials[trialIdx]);
  setChannels(q.get("channels") === "7" ? 7 : 3);
  if (q.has("frame")) {
    state.pos = clamp(parseFloat(q.get("frame")) || 0, 0, state.trial.frames - 1);
    state.playing = false;
    renderFrame();
  }
  setPlaying(state.playing);
  // QA / integration hook: deterministic frame + channel control.
  window.__myogenesis = {
    setFrame(f) { setPlaying(false); state.pos = f; renderFrame(); },
    setChannels, setPlaying,
    get state() { return { pos: state.pos, channels: state.channels, mae3: state.mae3, mae7: state.mae7, synthetic }; },
  };
  let last = performance.now();
  (function loop(now) {
    requestAnimationFrame(loop);
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    if (state.playing && state.trial && !state.scrubbing) {
      state.pos += dt * state.trial.fps;
      if (state.pos >= state.trial.frames - 1) state.pos = 0;
      renderFrame();
    }
  })(last);
  bootReady = true;
  } catch (err) {
    showFallback(err && err.message ? err.message : String(err));
  }
})();
