"""Streaming-style end-to-end latency measurement, batch=1, numpy only.

Companion to scripts/latency_benchmark.py (laptop, torch, random-init
GRU). This script measures the FROZEN models on this machine (VM CPU,
no torch): raw 200 ms x 7ch segment -> 8 primary joint angles, one
window at a time, windows taken in recording order at the protocol's
50 ms stride. Pipelines:

  ridge7 / ridge3        frozen ridge (primary-8 slice of the 18-output
                         model), log10 RMS/MAV/WL features, WITH
                         dead-channel detection cost included
                         (whole-window detect_dead_segment plus
                         intermittent dead_sample_mask, scoped to the
                         model's sensors; detection only, no
                         imputation/live-sample recompute - see
                         caveats)
  gru7_seed0             frozen final GRU seed 0, numpy forward pass
  gru7_ensemble3         frozen prediction per
                         results/final_gru_freeze.json: unweighted mean
                         of seeds 0/1/2, features extracted once
  gru3_clean_seed0       as gru7_seed0, channels [2, 3, 6] sliced
                         BEFORE filtering (clean 3ch)
  gru3_clean_ensemble3   3-seed mean, features extracted once

GRU feature extraction is copied from latency_benchmark.gru_feats
(3 causal Butterworth bandpasses 20-60/60-150/150-450 Hz, sosfilt over
the 200 samples from zero state each window, 8x25 ms subwindows,
covariance upper-triangle trace-normalised + log-trace per band +
log RMS/MAV/WL; d_in 108 for 7ch, 30 for 3ch). Naive per-window
re-filtering: a streaming implementation carrying filter state would
be cheaper, so this is an honest upper bound on feature cost, and it
differs from training-time extraction where the filter ran over the
whole recording. Filter coefficients, covariance index arrays and
transposed weight matrices are precomputed once at load (not timed),
as any deployment would.

Numpy GRU forward replicates scripts/train_v2_3ch_clean_loso.py Model
at inference (dropout off): standardise (x-mu)/sd, Linear(d_in,96),
exact-erf GELU (nn.GELU default; tanh approximation would not change
timing materially), GRU(96,96,1 layer) over 8 timesteps, Linear(96,8)
on the last hidden state, de-standardise y*ysd+ymu. PyTorch GRU gate
order r,z,n: r=sigmoid(W_ir x+b_ir+W_hr h+b_hr),
z=sigmoid(W_iz x+b_iz+W_hz h+b_hz),
n=tanh(W_in x+b_in + r*(W_hn h+b_hn)), h'=(1-z)*n+z*h. Input
projections for all 8 timesteps are one matmul (as cuDNN/torch do
internally); the recurrent step loops over 8 timesteps. A self-check
against a naive per-step implementation of the same equations runs
before timing. Output sanity (finite, plausible angle range) is
reported per pipeline; NO accuracy is claimed or measured here.

Data: real recorded raw EMG from ONE development subject
(src.loader.load_recordings, subjects=[DEV_SUBJECTS[0]] by default;
test subjects are refused). Windows are evenly spaced over all of
that subject's recordings at 50 ms stride, never crossing a recording
boundary, replayed in order. If loading fails, synthetic white-noise
raw (SD 0.03) is used instead and the JSON says so.

Reported per pipeline: mean/p50/p95/p99/max compute ms, jitter
(p95-p50), deadline-miss rate vs the 50 ms stride, sustained
throughput (windows/s at mean compute), a simulated-arrival backlog
check (windows arrive every 50 ms, single FIFO server, measured
compute times in sequence: max wait, max completion delay, final
backlog), and a latency budget (algorithmic window 200 ms + lag
100 ms + compute = effective delay; see JSON for the exact
definitions). This is offline compute timing on a shared VM CPU with
a numpy GRU forward. It is NOT a real-time or hardware claim: no
sensor acquisition, transport, OS scheduling, rendering, or laptop
GPU/torch numbers are included here (see results/latency_results.json
for the laptop torch benchmark).

Run:  python3 scripts/e2e_latency.py [--windows 1000] [--warmup 50]
Saves results/e2e_latency.json.
"""
import argparse
import json
import math
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy
from scipy.signal import butter, sosfilt
from scipy.special import erf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DEV_SUBJECTS, TEST_SUBJECTS  # noqa: E402
from src.dead_channel import dead_sample_mask, detect_dead_segment  # noqa: E402

CH3 = [2, 3, 6]
PRIMARY = [5, 6, 7, 8, 10, 11, 14, 15]  # primary 8 of 18 ridge outputs
WINDOW_MS, STRIDE_MS, LAG_MS = 200, 50, 100
BANDS = [(20, 60), (60, 150), (150, 450)]
SOS = [butter(4, [lo, hi], btype="bandpass", fs=1000, output="sos")
       for lo, hi in BANDS]
IU = {n: np.triu_indices(n) for n in (3, 7)}
SQRT2 = np.float32(math.sqrt(2.0))


# ---------- feature extraction (copied from latency_benchmark.py) ----------
def ridge_feats(raw, channels):
    seg = raw[:, channels]
    rms = np.sqrt(np.mean(seg ** 2, 0))
    mav = np.mean(np.abs(seg), 0)
    wl = np.mean(np.abs(np.diff(seg, axis=0)), 0)
    return np.log10(np.concatenate([rms, mav, wl]) + 1e-5)


def gru_feats(raw, channels):
    seg_all = raw[:, channels]  # sliced before filtering (clean 3ch)
    bands = [sosfilt(sos, seg_all, axis=0) for sos in SOS]
    iu = IU[len(channels)]
    seq = []
    for k in range(8):
        a, b = k * 25, (k + 1) * 25
        feats = []
        for bd in bands:
            c = np.cov(bd[a:b].T)
            tr = np.trace(c) + 1e-12
            feats.append(np.concatenate([c[iu] / tr,
                                         [np.log10(tr + 1e-12)]]))
        seg = seg_all[a:b]
        rms = np.sqrt(np.mean(seg ** 2, 0))
        mav = np.mean(np.abs(seg), 0)
        wl = np.mean(np.abs(np.diff(seg, axis=0)), 0)
        feats.append(np.log10(np.concatenate([rms, mav, wl]) + 1e-5))
        seq.append(np.concatenate(feats))
    return np.stack(seq).astype(np.float32)


# ---------- frozen models, numpy forward ----------
def load_ridge(name):
    d = np.load(ROOT / "models" / f"frozen_{name}.npz")
    return {"mu": d["mu"], "sd": d["sd"],
            "W": np.ascontiguousarray(d["W"][:, PRIMARY]),
            "y_mu": d["y_mu"][PRIMARY],
            "channels": [int(c) for c in d["channels"]]}


def load_gru(path):
    d = np.load(path)
    w = {k: d[k] for k in d.files}
    # transposes precomputed once at load, not timed
    w["proj_wt"] = np.ascontiguousarray(w["weight::proj.0.weight"].T)
    w["gru_wih_t"] = np.ascontiguousarray(w["weight::gru.weight_ih_l0"].T)
    w["gru_whh_t"] = np.ascontiguousarray(w["weight::gru.weight_hh_l0"].T)
    w["head_wt"] = np.ascontiguousarray(w["weight::head.1.weight"].T)
    return w


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def gru_forward(feats, w):
    """feats (8, d_in) float32 -> 8 angles (degrees), frozen weights w."""
    x = (feats - w["mu"]) / w["sd"]
    p = x @ w["proj_wt"] + w["weight::proj.0.bias"]
    p = np.float32(0.5) * p * (1.0 + erf(p / SQRT2))  # exact GELU
    gi = p @ w["gru_wih_t"] + w["weight::gru.bias_ih_l0"]  # (8, 3H)
    hidden = w["weight::head.1.weight"].shape[1]
    whh_t, b_hh = w["gru_whh_t"], w["weight::gru.bias_hh_l0"]
    h = np.zeros(hidden, dtype=np.float32)
    for t in range(feats.shape[0]):
        gh = h @ whh_t + b_hh
        r = _sigmoid(gi[t, :hidden] + gh[:hidden])
        z = _sigmoid(gi[t, hidden:2 * hidden] + gh[hidden:2 * hidden])
        n = np.tanh(gi[t, 2 * hidden:] + r * gh[2 * hidden:])
        h = (1.0 - z) * n + z * h
    y = h @ w["head_wt"] + w["weight::head.1.bias"]
    return y * w["ysd"] + w["ymu"]


def self_check_gru_math():
    """gru_forward vs naive per-step PyTorch-GRU equations, small random
    weights; also exact GELU vs math.erf. Raises on mismatch."""
    rng = np.random.default_rng(20261222)
    d_in, hidden, steps = 5, 4, 8
    r32 = lambda *s: (rng.standard_normal(s) * 0.3).astype(np.float32)
    w = {"weight::proj.0.weight": r32(hidden, d_in),
         "weight::proj.0.bias": r32(hidden),
         "weight::gru.weight_ih_l0": r32(3 * hidden, hidden),
         "weight::gru.weight_hh_l0": r32(3 * hidden, hidden),
         "weight::gru.bias_ih_l0": r32(3 * hidden),
         "weight::gru.bias_hh_l0": r32(3 * hidden),
         "weight::head.1.weight": r32(8, hidden),
         "weight::head.1.bias": r32(8),
         "mu": r32(d_in), "sd": np.abs(r32(d_in)) + 0.5,
         "ymu": r32(8) * 10, "ysd": np.abs(r32(8)) + 0.5}
    for dst, src in [("proj_wt", "weight::proj.0.weight"),
                     ("gru_wih_t", "weight::gru.weight_ih_l0"),
                     ("gru_whh_t", "weight::gru.weight_hh_l0"),
                     ("head_wt", "weight::head.1.weight")]:
        w[dst] = np.ascontiguousarray(w[src].T)
    feats = r32(steps, d_in)
    # naive reference, float64, one timestep at a time, no precompute
    W = {k: v.astype(np.float64) for k, v in w.items()
         if not k.endswith("_t") and k != "proj_wt"}
    h = np.zeros(hidden)
    for t in range(steps):
        x = (feats[t].astype(np.float64) - W["mu"]) / W["sd"]
        p = W["weight::proj.0.weight"] @ x + W["weight::proj.0.bias"]
        p = np.array([0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0)))
                      for v in p])
        gi = W["weight::gru.weight_ih_l0"] @ p + W["weight::gru.bias_ih_l0"]
        gh = W["weight::gru.weight_hh_l0"] @ h + W["weight::gru.bias_hh_l0"]
        r = 1.0 / (1.0 + np.exp(-(gi[:hidden] + gh[:hidden])))
        z = 1.0 / (1.0 + np.exp(-(gi[hidden:2 * hidden]
                                  + gh[hidden:2 * hidden])))
        n = np.tanh(gi[2 * hidden:] + r * gh[2 * hidden:])
        h = (1.0 - z) * n + z * h
    ref = (W["weight::head.1.weight"] @ h + W["weight::head.1.bias"]) \
        * W["ysd"] + W["ymu"]
    got = gru_forward(feats, w).astype(np.float64)
    max_abs = float(np.max(np.abs(got - ref)))
    assert max_abs < 1e-4, f"GRU self-check failed: max abs diff {max_abs}"
    return {"passed": True, "max_abs_diff_deg_vs_naive_float64": max_abs,
            "note": "random small weights (d_in=5, hidden=4); verifies "
                    "gate order r/z/n, exact-erf GELU, standardisation "
                    "and the precomputed input-projection indexing. "
                    "Not a torch cross-check (no torch on this VM)."}


# ---------- data ----------
def get_segments(n_windows, subject, force_synthetic):
    """Return (segments list of (200,7) views, data_source dict)."""
    if not force_synthetic:
        try:
            from src.loader import load_recordings
            t0 = time.perf_counter()
            recs, _log = load_recordings(subjects=[subject])
            load_s = time.perf_counter() - t0
            starts = [(rec.raw_emg, s) for rec in recs
                      for s in range(0, len(rec.raw_emg) - WINDOW_MS + 1,
                                     STRIDE_MS)]
            if len(starts) < n_windows:
                raise RuntimeError(
                    f"only {len(starts)} windows for subject {subject}")
            pick = np.unique(np.linspace(0, len(starts) - 1,
                                         n_windows).round().astype(int))
            segments = [starts[i][0][starts[i][1]:starts[i][1] + WINDOW_MS]
                        for i in pick]
            all_raw = np.vstack([rec.raw_emg for rec in recs])
            return segments, {
                "type": "real_recorded_dev_raw_emg",
                "subject": subject,
                "subject_is_dev": subject in DEV_SUBJECTS,
                "test_subjects_loaded": False,
                "n_recordings": len(recs),
                "total_windows_available_at_stride": len(starts),
                "window_selection": "evenly spaced over all of the "
                                    "subject's recordings in recording "
                                    "order, 50 ms stride, windows never "
                                    "cross a recording boundary",
                "raw_emg_sd_device_units": float(all_raw.std()),
                "raw_emg_mean_device_units": float(all_raw.mean()),
                "load_time_s_excluded_from_timing": load_s,
            }
        except Exception as exc:  # fall back, and say so in the JSON
            fallback_reason = f"{type(exc).__name__}: {exc}"
    else:
        fallback_reason = "--synthetic flag"
    rng = np.random.default_rng(20261222)
    need = WINDOW_MS + (n_windows - 1) * STRIDE_MS
    raw = rng.standard_normal((need, 7)) * 0.03
    segments = [raw[i * STRIDE_MS:i * STRIDE_MS + WINDOW_MS]
                for i in range(n_windows)]
    return segments, {
        "type": "synthetic_white_noise_raw_emg",
        "sd_device_units": 0.03,
        "fallback_reason": fallback_reason,
        "test_subjects_loaded": False,
    }


# ---------- timing / statistics ----------
def run_interleaved(jobs, segments, warmup, block=50):
    """Time every job over the same window sequence.

    Jobs are interleaved in blocks of `block` windows with rotating
    order, so a contention burst on this shared VM is spread across
    pipelines instead of landing entirely on whichever pipeline ran
    during it. Per-job times are reassembled in window order, so the
    backlog simulation still sees each pipeline's own sequence.
    jobs: [(name, fn, collect_outputs)]; fn(seg) -> (angles, dead).
    Returns {name: (times_ms, outputs_or_None, dead_windows)}.
    """
    n = len(segments)
    state = {}
    for name, fn, collect in jobs:
        for seg in segments[:warmup]:
            fn(seg)
        state[name] = [np.empty(n),
                       np.empty((n, 8)) if collect else None, 0]
    for block_start in range(0, n, block):
        block_idx = block_start // block
        order = jobs[block_idx % len(jobs):] + jobs[:block_idx % len(jobs)]
        for name, fn, collect in order:
            times, outputs, _ = state[name]
            for i in range(block_start, min(block_start + block, n)):
                t0 = time.perf_counter_ns()
                y, dead = fn(segments[i])
                times[i] = (time.perf_counter_ns() - t0) / 1e6
                if collect:
                    outputs[i] = y
                if dead is not None and bool(dead.any()):
                    state[name][2] += 1
    return {name: (v[0], v[1], v[2]) for name, v in state.items()}


def stats_ms(times):
    p50, p95 = np.percentile(times, [50, 95])
    out = {"mean_ms": float(times.mean()), "p50_ms": float(p50),
           "p95_ms": float(p95),
           "p99_ms": float(np.percentile(times, 99)),
           "max_ms": float(times.max()), "min_ms": float(times.min()),
           "jitter_p95_minus_p50_ms": float(p95 - p50),
           "n_windows": int(len(times)),
           # supplementary uncontended-compute estimators: on a shared
           # VM the tail is dominated by CPU-quota/neighbour stalls,
           # so p10 and the fastest block's median sit closer to the
           # pipeline's own cost. They supplement, never replace, the
           # full distribution above.
           "p10_ms": float(np.percentile(times, 10))}
    if len(times) % 50 == 0 and len(times) >= 100:
        block_medians = np.median(times.reshape(-1, 50), axis=1)
        out["best_block_median_ms"] = float(block_medians.min())
        out["median_block_median_ms"] = float(np.median(block_medians))
    return out


def backlog_simulation(times, stride_ms=STRIDE_MS):
    """Windows arrive every stride_ms; single FIFO server; measured
    compute times in sequence. Backlog = wait before compute starts."""
    arrival = np.arange(len(times)) * stride_ms
    start = np.empty(len(times))
    finish = np.empty(len(times))
    prev_finish = -np.inf
    for i, c in enumerate(times):
        start[i] = max(arrival[i], prev_finish)
        finish[i] = start[i] + c
        prev_finish = finish[i]
    wait = start - arrival
    completion_delay = finish - arrival
    return {
        "arrival_stride_ms": stride_ms,
        "server": "single FIFO, one window at a time, no dropping",
        "max_backlog_wait_ms": float(wait.max()),
        "mean_backlog_wait_ms": float(wait.mean()),
        "windows_that_waited": int((wait > 0).sum()),
        "max_completion_delay_ms": float(completion_delay.max()),
        "final_backlog_wait_ms": float(wait[-1]),
        "backlog_grows_unboundedly": bool(times.mean() > stride_ms),
        "simulated_deadline_miss_rate": float(
            (completion_delay > stride_ms).mean()),
        "note": "deadline = result ready before the next window "
                "arrives (arrival + 50 ms), queueing included",
    }


def pipeline_report(times, outputs, dead_windows, dead_included):
    s = stats_ms(times)
    return {
        "compute_ms": s,
        "deadline": {
            "stride_ms": STRIDE_MS,
            "compute_miss_rate": float((times > STRIDE_MS).mean()),
            "compute_misses": int((times > STRIDE_MS).sum()),
            "headroom_p95_ms": float(STRIDE_MS - s["p95_ms"]),
        },
        "sustained_throughput_windows_per_sec_at_mean_compute":
            float(1000.0 / s["mean_ms"]),
        "backlog_simulation": backlog_simulation(times),
        "latency_budget_ms": {
            "window_ms": WINDOW_MS,
            "lag_ms": LAG_MS,
            "algorithmic_window_plus_lag_ms": WINDOW_MS + LAG_MS,
            "compute_p50_ms": s["p50_ms"],
            "compute_p95_ms": s["p95_ms"],
            "effective_delay_p50_ms": WINDOW_MS + LAG_MS + s["p50_ms"],
            "effective_delay_p95_ms": WINDOW_MS + LAG_MS + s["p95_ms"],
            "newest_sample_age_at_result_p95_ms": LAG_MS + s["p95_ms"],
            "ready_relative_to_described_timestamp_p95_ms":
                s["p95_ms"] - LAG_MS,
            "definitions": "effective_delay = window + lag + compute "
                           "(age of the oldest EMG sample in the "
                           "window when the result is ready, compute "
                           "starting when the newest sample arrives). "
                           "The result describes the angle timestamped "
                           "lag_ms after the newest sample, so it is "
                           "ready (lag - compute) ms before that "
                           "timestamp when compute < lag; "
                           "ready_relative_to_described_timestamp is "
                           "negative in that case. Stride quantisation "
                           "(up to 50 ms waiting for the next window "
                           "end) is not included.",
        },
        "dead_channel_detection_included": dead_included,
        "dead_windows_observed": dead_windows if dead_included else None,
        "output_sanity": {
            "all_finite": bool(np.isfinite(outputs).all()),
            "min_deg": float(outputs.min()),
            "max_deg": float(outputs.max()),
            "mean_deg": float(outputs.mean()),
            "fraction_within_minus20_to_120_deg": float(
                ((outputs >= -20) & (outputs <= 120)).mean()),
            "first_window_angles_deg": [float(v) for v in outputs[0]],
            "note": "sanity only (finite, plausible range); no "
                    "accuracy measured or claimed",
        },
    }


def hardware_info():
    cpu_model = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    thread_env = {k: os.environ.get(k) for k in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
    blas = None
    try:
        import threadpoolctl
        blas = threadpoolctl.threadpool_info()
    except Exception:
        pass
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_model": cpu_model,
        "cpu_count_logical": os.cpu_count(),
        "cpu_affinity_count": (len(os.sched_getaffinity(0))
                               if hasattr(os, "sched_getaffinity")
                               else None),
        "load_average_at_start": (list(os.getloadavg())
                                  if hasattr(os, "getloadavg") else None),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "torch": "not installed on this VM; numpy forward only",
        "thread_env": thread_env,
        "threadpool_info": blas,
        "note": "shared VM CPU, not Revo's laptop (RTX 4050); absolute "
                "ms are machine-specific and subject to neighbour "
                "noise, ratios and deadline headroom are the portable "
                "part",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--windows", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--subject", type=int, default=DEV_SUBJECTS[0])
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results"
                                         / "e2e_latency.json"))
    args = ap.parse_args()
    if args.subject in TEST_SUBJECTS or args.subject not in DEV_SUBJECTS:
        raise SystemExit(f"subject {args.subject} is not a dev subject; "
                         "refusing (test subjects are never loaded)")
    t_start = time.perf_counter()
    hardware = hardware_info()
    check = self_check_gru_math()
    segments, data_source = get_segments(args.windows, args.subject,
                                         args.synthetic)
    assert all(seg.shape == (WINDOW_MS, 7) for seg in segments)

    ridge = {name: load_ridge(name) for name in ("ridge7", "ridge3")}
    gru = {name: [load_gru(ROOT / "models" / "final_gru"
                           / f"{name}_seed{seed}.npz")
                  for seed in range(3)]
           for name in ("gru7", "gru3_clean")}

    def ridge_pipeline(name):
        r = ridge[name]

        def fn(seg):
            # Whole-window + intermittent (sample-level) detection,
            # scoped to the model's sensors. Segment-local: a stream
            # implementation would carry run state across windows.
            dead, _reasons = detect_dead_segment(seg[:, r["channels"]])
            _sample_mask = dead_sample_mask(seg[:, r["channels"]])
            feats = ridge_feats(seg, r["channels"])
            y = (feats - r["mu"]) / r["sd"] @ r["W"] + r["y_mu"]
            return y, dead
        return fn

    def gru_pipeline(name, ensemble):
        chans = list(range(7)) if name == "gru7" else CH3
        weights = gru[name] if ensemble else gru[name][:1]

        def fn(seg):
            feats = gru_feats(seg, chans)
            if len(weights) == 1:
                return gru_forward(feats, weights[0]), None
            y = (gru_forward(feats, weights[0])
                 + gru_forward(feats, weights[1])
                 + gru_forward(feats, weights[2])) / np.float32(3.0)
            return y, None
        return fn

    pipelines = [
        ("ridge7", ridge_pipeline("ridge7"), True,
         "frozen ridge, 7ch, whole-window + intermittent sample-level "
         "dead detection on 200x7 included"),
        ("ridge3", ridge_pipeline("ridge3"), True,
         "frozen ridge, channels [2,3,6], whole-window + intermittent "
         "sample-level dead detection scoped to its 3 sensors"),
        ("gru7_seed0", gru_pipeline("gru7", False), False,
         "frozen final GRU 7ch seed 0, numpy forward, d_in=108"),
        ("gru7_ensemble3", gru_pipeline("gru7", True), False,
         "frozen prediction: mean of gru7 seeds 0/1/2, features "
         "extracted once, d_in=108"),
        ("gru3_clean_seed0", gru_pipeline("gru3_clean", False), False,
         "frozen final GRU clean 3ch [2,3,6] seed 0, numpy forward, "
         "d_in=30, channels sliced before filtering"),
        ("gru3_clean_ensemble3", gru_pipeline("gru3_clean", True), False,
         "frozen prediction: mean of gru3_clean seeds 0/1/2, "
         "features extracted once, d_in=30"),
    ]
    measured = run_interleaved(
        [(name, fn, True) for name, fn, _d, _desc in pipelines],
        segments, args.warmup)
    results = {}
    for name, fn, dead_included, desc in pipelines:
        times, outputs, dead_windows = measured[name]
        results[name] = {"description": desc,
                         **pipeline_report(times, outputs, dead_windows,
                                           dead_included)}
        s = results[name]["compute_ms"]
        print(f"{name:22s} mean {s['mean_ms']:7.3f}  p50 "
              f"{s['p50_ms']:7.3f}  p95 {s['p95_ms']:7.3f}  p99 "
              f"{s['p99_ms']:7.3f}  max {s['max_ms']:7.3f} ms  "
              f"miss {results[name]['deadline']['compute_miss_rate']:.3f}"
              f"  maxbacklog "
              f"{results[name]['backlog_simulation']['max_backlog_wait_ms']:.2f} ms",
              flush=True)

    # component costs on the same windows (decomposition, not pipelines)
    components = {}

    def component(fn):
        def wrapped(seg):
            fn(seg)
            return None, None
        return wrapped

    component_jobs = [
        ("dead_detection_200x7",
         component(lambda seg: detect_dead_segment(seg))),
        ("partial_dead_sample_mask_200x7",
         component(lambda seg: dead_sample_mask(seg))),
        ("partial_dead_sample_mask_200x3",
         component(lambda seg: dead_sample_mask(seg[:, CH3]))),
        ("ridge7_features_only",
         component(lambda seg: ridge_feats(seg, list(range(7))))),
        ("gru7_features_only",
         component(lambda seg: gru_feats(seg, list(range(7))))),
        ("gru3_clean_features_only",
         component(lambda seg: gru_feats(seg, CH3)))]
    measured_components = run_interleaved(
        [(name, fn, False) for name, fn in component_jobs],
        segments, args.warmup)
    for name, _fn in component_jobs:
        components[name] = stats_ms(measured_components[name][0])
        print(f"{name:22s} mean {components[name]['mean_ms']:7.3f}  "
              f"p50 {components[name]['p50_ms']:7.3f}  p95 "
              f"{components[name]['p95_ms']:7.3f} ms", flush=True)

    # laptop torch benchmark for context (different machine/weights)
    laptop_ref = None
    laptop_path = ROOT / "results" / "latency_results.json"
    if laptop_path.exists():
        try:
            laptop = json.loads(laptop_path.read_text())
            laptop_ref = {
                "source": "results/latency_results.json",
                "hardware": laptop.get("hardware"),
                "end_to_end": laptop.get("end_to_end"),
                "note": "Revo's laptop, torch, random-init GRU, single "
                        "synthetic segment repeated; NOT directly "
                        "comparable to the VM numpy frozen-weight "
                        "numbers above - shown so the two are never "
                        "quoted interchangeably",
            }
        except (OSError, json.JSONDecodeError):
            laptop_ref = None

    out = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "protocol": [
            "batch=1 streaming-style replay: one 200 ms window at a "
            "time, 50 ms stride (20 Hz), raw segment -> 8 primary "
            "joint angles, timed with time.perf_counter_ns around the "
            "full pipeline call",
            f"{args.windows} windows per pipeline after {args.warmup} "
            "warmup windows (warmup reuses the first windows of the "
            "sequence and is not timed); pipelines are interleaved "
            "in rotating blocks of 50 windows over the same window "
            "sequence, so shared-VM contention bursts are spread "
            "across pipelines rather than landing on one",
            "data: " + ("real recorded raw EMG, one dev subject "
                        f"({args.subject}), evenly spaced windows over "
                        "that subject's recordings"
                        if data_source["type"].startswith("real")
                        else "SYNTHETIC white-noise raw EMG (real "
                             "loading unavailable or --synthetic); "
                             "see data_source"),
            "frozen weights throughout: models/frozen_ridge7.npz, "
            "frozen_ridge3.npz (primary-8 slice), "
            "models/final_gru/gru7_seed{0,1,2}.npz and "
            "gru3_clean_seed{0,1,2}.npz; ensemble = unweighted 3-seed "
            "mean per results/final_gru_freeze.json, features "
            "extracted once per window",
            "numpy GRU forward (no torch on this VM): standardise, "
            "Linear(d_in,96), exact-erf GELU, 1-layer GRU(96,96) over "
            "8 timesteps with PyTorch gate order r/z/n, Linear(96,8) "
            "on last hidden state, de-standardise; dropout off",
            "GRU features copied from scripts/latency_benchmark.py "
            "gru_feats: naive per-window re-filtering (3 causal "
            "Butterworth bandpasses, sosfilt from zero state over the "
            "200 samples), 8x25 ms covariance/log-trace + log "
            "RMS/MAV/WL; 3ch sliced before filtering",
            "ridge pipelines include dead-channel detection cost: "
            "whole-window detect_dead_segment plus intermittent "
            "dead_sample_mask, scoped to the model's sensors "
            "(segment-local; a stream implementation would carry "
            "constant-run state across windows); GRU pipelines do "
            "not include it",
            "filter coefficients, covariance index arrays and "
            "transposed weights precomputed once at load, not timed; "
            "model/data load time excluded from per-window timing",
            "backlog simulation: windows arrive every 50 ms, single "
            "FIFO server, measured compute times replayed in sequence",
            "Python garbage collection left enabled during timing "
            "(deployment-realistic jitter, not a tuned benchmark)",
            "supplementary p10 / best-block-median estimators are "
            "reported alongside the full distribution because this "
            "shared VM's tail is dominated by CPU-quota and "
            "neighbour contention stalls, not pipeline cost; "
            "deadline-miss and backlog figures under contention are "
            "upper bounds for this VM, not intrinsic pipeline "
            "properties - rerun on a quiet machine for the tail",
        ],
        "caveats": [
            "NOT a real-time or hardware claim: no sensor acquisition, "
            "transport, OS scheduling, or rendering latency is "
            "included; this is offline compute timing only",
            "VM shared CPU with a numpy GRU forward, not Revo's laptop "
            "and not torch; absolute ms will differ elsewhere and "
            "p99/max include neighbour noise on the shared VM",
            "algorithmic latency dominates: 200 ms trailing window + "
            "100 ms lag; compute fitting the 50 ms stride does not "
            "make the prediction describe the present instant (see "
            "latency_budget_ms definitions per pipeline)",
            "naive per-window re-filtering from zero state is an upper "
            "bound on GRU feature cost and differs from training-time "
            "extraction (filter state carried over the recording); a "
            "streaming filter-state implementation would be cheaper "
            "and would change the features slightly",
            "dead-channel detection cost is included in the ridge "
            "pipelines but imputation is not timed; on clean windows "
            "imputation is a no-op copy, on dead windows it would add "
            "a small feature-level cost not measured here",
            "GRU pipelines include no dead-channel detection or "
            "handling; their robustness to a dead channel is a "
            "separate question from their latency",
            "one dev subject's recordings, one run; rotating-block "
            "interleaving mitigates but does not eliminate "
            "contention/cache/order effects on this shared VM",
            "output sanity checks finiteness and plausible angle "
            "range only; no accuracy is measured or claimed, and "
            "offline MAE (zero-phase-filtered ground truth upstream) "
            "does not demonstrate real-time MAE",
            "stride quantisation (waiting up to 50 ms for the next "
            "window end) and any downstream smoothing are excluded "
            "from the latency budget",
        ],
        "algorithmic_latency": {
            "window_ms": WINDOW_MS, "lag_ms": LAG_MS,
            "stride_ms": STRIDE_MS,
            "note": "prediction timestamped t uses EMG from "
                    "[t-300ms, t-100ms]; compute must fit the 50 ms "
                    "stride to sustain 20 Hz without backlog",
        },
        "hardware": {**hardware,
                     "load_average_at_end": (
                         list(os.getloadavg())
                         if hasattr(os, "getloadavg") else None)},
        "data_source": data_source,
        "n_windows_per_pipeline": args.windows,
        "warmup_windows_per_pipeline": args.warmup,
        "sanity_checks": {"gru_math_self_check": check},
        "pipelines": results,
        "components_ms": components,
        "laptop_torch_benchmark_reference": laptop_ref,
        "script_runtime_s": time.perf_counter() - t_start,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out}  runtime {out['script_runtime_s']:.1f}s  "
          f"data={data_source['type']}", flush=True)


if __name__ == "__main__":
    main()
