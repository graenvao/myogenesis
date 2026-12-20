"""Inference latency benchmark: ms per 200 ms window, CPU and GPU.

What is timed (batch=1 unless stated, the streaming case):
  model_only   precomputed features -> 8 primary joint angles
               (ridge7 21->8, ridge3 9->8, GRU7 8x108, GRU3 8x30;
               GRU architecture imported from
               train_v2_3ch_clean_loso.py, random-init weights --
               timing is weight-independent for dense/GRU ops)
  feature_only raw 200 ms x 7ch EMG segment -> features, naive
               re-computation from scratch each window:
               ridge log RMS/MAV/WL; GRU 3 causal Butterworth
               bandpasses (sosfilt over the 200 samples) + per-25 ms
               covariance/RMS/MAV/WL exactly as the extractors.
               A streaming implementation with filter state would be
               cheaper; this is an honest naive upper bound, and it
               also differs from training-time extraction, where the
               filter ran over the whole recording (state carried
               across windows). Filter coefficients are precomputed
               once (not timed), as any deployment would.
  end_to_end   raw segment -> angles (feature_only + model_only,
               timed as one pipeline; GPU variant includes the
               host->device copy of one window's features)
  throughput   batch 32 / 256 model_only, ms per window amortised

Also reported: algorithmic latency of the protocol itself (200 ms
trailing window + 100 ms lag = prediction describes the hand 100 ms
ago, using data up to 300 ms old; 50 ms stride = 20 Hz budget), so
compute latency is never quoted without it. No real-time hardware
claim: this is offline compute timing on one laptop.

Run on the laptop (GPU required for GPU rows; CPU rows always run):
  python scripts/latency_benchmark.py
Saves results/latency_results.json.
"""
import importlib.util
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

ROOT = Path(__file__).resolve().parent.parent
CH3 = [2, 3, 6]
BANDS = [(20, 60), (60, 150), (150, 450)]
SOS = [butter(4, [lo, hi], btype="bandpass", fs=1000, output="sos")
       for lo, hi in BANDS]
REPS, WARMUP = 300, 50


def load_clean_module():
    spec = importlib.util.spec_from_file_location(
        "train_v2_3ch_clean_loso",
        ROOT / "scripts" / "train_v2_3ch_clean_loso.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------- feature extraction from one raw 200 ms segment ----------
def ridge_feats(raw, channels):
    seg = raw[:, channels]
    rms = np.sqrt(np.mean(seg ** 2, 0))
    mav = np.mean(np.abs(seg), 0)
    wl = np.mean(np.abs(np.diff(seg, axis=0)), 0)
    return np.log10(np.concatenate([rms, mav, wl]) + 1e-5)


def gru_feats(raw, channels):
    seg_all = raw[:, channels]  # sliced before filtering (clean 3ch)
    bands = [sosfilt(sos, seg_all, axis=0) for sos in SOS]
    iu = np.triu_indices(len(channels))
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


def timeit(fn, reps=REPS, warmup=WARMUP):
    for _ in range(warmup):
        fn()
    ts = np.empty(reps)
    for i in range(reps):
        t0 = time.perf_counter()
        fn()
        ts[i] = (time.perf_counter() - t0) * 1000.0
    return {"mean_ms": float(ts.mean()), "p50_ms": float(np.median(ts)),
            "p95_ms": float(np.percentile(ts, 95)),
            "min_ms": float(ts.min()), "reps": reps}


def main():
    import torch
    M = load_clean_module()
    rng = np.random.default_rng(20261220)
    raw = (rng.standard_normal((200, 7)) * 1e-4).astype(np.float64)
    # frozen ridge weights (primary 8 outputs of the 18-output model)
    primary = [5, 6, 7, 8, 10, 11, 14, 15]
    ridge = {}
    for name, chans in [("ridge7", list(range(7))), ("ridge3", CH3)]:
        d = np.load(ROOT / "models" /
                    f"frozen_{'ridge7' if name == 'ridge7' else 'ridge3'}"
                    ".npz")
        ridge[name] = {"chans": chans, "mu": d["mu"], "sd": d["sd"],
                       "W": d["W"][:, primary], "y_mu": d["y_mu"][primary]}

    def ridge_predict(name, feats):
        r = ridge[name]
        return (feats - r["mu"]) / r["sd"] @ r["W"] + r["y_mu"]

    models = {}
    for name, d_in in [("gru7", 108), ("gru3_clean", 30)]:
        torch.manual_seed(0)
        m = M.Model(d_in)
        m.eval()
        models[name] = m
    feat = {"ridge7": ridge_feats(raw, list(range(7))),
            "ridge3": ridge_feats(raw, CH3),
            "gru7": gru_feats(raw, list(range(7))),
            "gru3_clean": gru_feats(raw, CH3)}
    assert feat["gru7"].shape == (8, 108) and feat["gru3_clean"].shape \
        == (8, 30)

    out = {
        "protocol": "batch=1 streaming timing per 200 ms window "
                    "(50 ms stride); naive feature recomputation; "
                    "see module docstring",
        "algorithmic_latency": {
            "window_ms": 200, "lag_ms": 100, "stride_ms": 50,
            "note": "prediction at time t uses EMG from "
                    "[t-300ms, t-100ms]; compute must fit the 50 ms "
                    "stride to sustain 20 Hz, and total effective "
                    "delay is ~100 ms + compute even if compute is "
                    "instant. Ground truth was zero-phase filtered "
                    "upstream, so offline MAE bounds real-time MAE.",
        },
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count_logical": os.cpu_count(),
            "torch_version": torch.__version__,
            "torch_cpu_threads": torch.get_num_threads(),
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu": (torch.cuda.get_device_name(0)
                    if torch.cuda.is_available() else None),
        },
        "reps": REPS, "warmup": WARMUP,
        "feature_only_cpu": {}, "model_only": {}, "end_to_end": {},
        "throughput_model_only": {},
    }

    # feature extraction (CPU)
    out["feature_only_cpu"]["ridge7"] = timeit(
        lambda: ridge_feats(raw, list(range(7))))
    out["feature_only_cpu"]["ridge3"] = timeit(
        lambda: ridge_feats(raw, CH3))
    out["feature_only_cpu"]["gru7"] = timeit(
        lambda: gru_feats(raw, list(range(7))))
    out["feature_only_cpu"]["gru3_clean"] = timeit(
        lambda: gru_feats(raw, CH3))

    # model only, CPU batch=1
    with torch.no_grad():
        for name in ("ridge7", "ridge3"):
            f = feat[name]
            out["model_only"][f"{name}_cpu"] = timeit(
                lambda f=f, name=name: ridge_predict(name, f))
        for name, m in models.items():
            x = torch.tensor(feat[name][None])
            out["model_only"][f"{name}_cpu"] = timeit(lambda x=x, m=m: m(x))
        # end to end CPU
        out["end_to_end"]["ridge7_cpu"] = timeit(
            lambda: ridge_predict("ridge7", ridge_feats(raw, range(7))))
        out["end_to_end"]["ridge3_cpu"] = timeit(
            lambda: ridge_predict("ridge3", ridge_feats(raw, CH3)))
        for name, m in models.items():
            chans = list(range(7)) if name == "gru7" else CH3
            out["end_to_end"][f"{name}_cpu"] = timeit(
                lambda m=m, chans=chans:
                m(torch.tensor(gru_feats(raw, chans)[None])))

        # GPU model-only + end-to-end (sync per call: true latency)
        if torch.cuda.is_available():
            for name, m in models.items():
                mg = m.cuda()
                xg = torch.tensor(feat[name][None]).cuda()
                torch.cuda.synchronize()

                def gpu_call(mg=mg, xg=xg):
                    mg(xg)
                    torch.cuda.synchronize()
                out["model_only"][f"{name}_gpu"] = timeit(gpu_call)
                chans = list(range(7)) if name == "gru7" else CH3

                def e2e_gpu(mg=mg, chans=chans):
                    f = gru_feats(raw, chans)
                    mg(torch.tensor(f[None]).cuda())
                    torch.cuda.synchronize()
                out["end_to_end"][f"{name}_gpu"] = timeit(e2e_gpu)
                m.cpu()

        # throughput batches (amortised ms/window)
        for batch in (32, 256):
            for name, m in models.items():
                x = torch.tensor(np.repeat(feat[name][None], batch, 0))
                r = timeit(lambda x=x, m=m: m(x), reps=100, warmup=20)
                out["throughput_model_only"][f"{name}_cpu_batch{batch}"] \
                    = {**r, "ms_per_window": r["mean_ms"] / batch}
                if torch.cuda.is_available():
                    mg = m.cuda()
                    xg = x.cuda()
                    torch.cuda.synchronize()

                    def gpu_batch(mg=mg, xg=xg):
                        mg(xg)
                        torch.cuda.synchronize()
                    r = timeit(gpu_batch, reps=100, warmup=20)
                    out["throughput_model_only"][
                        f"{name}_gpu_batch{batch}"] = \
                        {**r, "ms_per_window": r["mean_ms"] / batch}
                    m.cpu()
            for name in ("ridge7", "ridge3"):
                F = np.repeat(feat[name][None], batch, 0)
                r = timeit(lambda F=F, name=name: ridge_predict(name, F),
                           reps=100, warmup=20)
                out["throughput_model_only"][f"{name}_cpu_batch{batch}"] \
                    = {**r, "ms_per_window": r["mean_ms"] / batch}

    # parameter counts
    out["parameters"] = {
        name: int(sum(p.numel() for p in m.parameters()))
        for name, m in models.items()}
    out["parameters"]["ridge7"] = int(ridge["ridge7"]["W"].size)
    out["parameters"]["ridge3"] = int(ridge["ridge3"]["W"].size)
    out["limits"] = [
        "one laptop, one run; absolute ms will differ on other "
        "hardware, ratios are the portable part",
        "naive per-window re-filtering; streaming filter state "
        "would cut GRU feature cost",
        "GRU weights random-init (timing only); ridge uses frozen "
        "dev-trained weights, primary-8 output slice",
        "no sensor/acquisition, OS scheduling, or rendering latency "
        "included; not a real-time system demonstration",
    ]
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "latency_results.json", "w") as f:
        json.dump(out, f, indent=2)
    for section in ("feature_only_cpu", "model_only", "end_to_end"):
        for k, v in out[section].items():
            print(section, k, "mean", round(v["mean_ms"], 3),
                  "p50", round(v["p50_ms"], 3),
                  "p95", round(v["p95_ms"], 3), "ms", flush=True)
    print("gpu", out["hardware"]["gpu"], flush=True)


if __name__ == "__main__":
    main()
