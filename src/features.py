"""Causal trailing-window EMG features from RAW sEMG (1000 Hz).

For a prediction time t (kinematics clock) and lag L, features use raw
samples in (t-L-200ms, t-L] only -- never future samples. Per channel:
RMS, mean absolute value (MAV), waveform length (WL, mean |diff|).
log10(x+eps) compresses the heavy amplitude tail; eps=1e-5 in device
units. All later normalisation is fit on training participants only.
"""
import numpy as np

EPS = 1e-5


def window_features(raw_emg, raw_time, pred_times, window_ms=200, lag_ms=0):
    """raw_emg (m,7), pred_times (n,) -> features (n,21), valid mask (n,).

    Sample index for time t: raw_time starts at 0.001 s with dt=0.001, so
    idx = round(t*1000)-1. Window = last `window_ms` samples ending at
    idx-lag. Predictions without a full trailing window are invalid
    (excluded, never zero-filled).
    """
    m, ch = raw_emg.shape
    w = int(window_ms)  # 1 sample per ms at 1000 Hz
    end = np.round(pred_times * 1000).astype(int) - 1 - int(lag_ms)
    start = end - w + 1
    valid = (start >= 0) & (end < m)
    end_c = np.clip(end, 0, m - 1)
    start_c = np.clip(start, 0, m - 1)

    def csum(x):
        return np.vstack([np.zeros((1, ch)), np.cumsum(x, axis=0)])

    cs_abs = csum(np.abs(raw_emg))
    cs_sq = csum(raw_emg ** 2)
    d = np.abs(np.diff(raw_emg, axis=0, prepend=raw_emg[:1]))
    cs_wl = csum(d)
    n = float(w)
    mav = (cs_abs[end_c + 1] - cs_abs[start_c]) / n
    rms = np.sqrt(np.maximum(cs_sq[end_c + 1] - cs_sq[start_c], 0) / n)
    wl = (cs_wl[end_c + 1] - cs_wl[start_c]) / n
    feats = np.log10(np.hstack([rms, mav, wl]) + EPS)
    return feats, valid


def build_dataset(recordings, lag_ms=0, stride_ms=50, window_ms=200):
    """Window one participant partition. Caller must split participants
    BEFORE calling this (asserted in pipeline). Returns dict of arrays:
    X (n,21), Y (n,18) degrees, subject/adl/phase/time per window,
    plus persistence target (angles 200 ms earlier, same recording)."""
    Xs, Ys, meta, persist = [], [], [], []
    step = max(1, int(stride_ms // 10))  # kin at 100 Hz
    for r in recordings:
        idx = np.arange(0, len(r.kin_time), step)
        t = r.kin_time[idx]
        X, valid = window_features(r.raw_emg, r.raw_time, t, window_ms, lag_ms)
        # persistence: angle at t-200ms within same recording (oracle ref)
        back = idx - 20
        pvalid = back >= 0
        keep = valid & pvalid
        if not keep.any():
            continue
        Xs.append(X[keep]); Ys.append(r.angles[idx[keep]])
        persist.append(r.angles[back[keep]])
        meta.append(np.column_stack([
            np.full(keep.sum(), r.subject), np.full(keep.sum(), r.adl),
            r.phases[idx[keep]], t[keep]]))
    return {
        "X": np.vstack(Xs), "Y": np.vstack(Ys),
        "persist": np.vstack(persist),
        "meta": np.vstack(meta),  # subject, adl, phase, time
    }
