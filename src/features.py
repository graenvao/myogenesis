"""Causal trailing-window EMG features from RAW sEMG (1000 Hz).

For a prediction time t (kinematics clock) and lag L, features use raw
samples in (t-L-200ms, t-L] only -- never future samples. Per channel:
RMS, mean absolute value (MAV), waveform length (WL, mean |diff|).
log10(x+eps) compresses the heavy amplitude tail; eps=1e-5 in device
units. All later normalisation is fit on training participants only.

Dead channels (opt-in, dead_channel=True): per-window detection
(flat / near-zero / nonfinite / saturated, src/dead_channel.py) plus
imputation of dead channels' features from the live channels' median
amplitude. Default off, and with the flag on but no dead channel the
features are bit-identical to the default path. See
docs/DEAD_CHANNEL.md for why this exists and its measured effect.
"""
import numpy as np

from dead_channel import (DEFAULT_CONFIG, detect_dead_windows,
                          impute_dead_features)

EPS = 1e-5


def window_features(raw_emg, raw_time, pred_times, window_ms=200, lag_ms=0,
                    dead_channel=False, dead_config=DEFAULT_CONFIG):
    """raw_emg (m,7), pred_times (n,) -> features (n,21), valid mask (n,).

    Sample index for time t: raw_time starts at 0.001 s with dt=0.001, so
    idx = round(t*1000)-1. Window = last `window_ms` samples ending at
    idx-lag. Predictions without a full trailing window are invalid
    (excluded, never zero-filled).

    dead_channel=False (default): exactly the original behaviour,
    returns (feats, valid).
    dead_channel=True: returns (feats, valid, dead_mask) with
    dead_mask (n, ch) bool flagging channels detected dead in each
    window; their features are imputed from live-channel median
    amplitudes (src/dead_channel.py). Nonfinite raw samples are
    sanitised to 0 before the cumulative sums so one NaN cannot poison
    later windows. Windows with every channel dead have nothing to
    impute from: features are set to the log floor and valid=False.
    dead_mask is all-False on originally-invalid windows (no full
    window, no meaningful detection). With no dead channel anywhere,
    feats/valid are bit-identical to the default path.
    """
    m, ch = raw_emg.shape
    w = int(window_ms)  # 1 sample per ms at 1000 Hz
    end = np.round(pred_times * 1000).astype(int) - 1 - int(lag_ms)
    start = end - w + 1
    valid = (start >= 0) & (end < m)
    end_c = np.clip(end, 0, m - 1)
    start_c = np.clip(start, 0, m - 1)

    if dead_channel:
        # Sanitise nonfinite samples before cumsum (a single NaN/Inf
        # would otherwise propagate into every subsequent window).
        # Finite samples are untouched, so clean data is bit-identical.
        raw = np.where(np.isfinite(raw_emg), raw_emg, 0.0)
    else:
        raw = raw_emg

    def csum(x):
        return np.vstack([np.zeros((1, ch)), np.cumsum(x, axis=0)])

    cs_abs = csum(np.abs(raw))
    cs_sq = csum(raw ** 2)
    d = np.abs(np.diff(raw, axis=0, prepend=raw[:1]))
    cs_wl = csum(d)
    n = float(w)
    mav = (cs_abs[end_c + 1] - cs_abs[start_c]) / n
    rms = np.sqrt(np.maximum(cs_sq[end_c + 1] - cs_sq[start_c], 0) / n)
    wl = (cs_wl[end_c + 1] - cs_wl[start_c]) / n
    feats = np.log10(np.hstack([rms, mav, wl]) + EPS)
    if not dead_channel:
        return feats, valid

    dead_mask, _reasons = detect_dead_windows(raw_emg, end_c, w, dead_config)
    dead_mask = dead_mask & valid[:, None]
    feats = impute_dead_features(feats, dead_mask, eps=EPS)
    # Nothing live to impute from -> not a usable prediction window.
    valid = valid & ~dead_mask.all(axis=1)
    return feats, valid, dead_mask


def build_dataset(recordings, lag_ms=0, stride_ms=50, window_ms=200,
                  dead_channel=False, dead_config=DEFAULT_CONFIG):
    """Window one participant partition. Caller must split participants
    BEFORE calling this (asserted in pipeline). Returns dict of arrays:
    X (n,21), Y (n,18) degrees, subject/adl/phase/time per window,
    plus persistence target (angles 200 ms earlier, same recording).

    dead_channel=True additionally returns "dead_mask" (n, ch) aligned
    with X and applies detection+imputation inside window_features
    (all-dead windows are excluded via the valid mask). Default off:
    the returned dict is exactly as before."""
    Xs, Ys, meta, persist, masks = [], [], [], [], []
    step = max(1, int(stride_ms // 10))  # kin at 100 Hz
    for r in recordings:
        idx = np.arange(0, len(r.kin_time), step)
        t = r.kin_time[idx]
        if dead_channel:
            X, valid, dead_mask = window_features(
                r.raw_emg, r.raw_time, t, window_ms, lag_ms,
                dead_channel=True, dead_config=dead_config)
        else:
            X, valid = window_features(r.raw_emg, r.raw_time, t,
                                       window_ms, lag_ms)
            dead_mask = None
        # persistence: angle at t-200ms within same recording (oracle ref)
        back = idx - 20
        pvalid = back >= 0
        keep = valid & pvalid
        if not keep.any():
            continue
        Xs.append(X[keep]); Ys.append(r.angles[idx[keep]])
        persist.append(r.angles[back[keep]])
        if dead_mask is not None:
            masks.append(dead_mask[keep])
        meta.append(np.column_stack([
            np.full(keep.sum(), r.subject), np.full(keep.sum(), r.adl),
            r.phases[idx[keep]], t[keep]]))
    out = {
        "X": np.vstack(Xs), "Y": np.vstack(Ys),
        "persist": np.vstack(persist),
        "meta": np.vstack(meta),  # subject, adl, phase, time
    }
    if dead_channel:
        out["dead_mask"] = np.vstack(masks)
    return out
