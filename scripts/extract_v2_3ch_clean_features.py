"""V2 CLEAN 3-channel features: causal multi-band covariance sequences
recomputed from channels 3+4+7 (1-based; 0-based [2,3,6]) ONLY.

This replaces the withdrawn 3ch result (15.79 deg), whose features were
column-subset from the 7-channel extraction: covariance entries were
normalised by the 7-channel trace and the log-trace feature was the
7-channel trace, leaking the other 4 channels.

Clean protocol, identical to extract_v2_features.py except channel count:
the raw EMG is sliced to the 3 selected channels BEFORE any filtering or
feature computation, so no quantity in this file can depend on channels
1,2,5,6 (1-based). Per prediction window (trailing 200 ms, lag 100 ms,
stride 50 ms): 8 subwindows of 25 ms. Per subwindow, per band
(20-60, 60-150, 150-450 Hz, causal Butterworth sosfilt): 3x3 channel
covariance -> upper triangle (6 entries) normalised by the 3-channel
trace + log10 of the 3-channel trace. Plus per-subwindow log RMS/MAV/WL
of the 3 selected channels. Feature width per subwindow:
3 bands x (6 + 1) + 3 x 3 = 30, same width as the withdrawn subset, so
model capacity/budget in train_v2_3ch_clean_loso.py matches v2 exactly.
Test participants are never loaded (asserted).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DEV_SUBJECTS, TEST_SUBJECTS, PRIMARY_COLS
from src.loader import load_recordings

CH3 = [2, 3, 6]  # 0-based; channels 3+4+7 in 1-based numbering
BANDS = [(20, 60), (60, 150), (150, 450)]
LAG, WIN, SUB = 100, 200, 25
NSUB = WIN // SUB
N_FEATURES = 3 * (6 + 1) + 3 * 3  # 30


def band_signals_3ch(raw3):
    """raw3: (m, 3) already-sliced EMG -> list of 3 bandpassed (m, 3)."""
    assert raw3.ndim == 2 and raw3.shape[1] == 3
    out = []
    for lo, hi in BANDS:
        sos = butter(4, [lo, hi], btype="bandpass", fs=1000, output="sos")
        out.append(sosfilt(sos, raw3, axis=0))  # causal, per-channel
    return out


def cov_feats_3ch(seg):
    """seg: (25, 3) -> 7 features: 3x3 covariance upper triangle
    normalised by the 3-channel trace, plus log10(3-channel trace).
    Matches np.cov(seg.T) (ddof=1) semantics of the 7ch extractor."""
    assert seg.ndim == 2 and seg.shape[1] == 3
    c = np.cov(seg.T)  # 3x3
    tr = np.trace(c) + 1e-12
    iu = np.triu_indices(3)
    return np.concatenate([c[iu] / tr, [np.log10(tr + 1e-12)]])


def _cov_feats_batch(segs):
    """segs: (..., 25, 3) -> (..., 7), vectorised cov_feats_3ch."""
    n = segs.shape[-2]
    centred = segs - segs.mean(axis=-2, keepdims=True)
    cov = np.einsum("...ti,...tj->...ij", centred, centred) / (n - 1)
    tr = np.trace(cov, axis1=-2, axis2=-1) + 1e-12  # (...,)
    iu = np.triu_indices(3)
    upper = cov[..., iu[0], iu[1]] / tr[..., None]
    return np.concatenate([upper, np.log10(tr + 1e-12)[..., None]], axis=-1)


def recording_features(raw_emg, kin_time):
    """raw_emg: (m, 7) full raw EMG. Sliced to CH3 before anything else.
    Returns (X, valid_idx) with X (n_valid, 8, 30) float64 and the indices
    into the stride-5 kin samples that are valid, mirroring
    extract_v2_features.py windowing exactly."""
    raw3 = raw_emg[:, CH3]  # <-- only these 3 channels exist past here
    bands = band_signals_3ch(raw3)
    idx = np.arange(0, len(kin_time), 5)
    t = kin_time[idx]
    end = np.round(t * 1000).astype(int) - 1 - LAG
    start = end - WIN + 1
    valid = (start >= 0) & (end < len(raw3)) & (idx - 20 >= 0)
    j = np.where(valid)[0]
    # subwindow segment starts: (n_valid, NSUB)
    seg_start = start[j][:, None] + np.arange(NSUB)[None, :] * SUB
    # gather (n_valid, NSUB, SUB, 3) segments for a (m, 3) signal
    gather_idx = seg_start[:, :, None] + np.arange(SUB)[None, None, :]

    def segments(sig):
        return sig[gather_idx]  # (n, NSUB, SUB, 3)

    feats = [_cov_feats_batch(segments(bd)) for bd in bands]  # each (n,8,7)
    seg = segments(raw3)  # (n, 8, 25, 3)
    rms = np.sqrt(np.mean(seg**2, axis=2))
    mav = np.mean(np.abs(seg), axis=2)
    wl = np.mean(np.abs(np.diff(seg, axis=2)), axis=2)
    td = np.log10(np.concatenate([rms, mav, wl], axis=-1) + 1e-5)  # (n,8,9)
    feats.append(td)
    X = np.concatenate(feats, axis=-1)
    assert X.shape == (len(j), NSUB, N_FEATURES), X.shape
    return X, idx[j], t[j]


def main():
    assert not set(DEV_SUBJECTS) & set(TEST_SUBJECTS)
    recs, log = load_recordings(subjects=DEV_SUBJECTS)
    assert all(r.subject in DEV_SUBJECTS for r in recs)
    Xs, Ys, meta = [], [], []
    for r in recs:
        X, kin_idx, t = recording_features(r.raw_emg, r.kin_time)
        Xs.append(X)
        Ys.append(r.angles[kin_idx][:, PRIMARY_COLS])
        meta.append(np.column_stack([
            np.full(len(t), r.subject), np.full(len(t), r.adl),
            r.phases[kin_idx], t]))
    X = np.concatenate(Xs).astype(np.float32)
    Y = np.concatenate(Ys).astype(np.float32)
    meta = np.concatenate(meta).astype(np.float64)
    print("X", X.shape, "Y", Y.shape,
          "subjects", sorted(set(meta[:, 0].astype(int))))
    assert X.shape[1:] == (NSUB, N_FEATURES)
    assert not set(meta[:, 0].astype(int)) & set(TEST_SUBJECTS)
    assert np.isfinite(X).all() and np.isfinite(Y).all()
    out = Path(__file__).parent.parent / "data" / "v2_3ch_clean_dev_features.npz"
    np.savez_compressed(out, X=X, Y=Y, meta=meta)
    print("saved", out)


if __name__ == "__main__":
    main()
