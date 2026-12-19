"""V2 features: causal multi-band covariance sequences from RAW EMG, dev only.

Per prediction window (trailing 200 ms, lag 100 ms, stride 50 ms, matching v1):
8 subwindows of 25 ms. Per subwindow, per band (20-60, 60-150, 150-450 Hz,
causal Butterworth sosfilt): channel covariance -> trace-normalised upper
triangle + log trace (Riemannian-inspired; not full tangent-space mapping).
Plus per-subwindow log RMS/MAV/WL. Test participants never loaded.

WARNING: covariance normalisation uses the full 7-channel trace, so these
features are valid for the 7ch model only. Subsetting columns for a 3ch
model leaks the other channels (withdrawn 2026-12-19/20); a 3ch rerun needs
features recomputed from the 3-channel submatrix only.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DEV_SUBJECTS, TEST_SUBJECTS, PRIMARY_COLS
from src.loader import load_recordings

BANDS = [(20, 60), (60, 150), (150, 450)]
LAG, WIN, SUB = 100, 200, 25
NSUB = WIN // SUB

def band_signals(raw):
    out = []
    for lo, hi in BANDS:
        sos = butter(4, [lo, hi], btype="bandpass", fs=1000, output="sos")
        out.append(sosfilt(sos, raw, axis=0))  # causal
    return out  # list of (m,7)

def cov_feats(seg):  # seg (25,7) -> per band handled outside
    c = np.cov(seg.T)  # 7x7
    tr = np.trace(c) + 1e-12
    iu = np.triu_indices(7)
    return np.concatenate([c[iu] / tr, [np.log10(tr + 1e-12)]])

def main():
    assert not set(DEV_SUBJECTS) & set(TEST_SUBJECTS)
    recs, log = load_recordings(subjects=DEV_SUBJECTS)
    assert all(r.subject in DEV_SUBJECTS for r in recs)
    Xs, Ys, meta = [], [], []
    for r in recs:
        bands = band_signals(r.raw_emg)
        idx = np.arange(0, len(r.kin_time), 5)
        t = r.kin_time[idx]
        end = np.round(t * 1000).astype(int) - 1 - LAG
        start = end - WIN + 1
        valid = (start >= 0) & (end < len(r.raw_emg)) & (idx - 20 >= 0)
        for j in np.where(valid)[0]:
            s0 = start[j]
            seq = []
            for k in range(NSUB):
                a, b = s0 + k * SUB, s0 + (k + 1) * SUB
                feats = [cov_feats(bd[a:b]) for bd in bands]
                seg = r.raw_emg[a:b]
                rms = np.sqrt(np.mean(seg**2, 0)); mav = np.mean(np.abs(seg), 0)
                wl = np.mean(np.abs(np.diff(seg, axis=0)), 0)
                feats.append(np.log10(np.concatenate([rms, mav, wl]) + 1e-5))
                seq.append(np.concatenate(feats))
            Xs.append(np.stack(seq)); Ys.append(r.angles[idx[j], PRIMARY_COLS])
            meta.append([r.subject, r.adl, r.phases[idx[j]], t[j]])
    X = np.stack(Xs).astype(np.float32); Y = np.stack(Ys).astype(np.float32)
    meta = np.array(meta, dtype=np.float64)
    print("X", X.shape, "Y", Y.shape, "subjects", sorted(set(meta[:,0].astype(int))))
    assert not set(meta[:,0].astype(int)) & set(TEST_SUBJECTS)
    np.savez_compressed(Path(__file__).parent.parent / "data" / "v2_dev_features.npz",
                        X=X, Y=Y, meta=meta)
if __name__ == "__main__":
    main()
