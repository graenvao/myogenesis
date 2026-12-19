"""Synchronised loader for KIN-MUS UJI (Zenodo 3469380, CC BY 4.0).

KIN_MUS_UJI.mat: EMG_KIN_v4, 1716 phase records (572 recordings x 3
phases), kinematics 18 angles @100 Hz + processed EMG envelope @100 Hz.
RAW_EMG.mat: RAW_EMG, 572 recordings, raw sEMG 7 ch @1000 Hz, timestamps
on the same recording clock (KIN phase times are a trimmed subset).

Primary decoding uses RAW EMG only: the processed envelope was normalised
per subject by the maximum over 7 MVCs AND all 26 ADLs (whole-session
scaling, includes any future test ADL) and smoothed non-causally, so it
cannot support a calibration-free / strict-generalisation claim.

Known gaps (logged, never zero-filled):
- Subject 21 / ADL 25: kinematics lost (phase-1 NaN placeholder, phases
  2-3 absent). Descriptor paper says subject 22; the .mat file shows
  subject 22 ADL 25 present plus NaN placeholders. File wins; discrepancy
  logged in docs/PROTOCOL.md. Raw EMG exists but has no labels -> excluded.
- WRIST_F cable artefact, extreme extension esp. ADL 7/11 (descriptor).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _iv(x):
    return int(np.asarray(x).ravel()[0])


@dataclass
class Recording:
    subject: int
    adl: int
    kin_time: np.ndarray      # (n,) seconds, 100 Hz, phases concatenated
    angles: np.ndarray        # (n, 18) degrees
    phases: np.ndarray        # (n,) 1/2/3
    raw_time: np.ndarray      # (m,) seconds, 1000 Hz
    raw_emg: np.ndarray       # (m, 7) raw sEMG (device units, ~V scale)


def load_recordings(data_dir=DATA_DIR, subjects=None):
    """Return (recordings, audit_log). Split by participant happens in the
    caller BEFORE windowing; this loader never mixes participants."""
    data_dir = Path(data_dir)
    kin = list(loadmat(data_dir / "KIN_MUS_UJI.mat",
                       squeeze_me=False, struct_as_record=False)["EMG_KIN_v4"].flat)
    raw = list(loadmat(data_dir / "RAW_EMG.mat",
                       squeeze_me=False, struct_as_record=False)["RAW_EMG"].flat)
    raw_by = {(_iv(e.Subject), _iv(e.ADL)): e for e in raw}
    log = []
    phases_by = {}
    for e in kin:
        s, a, p = _iv(e.Subject), _iv(e.ADL), _iv(e.Phase)
        t = np.asarray(e.time, dtype=float).ravel()
        k = np.asarray(e.Kinematic_data, dtype=float)
        if k.ndim != 2 or k.shape[1] != 18 or np.isnan(t).any() or np.isnan(k).any():
            log.append(f"excluded NaN/placeholder kin record subject={s} adl={a} phase={p}")
            continue
        phases_by.setdefault((s, a), []).append((p, t, k))
    recs = []
    for (s, a), parts in sorted(phases_by.items()):
        if subjects is not None and s not in subjects:
            continue
        parts.sort()
        t = np.concatenate([x[1] for x in parts])
        k = np.vstack([x[2] for x in parts])
        ph = np.concatenate([np.full(len(x[1]), x[0]) for x in parts])
        order = np.argsort(t, kind="stable")
        t, k, ph = t[order], k[order], ph[order]
        # drop exact duplicate timestamps at phase boundaries (keep first)
        keep = np.ones(len(t), bool)
        keep[1:] = np.diff(t) > 1e-9
        t, k, ph = t[keep], k[keep], ph[keep]
        e = raw_by.get((s, a))
        if e is None:
            log.append(f"excluded recording without raw EMG subject={s} adl={a}")
            continue
        rt = np.asarray(e.time, dtype=float).ravel()
        re = np.asarray(e.Raw_EMG, dtype=float)
        assert re.shape[1] == 7 and len(rt) == len(re)
        assert not np.isnan(re).any(), f"NaN raw EMG {s}/{a}"
        recs.append(Recording(s, a, t, k, ph, rt, re))
    # recordings present in raw but without usable kinematics
    for (s, a) in sorted(raw_by):
        if (s, a) not in phases_by and (subjects is None or s in subjects):
            log.append(f"excluded recording without kinematics subject={s} adl={a} "
                       "(raw EMG present, no angle labels)")
    return recs, log
