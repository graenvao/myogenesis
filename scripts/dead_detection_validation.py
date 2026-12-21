#!/usr/bin/env python3
"""Automatic dead-channel detection validation, end to end, dev only.

Round-10 blocker: the dead-channel robustness numbers used the KNOWN
simulated mask; automatic detection was only unit-tested on synthetic
segments. This validates the shipped detector on real dev recordings
with simulated whole-session failures injected into the RAW signal,
and measures downstream MAE with the automatically detected mask
(never the known one) vs known-mask imputation vs no imputation.

Protocol
--------
- Dev participants only (17), raw recordings loaded via src/loader;
  test participants asserted absent, never loaded.
- Failure modes injected into one raw channel for the whole session:
  zero (amplitude 0), flat_offset (pinned 0.02), nan (all NaN),
  saturated (pinned at rail 1.0). Every channel 0-6 x every mode.
- Features via build_dataset(lag_ms=100, dead_channel=True,
  sensor_channels=<model set>): detection AND imputation see only
  the model's sensors (ridge7: all 7; ridge3: [2, 3, 6] only, so a
  dead non-sensor channel is invisible by construction).
- Detection metrics per window vs the injected truth: true-positive
  rate on the dead channel, false-positive rate on live sensor
  channels; plus clean-recording false positives (no injection).
- Downstream: LOSO ridge alpha=100 trained on cached clean dev
  features (data/v1_dev_ridge_features.npz, window alignment asserted
  per participant), held participant scored under: clean, dead raw
  (no handling), dead + automatic detection/imputation, dead +
  known-mask sensor-scoped imputation. Participant-macro primary MAE.
- Caveat that must travel: failures are simulated on clean recorded
  signal. Real dead electrodes can drift, crackle, or pick up mains
  hum; none of that is in this dataset, so this validates the
  detector against the failure modes it was designed for, not
  against field failures. Thresholds were chosen against dev clean
  margins (docs/DEAD_CHANNEL.md), so clean false-positive rates here
  are in-sample for the thresholds.

Output: results/dead_detection_validation.json. No commit.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from config import DEV_SUBJECTS, PRIMARY_COLS, TEST_SUBJECTS  # noqa: E402
from dead_channel import impute_dead_features_subset  # noqa: E402
from decoder import RidgeDecoder  # noqa: E402
from features import build_dataset  # noqa: E402
from loader import load_recordings  # noqa: E402

ALPHA = 100.0
LAG_MS = 100
CHANNEL_SETS = {"ridge7": list(range(7)), "ridge3": [2, 3, 6]}
MODES = ("zero", "flat_offset", "nan", "saturated")


def corrupt(recs, channel, mode):
    out = []
    for r in recs:
        raw = r.raw_emg.copy()
        if mode == "zero":
            raw[:, channel] = 0.0
        elif mode == "flat_offset":
            raw[:, channel] = 0.02
        elif mode == "nan":
            raw[:, channel] = np.nan
        elif mode == "saturated":
            raw[:, channel] = 1.0
        else:
            raise ValueError(mode)
        out.append(replace(r, raw_emg=raw))
    return out


def main():
    recs, _log = load_recordings(subjects=DEV_SUBJECTS)
    subjects = sorted({r.subject for r in recs})
    assert subjects == DEV_SUBJECTS, subjects
    assert not set(subjects) & set(TEST_SUBJECTS), "TEST LEAK"
    by_subject = {s: [r for r in recs if r.subject == s] for s in subjects}

    cache = np.load(ROOT / "data" / "v1_dev_ridge_features.npz")
    Xc, Yc, meta = cache["X"].astype(float), cache["Y"].astype(float), cache["meta"]
    subj_c = meta[:, 0].astype(int)
    assert sorted(set(subj_c.tolist())) == DEV_SUBJECTS

    # Detection tallies: [model][mode] -> tp, fn, fp, tn over windows.
    det = {m: {mode: dict(tp=0, fn=0, fp=0, tn=0) for mode in MODES}
           for m in CHANNEL_SETS}
    clean_fp = {m: dict(fp=0, tn=0) for m in CHANNEL_SETS}
    # per_part[model][condition][subject] = MAE
    conds = (["clean"] + [f"{mode}_ch{c}_{arm}" for mode in MODES
                          for c in range(7)
                          for arm in ("raw", "auto", "known")])
    per_part = {m: {k: {} for k in conds} for m in CHANNEL_SETS}
    n_windows = {}

    for s in subjects:
        rec_s = by_subject[s]
        tr = subj_c != s
        models = {m: RidgeDecoder(ALPHA, channels=tuple(ch)).fit(Xc[tr], Yc[tr])
                  for m, ch in CHANNEL_SETS.items()}

        def score(model_name, X, Y):
            return float(np.abs(models[model_name].predict(X) - Y).mean())

        for m, chans in CHANNEL_SETS.items():
            clean = build_dataset(rec_s, lag_ms=LAG_MS, dead_channel=True,
                                  sensor_channels=chans)
            Y = clean["Y"][:, PRIMARY_COLS]
            # Alignment with the cached clean features the LOSO models
            # were trained on (same windows, same order).
            te = subj_c == s
            assert clean["X"].shape[0] == te.sum(), (s, clean["X"].shape, te.sum())
            assert np.allclose(Y, Yc[te]), f"window misalignment subject {s}"
            n_windows[str(s)] = int(len(Y))
            mask = clean["dead_mask"][:, chans]
            clean_fp[m]["fp"] += int(mask.sum())
            clean_fp[m]["tn"] += int((~mask).sum())
            per_part[m]["clean"][str(s)] = score(m, clean["X"], Y)

            for mode in MODES:
                for c in range(7):
                    bad = corrupt(rec_s, c, mode)
                    auto = build_dataset(bad, lag_ms=LAG_MS,
                                         dead_channel=True,
                                         sensor_channels=chans)
                    assert np.allclose(auto["Y"][:, PRIMARY_COLS], Y)
                    amask = auto["dead_mask"]
                    if c in chans:
                        hit = amask[:, c]
                        det[m][mode]["tp"] += int(hit.sum())
                        det[m][mode]["fn"] += int((~hit).sum())
                        live = [x for x in chans if x != c]
                        det[m][mode]["fp"] += int(amask[:, live].sum())
                        det[m][mode]["tn"] += int((~amask[:, live]).sum())
                    else:
                        # Non-sensor channel: detector must not see it.
                        assert not amask[:, c].any()
                        det[m][mode]["fp"] += int(amask[:, chans].sum())
                        det[m][mode]["tn"] += int((~amask[:, chans]).sum())
                    per_part[m][f"{mode}_ch{c}_auto"][str(s)] = score(
                        m, auto["X"], Y)
                    raw = build_dataset(bad, lag_ms=LAG_MS,
                                        dead_channel=False)
                    # NaN mode: raw features are NaN by construction;
                    # score the sanitised-zero equivalent (what an
                    # unhandled pipeline that zeroes NaNs would feed).
                    X_raw = np.where(np.isfinite(raw["X"]), raw["X"],
                                     np.log10(1e-5))
                    per_part[m][f"{mode}_ch{c}_raw"][str(s)] = score(
                        m, X_raw, Y)
                    kmask = np.zeros((len(Y), 7), dtype=bool)
                    kmask[:, c] = True
                    X_known = impute_dead_features_subset(
                        X_raw, kmask, chans)
                    per_part[m][f"{mode}_ch{c}_known"][str(s)] = score(
                        m, X_known, Y)
        print(f"subject {s} done ({n_windows[str(s)]} windows)")

    def macro(m, cond):
        return float(np.mean([per_part[m][cond][str(s)] for s in subjects]))

    out_models = {}
    for m, chans in CHANNEL_SETS.items():
        clean_mae = macro(m, "clean")
        entry = {"channels_0based": chans, "clean_macro_mae_deg": clean_mae,
                 "clean_false_positive_rate": (
                     clean_fp[m]["fp"] / max(clean_fp[m]["fp"] + clean_fp[m]["tn"], 1)),
                 "clean_fp_windows": clean_fp[m]["fp"],
                 "detection": {}, "conditions": {}}
        for mode in MODES:
            d = det[m][mode]
            entry["detection"][mode] = {
                **d,
                "true_positive_rate_dead_channel": d["tp"] / max(d["tp"] + d["fn"], 1),
                "false_positive_rate_live_sensors": d["fp"] / max(d["fp"] + d["tn"], 1),
            }
            for arm in ("raw", "auto", "known"):
                used = [macro(m, f"{mode}_ch{c}_{arm}") for c in chans]
                entry["conditions"][f"{mode}_{arm}"] = {
                    "macro_mae_mean_over_used_channels_deg": float(np.mean(used)),
                    "delta_vs_clean_deg": float(np.mean(used) - clean_mae),
                    "worst_used_channel_macro_mae_deg": float(np.max(used)),
                    "per_used_channel_macro_mae_deg": {
                        str(c): macro(m, f"{mode}_ch{c}_{arm}") for c in chans},
                }
        out_models[m] = entry
        print(f"\n{m} clean {clean_mae:.3f}  clean FP rate "
              f"{entry['clean_false_positive_rate']:.5f} "
              f"({clean_fp[m]['fp']} windows)")
        for mode in MODES:
            dd = entry["detection"][mode]
            print(f"  {mode}: TPR {dd['true_positive_rate_dead_channel']:.4f} "
                  f"FPR {dd['false_positive_rate_live_sensors']:.5f} | "
                  + "  ".join(
                      f"{arm} {entry['conditions'][f'{mode}_{arm}']['macro_mae_mean_over_used_channels_deg']:.3f} "
                      f"({entry['conditions'][f'{mode}_{arm}']['delta_vs_clean_deg']:+.3f})"
                      for arm in ("raw", "auto", "known")))

    out = {
        "protocol": (
            "Automatic dead-channel detection validation, dev only "
            "(17 participants, raw recordings). Whole-session failure "
            "injected into one raw channel (zero/flat_offset 0.02/"
            "NaN/saturated rail 1.0), every channel x mode. Detection "
            "and imputation scoped to the model's sensor set "
            "(ridge3 sees [2,3,6] only). LOSO ridge alpha=100 trained "
            "on cached clean dev features, window alignment asserted. "
            "Arms: raw (no handling; NaN features scored as log "
            "floor), auto (shipped detector mask), known (oracle "
            "mask, sensor-scoped imputation). Participant-macro "
            f"primary MAE. Test participants {TEST_SUBJECTS} never "
            "loaded (asserted)."),
        "participants": subjects,
        "test_participants_not_loaded": TEST_SUBJECTS,
        "n_windows_per_participant": n_windows,
        "modes": list(MODES),
        "caveats": [
            "Failures simulated on clean recorded signal; real dead "
            "electrodes can drift/crackle/hum and are not represented.",
            "Detection thresholds were chosen against dev clean "
            "margins, so clean false-positive rates are in-sample "
            "for the thresholds.",
            "One dead channel, whole session, clean training, no "
            "recalibration. Dev-only; no held-out test claim.",
        ],
        "models": out_models,
        "per_participant_mae_deg": per_part,
    }
    path = ROOT / "results" / "dead_detection_validation.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
