#!/usr/bin/env python3
"""Intermittent-dropout (50-150 ms) detection + handling, dev only.

Round-11 blocker: automatic dead-channel detection was validated only
for whole-session failures; a 50-150 ms dropout inside a 200 ms
window is invisible to whole-window statistics. This injects
periodic bursts into one raw channel of real dev recordings and
compares three arms end to end through the shipped feature path:

- raw:    no handling (dead_channel=False; NaN features scored as
          the log floor, as in round 10);
- legacy: round-9/10 whole-window detection + imputation
          (dead_partial=False);
- new:    sample-level masking + live-sample features, imputation
          only when >75% of the window is dead (dead_partial=True).

Protocol
--------
- Dev participants only (17); test participants asserted absent,
  never loaded. LOSO ridge alpha=100 trained on cached clean dev
  features (window alignment asserted); ridge7 and ridge3 ([2,3,6],
  sensor-scoped detection/imputation).
- Bursts: duration 50/100/150 ms, period 1000 ms (5/10/15% duty),
  deterministic odd phase per recording (offset 373 + 137*adl mod
  500 ms) so bursts do not align with the 50 ms window stride or
  the 25 ms detector blocks. One channel at a time, channels
  [2, 3, 6] (the load-bearing 3-sensor set; ridge7 aggregates are
  over these three channels, not all seven -- stated, not hidden).
- Modes: zero, flat_offset (0.02), nan, saturated (pinned 1.0),
  attenuated (x0.01 gain, near-zero noise -- the partial-contact
  case with no exact signature).
- Metrics: participant-macro primary MAE overall and on
  burst-affected windows only (windows whose 200 ms trailing window
  overlaps a burst, computed from burst timing and window times --
  not from raw-feature differences, because unhandled NaN bursts
  poison every later window's cumulative sums, which would make
  "affected" mean "everything after the first burst"); window-level
  detection
  recall on affected windows (legacy dead_mask vs new
  partial_dead_mask); sample-level precision/recall of
  dead_sample_mask for channel 2 (both sensor scopes); clean
  false-positive rates (partial windows + sample mask).
- Caveats that must travel: failures simulated on clean recorded
  signal (drift/crackle/hum not represented); thresholds chosen
  against dev clean margins, so clean FP rates are in-sample;
  periodic bursts at fixed duty cycle, one channel, clean training,
  no recalibration; dev-only, no held-out test claim.

Output: results/intermittent_dropout_validation.json. No commit.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from config import DEV_SUBJECTS, PRIMARY_COLS, TEST_SUBJECTS  # noqa: E402
from dead_channel import dead_sample_mask  # noqa: E402
from decoder import RidgeDecoder  # noqa: E402
from features import build_dataset  # noqa: E402
from loader import load_recordings  # noqa: E402

ALPHA = 100.0
LAG_MS = 100
CHANNEL_SETS = {"ridge7": list(range(7)), "ridge3": [2, 3, 6]}
MODES = ("zero", "flat_offset", "nan", "saturated", "attenuated")
DURATIONS = (50, 100, 150)
CHANNELS = (2, 3, 6)
PERIOD_MS = 1000
ARMS = ("raw", "legacy", "new")


def burst_mask(m, adl, duration):
    """Boolean sample mask of periodic bursts in one recording."""
    mask = np.zeros(m, dtype=bool)
    start = 373 + (137 * adl) % 500
    while start < m:
        mask[start:start + duration] = True
        start += PERIOD_MS
    return mask


def affected_windows(meta_rows, duration):
    """meta_rows (n, 4) subject/adl/phase/time for kept windows.
    True where the trailing window [end-199, end] (end = round(t*1000)
    -1-lag) overlaps a burst interval for that recording's adl."""
    adl = meta_rows[:, 1].astype(int)
    end = np.round(meta_rows[:, 3] * 1000).astype(int) - 1 - LAG_MS
    start = end - 199
    out = np.zeros(len(meta_rows), dtype=bool)
    for a in np.unique(adl):
        sel = adl == a
        first = 373 + (137 * int(a)) % 500
        # Burst index range that could overlap [start, end].
        k_lo = np.maximum((start[sel] - duration - first) // PERIOD_MS, 0)
        k_hi = np.maximum((end[sel] - first) // PERIOD_MS, 0)
        hit = np.zeros(sel.sum(), dtype=bool)
        for k in range(int(k_lo.min()), int(k_hi.max()) + 1):
            b = first + k * PERIOD_MS
            hit |= (b <= end[sel]) & (b + duration - 1 >= start[sel])
        out[sel] = hit
    return out


def corrupt_in_place(recs, channel, mode, duration):
    """Apply bursts to recs' raw_emg in place; return restore data
    and per-recording truth masks."""
    saved, truths = [], []
    for r in recs:
        saved.append(r.raw_emg[:, channel].copy())
        truth = burst_mask(len(r.raw_emg), r.adl, duration)
        truths.append(truth)
        if mode == "zero":
            r.raw_emg[truth, channel] = 0.0
        elif mode == "flat_offset":
            r.raw_emg[truth, channel] = 0.02
        elif mode == "nan":
            r.raw_emg[truth, channel] = np.nan
        elif mode == "saturated":
            r.raw_emg[truth, channel] = 1.0
        elif mode == "attenuated":
            r.raw_emg[truth, channel] *= 0.01
        else:
            raise ValueError(mode)
    return saved, truths


def restore(recs, channel, saved):
    for r, col in zip(recs, saved):
        r.raw_emg[:, channel] = col


def main():
    recs, _log = load_recordings(subjects=DEV_SUBJECTS)
    subjects = sorted({r.subject for r in recs})
    assert subjects == DEV_SUBJECTS, subjects
    assert not set(subjects) & set(TEST_SUBJECTS), "TEST LEAK"
    by_subject = {s: [r for r in recs if r.subject == s] for s in subjects}

    cache = np.load(ROOT / "data" / "v1_dev_ridge_features.npz")
    Xc, Yc, meta = cache["X"].astype(float), cache["Y"].astype(float), \
        cache["meta"]
    subj_c = meta[:, 0].astype(int)
    assert sorted(set(subj_c.tolist())) == DEV_SUBJECTS

    # per_part[model][cond][subject] = (overall_mae, affected_mae, n_aff)
    conds = (["clean_legacy", "clean_new"]
             + [f"{mode}_{dur}_ch{c}_{arm}" for mode in MODES
                for dur in DURATIONS for c in CHANNELS for arm in ARMS])
    per_part = {m: {k: {} for k in conds} for m in CHANNEL_SETS}
    # Window detection tallies on affected windows: [model][mode][dur]
    det = {m: {mode: {dur: dict(affected=0, legacy_hit=0, new_hit=0,
                                 new_imputed=0)
                      for dur in DURATIONS} for mode in MODES}
           for m in CHANNEL_SETS}
    clean_fp = {m: dict(partial_windows=0, channel_windows=0,
                        dead_frac_sum=0.0) for m in CHANNEL_SETS}
    # Sample-level detection, channel 2 only, both scopes.
    sample_det = {scope: {mode: {dur: dict(tp=0, fp=0, fn=0)
                                 for dur in DURATIONS} for mode in MODES}
                  for scope in ("ridge7", "ridge3")}
    clean_sample_fp = {scope: dict(fp=0, total=0)
                       for scope in ("ridge7", "ridge3")}

    for s in subjects:
        rec_s = by_subject[s]
        tr, te = subj_c != s, subj_c == s
        models = {m: RidgeDecoder(ALPHA, channels=tuple(ch)).fit(
            Xc[tr], Yc[tr]) for m, ch in CHANNEL_SETS.items()}
        Y = Yc[te]
        X_clean_cache = Xc[te]

        def score(model_name, X, affected=None):
            err = np.abs(models[model_name].predict(X) - Y).mean(axis=1)
            if affected is None or not affected.any():
                return float(err.mean()), None, 0
            return (float(err.mean()), float(err[affected].mean()),
                    int(affected.sum()))

        for m, chans in CHANNEL_SETS.items():
            for arm, partial in (("legacy", False), ("new", True)):
                clean = build_dataset(
                    rec_s, lag_ms=LAG_MS, dead_channel=True,
                    sensor_channels=chans, dead_partial=partial)
                assert clean["X"].shape[0] == te.sum()
                assert np.allclose(clean["Y"][:, PRIMARY_COLS], Y), \
                    f"window misalignment subject {s}"
                per_part[m][f"clean_{arm}"][str(s)] = score(m, clean["X"])
                if arm == "new":
                    pm = clean["partial_dead_mask"][:, chans]
                    clean_fp[m]["partial_windows"] += int(pm.sum())
                    clean_fp[m]["channel_windows"] += int(pm.size)
                    clean_fp[m]["dead_frac_sum"] += float(
                        clean["dead_fraction"][:, chans].sum())

        # Clean sample-level FP (channel 2, both scopes).
        for r in rec_s:
            for scope, chans in CHANNEL_SETS.items():
                sm = dead_sample_mask(r.raw_emg[:, chans])
                col = chans.index(2)
                clean_sample_fp[scope]["fp"] += int(sm[:, col].sum())
                clean_sample_fp[scope]["total"] += len(sm)

        for mode in MODES:
            for dur in DURATIONS:
                for c in CHANNELS:
                    saved, truths = corrupt_in_place(rec_s, c, mode, dur)
                    try:
                        raw = build_dataset(rec_s, lag_ms=LAG_MS,
                                            dead_channel=False)
                        assert raw["X"].shape[0] == te.sum()
                        X_raw = np.where(np.isfinite(raw["X"]), raw["X"],
                                         np.log10(1e-5))
                        affected = affected_windows(meta[te], dur)
                        for m, chans in CHANNEL_SETS.items():
                            per_part[m][f"{mode}_{dur}_ch{c}_raw"][str(s)] \
                                = score(m, X_raw, affected)
                            for arm, partial in (("legacy", False),
                                                 ("new", True)):
                                ds = build_dataset(
                                    rec_s, lag_ms=LAG_MS,
                                    dead_channel=True,
                                    sensor_channels=chans,
                                    dead_partial=partial)
                                assert ds["X"].shape[0] == te.sum()
                                per_part[m][f"{mode}_{dur}_ch{c}_{arm}"][
                                    str(s)] = score(m, ds["X"], affected)
                                d = det[m][mode][dur]
                                if arm == "legacy":
                                    d["affected"] += int(affected.sum())
                                    d["legacy_hit"] += int(
                                        ds["dead_mask"][affected, c].sum())
                                else:
                                    d["new_hit"] += int(
                                        ds["partial_dead_mask"][
                                            affected, c].sum())
                                    d["new_imputed"] += int(
                                        ds["dead_mask"][affected, c].sum())
                        if c == 2:
                            for r, truth in zip(rec_s, truths):
                                for scope, chans in CHANNEL_SETS.items():
                                    sm = dead_sample_mask(r.raw_emg[:, chans])
                                    pred = sm[:, chans.index(2)]
                                    sd = sample_det[scope][mode][dur]
                                    sd["tp"] += int((pred & truth).sum())
                                    sd["fp"] += int((pred & ~truth).sum())
                                    sd["fn"] += int((~pred & truth).sum())
                    finally:
                        restore(rec_s, c, saved)
        print(f"subject {s} done", flush=True)

    def macro(m, cond, idx=0):
        vals = [per_part[m][cond][str(s)][idx] for s in subjects]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    out_models = {}
    for m, chans in CHANNEL_SETS.items():
        clean_new = macro(m, "clean_new")
        entry = {
            "channels_0based": chans,
            "clean_legacy_macro_mae_deg": macro(m, "clean_legacy"),
            "clean_new_macro_mae_deg": clean_new,
            "clean_partial_false_positive_rate": (
                clean_fp[m]["partial_windows"]
                / max(clean_fp[m]["channel_windows"], 1)),
            "clean_mean_dead_fraction": (
                clean_fp[m]["dead_frac_sum"]
                / max(clean_fp[m]["channel_windows"], 1)),
            "conditions": {},
            "window_detection_on_affected": {},
        }
        for mode in MODES:
            for dur in DURATIONS:
                for arm in ARMS:
                    overall = [macro(m, f"{mode}_{dur}_ch{c}_{arm}")
                               for c in CHANNELS]
                    aff = [macro(m, f"{mode}_{dur}_ch{c}_{arm}", idx=1)
                           for c in CHANNELS]
                    entry["conditions"][f"{mode}_{dur}ms_{arm}"] = {
                        "macro_mae_mean_over_channels_deg":
                            float(np.mean(overall)),
                        "delta_vs_clean_new_deg":
                            float(np.mean(overall) - clean_new),
                        "affected_window_macro_mae_deg":
                            float(np.mean(aff)),
                        "per_channel_macro_mae_deg": {
                            str(c): v for c, v in zip(CHANNELS, overall)},
                    }
                d = det[m][mode][dur]
                entry["window_detection_on_affected"][f"{mode}_{dur}ms"] = {
                    "affected_windows": d["affected"],
                    "legacy_recall": d["legacy_hit"] / max(d["affected"], 1),
                    "new_partial_recall":
                        d["new_hit"] / max(d["affected"], 1),
                    "new_imputed_fraction":
                        d["new_imputed"] / max(d["affected"], 1),
                }
        out_models[m] = entry
        print(f"\n{m} clean legacy {entry['clean_legacy_macro_mae_deg']:.3f}"
              f" new {clean_new:.3f} clean partial FP rate "
              f"{entry['clean_partial_false_positive_rate']:.5f}")
        for mode in MODES:
            for dur in DURATIONS:
                row = "  ".join(
                    f"{arm} {entry['conditions'][f'{mode}_{dur}ms_{arm}']['macro_mae_mean_over_channels_deg']:.3f}"
                    f" ({entry['conditions'][f'{mode}_{dur}ms_{arm}']['delta_vs_clean_new_deg']:+.3f})"
                    for arm in ARMS)
                wd = entry["window_detection_on_affected"][f"{mode}_{dur}ms"]
                print(f"  {mode} {dur}ms: {row} | recall legacy "
                      f"{wd['legacy_recall']:.3f} new "
                      f"{wd['new_partial_recall']:.3f}")

    sample_out = {}
    for scope in ("ridge7", "ridge3"):
        sample_out[scope] = {
            "clean_false_positive_sample_rate_ch2": (
                clean_sample_fp[scope]["fp"]
                / max(clean_sample_fp[scope]["total"], 1)),
            "by_mode_duration": {},
        }
        for mode in MODES:
            for dur in DURATIONS:
                sd = sample_det[scope][mode][dur]
                sample_out[scope]["by_mode_duration"][f"{mode}_{dur}ms"] = {
                    **sd,
                    "recall": sd["tp"] / max(sd["tp"] + sd["fn"], 1),
                    "precision": sd["tp"] / max(sd["tp"] + sd["fp"], 1),
                }

    out = {
        "protocol": (
            "Intermittent dropout validation, dev only (17 participants, "
            "raw recordings). Periodic bursts (50/100/150 ms, period "
            "1000 ms, odd deterministic phase) injected into one raw "
            "channel ([2,3,6] only; ridge7 aggregates over these three "
            "channels, not all seven). Modes zero/flat_offset 0.02/NaN/"
            "saturated rail 1.0/attenuated x0.01. Arms raw (no handling; "
            "NaN features scored as log floor), legacy (whole-window "
            "detection+imputation, dead_partial=False), new (sample-level "
            "mask + live-sample features, impute only >75% dead). LOSO "
            "ridge alpha=100 on cached clean dev features, alignment "
            "asserted, sensor-scoped handling. Participant-macro primary "
            "MAE overall and on burst-affected windows. Test "
            f"participants {TEST_SUBJECTS} never loaded (asserted)."),
        "participants": subjects,
        "test_participants_not_loaded": TEST_SUBJECTS,
        "modes": list(MODES),
        "durations_ms": list(DURATIONS),
        "period_ms": PERIOD_MS,
        "channels_tested_0based": list(CHANNELS),
        "caveats": [
            "Failures simulated on clean recorded signal; real "
            "intermittent electrodes can drift/crackle/hum and are not "
            "represented.",
            "Detection thresholds (incl. 25 ms run/block) were chosen "
            "against dev clean margins, so clean false-positive rates "
            "are in-sample for the thresholds.",
            "Periodic bursts at 5-15% duty cycle, one channel, clean "
            "training, no recalibration. Aperiodic or longer dropouts "
            "and multiple simultaneous channels are not measured.",
            "Dev-only and exploratory; no held-out test claim. The "
            "handling defaults on only when dead_channel=True is "
            "explicitly enabled; the frozen pipeline is unchanged.",
        ],
        "models": out_models,
        "sample_detection_ch2": sample_out,
        "per_participant_mae_deg": {
            m: {k: {s: list(v) for s, v in cond.items()}
                for k, cond in per_part[m].items()}
            for m in CHANNEL_SETS},
    }
    path = ROOT / "results" / "intermittent_dropout_validation.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
