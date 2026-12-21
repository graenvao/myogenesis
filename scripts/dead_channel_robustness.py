#!/usr/bin/env python3
"""Dead-channel robustness rerun: detection-imputation value, dev only.

Question: if exactly one EMG channel dies on a new participant, what
does (a) feeding it raw at amplitude 0 vs (b) imputing its features
from the live channels' median amplitude (src/dead_channel.py) do to
primary-joint MAE, for ridge7 and ridge3?

Protocol
--------
- Cached dev features only: data/v1_dev_ridge_features.npz
  (X (85465, 21) log10 [RMS(7), MAV(7), WL(7)], Y (85465, 8) primary
  joints, meta subject/adl/phase/time). Test participants are asserted
  absent from the cache and are never loaded.
- Leave-one-participant-out ridge, alpha=100 (frozen v1 config),
  train-only standardisation via src/decoder.RidgeDecoder. Training
  folds are always clean; the perturbation hits the held participant
  only, for their whole session (a dead electrode is a session-level
  event, not per-window noise).
- Conditions per model (ridge7 channels 0-6; ridge3 channels [2,3,6],
  the frozen best-3): clean; dead_ch{c}_no_impute (channel c amplitude
  -> 0, i.e. log10 floor -5, exactly what a zeroed raw channel
  produces); dead_ch{c}_imputed (same, then
  dead_channel.impute_dead_features_subset with the known dead mask,
  scoped to the model's sensor set: ridge3 imputes from its other two
  sensors only. (Round 10: the first run imputed ridge3 from all six
  live channels of the 7-channel recording, leaking sensors the
  3-sensor claim does not have; those ridge3 imputed numbers were
  withdrawn and rerun sensor-only.)
  Every c in 0..6 is run for both models; for ridge3 the four
  channels it does not use are exact no-ops and are reported as such,
  with a separate aggregate over model-used channels only.
- Participant is the statistical unit: macro MAE = mean over the 17
  dev participants of per-participant primary MAE; per-participant
  values retained; paired participant-bootstrap 95% CIs for delta vs
  clean. Aggregates over dead-channel choice average within
  participant first, then macro-average.

Honesty boundaries
------------------
- Simulated at feature level: a raw channel at exactly 0 gives RMS/
  MAV/WL amplitudes of exactly 0, so the no-impute condition is exact,
  and the imputation applied is the shipped function. But detection is
  NOT exercised here (the cache has no raw signal); the mask is the
  known simulated one. Detection is covered by unit tests
  (tests/test_dead_channel.py), not by this rerun, and its thresholds
  have never seen a real dead electrode.
- One dead channel, whole session, no recalibration, clean training.
  Intermittent dropout, multiple dead channels, and dead-during-
  training are not measured.
- Dev-only exploratory result; no held-out test claim.

Output: results/dead_channel_robustness.json. No commit.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from config import DEV_SUBJECTS, EMG_SPOTS, TEST_SUBJECTS  # noqa: E402
from dead_channel import impute_dead_features_subset  # noqa: E402
from decoder import RidgeDecoder  # noqa: E402

ALPHA = 100.0
EPS = 1e-5
FLOOR = float(np.log10(EPS))
N_BOOT = 4000
BOOT_SEED = 20261222
CHANNEL_SETS = {"ridge7": list(range(7)), "ridge3": [2, 3, 6]}
# Published dev LOSO clean anchors (docs/SESSION_ROBUSTNESS.md).
CLEAN_ANCHORS = {"ridge7": 16.667, "ridge3": 16.857}


def kill_channel(X, channel):
    """Amplitude -> 0 for one channel's RMS/MAV/WL features."""
    out = X.copy()
    for b in range(3):
        out[:, b * 7 + channel] = FLOOR
    return out


def impute_channel(X_dead, channel, sensor_channels):
    """Impute from live channels INSIDE the model's sensor set only.

    Round-10 fix: the previous version imputed ridge3's dead channel
    from the median of all six live channels of the 7-channel
    recording -- sensors a 3-sensor deployment does not have. That
    leaked 7-channel information into the 3-sensor robustness claim.
    Now ridge3 imputes from its other two sensors ([2, 3, 6]) only.
    """
    mask = np.zeros((len(X_dead), 7), dtype=bool)
    mask[:, channel] = True
    return impute_dead_features_subset(X_dead, mask, sensor_channels,
                                       eps=EPS)


def bootstrap_delta(per_part, clean_per_part, participants):
    """Paired participant-bootstrap CI for macro delta vs clean."""
    d = np.array([per_part[str(s)] - clean_per_part[str(s)]
                  for s in participants])
    rng = np.random.default_rng(BOOT_SEED)
    means = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    return {"delta_macro_deg": float(d.mean()),
            "delta_ci95_deg": [float(np.percentile(means, 2.5)),
                               float(np.percentile(means, 97.5))],
            "participants_worse": int((d > 0).sum()),
            "n_participants": len(participants)}


def summarise(per_part, clean_per_part, participants):
    entry = {"macro_mae_deg": float(np.mean(
                 [per_part[str(s)] for s in participants])),
             "per_participant_mae_deg": per_part}
    entry.update(bootstrap_delta(per_part, clean_per_part, participants))
    return entry


def main():
    d = np.load(ROOT / "data" / "v1_dev_ridge_features.npz")
    X, Y, meta = d["X"].astype(float), d["Y"].astype(float), d["meta"]
    subj = meta[:, 0].astype(int)
    participants = sorted(set(subj.tolist()))
    assert participants == DEV_SUBJECTS, participants
    assert not set(participants) & set(TEST_SUBJECTS), "TEST LEAK"
    assert X.shape == (85465, 21) and Y.shape == (85465, 8), (X.shape, Y.shape)
    print(f"dev windows={len(X)} participants={participants}")
    print(f"test participants {TEST_SUBJECTS} not loaded (asserted)")

    out_models = {}
    for name, chans in CHANNEL_SETS.items():
        # per_part[condition][subject] = primary MAE deg
        conditions = (["clean"]
                      + [f"dead_ch{c}_no_impute" for c in range(7)]
                      + [f"dead_ch{c}_imputed" for c in range(7)])
        per_part = {k: {} for k in conditions}
        for s in participants:
            tr, te = subj != s, subj == s
            assert s not in set(subj[tr].tolist())
            model = RidgeDecoder(ALPHA, channels=tuple(chans)).fit(
                X[tr], Y[tr])

            def mae(Xt):
                return float(np.abs(model.predict(Xt) - Y[te]).mean())

            per_part["clean"][str(s)] = mae(X[te])
            for c in range(7):
                X_dead = kill_channel(X[te], c)
                per_part[f"dead_ch{c}_no_impute"][str(s)] = mae(X_dead)
                per_part[f"dead_ch{c}_imputed"][str(s)] = mae(
                    impute_channel(X_dead, c, chans))
            print(f"{name} LOSO subject {s} done")

        clean = per_part["clean"]
        entries = {k: summarise(per_part[k], clean, participants)
                   for k in conditions}
        anchor = CLEAN_ANCHORS[name]
        assert abs(entries["clean"]["macro_mae_deg"] - anchor) < 0.01, (
            name, entries["clean"]["macro_mae_deg"], anchor)

        # Aggregates over dead-channel choice: average within
        # participant first (each participant contributes one value),
        # for all 7 channels and for model-used channels only.
        aggregates = {}
        for suffix in ("no_impute", "imputed"):
            for label, chan_list in (("all7_channels", list(range(7))),
                                     ("model_used_channels", chans)):
                agg = {str(s): float(np.mean(
                           [per_part[f"dead_ch{c}_{suffix}"][str(s)]
                            for c in chan_list]))
                       for s in participants}
                aggregates[f"mean_over_{label}_{suffix}"] = summarise(
                    agg, clean, participants)

        out_models[name] = {
            "channels_0based": chans,
            "clean_macro_mae_deg": entries["clean"]["macro_mae_deg"],
            "conditions": entries,
            "aggregates": aggregates,
        }
        print(f"\n{name} clean {entries['clean']['macro_mae_deg']:.3f} deg")
        for c in range(7):
            nd = entries[f"dead_ch{c}_no_impute"]
            im = entries[f"dead_ch{c}_imputed"]
            used = "used" if c in chans else "unused by model"
            print(f"  ch{c} ({EMG_SPOTS[c]}, {used}): "
                  f"no-impute {nd['macro_mae_deg']:.3f} "
                  f"({nd['delta_macro_deg']:+.3f})  "
                  f"imputed {im['macro_mae_deg']:.3f} "
                  f"({im['delta_macro_deg']:+.3f})")
        for key, agg in aggregates.items():
            print(f"  {key}: {agg['macro_mae_deg']:.3f} "
                  f"({agg['delta_macro_deg']:+.3f} "
                  f"[{agg['delta_ci95_deg'][0]:+.3f}, "
                  f"{agg['delta_ci95_deg'][1]:+.3f}], "
                  f"worse {agg['participants_worse']}/17)")

    out = {
        "protocol": (
            "Dead-channel robustness, dev only (17 participants, "
            "85,465 cached windows). LOSO ridge alpha=100, clean "
            "training folds, held participant perturbed for their "
            "whole session: exactly one channel killed at feature "
            "level (amplitude -> 0, log10 floor -5), with vs without "
            "live-channel median-amplitude imputation scoped to the "
            "model's own sensor set (ridge3 imputes from its other "
            "two sensors only, never the four non-sensor channels; "
            "src/dead_channel.impute_dead_features_subset, known "
            "simulated mask). Participant-macro primary MAE; paired "
            "participant-bootstrap 95% CIs vs clean. Test "
            f"participants {TEST_SUBJECTS} never loaded (asserted)."),
        "feature_layout": "X = log10([RMS(7), MAV(7), WL(7)] + 1e-5); "
                          "channel c at columns c, 7+c, 14+c; "
                          "Y = 8 primary joints",
        "participants": participants,
        "test_participants_not_loaded": TEST_SUBJECTS,
        "n_windows": int(len(Y)),
        "alpha": ALPHA,
        "channel_sets_0based": CHANNEL_SETS,
        "emg_spots": EMG_SPOTS,
        "clean_anchors_published_deg": CLEAN_ANCHORS,
        "caveats": [
            "Feature-level simulation: exact for a raw channel at "
            "exactly 0, and the imputation is the shipped function, "
            "but detection is not exercised (no raw signal in the "
            "cache; mask is the known simulated one). Detection "
            "thresholds are unit-tested only and have never seen a "
            "real dead electrode.",
            "One dead channel for the whole held session, clean "
            "training, no recalibration. Intermittent/multiple dead "
            "channels and dead-during-training are not measured.",
            "For ridge3, dead channels outside [2, 3, 6] are exact "
            "no-ops; the model_used_channels aggregate is the honest "
            "headline for that model, all7 dilutes it.",
            "Median-of-live imputation uses the other SENSOR "
            "channels' contemporaneous amplitudes (for ridge3, the "
            "two remaining sensors only), so it tracks overall effort "
            "but cannot recover the dead spot's muscle-specific "
            "signal; the residual delta is that information loss.",
            "Dev-only and exploratory: no held-out test claim.",
        ],
        "models": out_models,
    }
    path = ROOT / "results" / "dead_channel_robustness.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
