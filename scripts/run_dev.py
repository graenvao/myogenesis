#!/usr/bin/env python3
"""Development evaluation ONLY (17 participants). Test participants are
never loaded here. Protocol: docs/PROTOCOL.md.

- Lag/alpha tuned by inner participant-grouped 4-fold CV on dev (7ch).
- Outer: leave-one-subject-out (LOSO) on dev for ridge-7ch, all 35
  three-channel triplets (retrained, not zero-masked), median/mean pose,
  persistence, shuffled-EMG control. Same lag/alpha/budget for 7 vs 3.
- Participant is the statistical unit: macro-average over participants,
  participant-bootstrap CIs, all per-participant values retained.
"""
import itertools, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from config import (ALPHA_CANDIDATES, ANGLE_NAMES, DEV_SUBJECTS,
                    LAG_CANDIDATES_MS, PRIMARY_COLS, PRIMARY_NAMES,
                    SEED, TEST_SUBJECTS)
from decoder import RidgeDecoder, joint_metrics
from features import build_dataset, window_features
from loader import load_recordings


def macro_primary_mae(subjects_arr, Y, P):
    """Mean over participants of per-participant primary-joint MAE."""
    vals = []
    for s in sorted(set(subjects_arr.tolist())):
        m = subjects_arr == s
        vals.append(np.abs(P[m][:, PRIMARY_COLS] - Y[m][:, PRIMARY_COLS]).mean())
    return float(np.mean(vals)), vals


def main():
    t0 = time.time()
    assert not set(DEV_SUBJECTS) & set(TEST_SUBJECTS)
    recs, log = load_recordings(subjects=set(DEV_SUBJECTS))
    assert {r.subject for r in recs} <= set(DEV_SUBJECTS), "test subject leaked"
    print(f"dev recordings={len(recs)} subjects={sorted({r.subject for r in recs})}")
    for line in log:
        print("AUDIT:", line)

    # ---- inner tuning: lag x alpha, grouped 4-fold, 7ch, dev only ----
    datasets = {lag: build_dataset(recs, lag_ms=lag) for lag in LAG_CANDIDATES_MS}
    folds = {s: i % 4 for i, s in enumerate(DEV_SUBJECTS)}
    inner = []
    for lag, ds in datasets.items():
        subj = ds["meta"][:, 0].astype(int)
        for alpha in ALPHA_CANDIDATES:
            per_part = []
            for f in range(4):
                te = np.array([folds[s] == f for s in subj])
                model = RidgeDecoder(alpha).fit(ds["X"][~te], ds["Y"][~te])
                _, vals = macro_primary_mae(subj[te], ds["Y"][te],
                                            model.predict(ds["X"][te]))
                per_part += vals
            inner.append({"lag_ms": lag, "alpha": alpha,
                          "macro_primary_mae_deg": float(np.mean(per_part))})
            print("inner", inner[-1])
    best = min(inner, key=lambda d: d["macro_primary_mae_deg"])
    lag, alpha = best["lag_ms"], best["alpha"]
    print("FROZEN lag/alpha:", lag, alpha)

    ds = datasets[lag]
    X, Y, meta = ds["X"], ds["Y"], ds["meta"]
    subj, adl = meta[:, 0].astype(int), meta[:, 1].astype(int)
    print(f"dev windows={len(X)}")

    # ---- outer LOSO ----
    triplets = list(itertools.combinations(range(7), 3))
    assert len(triplets) == 35
    trip_part_mae = {t: {} for t in triplets}   # triplet -> subject -> mae
    preds = {k: np.zeros_like(Y) for k in
             ["ridge7", "median_pose", "mean_pose", "persistence", "shuffled7"]}
    preds["persistence"] = ds["persist"].copy()
    rng = np.random.default_rng(SEED)
    for s in DEV_SUBJECTS:
        te, tr = subj == s, subj != s
        assert s not in set(subj[tr].tolist())
        preds["ridge7"][te] = RidgeDecoder(alpha).fit(X[tr], Y[tr]).predict(X[te])
        preds["median_pose"][te] = np.median(Y[tr], axis=0)
        preds["mean_pose"][te] = Y[tr].mean(0)
        Xsh = X[tr][rng.permutation(tr.sum())]
        preds["shuffled7"][te] = RidgeDecoder(alpha).fit(Xsh, Y[tr]).predict(X[te])
        for t in triplets:
            p = RidgeDecoder(alpha, channels=t).fit(X[tr], Y[tr]).predict(X[te])
            trip_part_mae[t][s] = float(
                np.abs(p[:, PRIMARY_COLS] - Y[te][:, PRIMARY_COLS]).mean())
        print(f"LOSO subject {s} done ({time.time()-t0:.0f}s)")

    trip_summary = []
    for t in triplets:
        vals = [trip_part_mae[t][s] for s in DEV_SUBJECTS]
        trip_summary.append({"channels_0based": list(t),
                             "channels_1based": [c + 1 for c in t],
                             "macro_primary_mae_deg": float(np.mean(vals)),
                             "per_participant_mae_deg": {str(s): trip_part_mae[t][s]
                                                         for s in DEV_SUBJECTS}})
    trip_summary.sort(key=lambda d: d["macro_primary_mae_deg"])
    best3 = tuple(trip_summary[0]["channels_0based"])
    print("BEST 3CH (dev LOSO):", best3, trip_summary[0]["macro_primary_mae_deg"])
    print("WORST 3CH:", trip_summary[-1]["channels_0based"],
          trip_summary[-1]["macro_primary_mae_deg"])

    # LOSO predictions for frozen best-3 (retrained per fold, fair vs 7ch)
    pred3 = np.zeros_like(Y)
    for s in DEV_SUBJECTS:
        te, tr = subj == s, subj != s
        pred3[te] = RidgeDecoder(alpha, channels=best3).fit(X[tr], Y[tr]).predict(X[te])
    preds["ridge3_best"] = pred3

    # ---- aggregate: per-participant, per-joint, macro ----
    def summarise(P):
        per_part, joint_rows = {}, {j: [] for j in range(18)}
        for s in DEV_SUBJECTS:
            m = subj == s
            mae, rmse, r2 = joint_metrics(Y[m], P[m])
            per_part[str(s)] = {
                "primary_mae_deg": float(mae[PRIMARY_COLS].mean()),
                "all18_mae_deg": float(mae.mean()),
                "primary_rmse_deg": float(rmse[PRIMARY_COLS].mean()),
                "primary_r2_mean": float(r2[PRIMARY_COLS].mean()),
            }
            for j in range(18):
                joint_rows[j].append((mae[j], rmse[j], r2[j]))
        joints = []
        rng_range = np.percentile(Y, 95, axis=0) - np.percentile(Y, 5, axis=0)
        for j in range(18):
            a = np.array(joint_rows[j])
            joints.append({"col": j, "joint": ANGLE_NAMES[j],
                           "primary": j in PRIMARY_COLS,
                           "mae_deg_macro": float(a[:, 0].mean()),
                           "rmse_deg_macro": float(a[:, 1].mean()),
                           "r2_macro": float(a[:, 2].mean()),
                           "mae_over_p5p95_range": float(a[:, 0].mean() / rng_range[j])})
        prim = [per_part[str(s)]["primary_mae_deg"] for s in DEV_SUBJECTS]
        return {"macro_primary_mae_deg": float(np.mean(prim)),
                "macro_all18_mae_deg": float(np.mean(
                    [per_part[str(s)]["all18_mae_deg"] for s in DEV_SUBJECTS])),
                "per_participant": per_part, "per_joint": joints}

    models = {k: summarise(P) for k, P in preds.items()}
    for k, v in models.items():
        print(k, "primary MAE", round(v["macro_primary_mae_deg"], 3),
              "all18", round(v["macro_all18_mae_deg"], 3))

    # participant-bootstrap CI (dev, n=17) for 7ch, 3ch, paired diff
    def boot(vals, n=4000):
        vals = np.array(vals); r = np.random.default_rng(SEED)
        means = vals[r.integers(0, len(vals), (n, len(vals)))].mean(1)
        return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    p7 = [models["ridge7"]["per_participant"][str(s)]["primary_mae_deg"] for s in DEV_SUBJECTS]
    p3 = [models["ridge3_best"]["per_participant"][str(s)]["primary_mae_deg"] for s in DEV_SUBJECTS]
    paired = {str(s): float(p3[i] - p7[i]) for i, s in enumerate(DEV_SUBJECTS)}

    # wrist sensitivity (ridge7): wrist cols, ADL 7/11 vs rest
    wrist = {}
    for name, mask in [("adl7_11", np.isin(adl, [7, 11])),
                       ("other_adl", ~np.isin(adl, [7, 11]))]:
        vals = []
        for s in DEV_SUBJECTS:
            m = (subj == s) & mask
            if m.sum():
                vals.append(np.abs(preds["ridge7"][m][:, 16] - Y[m][:, 16]).mean())
        wrist[name] = {"WRIST_F_mae_deg_macro": float(np.mean(vals)),
                       "n_participants": len(vals)}

    # ---- freeze final dev-trained models for test script + demo ----
    (ROOT / "models").mkdir(exist_ok=True)
    frozen = {}
    for name, chans in [("ridge7", tuple(range(7))), ("ridge3", best3)]:
        mdl = RidgeDecoder(alpha, channels=chans).fit(X, Y)
        frozen[name] = mdl
        np.savez(ROOT / "models" / f"frozen_{name}.npz",
                 mu=mdl.mu_, sd=mdl.sd_, W=mdl.W_, y_mu=mdl.y_mu_,
                 channels=np.array(chans), alpha=alpha, lag_ms=lag)
    config = {"lag_ms": lag, "alpha": alpha, "window_ms": 200, "stride_ms": 50,
              "best3_channels_0based": list(best3),
              "dev_subjects": DEV_SUBJECTS, "test_subjects_reserved": TEST_SUBJECTS,
              "primary_cols": PRIMARY_COLS, "primary_names": PRIMARY_NAMES,
              "angle_names_inferred_order": ANGLE_NAMES,
              "trained_on": "all 17 development participants",
              "test_evaluated": False}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "frozen_config.json").write_text(json.dumps(config, indent=2))

    # ---- demo trials: LOSO (held-out dev participant) predictions ----
    demo = build_demo(recs, lag, alpha, best3)
    (ROOT / "results" / "demo_dev.json").write_text(json.dumps(demo))
    (ROOT / "demo" / "data").mkdir(parents=True, exist_ok=True)
    (ROOT / "demo" / "data" / "demo.json").write_text(json.dumps(demo))
    print("demo trials:", [(t["participant"], t["activity"],
                            round(t["primary_mae7_deg"], 2)) for t in demo["trials"]])

    results = {
        "protocol": "dev LOSO (17 participants); test 5 reserved, NOT evaluated",
        "test_subjects_reserved": TEST_SUBJECTS, "dev_subjects": DEV_SUBJECTS,
        "audit_log": log, "n_dev_recordings": len(recs), "n_dev_windows": int(len(X)),
        "inner_tuning": inner, "frozen_lag_ms": lag, "frozen_alpha": alpha,
        "models": models,
        "triplets_all35_ranked": trip_summary,
        "best3_channels_0based": list(best3),
        "bootstrap95_participant": {"ridge7_primary_mae": boot(p7),
                                    "ridge3_primary_mae": boot(p3),
                                    "paired_diff_3minus7": boot(np.array(p3) - np.array(p7))},
        "paired_diff_3minus7_per_participant_deg": paired,
        "wrist_sensitivity_ridge7": wrist,
        "runtime_s": round(time.time() - t0, 1),
    }
    (ROOT / "results" / "dev_results.json").write_text(json.dumps(results, indent=2))
    print("wrote results/dev_results.json, frozen_config.json, demo_dev.json")


def build_demo(recs, lag, alpha, best3, n_trials=6):
    """Median-error dev trials with LOSO predictions (participant held out
    of the model that predicts them). Selection: rank all dev recordings
    by primary MAE (7ch LOSO), take trials nearest the median from
    distinct participants. NOT test data."""
    # LOSO models per subject
    from features import build_dataset as bd
    ds = bd(recs, lag_ms=lag)
    subj = ds["meta"][:, 0].astype(int)
    models = {}
    for s in DEV_SUBJECTS:
        tr = subj != s
        models[s] = (RidgeDecoder(alpha).fit(ds["X"][tr], ds["Y"][tr]),
                     RidgeDecoder(alpha, channels=best3).fit(ds["X"][tr], ds["Y"][tr]))
    trials = []
    for r in recs:
        idx = np.arange(0, len(r.kin_time), 5)
        t = r.kin_time[idx]
        X, valid = window_features(r.raw_emg, r.raw_time, t, 200, lag)
        keep = valid & (idx >= 20)
        if keep.sum() < 40:
            continue
        m7, m3 = models[r.subject]
        Y = r.angles[idx[keep]]
        p7, p3 = m7.predict(X[keep]), m3.predict(X[keep])
        mae7 = float(np.abs(p7[:, PRIMARY_COLS] - Y[:, PRIMARY_COLS]).mean())
        emg_rms = 10 ** X[keep][:, :7]  # invert log10(rms+eps), approx rms
        trials.append((mae7, r, t[keep], Y, p7, p3, emg_rms))
    trials.sort(key=lambda x: x[0])
    median_i = len(trials) // 2
    order = sorted(range(len(trials)), key=lambda i: abs(i - median_i))
    chosen, seen = [], set()
    for i in order:
        if trials[i][1].subject in seen:
            continue
        seen.add(trials[i][1].subject); chosen.append(trials[i])
        if len(chosen) == n_trials:
            break

    def demo_rows(A):
        # 18 cols demo order: thumb/index/middle/ring/pinky x3 (DIP derived
        # = 0.67*PIP, labelled), wrist_flexion, wrist_deviation, palm_arch
        dip = lambda c: 0.67 * A[:, c]
        cols = [A[:, 0], A[:, 2], A[:, 3],
                A[:, 5], A[:, 6], dip(6), A[:, 7], A[:, 8], dip(8),
                A[:, 10], A[:, 11], dip(11), A[:, 14], A[:, 15], dip(15),
                A[:, 16], A[:, 17], A[:, 12]]
        return np.column_stack(cols).round(3).tolist()

    names = ["thumb_cmc", "thumb_mcp", "thumb_ip",
             "index_mcp", "index_pip", "index_dip_derived",
             "middle_mcp", "middle_pip", "middle_dip_derived",
             "ring_mcp", "ring_pip", "ring_dip_derived",
             "pinky_mcp", "pinky_pip", "pinky_dip_derived",
             "wrist_flexion", "wrist_deviation", "palm_arch"]
    out = {"selected_channels_3": list(best3),
           "source": "KIN-MUS UJI dev participants, LOSO predictions "
                     "(participant held out); median-error trial selection; "
                     "NOT final test set",
           "joint_names": names, "trials": []}
    for mae7, r, t, Y, p7, p3, emg in chosen:
        mae3 = float(np.abs(p3[:, PRIMARY_COLS] - Y[:, PRIMARY_COLS]).mean())
        out["trials"].append({
            "id": f"dev-s{r.subject:02d}-adl{r.adl:02d}",
            "participant": f"S{r.subject:02d} (dev, LOSO)",
            "activity": f"ADL {r.adl}",
            "fps": 20, "time_s": (t - t[0]).round(3).tolist(),
            "angles_measured": demo_rows(Y),
            "angles_pred7": demo_rows(p7),
            "angles_pred3": demo_rows(p3),
            "emg": emg.round(6).tolist(),
            "joint_names": names,
            "primary_mae7_deg": mae7, "primary_mae3_deg": mae3,
            "per_joint_mae7_deg": {ANGLE_NAMES[j]: float(np.abs(p7[:, j] - Y[:, j]).mean())
                                   for j in range(18)},
        })
    return out


if __name__ == "__main__":
    main()
