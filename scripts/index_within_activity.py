"""Within-activity tracking metrics, development LOSO only.

Question: once the between-activity pose is removed, does the decoder
track how the index finger (MCP2_F / PIP2_F, primary joints 0/1) moves
*inside* one participant x ADL recording -- or does it mostly recognise
which activity-like pose the hand is in?

Metrics (all 8 primary joints computed; index is the focus):
  * Within-recording demeaned R2 and correlation. Actual and predicted
    angles are each demeaned by their own participant x ADL recording
    mean, so per-recording pose/offset is removed from both. R2_w = 0
    is exactly "predict this recording's own mean pose" (an oracle
    constant); R2_w > 0 means the within-recording variation is tracked
    better than that constant, in squared-error terms. Correlation is
    amplitude-blind, so corr and R2_w together separate "moves in the
    right direction" from "moves by the right amount without jitter".
    Reported pooled over windows and participant-macro (per-participant
    value first, then mean over the 17 dev participants).
  * Step (velocity) correlation: corr of consecutive-window differences
    (50 ms stride) within recordings, pooled and participant-macro,
    plus mean |step| and step-SD ratio (jitter amplitude). Displacement
    correlations at 5/10-window horizons are secondary context.
  * MAE against an activity-known LOSO median baseline: for participant
    s in ADL a, the per-joint median angle of the other 16 participants
    in ADL a. The true activity label is NOT available to the decoder,
    so this is an oracle diagnostic, not a competitor. Reported with
    the fraction of ADLs (participant-macro MAE within each ADL) and of
    recordings in which the model beats it.

Models (dev LOSO predictions only; test participants [5, 14, 15, 18, 20]
are never loaded, asserted):
  gru7_seed0            results/v2_dev_preds.npz gru_riem_7ch
                        (gru_riem_3ch in that file is the withdrawn
                        leaked run and is never used)
  gru3_clean_ensemble   mean of preds_seed0/1/2 in
                        results/v2_3ch_clean_preds.npz
  ridge7_loso           recomputed closed-form from cached v1 features
                        (data/v1_dev_ridge_features.npz, alpha=100,
                        train-only standardisation, outer LOSO), the
                        same protocol as scripts/index_joint_experiment.py
                        layer C; anchored to the published 16.67 deg.
                        NOTE: ridge7/median_pose in
                        results/unseen_activity_preds.npz are
                        leave-activity-GROUP-out (participants seen on
                        other ADLs), not LOSO, so they are deliberately
                        not used here -- mixing splits would flatter or
                        penalise ridge against the GRU LOSO predictions.

meta columns (src/features.py): subject, adl, phase, time_s.
Primary joint order (src/config.py PRIMARY_COLS): MCP2_F, PIP2_F,
MCP3_F, PIP3_F, MCP4_F, PIP4_F, MCP5_F, PIP5_F.

Caveats: demeaning uses each recording's full mean (future included),
so this is a diagnostic decomposition, not a deployable/causal metric
and not comparable to headline MAE. One trial per ADL in fixed order:
activity identity is confounded with time/fatigue. 441 of 442
participant x ADL recordings are present (S21 ADL 25 absent).

Output: results/index_within_activity.json. No commit is made.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEV = [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 19, 21, 22]
TEST = [5, 14, 15, 18, 20]
JOINTS = ["MCP2_F", "PIP2_F", "MCP3_F", "PIP3_F",
          "MCP4_F", "PIP4_F", "MCP5_F", "PIP5_F"]


# ---------------------------------------------------------------- helpers
def _corr(a, b):
    """Pearson r; nan if either side is constant / too short."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _r2(pred_c, y_c):
    """1 - SS_res/SS_tot on already-demeaned arrays; nan if SS_tot = 0."""
    ss = float((y_c ** 2).sum())
    if ss == 0:
        return float("nan")
    return float(1.0 - ((pred_c - y_c) ** 2).sum() / ss)


def _clean(x):
    """float, with nan -> None for JSON."""
    x = float(x)
    return None if np.isnan(x) else x


def _nanmean(a):
    a = np.asarray(a, float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


def _nanmedian(a):
    a = np.asarray(a, float)
    return float(np.nanmedian(a)) if np.isfinite(a).any() else float("nan")


def group_codes(subj, adl):
    """Integer code per participant x ADL recording + sorted key list."""
    keys = sorted(set(zip(subj.tolist(), adl.tolist())))
    index = {k: i for i, k in enumerate(keys)}
    codes = np.array([index[k] for k in zip(subj.tolist(), adl.tolist())])
    return codes, keys


def demean_by_group(A, codes, n_groups):
    """Subtract each recording's own mean (per column)."""
    A = np.asarray(A, float)
    out = A.copy()
    for g in range(n_groups):
        m = codes == g
        out[m] = A[m] - A[m].mean(axis=0)
    return out


def step_pairs(subj, adl, lag=1):
    """Row index pairs (i, i+lag) inside one recording, in file order.

    A pair is kept only if every row from i to i+lag belongs to the same
    participant x ADL, so differences never cross a recording boundary.
    """
    same = (subj[lag:] == subj[:-lag]) & (adl[lag:] == adl[:-lag])
    # for lag > 1 also require the interior rows to match the endpoints
    for k in range(1, lag):
        same &= (subj[k:len(subj) - lag + k] == subj[:-lag]) & \
                (adl[k:len(adl) - lag + k] == adl[:-lag])
    start = np.flatnonzero(same)
    return start, start + lag


# ---------------------------------------------------------------- metrics
def within_metrics(P, Y, subj, adl, participants):
    """Demeaned R2/corr per joint: pooled + participant-macro + spread."""
    codes, keys = group_codes(subj, adl)
    Yc = demean_by_group(Y, codes, len(keys))
    Pc = demean_by_group(P, codes, len(keys))
    out = {}
    for j, name in enumerate(JOINTS[:Y.shape[1]]):
        per_part = {}
        for s in participants:
            m = subj == s
            per_part[str(s)] = {
                "r2_within": _clean(_r2(Pc[m, j], Yc[m, j])),
                "corr_within": _clean(_corr(Pc[m, j], Yc[m, j])),
            }
        r2s = np.array([v["r2_within"] for v in per_part.values()],
                       dtype=float)
        cs = np.array([v["corr_within"] for v in per_part.values()],
                      dtype=float)
        out[name] = {
            "r2_within_pooled": _clean(_r2(Pc[:, j], Yc[:, j])),
            "r2_within_participant_macro": _clean(_nanmean(r2s)),
            "r2_within_participant_median": _clean(_nanmedian(r2s)),
            "r2_within_participants_positive":
                int(np.nansum(r2s > 0)),
            "corr_within_pooled": _clean(_corr(Pc[:, j], Yc[:, j])),
            "corr_within_participant_macro": _clean(_nanmean(cs)),
            "corr_within_participant_median": _clean(_nanmedian(cs)),
            "corr_within_participants_positive":
                int(np.nansum(cs > 0)),
            "per_participant": per_part,
        }
    return out


def step_metrics(P, Y, subj, adl, participants, lag=1):
    """Step/displacement correlation per joint at a given window lag."""
    start, end = step_pairs(subj, adl, lag)
    out = {}
    for j, name in enumerate(JOINTS[:Y.shape[1]]):
        dy = Y[end, j] - Y[start, j]
        dp = P[end, j] - P[start, j]
        per_part = {}
        for s in participants:
            m = subj[start] == s
            per_part[str(s)] = _clean(_corr(dp[m], dy[m]))
        cs = np.array(list(per_part.values()), dtype=float)
        out[name] = {
            "lag_windows": lag,
            "lag_ms": lag * 50,
            "n_pairs": int(len(start)),
            "step_corr_pooled": _clean(_corr(dp, dy)),
            "step_corr_participant_macro": _clean(_nanmean(cs)),
            "step_corr_participant_median": _clean(_nanmedian(cs)),
            "mean_abs_step_pred_deg": float(np.abs(dp).mean()),
            "mean_abs_step_actual_deg": float(np.abs(dy).mean()),
            "step_sd_ratio_pred_over_actual":
                _clean(dp.std() / dy.std()) if dy.std() else None,
            "per_participant_step_corr": per_part,
        }
    return out


def activity_known_median(Y, subj, adl, participants):
    """Oracle diagnostic: per-joint median of the OTHER participants in
    the same ADL, constant within each recording. Uses the true ADL
    label, which the decoder does not get."""
    out = np.full_like(np.asarray(Y, float), np.nan)
    for s in participants:
        for a in sorted(set(adl.tolist())):
            te = (subj == s) & (adl == a)
            if not te.any():
                continue
            tr = (subj != s) & (adl == a)
            out[te] = np.median(Y[tr], axis=0)
    assert np.isfinite(out).all()
    return out


def mae_participant_macro(P, Y, subj, participants):
    """Per-joint MAE macro over participants + primary macro."""
    per_joint = {}
    for j, name in enumerate(JOINTS[:Y.shape[1]]):
        per_joint[name] = float(np.mean(
            [np.abs(P[subj == s, j] - Y[subj == s, j]).mean()
             for s in participants]))
    macro = float(np.mean(
        [np.abs(P[subj == s] - Y[subj == s]).mean()
         for s in participants]))
    return macro, per_joint


def beating_oracle(P, O, Y, subj, adl, participants):
    """Fraction of ADLs / recordings where model MAE < oracle MAE.

    Per-ADL comparison is participant-macro within the ADL (mean of the
    per-participant MAEs in that ADL); the pooled-window count is kept
    alongside so the definition is auditable.
    """
    adls = sorted(set(adl.tolist()))
    codes, keys = group_codes(subj, adl)
    out = {}
    for j, name in enumerate(JOINTS[:Y.shape[1]]):
        adl_win, adl_win_pooled, rec_win = [], [], 0
        for a in adls:
            pm, om = [], []
            for s in participants:
                m = (subj == s) & (adl == a)
                if m.any():
                    pm.append(np.abs(P[m, j] - Y[m, j]).mean())
                    om.append(np.abs(O[m, j] - Y[m, j]).mean())
            if np.mean(pm) < np.mean(om):
                adl_win.append(a)
            m = adl == a
            if np.abs(P[m, j] - Y[m, j]).mean() < \
                    np.abs(O[m, j] - Y[m, j]).mean():
                adl_win_pooled.append(a)
        for g in range(len(keys)):
            m = codes == g
            if np.abs(P[m, j] - Y[m, j]).mean() < \
                    np.abs(O[m, j] - Y[m, j]).mean():
                rec_win += 1
        out[name] = {
            "adls_beating_oracle_count": len(adl_win),
            "adls_total": len(adls),
            "adls_beating_oracle_fraction": len(adl_win) / len(adls),
            "adls_beating_oracle_list": adl_win,
            "adls_beating_oracle_pooled_window_count":
                len(adl_win_pooled),
            "recordings_beating_oracle_count": int(rec_win),
            "recordings_total": len(keys),
            "recordings_beating_oracle_fraction": rec_win / len(keys),
        }
    return out


def ridge_loso_preds(X, Y, subj, participants, alpha=100.0):
    """Closed-form v1 ridge, outer LOSO, train-only standardisation."""
    P = np.full_like(np.asarray(Y, float), np.nan)
    for s in participants:
        tr, te = subj != s, subj == s
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd = np.where(sd < 1e-9, 1.0, sd)
        Z = (X[tr] - mu) / sd
        W = np.linalg.solve(Z.T @ Z + alpha * np.eye(X.shape[1]),
                            Z.T @ (Y[tr] - Y[tr].mean(0)))
        P[te] = ((X[te] - mu) / sd) @ W + Y[tr].mean(0)
    assert np.isfinite(P).all()
    return P


# ---------------------------------------------------------------- main
def main():
    d = np.load(ROOT / "results" / "v2_dev_preds.npz")
    Y, meta = d["Y"].astype(float), d["meta"]
    subj, adl = meta[:, 0].astype(int), meta[:, 1].astype(int)
    assert sorted(set(subj.tolist())) == DEV
    assert not set(subj.tolist()) & set(TEST), "TEST LEAK"
    assert Y.shape[1] == 8
    codes, keys = group_codes(subj, adl)

    models = {"gru7_seed0": d["gru_riem_7ch"].astype(float)}
    # d["gru_riem_3ch"] is the withdrawn leaked run: never used.
    d3 = np.load(ROOT / "results" / "v2_3ch_clean_preds.npz")
    assert np.array_equal(d3["meta"], meta) and np.allclose(d3["Y"], Y)
    models["gru3_clean_seed_ensemble"] = np.mean(
        [d3[f"preds_seed{i}"].astype(float) for i in range(3)], axis=0)

    dr = np.load(ROOT / "data" / "v1_dev_ridge_features.npz")
    assert np.array_equal(dr["meta"], meta) and np.allclose(dr["Y"], Y)
    models["ridge7_loso"] = ridge_loso_preds(
        dr["X"].astype(float), Y, subj, DEV, alpha=100.0)

    oracle = activity_known_median(Y, subj, adl, DEV)
    o_macro, o_joint = mae_participant_macro(oracle, Y, subj, DEV)

    # Reproduction anchors against already-published dev numbers.
    anchors = {}
    for name, expected in [("gru7_seed0", 15.485),
                           ("gru3_clean_seed_ensemble", 15.603),
                           ("ridge7_loso", 16.667)]:
        macro, _ = mae_participant_macro(models[name], Y, subj, DEV)
        anchors[name] = {"macro_mae_deg": macro,
                         "published_deg": expected}
        assert abs(macro - expected) < 0.01, (name, macro, expected)
    anchors["activity_known_median_oracle"] = {
        "macro_mae_deg": o_macro, "published_deg": 13.789}
    assert abs(o_macro - 13.789) < 0.01

    # How much variance is even within-recording?
    Yc = demean_by_group(Y, codes, len(keys))
    variance = {}
    for j, name in enumerate(JOINTS):
        within_participant_ss = sum(
            float(((Y[subj == s, j] - Y[subj == s, j].mean()) ** 2).sum())
            for s in DEV)
        variance[name] = {
            "within_recording_sd_pooled_deg": float(Yc[:, j].std()),
            "within_recording_ss_over_within_participant_ss":
                float((Yc[:, j] ** 2).sum() / within_participant_ss),
        }

    model_out = {}
    for name, P in models.items():
        macro, per_joint_mae = mae_participant_macro(P, Y, subj, DEV)
        within = within_metrics(P, Y, subj, adl, DEV)
        steps = {f"lag{lag}": step_metrics(P, Y, subj, adl, DEV, lag)
                 for lag in (1, 5, 10)}
        beating = beating_oracle(P, oracle, Y, subj, adl, DEV)
        per_joint = {}
        for jname in JOINTS:
            per_joint[jname] = {
                "mae_deg_participant_macro": per_joint_mae[jname],
                "mae_diff_vs_activity_known_oracle_deg":
                    per_joint_mae[jname] - o_joint[jname],
                **beating[jname],
                "within_recording": within[jname],
                "step_lag1_50ms": steps["lag1"][jname],
                "displacement_lag5_250ms": {
                    k: steps["lag5"][jname][k] for k in
                    ("step_corr_pooled", "step_corr_participant_macro")},
                "displacement_lag10_500ms": {
                    k: steps["lag10"][jname][k] for k in
                    ("step_corr_pooled", "step_corr_participant_macro")},
            }
        model_out[name] = {
            "macro_primary_mae_deg": macro,
            "macro_primary_mae_diff_vs_oracle_deg": macro - o_macro,
            "per_joint": per_joint,
        }

    out = {
        "protocol": (
            "Development LOSO only (17 participants, 85,465 windows, "
            "441 participant x ADL recordings; S21 ADL 25 absent). "
            "Held-out test participants [5, 14, 15, 18, 20] never "
            "loaded. Within-recording metrics demean actual and "
            "predicted angles by each recording's own mean; step "
            "metrics use consecutive-window differences inside "
            "recordings only. Activity-known median is an oracle "
            "diagnostic (true ADL label given), not a competitor."),
        "joint_order_primary": JOINTS,
        "index_joints": JOINTS[:2],
        "meta_columns": ["subject", "adl", "phase", "time_s"],
        "n_windows": int(len(Y)),
        "n_participants": len(DEV),
        "participants": DEV,
        "n_recordings": len(keys),
        "missing_recordings": [[21, 25]],
        "inputs": {
            "gru7_seed0": "results/v2_dev_preds.npz:gru_riem_7ch "
                          "(gru_riem_3ch withdrawn/leaked, unused)",
            "gru3_clean_seed_ensemble":
                "mean of preds_seed0/1/2, "
                "results/v2_3ch_clean_preds.npz",
            "ridge7_loso":
                "recomputed closed-form LOSO from "
                "data/v1_dev_ridge_features.npz (alpha=100); "
                "results/unseen_activity_preds.npz ridge7 is "
                "leave-activity-group-out, not LOSO, and was not used",
        },
        "definitions": {
            "r2_within": "1 - sum((pred_c - y_c)^2)/sum(y_c^2) after "
                         "demeaning pred and y by recording mean; "
                         "0 = predicting the recording's own mean "
                         "pose, negative = worse than that constant",
            "corr_within": "Pearson corr of demeaned pred vs demeaned "
                           "actual (amplitude-blind)",
            "pooled": "all windows together",
            "participant_macro": "metric per participant (their "
                                 "recordings pooled), then mean over 17",
            "step_corr": "Pearson corr of lag-1 (50 ms) differences "
                         "within recordings; lag5/lag10 are 250/500 ms "
                         "displacement correlations",
            "activity_known_median_oracle":
                "per-joint median of the other 16 participants in "
                "the same ADL; constant per recording",
            "adls_beating_oracle": "participant-macro MAE within the "
                                   "ADL below the oracle's; pooled-"
                                   "window count also reported",
        },
        "caveats": [
            "Demeaning uses the full recording mean (future included): "
            "diagnostic decomposition, not a causal/deployable metric, "
            "not comparable to headline MAE.",
            "Activity-known median uses the true ADL label, which the "
            "decoder does not receive; beating/losing to it sizes how "
            "much is between-activity pose, it is not a baseline model.",
            "One trial per ADL in fixed ascending order: activity "
            "identity confounded with time/fatigue; single session, "
            "lab-placed electrodes.",
            "GRU 7ch is seed 0 only (multi-seed predictions not saved); "
            "GRU 3ch is the 3-seed ensemble, so part of its within-"
            "recording advantage is ensembling, not channel count.",
            "Step correlation at 50 ms is dominated by prediction "
            "jitter and by the smoothness of the filtered kinematics; "
            "near-zero step corr does not by itself prove zero signal "
            "at longer horizons (see lag5/lag10), and positive "
            "within-recording corr does not imply usable velocity "
            "tracking.",
            "Dev-only and exploratory: no held-out test claim.",
        ],
        "reproduction_anchors": anchors,
        "variance_decomposition_actual": variance,
        "activity_known_median_oracle": {
            "label": "oracle diagnostic, true ADL label given",
            "macro_primary_mae_deg": o_macro,
            "per_joint_mae_deg_participant_macro": o_joint,
        },
        "models": model_out,
    }
    path = ROOT / "results" / "index_within_activity.json"
    path.write_text(json.dumps(out, indent=2) + "\n")

    print(f"oracle activity-known median macro {o_macro:.3f} deg "
          f"(MCP2 {o_joint['MCP2_F']:.2f}, PIP2 {o_joint['PIP2_F']:.2f})")
    for name, m in model_out.items():
        print(f"\n{name} macro MAE {m['macro_primary_mae_deg']:.3f}")
        print(f"{'joint':7s} {'MAE':>6s} {'vsOra':>6s} {'ADLwin':>7s} "
              f"{'R2w_pool':>8s} {'R2w_mac':>8s} {'corr_pool':>9s} "
              f"{'corr_mac':>8s} {'step_r':>7s} {'step_mac':>8s}")
        for jname in JOINTS:
            v = m["per_joint"][jname]
            w, s = v["within_recording"], v["step_lag1_50ms"]
            print(f"{jname:7s} {v['mae_deg_participant_macro']:6.2f} "
                  f"{v['mae_diff_vs_activity_known_oracle_deg']:+6.2f} "
                  f"{v['adls_beating_oracle_count']:3d}/26  "
                  f"{w['r2_within_pooled']:+8.3f} "
                  f"{w['r2_within_participant_macro']:+8.3f} "
                  f"{w['corr_within_pooled']:+9.3f} "
                  f"{w['corr_within_participant_macro']:+8.3f} "
                  f"{s['step_corr_pooled']:+7.3f} "
                  f"{s['step_corr_participant_macro']:+8.3f}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
