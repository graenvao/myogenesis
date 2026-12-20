"""Calibration / error analysis from existing dev LOSO predictions.

Inputs (no retraining, no test participants):
  results/v2_dev_preds.npz          GRU 7ch seed 0 (gru_riem_7ch);
                                    the gru_riem_3ch array in the same
                                    file is the WITHDRAWN leaked 3ch
                                    run and is deliberately ignored
  results/v2_3ch_clean_preds.npz    clean GRU 3ch seeds 0/1/2
  results/v2_7ch_multiseed_preds.npz  GRU 7ch seeds 0/1/2, if present
                                    (train_v2_7ch_multiseed_loso.py)
  results/dev_results.json          v1 ridge/median LOSO summaries
                                    (per-window ridge preds were not
                                    saved; summary values only)

Per model: macro-over-participant primary MAE/RMSE/R2, per-joint
MAE/RMSE/R2/bias, per-participant, per-ADL, per-phase (1 reaching /
2 manipulation / 3 releasing), worst participant x ADL recordings,
per-window error quantiles and coverage (% windows with mean primary
|error| under 5/10/15/20 deg), and calibration: OLS slope/intercept
of actual ~ predicted per joint (slope < 1 = extreme predictions
overshoot E[actual|pred]), predicted/actual SD ratio, and binned calibration
(predicted-value deciles vs mean actual). Also error vs actual
flexion magnitude. Seed-ensemble (mean of seed predictions) is
reported where multi-seed preds exist.

Saves results/error_analysis.json. CPU/numpy only; runs anywhere.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEV = [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 19, 21, 22]
TEST = [5, 14, 15, 18, 20]
JOINT_NAMES = ["MCP2_F", "PIP2_F", "MCP3_F", "PIP3_F",
               "MCP4_F", "PIP4_F", "MCP5_F", "PIP5_F"]
PHASES = {1: "reaching", 2: "manipulation", 3: "releasing"}


def macro(vals_by_part):
    return float(np.mean(list(vals_by_part.values())))


def analyse(preds, Y, meta):
    subj, adl, phase = (meta[:, 0].astype(int), meta[:, 1].astype(int),
                        meta[:, 2].astype(int))
    err = preds - Y
    abs_err = np.abs(err)
    win_mae = abs_err.mean(axis=1)

    per_part = {}
    for s in DEV:
        m = subj == s
        per_part[str(s)] = {
            "mae_deg": float(abs_err[m].mean()),
            "rmse_deg": float(np.sqrt((err[m] ** 2).mean())),
            "bias_deg": float(err[m].mean()),
            "n_windows": int(m.sum()),
        }
    per_joint = {}
    for j, nm in enumerate(JOINT_NAMES):
        maes, r2s, biases = {}, {}, {}
        for s in DEV:
            m = subj == s
            maes[s] = float(abs_err[m, j].mean())
            biases[s] = float(err[m, j].mean())
            r2s[s] = float(1 - (err[m, j] ** 2).sum()
                           / ((Y[m, j] - Y[m, j].mean()) ** 2).sum())
        # calibration OLS actual ~ a + b*pred, pooled windows
        p, y = preds[:, j].astype(np.float64), Y[:, j].astype(np.float64)
        b, a = np.polyfit(p, y, 1)
        # binned calibration by predicted decile
        qs = np.quantile(p, np.linspace(0, 1, 11))
        bins = []
        for i in range(10):
            m = (p >= qs[i]) & (p <= qs[i + 1] if i == 9 else p < qs[i + 1])
            if m.any():
                bins.append({"pred_mean_deg": float(p[m].mean()),
                             "actual_mean_deg": float(y[m].mean()),
                             "n": int(m.sum())})
        per_joint[nm] = {
            "mae_deg_macro": macro(maes),
            "rmse_deg_pooled": float(np.sqrt((err[:, j] ** 2).mean())),
            "r2_macro": macro(r2s),
            "bias_deg_macro": macro(biases),
            "calibration_actual_on_pred": {
                "slope": float(b), "intercept_deg": float(a),
                "note": "slope<1: extreme predictions overshoot on "
                        "average (E[actual|pred] shrinks toward the "
                        "mean); read with pred_sd_over_actual_sd<1 "
                        "and error_vs_actual_flexion, which show the "
                        "complementary conditional-on-actual "
                        "compression (high flexion underpredicted)"},
            "pred_sd_over_actual_sd": float(p.std() / y.std()),
            "actual_mean_deg": float(y.mean()),
            "actual_sd_deg": float(y.std()),
            "binned_calibration_deciles": bins,
        }
    per_adl = {}
    for a in range(1, 27):
        vals = [float(abs_err[(subj == s) & (adl == a)].mean())
                for s in DEV if ((subj == s) & (adl == a)).any()]
        per_adl[str(a)] = {"mae_deg_macro_over_participants":
                           float(np.mean(vals)),
                           "n_participants": len(vals),
                           "n_windows": int((adl == a).sum())}
    per_phase = {}
    for ph, nm in PHASES.items():
        vals = [float(abs_err[(subj == s) & (phase == ph)].mean())
                for s in DEV if ((subj == s) & (phase == ph)).any()]
        per_phase[nm] = {"mae_deg_macro_over_participants":
                         float(np.mean(vals)),
                         "n_windows": int((phase == ph).sum())}
    recordings = []
    for s in DEV:
        for a in range(1, 27):
            m = (subj == s) & (adl == a)
            if m.sum() >= 20:
                recordings.append({
                    "participant": s, "adl": a,
                    "mae_deg": float(abs_err[m].mean()),
                    "bias_deg": float(err[m].mean()),
                    "n_windows": int(m.sum())})
    recordings.sort(key=lambda r: -r["mae_deg"])
    # error vs actual flexion magnitude (pooled joints, actual deciles
    # of |actual - per-joint median| is overkill; use actual value bins)
    flex_bins = []
    y_all, e_all = Y.ravel(), abs_err.ravel()
    for lo, hi in [(-1e9, 0), (0, 20), (20, 40), (40, 60), (60, 1e9)]:
        m = (y_all >= lo) & (y_all < hi)
        flex_bins.append({
            "actual_deg_range": [None if abs(lo) > 1e8 else lo,
                                 None if abs(hi) > 1e8 else hi],
            "mae_deg": float(e_all[m].mean()),
            "bias_deg": float(err.ravel()[m].mean()),
            "n_joint_windows": int(m.sum())})
    return {
        "macro_primary_mae_deg":
            macro({s: per_part[str(s)]["mae_deg"] for s in DEV}),
        "macro_primary_rmse_deg":
            macro({s: per_part[str(s)]["rmse_deg"] for s in DEV}),
        "per_participant": per_part,
        "per_joint": per_joint,
        "per_adl": per_adl,
        "per_phase": per_phase,
        "worst_recordings_top10": recordings[:10],
        "best_recordings_top5": recordings[-5:][::-1],
        "per_window_mae_quantiles_deg": {
            f"p{q}": float(np.percentile(win_mae, q))
            for q in (10, 25, 50, 75, 90, 95, 99)},
        "coverage_pct_windows_mae_under": {
            f"{t}deg": float(100 * (win_mae < t).mean())
            for t in (5, 10, 15, 20, 30)},
        "error_vs_actual_flexion": flex_bins,
    }


def main():
    models = {}
    sources = {}
    d = np.load(ROOT / "results" / "v2_dev_preds.npz")
    Y, meta = d["Y"], d["meta"]
    subj = meta[:, 0].astype(int)
    assert not set(subj) & set(TEST), "TEST LEAK"
    assert sorted(set(subj.tolist())) == DEV
    models["gru7_seed0"] = d["gru_riem_7ch"]
    sources["gru7_seed0"] = "v2_dev_preds.npz:gru_riem_7ch"
    # NOTE: d["gru_riem_3ch"] is withdrawn/leaked; never analysed.

    d3 = np.load(ROOT / "results" / "v2_3ch_clean_preds.npz")
    assert np.array_equal(d3["meta"], meta) and np.allclose(d3["Y"], Y)
    seeds3 = [d3[f"preds_seed{s}"] for s in (0, 1, 2)]
    for s, p in enumerate(seeds3):
        models[f"gru3_clean_seed{s}"] = p
        sources[f"gru3_clean_seed{s}"] = \
            f"v2_3ch_clean_preds.npz:preds_seed{s}"
    models["gru3_clean_seed_ensemble"] = np.mean(seeds3, axis=0)
    sources["gru3_clean_seed_ensemble"] = "mean of clean 3ch seed preds"

    p7 = ROOT / "results" / "v2_7ch_multiseed_preds.npz"
    if p7.exists():
        d7 = np.load(p7)
        assert np.array_equal(d7["meta"], meta) \
            and np.allclose(d7["Y"], Y)
        seeds7 = [d7[f"preds_seed{s}"] for s in (0, 1, 2)
                  if f"preds_seed{s}" in d7.files]
        for s, p in enumerate(seeds7):
            models[f"gru7_seed{s}"] = p
            sources[f"gru7_seed{s}"] = \
                f"v2_7ch_multiseed_preds.npz:preds_seed{s}"
        if len(seeds7) > 1:
            models["gru7_seed_ensemble"] = np.mean(seeds7, axis=0)
            sources["gru7_seed_ensemble"] = "mean of 7ch seed preds"

    out = {
        "protocol": "dev LOSO predictions only (17 participants, "
                    f"{len(Y)} windows, 8 primary joints); no "
                    "retraining; withdrawn leaked 3ch preds excluded",
        "sources": sources,
        "models": {name: analyse(p, Y, meta)
                   for name, p in models.items()},
        "ridge_median_summary_only": {},
        "limits": [
            "calibration slopes/bins pool windows across participants "
            "(participant is the unit for MAE macros, not for "
            "calibration shape)",
            "worst recordings are single trials (one per participant "
            "x ADL); ranking is descriptive, not a significance test",
            "ridge per-window preds were not saved in v1, so ridge "
            "calibration cannot be computed without rerunning LOSO",
        ],
    }
    dev_res = json.loads((ROOT / "results" / "dev_results.json")
                         .read_text())
    for name in ("ridge7", "ridge3_best", "median_pose"):
        m = dev_res["models"][name]
        out["ridge_median_summary_only"][name] = {
            "macro_primary_mae_deg": m["macro_primary_mae_deg"],
            "per_participant_primary_mae_deg": {
                s: v["primary_mae_deg"]
                for s, v in m["per_participant"].items()},
            "source": "dev_results.json (summary only)"}
    with open(ROOT / "results" / "error_analysis.json", "w") as f:
        json.dump(out, f, indent=2)
    for name, m in out["models"].items():
        print(name, "MAE", round(m["macro_primary_mae_deg"], 4),
              "worst_rec", m["worst_recordings_top10"][0], flush=True)


if __name__ == "__main__":
    main()
