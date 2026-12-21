#!/usr/bin/env python3
"""ONE-SHOT final test evaluation. Coordinator runs this ONCE after freeze.

Refuses to run without --i-confirm-frozen. Loads frozen dev-trained ridge
models (models/frozen_*.npz) + results/frozen_config.json, evaluates the
5 reserved participants, writes results/test_results.json with ALL
per-participant paired differences (n=5: Wilcoxon minimum two-sided
p=0.0625, so no p<0.05 claim is possible; no equivalence claim).
Median-pose baseline uses the dev median, recomputed below from the 17
development participants: no standalone median-pose artefact is stored
(the frozen .npz files hold y_mu, the mean pose, not the median).
"""
import argparse, itertools, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from config import ANGLE_NAMES, DEV_SUBJECTS, PRIMARY_COLS, SEED, TEST_SUBJECTS
from decoder import joint_metrics
from features import build_dataset
from loader import load_recordings


def load_model(name):
    d = np.load(ROOT / "models" / f"frozen_{name}.npz")
    chans = [int(c) for c in d["channels"]]
    cols = [b * 7 + c for b in range(3) for c in chans]
    return lambda X: ((X[:, cols] - d["mu"]) / d["sd"]) @ d["W"] + d["y_mu"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--i-confirm-frozen", action="store_true",
                    help="confirm config/channels frozen before touching test")
    args = ap.parse_args()
    if not args.i_confirm_frozen:
        sys.exit("REFUSED: pass --i-confirm-frozen only after coordinator freeze. "
                 "Test set must be evaluated once.")
    cfg = json.loads((ROOT / "results" / "frozen_config.json").read_text())
    assert cfg["test_subjects_reserved"] == TEST_SUBJECTS
    # dev median pose baseline (fit on dev only)
    dev_recs, _ = load_recordings(subjects=set(DEV_SUBJECTS))
    dev_ds = build_dataset(dev_recs, lag_ms=cfg["lag_ms"])
    median_pose = np.median(dev_ds["Y"], axis=0)

    recs, log = load_recordings(subjects=set(TEST_SUBJECTS))
    assert {r.subject for r in recs} == set(TEST_SUBJECTS)
    ds = build_dataset(recs, lag_ms=cfg["lag_ms"])
    X, Y, subj = ds["X"], ds["Y"], ds["meta"][:, 0].astype(int)
    preds = {"ridge7": load_model("ridge7")(X), "ridge3": load_model("ridge3")(X),
             "median_pose": np.tile(median_pose, (len(Y), 1)),
             "persistence": ds["persist"]}
    out = {"config": cfg, "audit_log": log, "n_windows": int(len(Y)),
           "models": {}, "note": "n=5 participants; report all paired diffs; "
           "Wilcoxon min two-sided p=0.0625; no equivalence claim"}
    per_part = {}
    for name, P in preds.items():
        pp = {}
        for s in TEST_SUBJECTS:
            m = subj == s
            mae, rmse, r2 = joint_metrics(Y[m], P[m])
            pp[str(s)] = {"primary_mae_deg": float(mae[PRIMARY_COLS].mean()),
                          "all18_mae_deg": float(mae.mean()),
                          "per_joint_mae_deg": {ANGLE_NAMES[j]: float(mae[j]) for j in range(18)},
                          "per_joint_rmse_deg": {ANGLE_NAMES[j]: float(rmse[j]) for j in range(18)},
                          "per_joint_r2": {ANGLE_NAMES[j]: float(r2[j]) for j in range(18)}}
        per_part[name] = pp
        out["models"][name] = {
            "macro_primary_mae_deg": float(np.mean([pp[str(s)]["primary_mae_deg"] for s in TEST_SUBJECTS])),
            "macro_all18_mae_deg": float(np.mean([pp[str(s)]["all18_mae_deg"] for s in TEST_SUBJECTS])),
            "per_participant": pp}
    diffs = [per_part["ridge3"][str(s)]["primary_mae_deg"]
             - per_part["ridge7"][str(s)]["primary_mae_deg"] for s in TEST_SUBJECTS]
    r = np.random.default_rng(SEED)
    boot = np.array(diffs)[r.integers(0, 5, (4000, 5))].mean(1)
    out["paired_diff_3minus7_primary_mae_deg"] = {
        "per_participant": {str(s): float(d) for s, d in zip(TEST_SUBJECTS, diffs)},
        "mean": float(np.mean(diffs)),
        "bootstrap95_participant": [float(np.percentile(boot, 2.5)),
                                    float(np.percentile(boot, 97.5))],
        "effect_size_dz": float(np.mean(diffs) / (np.std(diffs, ddof=1) + 1e-12))}
    (ROOT / "results" / "test_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v["macro_primary_mae_deg"] for k, v in out["models"].items()}, indent=2))
    print("paired diffs 3-7:", out["paired_diff_3minus7_primary_mae_deg"])


if __name__ == "__main__":
    main()
