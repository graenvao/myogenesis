"""Unseen-activity generalisation, dev participants only.

Every headline number so far (v1 ridge, v2 GRU) is leave-one-
participant-out with the SAME 26 ADLs in train and test: interpolation
inside a fixed task set. This script asks the orthogonal question:
train on a subset of activities, test on activities never seen in
training (participants ARE seen, on other activities). A second,
harder ridge-only evaluation holds out participant AND activity group
simultaneously.

Activity groups were defined from ADL names only (descriptor Table 1,
via Salatiello & Giese 2021 Table I) BEFORE any model was run here,
grouping by grasp/task type so a held-out group is a coherent family,
not a random sprinkle of near-duplicates:

  pinch_small_objects : 1 coin->purse, 2 zip, 3 coin purse->table,
                        12 buttons, 18 paper clip
  turn_torque         : 6 screwdriver, 7 nut on bolt, 8 key in lock,
                        9 door handle, 11 jar lid
  large_grasp_pour    : 5 iron, 20 phone, 21 milk carton pour,
                        22 jug pour, 23 glass pour
  dexterous_daily     : 10 shoelaces, 13 compression stockings,
                        14 knife cut clay, 15 spoon to mouth, 16 pen
  common_grasp_misc   : 4 wooden cubes, 17 fold paper/envelope,
                        19 keyboard, 24 toothpaste, 25 spray bottle,
                        26 cloth wipe

Models (all frozen v1/v2 protocols, no tuning on held-out ADLs):
  median_pose  median primary pose of the training activities
  ridge7/ridge3  v1 features (log RMS/MAV/WL, 200 ms trailing window,
               100 ms lag), alpha 100, channels 7 / spots 3+4+7
  gru7/gru3    v2 GRU (train_v2_3ch_clean_loso.py protocol imported
               unchanged), seeds 0/1/2; early stop on one held-out
               TRAINING activity (lowest-numbered train ADL, excluded
               from gradient training) so early stopping never sees
               the test activities. Ridge/median train on all train
               ADLs (no early stop needed), a small disclosed
               asymmetry in GRU's disfavour.

Also ridge+median only: leave-one-ADL-out (26 folds) and double
holdout (leave-one-participant-out x leave-activity-group-out,
17 x 5 folds; GRU double holdout = 85 folds/seed, not run).

Metric: primary MAE (deg, 8 non-thumb MCP/PIP joints), macro over the
17 dev participants (each participant's windows are tested exactly
once across the 5 group folds), participant-bootstrap 95% CI.
Test participants [5,14,15,18,20] are never loaded (asserted).
GPU required for GRU part: aborts if CUDA unavailable unless
--ridge-only is passed explicitly (never silent CPU GRU training).

Inputs: data/v2_dev_features.npz, data/v2_3ch_clean_dev_features.npz,
and v1 ridge features (data/v1_dev_ridge_features.npz with X (n,21),
Y (n,8) primary, meta (n,4); build with --build-ridge-features from
the raw .mat files, dev only). All three must share identical
meta/Y (asserted) so every model sees the same 85,465 windows.
Saves results/unseen_activity_results.json +
results/unseen_activity_preds.npz (gitignored).
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEV = [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 19, 21, 22]
TEST = [5, 14, 15, 18, 20]
CH3 = [2, 3, 6]
JOINT_NAMES = ["MCP2_F", "PIP2_F", "MCP3_F", "PIP3_F",
               "MCP4_F", "PIP4_F", "MCP5_F", "PIP5_F"]
ADL_NAMES = {
    1: "Coin: from table to change purse", 2: "Zip: open and close",
    3: "Coin: from change purse to table",
    4: "Wooden cube: pick and place (twice)",
    5: "Iron: pick and place",
    6: "Screwdriver: grasp and screw 360 deg",
    7: "Nut: grasp and screw onto bolt",
    8: "Key: grasp, insert into lock, and turn 180 deg",
    9: "Door handle: turn 30 deg", 10: "Shoelaces: tie",
    11: "Jar lid: grasp, unscrew, and place (twice)",
    12: "Button: pass through buttonholes (twice)",
    13: "Compression stockings: apply to left arm",
    14: "Knife: cut piece of clay",
    15: "Spoon: bring to mouth (five times)",
    16: "Pen: pick, write own name, and place",
    17: "Paper sheet: fold and insert into envelope",
    18: "Paper clip: put on envelope", 19: "Keyboard: type",
    20: "Phone: grasp, bring to ear, and place",
    21: "Milk carton: pour content into jug",
    22: "Jug: pour content into glass",
    23: "Glass: pour content into jug",
    24: "Toothpaste tube: squeeze content on toothbrush",
    25: "Spray bottle: spray content on table",
    26: "Cloth: wipe table (5 sec)",
}
GROUPS = {
    "pinch_small_objects": [1, 2, 3, 12, 18],
    "turn_torque": [6, 7, 8, 9, 11],
    "large_grasp_pour": [5, 20, 21, 22, 23],
    "dexterous_daily": [10, 13, 14, 15, 16],
    "common_grasp_misc": [4, 17, 19, 24, 25, 26],
}
assert sorted(a for g in GROUPS.values() for a in g) == list(range(1, 27))


def load_clean_module():
    spec = importlib.util.spec_from_file_location(
        "train_v2_3ch_clean_loso",
        ROOT / "scripts" / "train_v2_3ch_clean_loso.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_ridge_features(out_path):
    """v1 ridge features for dev only, from raw .mat (lag 100 ms)."""
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from config import DEV_SUBJECTS, PRIMARY_COLS, TEST_SUBJECTS
    from features import build_dataset
    from loader import load_recordings
    assert not set(DEV_SUBJECTS) & set(TEST_SUBJECTS)
    recs, log = load_recordings(subjects=set(DEV_SUBJECTS))
    assert {r.subject for r in recs} <= set(DEV_SUBJECTS)
    ds = build_dataset(recs, lag_ms=100)
    X = ds["X"].astype(np.float32)
    Y = ds["Y"][:, PRIMARY_COLS].astype(np.float32)
    meta = ds["meta"].astype(np.float64)
    assert not set(meta[:, 0].astype(int)) & set(TEST)
    np.savez_compressed(out_path, X=X, Y=Y, meta=meta)
    print("built", out_path, X.shape, "audit:", log, flush=True)


class RidgePrimary:
    """Closed-form ridge, v1 protocol (alpha 100, train-only scaling)."""

    def __init__(self, channels, alpha=100.0):
        self.cols = [b * 7 + c for b in range(3) for c in channels]
        self.alpha = alpha

    def fit(self, X, Y):
        Xc = X[:, self.cols].astype(np.float64)
        self.mu_, self.sd_ = Xc.mean(0), Xc.std(0)
        self.sd_[self.sd_ < 1e-9] = 1.0
        Z = (Xc - self.mu_) / self.sd_
        self.y_mu_ = Y.mean(0).astype(np.float64)
        A = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        self.W_ = np.linalg.solve(A, Z.T @ (Y - self.y_mu_))
        return self

    def predict(self, X):
        Z = (X[:, self.cols].astype(np.float64) - self.mu_) / self.sd_
        return (Z @ self.W_ + self.y_mu_).astype(np.float32)


def bootstrap_ci(values, rng, n_boot=10000):
    v = np.asarray(values, dtype=float)
    draws = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return [float(np.percentile(draws, 2.5)),
            float(np.percentile(draws, 97.5))]


def summarise(preds, Y, meta, rng):
    """Macro-over-participant primary MAE + breakdowns. preds cover
    every window exactly once (asserted by caller via coverage)."""
    subj, adl = meta[:, 0].astype(int), meta[:, 1].astype(int)
    per_part = {s: float(np.abs(preds[subj == s] - Y[subj == s]).mean())
                for s in DEV}
    per_adl = {}
    for a in range(1, 27):
        vals = [float(np.abs(preds[(subj == s) & (adl == a)]
                             - Y[(subj == s) & (adl == a)]).mean())
                for s in DEV if ((subj == s) & (adl == a)).any()]
        per_adl[str(a)] = {"adl_name": ADL_NAMES[a],
                           "mae_deg_macro_over_participants":
                               float(np.mean(vals)),
                           "n_participants": len(vals)}
    per_joint = {}
    for j, nm in enumerate(JOINT_NAMES):
        maes, r2s = [], []
        for s in DEV:
            m = subj == s
            maes.append(np.abs(preds[m, j] - Y[m, j]).mean())
            r2s.append(1 - ((preds[m, j] - Y[m, j]) ** 2).sum()
                       / ((Y[m, j] - Y[m, j].mean()) ** 2).sum())
        per_joint[nm] = {"mae_deg": float(np.mean(maes)),
                         "r2_macro": float(np.mean(r2s))}
    per_group = {}
    for g, adls in GROUPS.items():
        m = np.isin(adl, adls)
        vals = [float(np.abs(preds[(subj == s) & m]
                             - Y[(subj == s) & m]).mean()) for s in DEV]
        per_group[g] = {"adls": adls,
                        "mae_deg_macro_over_participants":
                            float(np.mean(vals)),
                        "n_windows": int(m.sum())}
    return {
        "macro_primary_mae_deg": float(np.mean(list(per_part.values()))),
        "bootstrap95_participant":
            bootstrap_ci(list(per_part.values()), rng),
        "per_participant_mae_deg": {str(s): per_part[s] for s in DEV},
        "per_activity_group": per_group,
        "per_adl": per_adl,
        "per_joint": per_joint,
    }


def paired(a_per, b_per, rng):
    diffs = {s: a_per[s] - b_per[s] for s in a_per}
    vals = list(diffs.values())
    return {"mean_diff_deg": float(np.mean(vals)),
            "bootstrap95_participant": bootstrap_ci(vals, rng),
            "per_participant_diff_deg": {str(s): float(d)
                                         for s, d in diffs.items()},
            "better_participants": int(sum(1 for v in vals if v < 0)),
            "n_participants": len(vals)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ridge-only", action="store_true",
                    help="explicitly skip GRU (default: GRU on GPU, "
                         "abort if CUDA unavailable)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--build-ridge-features", action="store_true")
    ap.add_argument("--skip-ridge", action="store_true",
                    help="skip ridge models (e.g. ridge feature file "
                         "not present on the GPU machine; ridge is "
                         "closed-form CPU and can be merged from a "
                         "ridge-only run with --merge-ridge-from)")
    ap.add_argument("--merge-ridge-from", default=None,
                    help="unseen_activity_results.json from a "
                         "--ridge-only run; its ridge sections are "
                         "merged in with provenance recorded")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    t_start = time.time()

    ridge_path = ROOT / "data" / "v1_dev_ridge_features.npz"
    if args.build_ridge_features or (not ridge_path.exists()
                                     and not args.skip_ridge):
        build_ridge_features(ridge_path)
    d7 = np.load(ROOT / "data" / "v2_dev_features.npz")
    d3 = np.load(ROOT / "data" / "v2_3ch_clean_dev_features.npz")
    X7, X3 = d7["X"], d3["X"]
    Y, meta = d7["Y"], d7["meta"]
    XR = None
    if not args.skip_ridge:
        dr = np.load(ridge_path)
        XR = dr["X"]
        assert np.array_equal(dr["meta"], meta), "meta misalignment"
        assert np.allclose(dr["Y"], Y), "Y misalignment"
    for d in (d3,):
        assert np.array_equal(d["meta"], meta), "meta misalignment"
        assert np.allclose(d["Y"], Y), "Y misalignment"
    subj, adl = meta[:, 0].astype(int), meta[:, 1].astype(int)
    assert not set(subj) & set(TEST), "TEST LEAK"
    assert sorted(set(subj.tolist())) == DEV
    assert X7.shape[1:] == (8, 108) and X3.shape[1:] == (8, 30)
    if XR is not None:
        assert XR.shape[1] == 21
    print("windows", len(Y), "X7", X7.shape, "X3", X3.shape,
          "XR", None if XR is None else XR.shape, flush=True)
    rng = np.random.default_rng(20261220)
    preds_all = {}

    # ---- leave-activity-group-out: median + ridge ----
    def group_folds():
        for g, adls in GROUPS.items():
            te = np.isin(adl, adls)
            yield g, adls, ~te, te

    ridge_models = [] if args.skip_ridge else [
        ("ridge7", lambda: RidgePrimary(range(7))),
        ("ridge3", lambda: RidgePrimary(CH3))]
    for name, make in [("median_pose", None)] + ridge_models:
        preds = np.full_like(Y, np.nan)
        for g, adls, tr, te in group_folds():
            if make is None:
                preds[te] = np.median(Y[tr], axis=0)
            else:
                preds[te] = make().fit(XR[tr], Y[tr]).predict(XR[te])
            print(name, "group", g, "test windows", int(te.sum()),
                  flush=True)
        assert np.isfinite(preds).all()
        preds_all[name] = preds

    # ---- leave-activity-group-out: GRU 7ch / clean 3ch, multi-seed ----
    gru_info = {}
    if not args.ridge_only:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit(
                "CUDA unavailable: refusing to CPU-train GRU. Run on "
                "the laptop GPU or pass --ridge-only explicitly.")
        M = load_clean_module()
        gru_info = {"gpu": torch.cuda.get_device_name(0),
                    "torch_version": torch.__version__}
        print("device", gru_info["gpu"], flush=True)
        for name, X in [("gru7", X7), ("gru3_clean", X3)]:
            for seed in seeds:
                preds = np.full_like(Y, np.nan)
                fold_info = {}
                t0 = time.time()
                for g, adls, tr_all, te in group_folds():
                    train_adls = sorted(set(adl[tr_all].tolist()))
                    val_adl = train_adls[0]
                    va = adl == val_adl
                    tr = tr_all & ~va
                    assert not (set(adl[te].tolist()) & set(train_adls))
                    model, mu, sd, ymu, ysd, best, eps = M.train_fold(
                        X[tr], Y[tr], X[va], Y[va], seed=seed)
                    preds[te] = M.predict(model, X[te], mu, sd, ymu, ysd)
                    fold_info[g] = {"test_adls": adls,
                                    "val_adl_early_stop": int(val_adl),
                                    "epochs_run": eps,
                                    "best_val_mae_deg": float(best)}
                    print(name, "seed", seed, "group", g, "val_adl",
                          val_adl, "epochs", eps, flush=True)
                assert np.isfinite(preds).all()
                key = f"{name}_seed{seed}"
                preds_all[key] = preds
                gru_info[key] = {"folds": fold_info,
                                 "runtime_s": time.time() - t0}

    models = {}
    for name, preds in preds_all.items():
        models[name] = summarise(preds, Y, meta, rng)
        print(name, "MACRO",
              round(models[name]["macro_primary_mae_deg"], 4), flush=True)
    # seed-averaged GRU summaries (mean of per-seed macros + mean preds)
    for name in ("gru7", "gru3_clean"):
        keys = [f"{name}_seed{s}" for s in seeds
                if f"{name}_seed{s}" in models]
        if not keys:
            continue
        macros = [models[k]["macro_primary_mae_deg"] for k in keys]
        mean_per = {s: float(np.mean(
            [models[k]["per_participant_mae_deg"][str(s)] for k in keys]))
            for s in DEV}
        ens = np.mean([preds_all[k] for k in keys], axis=0)
        preds_all[f"{name}_seed_ensemble"] = ens
        models[name] = {
            "macro_primary_mae_deg_mean_over_seeds": float(np.mean(macros)),
            "macro_primary_mae_deg_std_over_seeds":
                float(np.std(macros, ddof=1)) if len(macros) > 1 else 0.0,
            "macro_primary_mae_deg_per_seed": macros,
            "per_participant_mae_deg_mean_over_seeds":
                {str(s): mean_per[s] for s in DEV},
            "bootstrap95_participant_macro_mean_over_seeds":
                bootstrap_ci(list(mean_per.values()), rng),
            "seed_ensemble_of_predictions": summarise(ens, Y, meta, rng),
        }

    def per_part_of(name):
        m = models[name]
        if "per_participant_mae_deg" in m:
            return {int(s): v for s, v in
                    m["per_participant_mae_deg"].items()}
        return {int(s): v for s, v in
                m["per_participant_mae_deg_mean_over_seeds"].items()}

    comparisons = {}
    for name in models:
        if name == "median_pose" or "_seed" in name:
            continue
        comparisons[f"{name}_minus_median_pose"] = paired(
            per_part_of(name), per_part_of("median_pose"), rng)
    if "gru7" in models and "gru3_clean" in models:
        comparisons["gru3_clean_minus_gru7"] = paired(
            per_part_of("gru3_clean"), per_part_of("gru7"), rng)
    if not args.skip_ridge:
        comparisons["ridge3_minus_ridge7"] = paired(
            per_part_of("ridge3"), per_part_of("ridge7"), rng)

    # ---- leave-one-ADL-out: median + ridge ----
    loao = {}
    for name, make in [("median_pose", None)] + ridge_models:
        preds = np.full_like(Y, np.nan)
        for a in range(1, 27):
            te, tr = adl == a, adl != a
            if make is None:
                preds[te] = np.median(Y[tr], axis=0)
            else:
                preds[te] = make().fit(XR[tr], Y[tr]).predict(XR[te])
        assert np.isfinite(preds).all()
        loao[name] = summarise(preds, Y, meta, rng)
        preds_all[f"loao_{name}"] = preds
        print("LOAO", name, "MACRO",
              round(loao[name]["macro_primary_mae_deg"], 4), flush=True)

    # ---- double holdout: LOSO x activity-group, median + ridge ----
    double = {}
    for name, make in [("median_pose", None)] + ridge_models:
        preds = np.full_like(Y, np.nan)
        for s in DEV:
            for g, adls in GROUPS.items():
                te = (subj == s) & np.isin(adl, adls)
                tr = (subj != s) & ~np.isin(adl, adls)
                if make is None:
                    preds[te] = np.median(Y[tr], axis=0)
                else:
                    preds[te] = make().fit(XR[tr], Y[tr]).predict(XR[te])
        assert np.isfinite(preds).all()
        double[name] = summarise(preds, Y, meta, rng)
        preds_all[f"double_holdout_{name}"] = preds
        print("DOUBLE", name, "MACRO",
              round(double[name]["macro_primary_mae_deg"], 4), flush=True)

    out = {
        "protocol": "leave-activity-group-out on 17 dev participants "
                    "(participants seen on other activities, test "
                    "activities never in training); plus leave-one-"
                    "ADL-out and double holdout (unseen participant x "
                    "unseen activity group) for ridge/median. Test "
                    "participants [5,14,15,18,20] never loaded.",
        "activity_groups_defined_before_running": {
            g: {"adls": adls,
                "adl_names": {str(a): ADL_NAMES[a] for a in adls}}
            for g, adls in GROUPS.items()},
        "grouping_basis": "ADL names from descriptor Table 1 (via "
                          "Salatiello & Giese 2021, arXiv:2104.14049, "
                          "Table I), grouped by grasp/task type before "
                          "any model run; not tuned on results",
        "n_windows": int(len(Y)),
        "n_participants": len(DEV),
        "gru": gru_info,
        "gru_seeds": seeds if not args.ridge_only else [],
        "leave_activity_group_out": models,
        "paired_comparisons_group_out": comparisons,
        "leave_one_adl_out_ridge_median": loao,
        "double_holdout_loso_x_group_ridge_median": double,
        "seen_activity_reference_not_directly_comparable": {
            "note": "LOSO (unseen participant, seen activities) dev "
                    "numbers from existing results; different split, "
                    "shown only to size the unseen-activity penalty",
            "ridge7_loso_deg": 16.666758237730335,
            "ridge3_loso_deg": 16.85702478109231,
            "median_pose_loso_deg": 18.475277216192055,
            "gru7_loso_single_seed_deg": 15.485043357400333,
            "gru3_clean_loso_mean_over_seeds_deg": 15.718420458774942,
        },
        "runtime_s_total": time.time() - t_start,
        "limits": [
            "participants are SEEN (on other ADLs) in group-out and "
            "LOAO; only double holdout tests unseen participant + "
            "unseen activity, and only for ridge/median",
            "GRU early-stops on one held-out training ADL excluded "
            "from gradient training; ridge/median use all train ADLs",
            "single trial per ADL per participant, fixed ascending "
            "ADL order: order/fatigue confounded with ADL identity",
            "held-out groups still share grasp primitives with train "
            "ADLs (e.g. other pinch tasks); this is unseen-activity, "
            "not unseen-grasp-family in an absolute sense",
            "ground-truth angles zero-phase filtered upstream; "
            "offline numbers bound real-time performance",
        ],
    }
    if args.merge_ridge_from:
        src = json.loads(Path(args.merge_ridge_from).read_text())
        assert src["n_windows"] == out["n_windows"]
        for name in ("ridge7", "ridge3"):
            out["leave_activity_group_out"][name] = \
                src["leave_activity_group_out"][name]
            out["leave_one_adl_out_ridge_median"][name] = \
                src["leave_one_adl_out_ridge_median"][name]
            out["double_holdout_loso_x_group_ridge_median"][name] = \
                src["double_holdout_loso_x_group_ridge_median"][name]
        for k, v in src["paired_comparisons_group_out"].items():
            out["paired_comparisons_group_out"].setdefault(k, v)
        out["ridge_provenance"] = (
            "ridge7/ridge3 sections merged from a --ridge-only run "
            "of this identical script/protocol (closed-form CPU "
            "ridge, deterministic; ridge feature file was not "
            "transferred to the GPU laptop). Median/GRU sections "
            "computed in this run; median values cross-checked "
            "identical between runs: " + str(
                abs(src["leave_activity_group_out"]["median_pose"]
                    ["macro_primary_mae_deg"]
                    - out["leave_activity_group_out"]["median_pose"]
                    ["macro_primary_mae_deg"]) < 1e-9))
    (ROOT / "results").mkdir(exist_ok=True)
    np.savez_compressed(ROOT / "results" / "unseen_activity_preds.npz",
                        Y=Y, meta=meta, **preds_all)
    with open(ROOT / "results" / "unseen_activity_results.json",
              "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({
        k: (v.get("macro_primary_mae_deg")
            or v.get("macro_primary_mae_deg_mean_over_seeds"))
        for k, v in models.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
