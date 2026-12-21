"""V2 7ch GRU, 3 seeds, dev LOSO only. Test participants excluded (asserted).

This is the seed-variance counterpart to the clean 3ch run
(train_v2_3ch_clean_loso.py, seeds 0/1/2, 15.72 +/- 0.05 deg). The
original v2 7ch number (15.49 deg) was single-seed, so the 3ch-vs-7ch
cost could not be separated from 7ch seed noise. Protocol and budget
are imported unchanged from train_v2_3ch_clean_loso.py (hidden 96,
dropout 0.25, AdamW lr 1e-3 wd 1e-4, cosine over 60 epochs, Huber
beta 0.5 on standardised angles, batch 256, grad clip 1.0, early stop
patience 8 on the next dev participant in the list, excluded from fold
training; standardisation from the training fold only). The only
difference from the 3ch run is the input: data/v2_dev_features.npz,
108 features/subwindow from all 7 channels (multi-band covariance
trace-normalised by the 7ch trace + log trace + log RMS/MAV/WL).

GPU required: aborts if CUDA is unavailable (no silent CPU training).
Saves results/v2_7ch_multiseed_results.json +
results/v2_7ch_multiseed_preds.npz (preds gitignored via *.npz).
Run on laptop GPU:
  python scripts/train_v2_7ch_multiseed_loso.py [features.npz] [seeds]
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent


def _load_clean_module():
    spec = importlib.util.spec_from_file_location(
        "train_v2_3ch_clean_loso",
        ROOT / "scripts" / "train_v2_3ch_clean_loso.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load_clean_module()
DEV, TEST, SEEDS = M.DEV, M.TEST, [0, 1, 2]


def main():
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA unavailable: refusing to CPU-train the production run. "
            "Run on the laptop GPU (RTX 4050).")
    path = sys.argv[1] if len(sys.argv) > 1 else \
        str(ROOT / "data" / "v2_dev_features.npz")
    seeds = [int(a) for a in sys.argv[2].split(",")] if len(sys.argv) > 2 \
        else SEEDS
    d = np.load(path)
    X, Y, meta = d["X"], d["Y"], d["meta"]
    subj = meta[:, 0].astype(int)
    assert not set(subj) & set(TEST), "TEST LEAK"
    assert sorted(set(subj.tolist())) == DEV
    assert X.shape[1:] == (8, 108), X.shape
    gpu = torch.cuda.get_device_name(0)
    print("device", gpu, "X", X.shape, "seeds", seeds, flush=True)

    per_seed, preds_all = {}, {}
    t_start = time.time()
    for seed in seeds:
        per, fold_info, preds = {}, {}, np.zeros_like(Y)
        t0 = time.time()
        for fi, s in enumerate(DEV):
            val_s = DEV[(fi + 1) % len(DEV)]
            tr = (subj != s) & (subj != val_s)
            va = subj == val_s
            te = subj == s
            model, mu, sd, ymu, ysd, best, eps = M.train_fold(
                X[tr], Y[tr], X[va], Y[va], seed=seed)
            p = M.predict(model, X[te], mu, sd, ymu, ysd)
            preds[te] = p
            per[s] = float(np.abs(p - Y[te]).mean())
            fold_info[str(s)] = {"val_participant": val_s,
                                 "epochs_run": eps,
                                 "best_val_mae_deg": float(best)}
            print(f"seed {seed} fold {s} val {val_s} epochs {eps} "
                  f"MAE {per[s]:.3f}", flush=True)
        macro = float(np.mean(list(per.values())))
        per_seed[seed] = {
            "macro_primary_mae_deg": macro,
            "per_participant_mae_deg": {str(s): per[s] for s in DEV},
            "per_joint": M.per_joint(preds, Y, subj),
            "folds": fold_info,
            "runtime_s": time.time() - t0,
        }
        preds_all[f"preds_seed{seed}"] = preds
        print(f"seed {seed} MACRO {macro:.4f}", flush=True)

    macros = [per_seed[s]["macro_primary_mae_deg"] for s in seeds]
    mean_per = {s: float(np.mean(
        [per_seed[seed]["per_participant_mae_deg"][str(s)]
         for seed in seeds])) for s in DEV}
    mean_macro = float(np.mean(macros))
    rng = np.random.default_rng(20261220)

    # Comparators: clean 3ch GRU (same seeds) and v1 ridge 7ch, dev LOSO.
    clean3 = json.loads(
        (ROOT / "results" / "v2_3ch_clean_results.json").read_text())
    clean3_per_seed = {
        int(seed): {int(s): v for s, v in
                    clean3["per_seed"][seed]
                    ["per_participant_mae_deg"].items()}
        for seed in clean3["per_seed"]}
    clean3_mean_per = {int(s): v for s, v in
                       clean3["per_participant_mae_deg_mean_over_seeds"]
                       .items()}
    assert sorted(clean3_mean_per) == DEV
    dev_res = json.loads((ROOT / "results" / "dev_results.json").read_text())
    ridge7_per = {int(s): v["primary_mae_deg"] for s, v in
                  dev_res["models"]["ridge7"]["per_participant"].items()}
    assert sorted(ridge7_per) == DEV
    v2_old = json.loads((ROOT / "results" / "v2_dev_results.json")
                        .read_text())
    old7_macro = v2_old["configs"]["gru_riem_7ch"]["macro_primary_mae_deg"]

    # Seed-matched 3ch-7ch cost: per participant, average the paired
    # difference over matched seeds, then participant-bootstrap.
    matched = {}
    for s in DEV:
        diffs = [clean3_per_seed[seed][s]
                 - per_seed[seed]["per_participant_mae_deg"][str(s)]
                 for seed in seeds if seed in clean3_per_seed]
        matched[s] = float(np.mean(diffs))
    matched_vals = list(matched.values())

    out = {
        "protocol": "v2 7ch GRU dev LOSO only (17 participants), "
                    "3 seeds matching the clean 3ch protocol exactly; "
                    "test [5,14,15,18,20] never loaded/evaluated",
        "channels_0based": list(range(7)),
        "feature_provenance": "data/v2_dev_features.npz: 3 bands x "
                              "(28 upper-tri 7x7 covariance normalised "
                              "by 7ch trace + log10 7ch trace) + log "
                              "RMS/MAV/WL of 7 channels = 108/subwindow",
        "n_features_per_subwindow": 108,
        "n_subwindows": 8,
        "n_windows": int(len(X)),
        "gpu": gpu,
        "torch_version": torch.__version__,
        "seeds": seeds,
        "per_seed": {str(s): per_seed[s] for s in seeds},
        "macro_primary_mae_deg_mean_over_seeds": mean_macro,
        "macro_primary_mae_deg_std_over_seeds":
            float(np.std(macros, ddof=1)) if len(macros) > 1 else 0.0,
        "macro_primary_mae_deg_per_seed": macros,
        "per_participant_mae_deg_mean_over_seeds":
            {str(s): mean_per[s] for s in DEV},
        "bootstrap95_participant_macro_mean_over_seeds":
            M.bootstrap_ci(list(mean_per.values()), rng),
        "previous_single_seed_7ch": {
            "macro_primary_mae_deg": old7_macro,
            "note": "v2_dev_results.json gru_riem_7ch, seed 0 only; "
                    "seed 0 here reruns the identical protocol, any "
                    "difference is GPU nondeterminism, not a protocol "
                    "change",
            "seed0_rerun_macro_primary_mae_deg":
                per_seed[0]["macro_primary_mae_deg"] if 0 in per_seed
                else None,
        },
        "paired_clean3ch_minus_7ch": {
            "comparator": "v2 clean 3ch GRU, seeds 0/1/2, dev LOSO",
            "comparator_macro_primary_mae_deg_mean_over_seeds":
                clean3["macro_primary_mae_deg_mean_over_seeds"],
            "comparator_macro_primary_mae_deg_std_over_seeds":
                clean3["macro_primary_mae_deg_std_over_seeds"],
            "seed_matched_mean_over_seeds": {
                "mean_diff_deg": float(np.mean(matched_vals)),
                "bootstrap95_participant":
                    M.bootstrap_ci(matched_vals, rng),
                "per_participant_diff_deg":
                    {str(s): matched[s] for s in DEV},
                "participants_where_3ch_better":
                    int(sum(1 for v in matched_vals if v < 0)),
                "n_participants": len(matched_vals),
                "note": "positive = dropping 7->3 channels costs MAE; "
                        "participant-bootstrap CI does not include "
                        "residual seed variance beyond the 3 matched "
                        "seeds averaged per participant",
            },
            "mean_over_seeds_unmatched":
                M.paired(clean3_mean_per, mean_per, rng),
            "per_seed_mean_diff_deg": {
                str(seed): float(np.mean([
                    clean3_per_seed[seed][s]
                    - per_seed[seed]["per_participant_mae_deg"][str(s)]
                    for s in DEV]))
                for seed in seeds if seed in clean3_per_seed},
        },
        "paired_vs_ridge_7ch": {
            "comparator_macro_primary_mae_deg":
                dev_res["models"]["ridge7"]["macro_primary_mae_deg"],
            "comparator_note": "v1 ridge 7ch, dev LOSO",
            "mean_over_seeds": M.paired(mean_per, ridge7_per, rng),
        },
        "runtime_s_total": time.time() - t_start,
        "runtime_note": "runtime_s/runtime_s_total are wall-clock "
                        "elapsed seconds (time.time()), not compute "
                        "time; they include any laptop sleep/suspend/"
                        "pause while the process waited to resume. "
                        "A seed far slower than the others at similar "
                        "epoch counts indicates a wall-clock gap, not "
                        "extra training work.",
        "limits": [
            "dev LOSO only; no test claim (test already spent on v1)",
            "early-stop val participant excluded from fold training "
            "(15 train participants per fold, as in clean 3ch)",
            "covariance trace-normalised upper triangle, not full "
            "Riemannian tangent-space mapping",
            "3 seeds quantify seed variance coarsely; std over 3 "
            "seeds is itself noisy",
        ],
    }
    (ROOT / "results").mkdir(exist_ok=True)
    np.savez_compressed(ROOT / "results" / "v2_7ch_multiseed_preds.npz",
                        Y=Y, meta=meta, **preds_all)
    with open(ROOT / "results" / "v2_7ch_multiseed_results.json",
              "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({
        "per_seed_macro": macros,
        "mean_macro": mean_macro,
        "std_over_seeds": out["macro_primary_mae_deg_std_over_seeds"],
        "clean3ch_minus_7ch_seed_matched_deg":
            out["paired_clean3ch_minus_7ch"]
            ["seed_matched_mean_over_seeds"]["mean_diff_deg"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
