"""V2 CLEAN 3ch GRU, dev LOSO only. Test participants excluded (asserted).

Features must come from extract_v2_3ch_clean_features.py: covariance,
trace/log-trace and RMS/MAV/WL recomputed from channels 3+4+7 (1-based,
0-based [2,3,6]) only. This is the valid rerun replacing the withdrawn
15.79 deg result, which subset 7-channel-normalised features.

Protocol/budget identical to the v2 7ch run (train_v2_loso.py):
hidden 96, dropout 0.25, AdamW lr 1e-3 wd 1e-4, cosine schedule over
60 epochs, Huber (SmoothL1 beta 0.5) on standardised angles, batch 256,
grad clip 1.0, early stop patience 8 on one held-out dev participant
inside each fold (next in list, excluded from fold training),
standardisation from the training fold only. Seed 0 matches the 7ch
run's seed; seeds 1 and 2 quantify seed variance.

GPU required: aborts if CUDA is unavailable (no silent CPU training).
Saves results/v2_3ch_clean_results.json + results/v2_3ch_clean_preds.npz.
Run on laptop GPU:
  python scripts/train_v2_3ch_clean_loso.py data/v2_3ch_clean_dev_features.npz
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DEV = [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 19, 21, 22]
TEST = [5, 14, 15, 18, 20]
CH3_0BASED = [2, 3, 6]
SEEDS = [0, 1, 2]
JOINT_NAMES = ["MCP2_F", "PIP2_F", "MCP3_F", "PIP3_F",
               "MCP4_F", "PIP4_F", "MCP5_F", "PIP5_F"]


class Model(nn.Module):
    def __init__(self, d_in, hidden=96, drop=0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(),
                                  nn.Dropout(drop))
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden, 8))

    def forward(self, x):
        h, _ = self.gru(self.proj(x))
        return self.head(h[:, -1])


def train_fold(Xtr, Ytr, Xva, Yva, seed=0, epochs=60):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda"  # asserted available in main(); never CPU
    mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(0)
    sd = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
    ymu, ysd = Ytr.mean(0), Ytr.std(0) + 1e-6

    def T(X, Y=None):
        x = torch.tensor((X - mu) / sd, dtype=torch.float32)
        return x if Y is None else (
            x, torch.tensor((Y - ymu) / ysd, dtype=torch.float32))

    Xtr_t, Ytr_t = T(Xtr, Ytr)
    Xva_t, _ = T(Xva, Yva)
    model = Model(Xtr.shape[-1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.SmoothL1Loss(beta=0.5)  # Huber on standardised angles
    best, best_state, bad = 1e9, None, 0
    n = len(Xtr_t)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            xb, yb = Xtr_t[b].to(dev), Ytr_t[b].to(dev)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = torch.cat([model(Xva_t[i:i + 1024].to(dev)).cpu()
                            for i in range(0, len(Xva_t), 1024)])
            mae = (pv * torch.tensor(ysd) + torch.tensor(ymu)
                   - torch.tensor(Yva)).abs().mean().item()
        if mae < best - 1e-4:
            best, bad = mae, 0
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, mu, sd, ymu, ysd, best, ep + 1


def predict(model, X, mu, sd, ymu, ysd):
    dev = next(model.parameters()).device
    x = torch.tensor((X - mu) / sd, dtype=torch.float32)
    with torch.no_grad():
        p = torch.cat([model(x[i:i + 1024].to(dev)).cpu()
                       for i in range(0, len(x), 1024)]).numpy()
    return p * ysd + ymu


def per_joint(preds, Y, subj):
    pj = {}
    for j, nm in enumerate(JOINT_NAMES):
        maes, r2s = [], []
        for s in DEV:
            m = subj == s
            maes.append(np.abs(preds[m, j] - Y[m, j]).mean())
            ss = 1 - ((preds[m, j] - Y[m, j]) ** 2).sum() / \
                ((Y[m, j] - Y[m, j].mean()) ** 2).sum()
            r2s.append(ss)
        pj[nm] = {"mae_deg": float(np.mean(maes)),
                  "r2_macro": float(np.mean(r2s))}
    return pj


def bootstrap_ci(values, rng, n_boot=10000):
    """Participant-level bootstrap 95% CI of the mean."""
    v = np.asarray(values, dtype=float)
    draws = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return [float(np.percentile(draws, 2.5)),
            float(np.percentile(draws, 97.5))]


def paired(per_participant, comparator_per_participant, rng):
    diffs = {s: per_participant[s] - comparator_per_participant[s]
             for s in per_participant}
    vals = list(diffs.values())
    return {
        "mean_diff_deg": float(np.mean(vals)),
        "bootstrap95_participant": bootstrap_ci(vals, rng),
        "per_participant_diff_deg": {str(s): float(d)
                                     for s, d in diffs.items()},
        "better_participants": int(sum(1 for d in vals if d < 0)),
        "n_participants": len(vals),
    }


def main():
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA unavailable: refusing to CPU-train the production run. "
            "Run on the laptop GPU (RTX 4050).")
    root = Path(__file__).resolve().parent.parent
    path = sys.argv[1] if len(sys.argv) > 1 else \
        str(root / "data" / "v2_3ch_clean_dev_features.npz")
    seeds = [int(a) for a in sys.argv[2].split(",")] if len(sys.argv) > 2 \
        else SEEDS
    d = np.load(path)
    X, Y, meta = d["X"], d["Y"], d["meta"]
    subj = meta[:, 0].astype(int)
    assert not set(subj) & set(TEST), "TEST LEAK"
    assert sorted(set(subj.tolist())) == DEV
    assert X.shape[1:] == (8, 30), X.shape
    gpu = torch.cuda.get_device_name(0)
    print("device", gpu, "X", X.shape, "seeds", seeds, flush=True)

    per_seed = {}
    preds_all = {}
    t_start = time.time()
    for seed in seeds:
        per, fold_info, preds = {}, {}, np.zeros_like(Y)
        t0 = time.time()
        for fi, s in enumerate(DEV):
            val_s = DEV[(fi + 1) % len(DEV)]
            tr = (subj != s) & (subj != val_s)
            va = subj == val_s
            te = subj == s
            model, mu, sd, ymu, ysd, best, eps = train_fold(
                X[tr], Y[tr], X[va], Y[va], seed=seed)
            p = predict(model, X[te], mu, sd, ymu, ysd)
            preds[te] = p
            per[s] = float(np.abs(p - Y[te]).mean())
            fold_info[str(s)] = {"val_participant": val_s, "epochs_run": eps,
                                 "best_val_mae_deg": float(best)}
            print(f"seed {seed} fold {s} val {val_s} epochs {eps} "
                  f"MAE {per[s]:.3f}", flush=True)
        macro = float(np.mean(list(per.values())))
        per_seed[seed] = {
            "macro_primary_mae_deg": macro,
            "per_participant_mae_deg": {str(s): per[s] for s in DEV},
            "per_joint": per_joint(preds, Y, subj),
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

    # Comparators from existing dev results (same 17 participants).
    rng = np.random.default_rng(20261220)
    v2 = json.loads((root / "results" / "v2_dev_results.json").read_text())
    gru7_per = {int(s): v for s, v in
                v2["configs"]["gru_riem_7ch"]
                ["per_participant_mae_deg"].items()}
    dev_res = json.loads((root / "results" / "dev_results.json").read_text())
    ridge3_per = {int(s): v["primary_mae_deg"] for s, v in
                  dev_res["models"]["ridge3_best"]["per_participant"].items()}
    assert sorted(gru7_per) == DEV and sorted(ridge3_per) == DEV

    out = {
        "protocol": "v2 CLEAN 3ch GRU dev LOSO only (17 participants); "
                    "test [5,14,15,18,20] never loaded/evaluated",
        "channels_0based": CH3_0BASED,
        "channels_1based": [c + 1 for c in CH3_0BASED],
        "feature_provenance": "recomputed from the 3 selected channels "
                              "only (sliced before filtering); 3x3 "
                              "covariance normalised by 3ch trace, "
                              "log10 3ch trace, log RMS/MAV/WL of the "
                              "3 channels; zero 7ch information",
        "n_features_per_subwindow": 30,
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
            bootstrap_ci(list(mean_per.values()), rng),
        "paired_vs_gru_7ch": {
            "comparator_macro_primary_mae_deg":
                v2["configs"]["gru_riem_7ch"]["macro_primary_mae_deg"],
            "comparator_note": "v2 GRU 7ch, single seed 0, same protocol",
            "mean_over_seeds": paired(mean_per, gru7_per, rng),
            "seed0_only": paired(
                {s: per_seed[0]["per_participant_mae_deg"][str(s)]
                 for s in DEV}, gru7_per, rng) if 0 in per_seed else None,
        },
        "paired_vs_ridge_3ch": {
            "comparator_macro_primary_mae_deg":
                dev_res["models"]["ridge3_best"]["macro_primary_mae_deg"],
            "comparator_note": "v1 ridge best-3 (channels 3+4+7), dev LOSO",
            "mean_over_seeds": paired(mean_per, ridge3_per, rng),
            "seed0_only": paired(
                {s: per_seed[0]["per_participant_mae_deg"][str(s)]
                 for s in DEV}, ridge3_per, rng) if 0 in per_seed else None,
        },
        "runtime_s_total": time.time() - t_start,
        "limits": [
            "dev LOSO only; no test claim",
            "early-stop val participant excluded from fold training "
            "(15 train participants per fold, as in v2 7ch)",
            "covariance trace-normalised upper triangle, not full "
            "Riemannian tangent-space mapping",
            "7ch comparator is single-seed; paired CIs are "
            "participant-bootstrap and do not include comparator "
            "seed variance",
        ],
    }
    (root / "results").mkdir(exist_ok=True)
    np.savez_compressed(root / "results" / "v2_3ch_clean_preds.npz",
                        Y=Y, meta=meta, **preds_all)
    with open(root / "results" / "v2_3ch_clean_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({
        "per_seed_macro": macros,
        "mean_macro": mean_macro,
        "paired_vs_7ch_mean_diff":
            out["paired_vs_gru_7ch"]["mean_over_seeds"]["mean_diff_deg"],
        "paired_vs_ridge3_mean_diff":
            out["paired_vs_ridge_3ch"]["mean_over_seeds"]["mean_diff_deg"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
