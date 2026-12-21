"""Freeze final v2 GRU artefacts per docs/PREREGISTRATION.md section 4.2.

Trains GRU 7ch and clean GRU 3ch, seeds 0/1/2 each, on the 16 KIN-MUS
development participants other than participant 22, who is the internal
early-stopping validation participant for every seed/channel set.
Test participants [5,14,15,18,20] are never loaded (asserted absent
from feature files). Hyperparameters identical to the LOSO scripts:
hidden 96, dropout 0.25, AdamW lr 1e-3 wd 1e-4, cosine over 60 epochs,
Huber/SmoothL1 beta 0.5 on standardised angles, batch 256, grad clip
1.0, early-stop patience 8. Prediction = unweighted mean of 3 seeds.

Weights + normalisation statistics are saved as .npz (plain arrays, no
pickle) under models/final_gru/ (git-ignored; distributed as release
assets). results/final_gru_freeze.json records SHA-256 per file and the
training environment. The seed ensemble is a new predictor: its
development performance is NOT claimed; participant-22 MAE below is an
internal early-stopping diagnostic only.

GPU required: aborts if CUDA unavailable (no silent CPU training).
Run on laptop GPU:
  python scripts/train_final_gru.py
"""
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DEV = [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 19, 21, 22]
TEST = [5, 14, 15, 18, 20]
VAL_PARTICIPANT = 22
SEEDS = [0, 1, 2]
JOINT_NAMES = ["MCP2_F", "PIP2_F", "MCP3_F", "PIP3_F",
               "MCP4_F", "PIP4_F", "MCP5_F", "PIP5_F"]
CONFIGS = {
    "gru7": {"features": "data/v2_dev_features.npz", "d_in": 108,
             "channels_0based": [0, 1, 2, 3, 4, 5, 6]},
    "gru3_clean": {"features": "data/v2_3ch_clean_dev_features.npz",
                   "d_in": 30, "channels_0based": [2, 3, 6]},
}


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


def train_one(Xtr, Ytr, Xva, Yva, seed=0, epochs=60):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda"
    mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(0)
    sd = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
    ymu, ysd = Ytr.mean(0), Ytr.std(0) + 1e-6
    Xtr_t = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    Ytr_t = torch.tensor((Ytr - ymu) / ysd, dtype=torch.float32)
    Xva_t = torch.tensor((Xva - mu) / sd, dtype=torch.float32)
    model = Model(Xtr.shape[-1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.SmoothL1Loss(beta=0.5)
    best, best_state, bad, ep = 1e9, None, 0, 0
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
    return model, mu, sd, ymu, ysd, float(best), ep + 1


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable: refusing CPU training. "
                         "Run on the laptop GPU (RTX 4050).")
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "models" / "final_gru"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol": "docs/PREREGISTRATION.md section 4.2",
        "val_participant": VAL_PARTICIPANT,
        "train_participants": [s for s in DEV if s != VAL_PARTICIPANT],
        "test_participants_excluded": TEST,
        "seeds": SEEDS,
        "prediction": "unweighted mean of 3 seed models per channel set",
        "ensemble_development_performance_claimed": False,
        "hyperparameters": {"hidden": 96, "dropout": 0.25,
                            "optimizer": "AdamW lr 1e-3 wd 1e-4",
                            "schedule": "cosine 60 epochs",
                            "loss": "SmoothL1 beta 0.5 standardised",
                            "batch": 256, "grad_clip": 1.0,
                            "early_stop_patience": 8},
        "environment": {"python": platform.python_version(),
                        "torch": torch.__version__,
                        "cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name(0),
                        "platform": platform.platform()},
        "models": {},
    }
    for name, cfg in CONFIGS.items():
        d = np.load(root / cfg["features"])
        X, Y, meta = d["X"], d["Y"], d["meta"]
        subj = meta[:, 0].astype(int)
        assert not set(subj) & set(TEST), "TEST LEAK"
        assert sorted(set(subj.tolist())) == DEV
        assert X.shape[1:] == (8, cfg["d_in"]), X.shape
        tr = subj != VAL_PARTICIPANT
        va = subj == VAL_PARTICIPANT
        entry = {"features": cfg["features"], "d_in": cfg["d_in"],
                 "channels_0based": cfg["channels_0based"], "seeds": {}}
        for seed in SEEDS:
            t0 = time.time()
            model, mu, sd, ymu, ysd, best, eps = train_one(
                X[tr], Y[tr], X[va], Y[va], seed=seed)
            fname = f"{name}_seed{seed}.npz"
            arrays = {f"weight::{k}": v.cpu().numpy()
                      for k, v in model.state_dict().items()}
            arrays.update({"mu": mu, "sd": sd, "ymu": ymu, "ysd": ysd})
            np.savez(out_dir / fname, **arrays)
            entry["seeds"][str(seed)] = {
                "file": f"models/final_gru/{fname}",
                "sha256": sha256_file(out_dir / fname),
                "bytes": (out_dir / fname).stat().st_size,
                "epochs_run": eps,
                "val22_mae_deg_internal_diagnostic_only": best,
                "runtime_s": time.time() - t0,
            }
            print(name, "seed", seed, "epochs", eps,
                  "val22 MAE", round(best, 3), flush=True)
        manifest["models"][name] = entry
    with open(root / "results" / "final_gru_freeze.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps({k: {s: v["val22_mae_deg_internal_diagnostic_only"]
                          for s, v in e["seeds"].items()}
                      for k, e in manifest["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
