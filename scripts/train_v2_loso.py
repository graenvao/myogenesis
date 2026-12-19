"""V2 GRU + multi-band covariance, dev LOSO only. Test participants excluded
(asserted). 7ch only.

The 3ch path is DISABLED (2026-12-20 audit): features from
extract_v2_features.py are trace-normalised by the 7-channel trace and carry
the 7-channel log-trace, so subsetting them to 3 channels leaks the other
4 channels. The earlier 3ch result (15.79 deg, +0.30 deg cost) is withdrawn
in results/v2_dev_results.json. A valid 3ch rerun must recompute covariance
features from the 3-channel submatrix only, in a new extraction script.
Early stop on one held-out dev participant inside each fold (next in list).
Huber loss, dropout 0.25, AdamW. Saves results/v2_dev_results.json + preds.
Run on laptop GPU: python train_v2_loso.py data/v2_dev_features.npz
"""
import json, sys, time
import numpy as np
import torch
import torch.nn as nn

DEV = [1,2,3,4,6,7,8,9,10,11,12,13,16,17,19,21,22]
TEST = [5,14,15,18,20]
CH3 = [2,3,6]
# feature layout per subwindow: 3 bands x (28 cov upper-tri + logtrace) + 21 td
IU = [(i,j) for i in range(7) for j in range(i,7)]
def idx_3ch():
    raise RuntimeError(
        "3ch GRU path disabled: v2 features are normalised by the 7-channel "
        "trace and include the 7-channel log-trace, so a 3-channel subset "
        "leaks the other 4 channels (withdrawn 15.79 deg result). Recompute "
        "features from the 3-channel submatrix only before any 3ch rerun.")
    keep = []  # unreachable; kept as audit trail of the leaked selection
    for b in range(3):
        base = b*29
        for k,(i,j) in enumerate(IU):
            if i in CH3 and j in CH3: keep.append(base+k)
        keep.append(base+28)  # log trace (7ch trace; disclosed approximation)
    for blk in range(3):  # rms/mav/wl blocks of 7
        for c in CH3: keep.append(87 + blk*7 + c)
    return keep

class Model(nn.Module):
    def __init__(self, d_in, hidden=96, drop=0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(drop))
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden, 8))
    def forward(self, x):
        h,_ = self.gru(self.proj(x))
        return self.head(h[:, -1])

def train_fold(Xtr,Ytr,Xva,Yva,seed=0,epochs=60):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mu, sd = Xtr.reshape(-1,Xtr.shape[-1]).mean(0), Xtr.reshape(-1,Xtr.shape[-1]).std(0)+1e-6
    ymu, ysd = Ytr.mean(0), Ytr.std(0)+1e-6
    def T(X,Y=None):
        x = torch.tensor((X-mu)/sd, dtype=torch.float32)
        return x if Y is None else (x, torch.tensor((Y-ymu)/ysd, dtype=torch.float32))
    Xtr_t,Ytr_t = T(Xtr,Ytr); Xva_t,Yva_t = T(Xva,Yva)
    model = Model(Xtr.shape[-1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.SmoothL1Loss(beta=0.5)  # Huber on standardised angles
    best, best_state, bad = 1e9, None, 0
    n = len(Xtr_t)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i+256]
            xb, yb = Xtr_t[b].to(dev), Ytr_t[b].to(dev)
            opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step(); model.eval()
        with torch.no_grad():
            pv = torch.cat([model(Xva_t[i:i+1024].to(dev)).cpu() for i in range(0,len(Xva_t),1024)])
            mae = (pv*torch.tensor(ysd)+torch.tensor(ymu) - torch.tensor(Yva)).abs().mean().item()
        if mae < best - 1e-4:
            best, bad = mae, 0
            best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 8: break
    model.load_state_dict(best_state); model.eval()
    return model, mu, sd, ymu, ysd, best, ep+1

def predict(model, X, mu, sd, ymu, ysd):
    dev = next(model.parameters()).device
    x = torch.tensor((X-mu)/sd, dtype=torch.float32)
    with torch.no_grad():
        p = torch.cat([model(x[i:i+1024].to(dev)).cpu() for i in range(0,len(x),1024)]).numpy()
    return p*ysd + ymu

def main():
    path = sys.argv[1] if len(sys.argv)>1 else "data/v2_dev_features.npz"
    d = np.load(path); X, Y, meta = d["X"], d["Y"], d["meta"]
    subj = meta[:,0].astype(int)
    assert not set(subj) & set(TEST), "TEST LEAK"
    print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
          "X", X.shape, flush=True)
    # 3ch intentionally absent: see idx_3ch() guard / module docstring.
    configs = {"gru_riem_7ch": list(range(X.shape[-1]))}
    out = {"protocol":"v2 dev LOSO only; test [5,14,15,18,20] never loaded/evaluated",
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "configs":{}}
    preds_all = {}
    for name, cols in configs.items():
        Xc = X[:,:,cols]; per, preds = {}, np.zeros_like(Y)
        t0=time.time()
        for fi, s in enumerate(DEV):
            val_s = DEV[(fi+1) % len(DEV)]
            tr = (subj!=s)&(subj!=val_s); va = subj==val_s; te = subj==s
            model,mu,sd,ymu,ysd,best,eps = train_fold(Xc[tr],Y[tr],Xc[va],Y[va])
            p = predict(model, Xc[te], mu,sd,ymu,ysd); preds[te]=p
            per[str(s)] = float(np.abs(p-Y[te]).mean())
            print(name, "fold", s, "val", val_s, "epochs", eps,
                  "MAE", round(per[str(s)],3), flush=True)
        macro = float(np.mean(list(per.values())))
        # per-joint
        pj = {}
        names=["MCP2_F","PIP2_F","MCP3_F","PIP3_F","MCP4_F","PIP4_F","MCP5_F","PIP5_F"]
        for j,nm in enumerate(names):
            maes=[]; r2s=[]
            for s in DEV:
                m=subj==s; maes.append(np.abs(preds[m,j]-Y[m,j]).mean())
                ss=1-((preds[m,j]-Y[m,j])**2).sum()/((Y[m,j]-Y[m,j].mean())**2).sum()
                r2s.append(ss)
            pj[nm]={"mae_deg":float(np.mean(maes)),"r2_macro":float(np.mean(r2s))}
        out["configs"][name]={"macro_primary_mae_deg":macro,
            "per_participant_mae_deg":per,"per_joint":pj,
            "runtime_s":time.time()-t0,"n_features":len(cols)}
        preds_all[name]=preds
        print(name,"MACRO",round(macro,3), flush=True)
    np.savez_compressed("results/v2_dev_preds.npz", Y=Y, meta=meta, **preds_all)
    json.dump(out, open("results/v2_dev_results.json","w"), indent=2)
    print(json.dumps({k:v["macro_primary_mae_deg"] for k,v in out["configs"].items()}))
if __name__=="__main__":
    main()
