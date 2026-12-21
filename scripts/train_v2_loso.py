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
Rewriting results merge-preserves withdrawn entries (see
merge_preserve_withdrawn): a retrain must never drop the withdrawn_invalid
15.79 deg 3ch entry, its valid:false flag / withdrawal reason, or the
withdrawn paired_3minus7 comparison.
Run on laptop GPU: python train_v2_loso.py data/v2_dev_features.npz
"""
import copy, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

# --- Withdrawal preservation (merge-preserve, never drop) -------------------
# Exact reason recorded in results/v2_dev_results.json; a test pins this
# constant to the file so the two cannot drift apart silently.
WITHDRAWAL_REASON = (
    "WITHDRAWN/INVALID: covariance entries were trace-normalised by the "
    "7-channel trace and the log-trace feature was the 7-channel trace, so "
    "this is not a valid 3-sensor result. Kept only as an audit trail; do "
    "not quote 15.79 deg or the +0.30 deg cost. Valid rerun requires "
    "features recomputed from the 3-channel submatrix only."
)
# Minimal tombstones, used ONLY if a rewrite finds no withdrawn entry to
# preserve (e.g. results file deleted before a retrain). When the existing
# file has the full withdrawn entries they are carried over verbatim,
# per-participant/per-joint detail included; these never replace them.
_WITHDRAWN_CONFIG_TOMBSTONE = {
    "status": "withdrawn_invalid",
    "valid": False,
    "withdrawal_reason": WITHDRAWAL_REASON,
    "macro_primary_mae_deg": 15.785114568822523,
    "note": ("Tombstone restored by train_v2_loso.py merge-preserve because "
             "no withdrawn entry was present to carry over; the full "
             "withdrawn entry is in the git history of "
             "results/v2_dev_results.json."),
}
_WITHDRAWN_PAIRED_TOMBSTONE = {
    "status": "withdrawn_invalid",
    "valid": False,
    "withdrawal_reason": WITHDRAWAL_REASON,
    "mean_deg": 0.30007121142219095,
    "note": _WITHDRAWN_CONFIG_TOMBSTONE["note"],
}


def _is_withdrawn(entry):
    return isinstance(entry, dict) and (
        entry.get("status") == "withdrawn_invalid" or entry.get("valid") is False)


def merge_preserve_withdrawn(new_results, existing_results=None):
    """Merge a fresh retrain result over the existing results file content.

    Fresh values win for everything the retrain actually recomputed (e.g.
    configs.gru_riem_7ch), EXCEPT withdrawn entries: any existing top-level
    or configs.* entry marked status="withdrawn_invalid" / valid=false is
    carried over verbatim and wins over a same-key fresh entry, so a
    rewrite can neither drop nor resurrect the withdrawn 15.79 deg 3ch
    result or paired_3minus7. Existing "limits" lines (incl. the
    withdrawal reason) are union-merged, never dropped. If no withdrawn
    3ch entry exists to preserve,
    minimal tombstones are inserted so the metadata is never absent.
    Neither input is mutated.
    """
    merged = copy.deepcopy(new_results)
    existing = existing_results if isinstance(existing_results, dict) else {}
    merged.setdefault("configs", {})
    if not isinstance(merged["configs"], dict):
        raise ValueError("new_results['configs'] must be a dict")
    existing_configs = existing.get("configs")
    if not isinstance(existing_configs, dict):
        existing_configs = {}
    for name, entry in existing_configs.items():
        if _is_withdrawn(entry):
            merged["configs"][name] = copy.deepcopy(entry)
    for key, entry in existing.items():
        if key != "configs" and _is_withdrawn(entry):
            merged[key] = copy.deepcopy(entry)
    # Never absent: tombstone fallback if nothing was there to preserve.
    if not _is_withdrawn(merged["configs"].get("gru_riem_3ch")):
        merged["configs"]["gru_riem_3ch"] = copy.deepcopy(
            _WITHDRAWN_CONFIG_TOMBSTONE)
    if not _is_withdrawn(merged.get("paired_3minus7")):
        merged["paired_3minus7"] = copy.deepcopy(_WITHDRAWN_PAIRED_TOMBSTONE)
    # Union-merge limits: existing lines (incl. the withdrawal reason,
    # which is also inside each withdrawn entry) are never dropped, fresh
    # lines are appended. The withdrawal reason is guaranteed present.
    limits = [line for line in existing.get("limits") or []
              if isinstance(line, str)]
    for line in merged.get("limits") or []:
        if isinstance(line, str) and line not in limits:
            limits.append(line)
    if WITHDRAWAL_REASON not in limits:
        limits.append(WITHDRAWAL_REASON)
    merged["limits"] = limits
    return merged


def write_results(new_results, path="results/v2_dev_results.json"):
    """Write retrain results to path, merge-preserving withdrawn metadata.

    Refuses to overwrite an existing file that cannot be parsed (or is not
    a JSON object): overwriting it could silently destroy the withdrawn
    entry. The write itself is atomic (temp file + os.replace) so a crash
    mid-write cannot truncate the existing audit trail. Returns the merged
    dict that was written.
    """
    existing = None
    if os.path.exists(path):
        try:
            with open(path) as f:
                existing = json.load(f)
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"refusing to overwrite unparseable existing results "
                f"{path!r} ({exc}); fix or move it first so withdrawn "
                f"metadata is not destroyed") from exc
        if not isinstance(existing, dict):
            raise RuntimeError(
                f"refusing to overwrite existing results {path!r}: "
                f"top level is not a JSON object")
    merged = merge_preserve_withdrawn(new_results, existing)
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = os.path.join(parent, ".v2_dev_results.json.tmp")
    with open(tmp, "w") as f:
        json.dump(merged, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)
    return merged


def save_preds_preserving_withdrawn(path, Y, meta, preds_all):
    """Save preds npz, carrying over the withdrawn gru_riem_3ch array.

    Same never-drop rule as the JSON: a 7ch-only retrain must not erase
    the withdrawn run's predictions from the audit trail. The array is
    carried only if its shape still matches Y (otherwise it no longer
    aligns with the saved targets and carrying it would be misleading).
    Refuses to overwrite an existing npz it cannot read. Atomic replace.
    """
    arrays = {"Y": Y, "meta": meta, **preds_all}
    if "gru_riem_3ch" not in arrays and os.path.exists(path):
        try:
            with np.load(path) as old:
                if "gru_riem_3ch" in old:
                    withdrawn = old["gru_riem_3ch"]
                    if withdrawn.shape == np.asarray(Y).shape:
                        arrays["gru_riem_3ch"] = withdrawn
        except Exception as exc:
            raise RuntimeError(
                f"refusing to overwrite unreadable existing preds "
                f"{path!r} ({exc}); fix or move it first so withdrawn "
                f"predictions are not destroyed") from exc
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = os.path.join(parent, ".v2_dev_preds.npz.tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)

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
    # Merge-preserve: never drop withdrawn 3ch metadata/preds on rewrite.
    save_preds_preserving_withdrawn("results/v2_dev_preds.npz", Y, meta, preds_all)
    write_results(out, "results/v2_dev_results.json")
    print(json.dumps({k:v["macro_primary_mae_deg"] for k,v in out["configs"].items()}))
if __name__=="__main__":
    main()
