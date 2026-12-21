"""Index within-activity post-processing, second attempt (dev LOSO only).

Round 6 (scripts/index_within_activity.py) showed the index joints
have real within-recording direction signal (demeaned corr ~0.30
MCP2_F / ~0.35-0.39 PIP2_F) but raw GRU7 R2_within is negative
because prediction jitter/amplitude error eats it. This script asks
whether CAUSAL post-processing of the saved dev predictions can
recover within-activity tracking for MCP2_F / PIP2_F, with the
transform chosen by nested participant CV so the reported gain is
not selection on the evaluated participant.

Candidate transforms (index joints only; other joints untouched):
  raw                 identity
  ema_a               causal EMA, weight a on current prediction
  slow_shrink         slow causal EMA (pose level) + amp * (pred - slow)
                      -- amplitude rescaling of fast deviations around
                      an activity-mean-free causal level estimate;
                      uses no activity label and no future
  ema_slow_shrink     EMA first, then slow_shrink
  global_shrink       m + amp * (pred - m), m = other participants'
                      mean actual angle (training-participant
                      calibration constant, exclude-self)
  delay_k             prediction delayed k windows (50 ms each),
                      causal; tests timing misalignment
  delay_ema           delay + EMA

Nested selection: for each held participant, the candidate is chosen
on the other 16 participants (objective A: mean participant-macro
R2_within over the two index joints; objective B: index MAE), then
applied to the held participant. Bases are saved LOSO predictions,
so this is nested at the post-hoc layer only: the other 16
participants' base predictions come from models trained including
the held participant (same caveat as docs/INDEX_JOINT.md layer B).
For the ridge7 base a FULLY nested variant is also run: inner LOSO
ridge predictions are regenerated inside each outer fold (closed
form, Gram statistics) and used for selection, so the held
participant is in no fit at any layer.

Bases: gru7_seed0 (v2_dev_preds.npz gru_riem_7ch; gru_riem_3ch is
the withdrawn leaked run, never used), gru3_clean_seed_ensemble
(v2_3ch_clean_preds.npz), ens50 (0.5/0.5 mean), ridge7_loso
(recomputed from cached v1 features, anchored 16.67 deg).
results/unseen_activity_preds.npz was inspected and deliberately
NOT used: its ridge7 is leave-activity-group-out (participants seen
on other ADLs), a different split that must not be mixed with LOSO.

Metrics: within-recording demeaned R2/corr (as round 6; demeaning
uses the full recording mean, a diagnostic, not deployable),
index MAE, and overall primary MAE (other 6 joints raw). Paired
participant-bootstrap CIs vs raw for the nested pipelines. A
non-causal shift diagnostic (advancing predictions) is reported
separately and is never selectable.

Dev only: test participants [5, 14, 15, 18, 20] never loaded
(asserted). Output: results/index_within_activity_v2.json. No commit.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEV = [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 19, 21, 22]
TEST = [5, 14, 15, 18, 20]
JOINTS = ["MCP2_F", "PIP2_F", "MCP3_F", "PIP3_F",
          "MCP4_F", "PIP4_F", "MCP5_F", "PIP5_F"]
INDEX = [0, 1]
BASE_SEED = 20261222

EMA_ALPHAS = [0.7, 0.5, 0.3, 0.2, 0.15, 0.1]
SLOW_ALPHAS = [0.02, 0.05, 0.1]
AMPS = [0.3, 0.5, 0.7, 0.85]
GLOBAL_AMPS = [0.5, 0.7, 0.85]
DELAYS = [1, 2, 3]


# ------------------------------------------------------------- transforms
def recording_bounds(subj, adl):
    """Start indices of each participant x ADL recording (file order)."""
    change = np.flatnonzero((subj[1:] != subj[:-1]) |
                            (adl[1:] != adl[:-1])) + 1
    return np.concatenate([[0], change, [len(subj)]])


def causal_ema(P, alpha, bounds):
    """Causal EMA within recordings; state initialised to first pred.

    y_t = alpha x_t + (1-alpha) y_{t-1}, y_start = x_start, computed
    with scipy lfilter (zero state) plus the homogeneous correction
    (1-alpha)^(t+1) x_start. Verified against the direct recurrence
    in tests."""
    from scipy.signal import lfilter
    P = np.asarray(P, float)
    if alpha >= 1.0:
        return P.copy()
    out = np.empty_like(P)
    beta = 1.0 - alpha
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        seg = P[lo:hi]
        y = lfilter([alpha], [1.0, -beta], seg, axis=0)
        t = np.arange(1, hi - lo + 1)
        out[lo:hi] = y + (beta ** t)[:, None] * seg[0]
    return out


def delay(P, k, bounds):
    """Delay by k windows within recordings (k>0 causal; k<0 advances,
    diagnostic only). Edge rows repeat the boundary prediction."""
    P = np.asarray(P, float)
    if k == 0:
        return P.copy()
    out = np.empty_like(P)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        idx = np.clip(np.arange(lo, hi) - k, lo, hi - 1)
        out[lo:hi] = P[idx]
    return out


def build_candidates(P_index, bounds, global_mean_rows):
    """All candidate transforms of index predictions (n, 2).

    global_mean_rows: (n, 2) exclude-self training mean per row.
    Returns dict name -> (n, 2) array. Every candidate is causal
    (output at t uses predictions at <= t only)."""
    cand = {"raw": P_index.copy()}
    emas = {}
    for a in EMA_ALPHAS:
        emas[a] = causal_ema(P_index, a, bounds)
        cand[f"ema_{a}"] = emas[a]
    for sa in SLOW_ALPHAS:
        slow = causal_ema(P_index, sa, bounds)
        for amp in AMPS:
            cand[f"slow_shrink_s{sa}_a{amp}"] = slow + amp * (P_index - slow)
    slow05 = causal_ema(P_index, 0.05, bounds)
    for amp in (0.5, 0.7, 0.85):
        cand[f"ema0.3_slow_shrink_a{amp}"] = \
            slow05 + amp * (emas[0.3] - slow05)
    for amp in GLOBAL_AMPS:
        cand[f"global_shrink_a{amp}"] = \
            global_mean_rows + amp * (P_index - global_mean_rows)
    for k in DELAYS:
        cand[f"delay_{k}"] = delay(P_index, k, bounds)
    cand["delay_1_ema_0.3"] = delay(emas[0.3], 1, bounds)
    cand["delay_2_ema_0.3"] = delay(emas[0.3], 2, bounds)
    return cand


# ---------------------------------------------------------------- metrics
class WithinScorer:
    """Per-participant within-recording R2/corr + MAE for (n, 2) preds."""

    def __init__(self, Y, subj, adl, participants):
        self.Y = Y
        self.subj = subj
        self.participants = participants
        self.pcode = np.array([participants.index(s) for s in subj])
        keys = sorted(set(zip(subj.tolist(), adl.tolist())))
        kidx = {k: i for i, k in enumerate(keys)}
        self.rcode = np.array([kidx[k] for k in zip(subj.tolist(),
                                                    adl.tolist())])
        self.n_rec = len(keys)
        self.Yc = self._demean(Y)
        self.ss_tot = np.array([
            np.bincount(self.pcode, weights=self.Yc[:, j] ** 2,
                        minlength=len(participants))
            for j in range(Y.shape[1])]).T          # (n_part, 2)
        self.counts = np.bincount(self.pcode,
                                  minlength=len(participants)).astype(float)

    def _demean(self, A):
        out = np.empty_like(np.asarray(A, float))
        for j in range(A.shape[1]):
            sums = np.bincount(self.rcode, weights=A[:, j],
                               minlength=self.n_rec)
            ns = np.bincount(self.rcode, minlength=self.n_rec)
            out[:, j] = A[:, j] - (sums / ns)[self.rcode]
        return out

    def score(self, P):
        """Dict of per-participant arrays (n_part, 2) + pooled values."""
        Pc = self._demean(P)
        n_part = len(self.participants)
        r2 = np.empty((n_part, 2))
        corr = np.empty((n_part, 2))
        mae = np.empty((n_part, 2))
        pooled = {}
        for j in range(2):
            ss_res = np.bincount(self.pcode,
                                 weights=(Pc[:, j] - self.Yc[:, j]) ** 2,
                                 minlength=n_part)
            r2[:, j] = 1.0 - ss_res / self.ss_tot[:, j]
            sxy = np.bincount(self.pcode, weights=Pc[:, j] * self.Yc[:, j],
                              minlength=n_part)
            sxx = np.bincount(self.pcode, weights=Pc[:, j] ** 2,
                              minlength=n_part)
            with np.errstate(invalid="ignore", divide="ignore"):
                corr[:, j] = sxy / np.sqrt(sxx * self.ss_tot[:, j])
            mae[:, j] = np.bincount(
                self.pcode, weights=np.abs(P[:, j] - self.Y[:, j]),
                minlength=n_part) / self.counts
            denom = float((Pc[:, j] ** 2).sum())
            pooled[JOINTS[j]] = {
                "r2_within_pooled": float(
                    1.0 - ((Pc[:, j] - self.Yc[:, j]) ** 2).sum() /
                    (self.Yc[:, j] ** 2).sum()),
                "corr_within_pooled": float(
                    (Pc[:, j] * self.Yc[:, j]).sum() /
                    np.sqrt(denom * (self.Yc[:, j] ** 2).sum()))
                if denom > 0 else float("nan"),
                "optimal_amplitude_slope_pooled": float(
                    (Pc[:, j] * self.Yc[:, j]).sum() / denom)
                if denom > 0 else float("nan"),
            }
        return {"r2": r2, "corr": corr, "mae": mae, "pooled": pooled}


def summarise(score, participants, other6_mae_part):
    """Participant-macro summary from per-participant score arrays."""
    out = {"per_joint": {}}
    for j in range(2):
        out["per_joint"][JOINTS[j]] = {
            "r2_within_macro": float(score["r2"][:, j].mean()),
            "r2_within_median": float(np.median(score["r2"][:, j])),
            "corr_within_macro": float(score["corr"][:, j].mean()),
            "mae_deg_macro": float(score["mae"][:, j].mean()),
            **score["pooled"][JOINTS[j]],
            "per_participant_r2_within": {
                str(s): float(score["r2"][i, j])
                for i, s in enumerate(participants)},
        }
    out["mean_index_r2_within_macro"] = float(score["r2"].mean())
    out["index_mae_deg_macro"] = float(score["mae"].mean())
    overall_part = (other6_mae_part * 6 + score["mae"].sum(1)) / 8.0
    out["overall_primary_mae_deg_macro"] = float(overall_part.mean())
    out["_per_participant"] = {
        "mean_index_r2": score["r2"].mean(1),
        "index_mae": score["mae"].mean(1),
        "overall_mae": overall_part,
    }
    return out


def bootstrap_delta(vals, raw_vals, n_boot=4000):
    d = np.asarray(vals, float) - np.asarray(raw_vals, float)
    rng = np.random.default_rng(BASE_SEED)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {"delta": float(d.mean()),
            "ci95": [float(np.percentile(means, 2.5)),
                     float(np.percentile(means, 97.5))],
            "participants_better": None}  # filled by caller (sign-aware)


def candidate_lag_ms(name):
    """Mean added lag of a candidate transform (impulse-response
    centroid), ms. EMA alpha: (1-alpha)/alpha * 50. slow_shrink is
    amp * identity + (1-amp) * slow EMA. ema0.3_slow_shrink is
    amp * EMA(0.3) + (1-amp) * slow EMA(0.05)."""
    if name == "raw" or name.startswith("global_shrink"):
        return 0.0
    if name.startswith("ema0.3_slow_shrink_a"):
        amp = float(name.rsplit("_a", 1)[1])
        return amp * (0.7 / 0.3 * 50) + (1 - amp) * (0.95 / 0.05 * 50)
    if name.startswith("slow_shrink_s"):
        import re
        m = re.fullmatch(r"slow_shrink_s([\d.]+)_a([\d.]+)", name)
        sa, amp = float(m.group(1)), float(m.group(2))
        return (1 - amp) * (1 - sa) / sa * 50
    if name.startswith("delay_") and name.endswith("_ema_0.3"):
        return int(name.split("_")[1]) * 50 + 0.7 / 0.3 * 50
    if name.startswith("delay_"):
        return int(name.split("_")[1]) * 50.0
    if name.startswith("ema_"):
        a = float(name.split("_")[1])
        return (1 - a) / a * 50
    raise ValueError(name)


def nested_pipeline(cand_scores, participants, objective, allowed=None):
    """Select candidate on other 16, apply to held; rotate.

    cand_scores: name -> score dict (per-participant arrays).
    objective: 'r2' (maximise mean index R2_within) or 'mae'
    (minimise index MAE). allowed: optional candidate subset (e.g.
    lag-constrained). Returns assembled score + selections."""
    names = [n for n in cand_scores if allowed is None or n in allowed]
    assert names
    n_part = len(participants)
    assembled = {"r2": np.empty((n_part, 2)), "corr": np.empty((n_part, 2)),
                 "mae": np.empty((n_part, 2)), "pooled": None}
    selections = {}
    for i, s in enumerate(participants):
        others = [j for j in range(n_part) if j != i]
        def obj(name):
            sc = cand_scores[name]
            return sc["r2"][others].mean() if objective == "r2" \
                else -sc["mae"][others].mean()
        best = max(names, key=obj)
        selections[str(s)] = best
        for k in ("r2", "corr", "mae"):
            assembled[k][i] = cand_scores[best][k][i]
    return assembled, selections


# ------------------------------------------------------- ridge (Gram LOSO)
def ridge_preds_from_stats(X, Y, subj, participants, train_exclude):
    """Ridge7 predictions for participants not in train_exclude set
    is NOT what this does: it predicts each participant in
    `participants` from a model trained on DEV minus
    train_exclude minus that participant (inner LOSO)."""
    stats = {}
    for s in DEV:
        m = subj == s
        stats[s] = (int(m.sum()), X[m].sum(0), Y[m].sum(0),
                    X[m].T @ X[m], X[m].T @ Y[m])
    P = np.full_like(Y, np.nan)
    for s in participants:
        excl = set(train_exclude) | {s}
        n = sum(stats[t][0] for t in DEV if t not in excl)
        sx = sum(stats[t][1] for t in DEV if t not in excl)
        sy = sum(stats[t][2] for t in DEV if t not in excl)
        sxx = sum(stats[t][3] for t in DEV if t not in excl)
        sxy = sum(stats[t][4] for t in DEV if t not in excl)
        mu, y_mu = sx / n, sy / n
        sd = np.sqrt(np.maximum(np.diag(sxx) / n - mu ** 2, 0.0))
        sd = np.where(sd < 1e-9, 1.0, sd)
        G = (sxx / n - np.outer(mu, mu)) / np.outer(sd, sd) * n
        C = (sxy / n - np.outer(mu, y_mu)) / sd[:, None] * n
        W = np.linalg.solve(G + 100.0 * np.eye(21), C)
        m = subj == s
        P[m] = ((X[m] - mu) / sd) @ W + y_mu
    return P


# ------------------------------------------------------------------- main
def main():
    d = np.load(ROOT / "results" / "v2_dev_preds.npz")
    Y, meta = d["Y"].astype(float), d["meta"]
    subj, adl = meta[:, 0].astype(int), meta[:, 1].astype(int)
    assert sorted(set(subj.tolist())) == DEV
    assert not set(subj.tolist()) & set(TEST), "TEST LEAK"
    bounds = recording_bounds(subj, adl)
    assert len(bounds) - 1 == 441

    bases = {"gru7_seed0": d["gru_riem_7ch"].astype(float)}
    # d["gru_riem_3ch"] is the withdrawn leaked run: never used.
    d3 = np.load(ROOT / "results" / "v2_3ch_clean_preds.npz")
    assert np.array_equal(d3["meta"], meta) and np.allclose(d3["Y"], Y)
    bases["gru3_clean_seed_ensemble"] = np.mean(
        [d3[f"preds_seed{i}"].astype(float) for i in range(3)], axis=0)
    bases["ens50"] = 0.5 * bases["gru7_seed0"] + \
        0.5 * bases["gru3_clean_seed_ensemble"]

    dr = np.load(ROOT / "data" / "v1_dev_ridge_features.npz")
    assert np.array_equal(dr["meta"], meta) and np.allclose(dr["Y"], Y)
    X = dr["X"].astype(float)
    bases["ridge7_loso"] = ridge_preds_from_stats(X, Y, subj, DEV, set())

    # Exclude-self global mean rows (index joints).
    global_mean_rows = np.empty((len(Y), 2))
    for s in DEV:
        global_mean_rows[subj == s] = Y[subj != s][:, INDEX].mean(0)

    scorer = WithinScorer(Y[:, INDEX], subj, adl, DEV)
    out_bases = {}
    for name, P in bases.items():
        macro = float(np.mean([np.abs(P[subj == s] - Y[subj == s]).mean()
                               for s in DEV]))
        other6 = np.array([np.abs(P[subj == s][:, 2:] -
                                  Y[subj == s][:, 2:]).mean() for s in DEV])
        cands = build_candidates(P[:, INDEX], bounds, global_mean_rows)
        cand_scores = {k: scorer.score(v) for k, v in cands.items()}
        fixed = {}
        for k, sc in cand_scores.items():
            summ = summarise(sc, DEV, other6)
            summ.pop("_per_participant")
            summ["mean_added_lag_ms"] = candidate_lag_ms(k)
            fixed[k] = summ
        raw_summ = summarise(cand_scores["raw"], DEV, other6)

        pipelines = {}
        lag_allowed = {
            budget: {k for k in cand_scores
                     if candidate_lag_ms(k) <= budget}
            for budget in (150, 300)}
        for objective, tag, allowed in (
                ("r2", "nested_select_by_r2within", None),
                ("mae", "nested_select_by_index_mae", None),
                ("r2", "nested_select_by_r2within_lag_le_150ms",
                 lag_allowed[150]),
                ("r2", "nested_select_by_r2within_lag_le_300ms",
                 lag_allowed[300])):
            assembled, selections = nested_pipeline(
                cand_scores, DEV, objective, allowed=allowed)
            # Pooled values for the assembled pipeline need the actual
            # assembled predictions; rebuild them row-wise.
            P_asm = np.empty((len(Y), 2))
            for i, s in enumerate(DEV):
                P_asm[subj == s] = cands[selections[str(s)]][subj == s]
            assembled["pooled"] = scorer.score(P_asm)["pooled"]
            summ = summarise(assembled, DEV, other6)
            per_part = summ.pop("_per_participant")
            raw_pp = raw_summ["_per_participant"]
            deltas = {}
            for metric, better_sign in (("mean_index_r2", +1),
                                        ("index_mae", -1),
                                        ("overall_mae", -1)):
                dd = bootstrap_delta(per_part[metric], raw_pp[metric])
                diff = per_part[metric] - raw_pp[metric]
                dd["participants_better"] = int(
                    (diff * better_sign > 0).sum())
                deltas[metric] = dd
            summ["delta_vs_raw_participant_bootstrap"] = deltas
            summ["selections_per_held_participant"] = selections
            summ["selection_counts"] = dict(Counter(selections.values()))
            pipelines[tag] = summ

        # Best fixed candidate on all dev (exploratory upper bound).
        best_fixed = max(fixed, key=lambda k:
                         fixed[k]["mean_index_r2_within_macro"])
        out_bases[name] = {
            "macro_primary_mae_deg_raw": macro,
            "raw": {k: v for k, v in raw_summ.items()
                    if k != "_per_participant"},
            "fixed_candidates_exploratory": fixed,
            "best_fixed_on_all_dev_exploratory": best_fixed,
            "pipelines": pipelines,
        }
        print(f"\n{name} raw macro MAE {macro:.3f}  "
              f"index R2w {raw_summ['mean_index_r2_within_macro']:+.3f} "
              f"(MCP2 {raw_summ['per_joint']['MCP2_F']['r2_within_macro']:+.3f}, "
              f"PIP2 {raw_summ['per_joint']['PIP2_F']['r2_within_macro']:+.3f})  "
              f"index MAE {raw_summ['index_mae_deg_macro']:.3f}")
        for tag, summ in pipelines.items():
            dd = summ["delta_vs_raw_participant_bootstrap"]
            print(f"  {tag}: R2w {summ['mean_index_r2_within_macro']:+.3f} "
                  f"(delta {dd['mean_index_r2']['delta']:+.3f} "
                  f"[{dd['mean_index_r2']['ci95'][0]:+.3f},"
                  f"{dd['mean_index_r2']['ci95'][1]:+.3f}])  "
                  f"index MAE {summ['index_mae_deg_macro']:.3f} "
                  f"(delta {dd['index_mae']['delta']:+.3f})  "
                  f"overall MAE {summ['overall_primary_mae_deg_macro']:.3f} "
                  f"(delta {dd['overall_mae']['delta']:+.3f})  "
                  f"sel {summ['selection_counts']}")
        bf = fixed[best_fixed]
        print(f"  best fixed on all dev (exploratory): {best_fixed} "
              f"R2w {bf['mean_index_r2_within_macro']:+.3f} "
              f"index MAE {bf['index_mae_deg_macro']:.3f}")

    # Fully nested ridge: selection data regenerated inside each fold.
    P_ridge = bases["ridge7_loso"]
    other6 = np.array([np.abs(P_ridge[subj == s][:, 2:] -
                              Y[subj == s][:, 2:]).mean() for s in DEV])
    raw_summ = summarise(scorer.score(P_ridge[:, INDEX]), DEV, other6)
    outer_cands = build_candidates(P_ridge[:, INDEX], bounds,
                                   global_mean_rows)
    inner_scores = {}   # held participant -> {candidate: score}
    for s in DEV:
        inner_parts = [t for t in DEV if t != s]
        P_inner = ridge_preds_from_stats(X, Y, subj, inner_parts, {s})
        # Global-mean rows for inner selection exclude outer + self.
        gm_inner = np.empty((len(Y), 2))
        for t in inner_parts:
            gm_inner[subj == t] = \
                Y[(subj != t) & (subj != s)][:, INDEX].mean(0)
        gm_inner[subj == s] = Y[subj != s][:, INDEX].mean(0)
        inner_cands = build_candidates(
            np.where(np.isnan(P_inner[:, INDEX]), 0.0,
                     P_inner[:, INDEX]), bounds, gm_inner)
        inner_scores[s] = {k: scorer.score(v)
                           for k, v in inner_cands.items()}
    fully = {}
    for objective, tag in (("r2", "fully_nested_select_by_r2within"),
                           ("mae", "fully_nested_select_by_index_mae")):
        P_asm = np.empty((len(Y), 2))
        selections = {}
        for s in DEV:
            rows = [DEV.index(t) for t in DEV if t != s]
            def obj(k):
                sc = inner_scores[s][k]
                return sc["r2"][rows].mean() if objective == "r2" \
                    else -sc["mae"][rows].mean()
            best = max(inner_scores[s], key=obj)
            selections[str(s)] = best
            P_asm[subj == s] = outer_cands[best][subj == s]
        sc_asm = scorer.score(P_asm)
        summ = summarise(sc_asm, DEV, other6)
        per_part = summ.pop("_per_participant")
        raw_pp = raw_summ["_per_participant"]
        deltas = {}
        for metric, better_sign in (("mean_index_r2", +1),
                                    ("index_mae", -1),
                                    ("overall_mae", -1)):
            dd = bootstrap_delta(per_part[metric], raw_pp[metric])
            diff = per_part[metric] - raw_pp[metric]
            dd["participants_better"] = int((diff * better_sign > 0).sum())
            deltas[metric] = dd
        summ["delta_vs_raw_participant_bootstrap"] = deltas
        summ["selections_per_held_participant"] = selections
        summ["selection_counts"] = dict(Counter(selections.values()))
        fully[tag] = summ
        dd = deltas
        print(f"\nridge7 {tag}: R2w {summ['mean_index_r2_within_macro']:+.3f} "
              f"(delta {dd['mean_index_r2']['delta']:+.3f} "
              f"[{dd['mean_index_r2']['ci95'][0]:+.3f},"
              f"{dd['mean_index_r2']['ci95'][1]:+.3f}])  "
              f"index MAE {summ['index_mae_deg_macro']:.3f} "
              f"(delta {dd['index_mae']['delta']:+.3f})  "
              f"sel {summ['selection_counts']}")
    out_bases["ridge7_loso"]["fully_nested_pipelines"] = fully

    # Non-causal shift diagnostic (never selectable): advance/delay curve.
    shift_diag = {}
    for name in ("gru7_seed0", "ens50"):
        rows = {}
        for k in (-3, -2, -1, 0, 1, 2, 3):
            sc = scorer.score(delay(bases[name][:, INDEX], k, bounds))
            rows[str(k)] = {
                "mean_index_r2_within_macro": float(sc["r2"].mean()),
                "index_mae_deg_macro": float(sc["mae"].mean()),
                "causal": bool(k >= 0),
            }
        shift_diag[name] = rows
        print(f"\nshift diagnostic {name} (k>0 delay/causal, k<0 advance/"
              f"NON-causal): " + "  ".join(
                  f"k={k}: R2w {v['mean_index_r2_within_macro']:+.3f}"
                  for k, v in rows.items()))

    anchors = {
        "gru7_seed0_macro_mae_deg":
            out_bases["gru7_seed0"]["macro_primary_mae_deg_raw"],
        "gru7_published_deg": 15.485,
        "ridge7_loso_macro_mae_deg":
            out_bases["ridge7_loso"]["macro_primary_mae_deg_raw"],
        "ridge7_published_deg": 16.667,
        "gru7_mcp2_r2_within_macro_round6": -0.181,
        "gru7_mcp2_r2_within_macro_here":
            out_bases["gru7_seed0"]["raw"]["per_joint"]["MCP2_F"]
            ["r2_within_macro"],
    }
    assert abs(anchors["gru7_seed0_macro_mae_deg"] - 15.485) < 0.01
    assert abs(anchors["ridge7_loso_macro_mae_deg"] - 16.667) < 0.01
    assert abs(anchors["gru7_mcp2_r2_within_macro_here"] + 0.181) < 0.01

    out = {
        "protocol": (
            "Dev LOSO only (17 participants, 85,465 windows, 441 "
            "recordings). Causal post-processing of saved index-joint "
            "predictions; candidate chosen by nested participant CV "
            "(tune on 16, evaluate held participant, rotate). "
            "Post-hoc-layer nesting only for GRU bases (other "
            "participants' base preds come from models trained "
            "including the held participant); ridge7 also run fully "
            "nested. Test participants [5, 14, 15, 18, 20] never "
            "loaded. unseen_activity_preds.npz inspected, not used "
            "(leave-activity-group-out split, not LOSO)."),
        "participants": DEV,
        "candidate_grid": {
            "ema_alphas": EMA_ALPHAS, "slow_alphas": SLOW_ALPHAS,
            "amps": AMPS, "global_amps": GLOBAL_AMPS, "delays": DELAYS,
            "note": "30 candidates per base incl. raw; all causal. "
                    "EMA alpha mean lag = (1-alpha)/alpha * 50 ms on "
                    "top of the 200 ms window + 100 ms feature lag.",
        },
        "reproduction_anchors": anchors,
        "caveats": [
            "R2_within demeaning uses each recording's full mean "
            "(future included): diagnostic decomposition, not a "
            "causal/deployable metric.",
            "Smoothing trades lag for jitter reduction; EMA alpha "
            "0.1-0.3 adds ~450-117 ms mean lag. Offline numbers, not "
            "real-time claims.",
            "Candidate grid and objectives were designed after seeing "
            "round-6 dev results; nested selection removes "
            "per-participant selection bias, not design-level "
            "dev adaptation. Freezing one pipeline and evaluating "
            "once on held-out participants is the only route to a "
            "claim; not run here.",
            "GRU7 is seed 0 only; GRU3 is a 3-seed ensemble.",
            "Dev-only and exploratory: no held-out test claim.",
        ],
        "bases": out_bases,
        "shift_diagnostic_noncausal_advance": shift_diag,
    }
    path = ROOT / "results" / "index_within_activity_v2.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
