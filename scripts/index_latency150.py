"""Practical-latency (<=150 ms added) index post-processing, dev LOSO only.

Round 8 (scripts/index_within_activity_v2.py) left the lag<=150 ms
rows weak: selection there was by within-activity R2, which for GRU7
picked global-shrink (R2_within up, index MAE *worse* by 0.07 deg),
and its EMA grid had no alpha between 0.2 (200 ms mean lag) and 0.3
(117 ms), so the 150 ms budget was never actually spent. This script
spends the full budget and selects by MAE as well as by R2_within.

Lag accounting (50 ms stride; budget = 3 strides of *added* lag):
  The saved predictions already carry the pipeline's algorithmic
  delay: prediction at t uses EMG from [t-300 ms, t-100 ms]
  (results/latency_results.json), i.e. ~100 ms + compute before any
  post-processing. Everything here is added lag on top of that.
  - LTI transforms (EMA, cascaded EMA, EMA+lead, alpha-beta,
    shrink/slow-shrink combos): mean lag = centroid of the impulse
    response. That alone is gameable -- an alpha-beta filter's
    velocity extrapolation makes its centroid exactly 0 ms while it
    smooths over hundreds of ms and overshoots -- so compliance
    uses the |impulse|-weighted centroid (abs-centroid), which
    penalises ringing/overshoot lobes. For EMA/shrink families
    abs-centroid == centroid (all-positive impulse response).
  - Nonlinear transforms (slew-rate / velocity limit, capped EMA,
    causal median): no single lag exists; lag is amplitude
    dependent. Compliance uses the step-response centroid
    (centroid of output increments for a step input, which equals
    the impulse centroid for LTI) at specified amplitudes.
  Two tiers are reported, never merged:
    strict   abs-centroid <= 150 ms (LTI) or 20 deg-step centroid
             <= 150 ms (nonlinear). A 20 deg step is a modest
             finger movement; this is the headline tier.
    typical  10 deg-step centroid <= 150 ms (and abs-centroid
             <= 150 ms for LTI). Admits stronger slew limits whose
             20/40 deg-step lag exceeds the budget; labelled
             typical-amplitude only, not a worst-case guarantee.
  Alpha-beta candidates whose abs-centroid exceeds 150 ms are
  excluded from both tiers and reported as a diagnostic of the
  centroid trap.

Candidates (each applied index-joints-only and all-joint):
  raw; EMA alpha>=0.25; cascaded EMA; EMA + lead compensation
  (centroid set to 100/150 ms); alpha-beta (Kalman-ish constant-
  velocity) grid filtered by abs-centroid; global shrink toward
  other participants' mean angle, alone and after EMA; slow-EMA
  level shrink, alone and after EMA; causal median-3/5 alone and
  before EMA; slew-rate limit vmax deg/step; capped EMA
  (delta = clip(alpha*e, -vmax, vmax)); slew+EMA cascades.

Selection is nested participant CV: choose the candidate on the
other 16 participants, evaluate the held participant, rotate.
Index-only pool is selected by index MAE (primary) and by mean
index R2_within (for comparison with round 8); all-joint pool by
overall primary MAE. Bases are saved LOSO predictions, so nesting
is at the post-hoc layer only (other participants' base preds come
from models trained including the held participant; the global-
shrink mean likewise excludes only the row's own participant).
The candidate grid was designed after seeing rounds 6-8 dev
results, so nested selection removes per-participant selection
bias, not design-level dev adaptation.

Bases: gru7_seed0 (v2_dev_preds.npz gru_riem_7ch; gru_riem_3ch is
the withdrawn leaked run, never used), ens50 (0.5*GRU7 + 0.5*clean
GRU3 seed ensemble). Dev only: test participants [5, 14, 15, 18,
20] never loaded (asserted). Output: results/index_latency150.json.
No commit, no video/post.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parent.parent
DEV = [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 19, 21, 22]
TEST = [5, 14, 15, 18, 20]
JOINTS = ["MCP2_F", "PIP2_F", "MCP3_F", "PIP3_F",
          "MCP4_F", "PIP4_F", "MCP5_F", "PIP5_F"]
INDEX = [0, 1]
STRIDE_MS = 50.0
BUDGET_MS = 150.0
BASE_SEED = 20261222


# ------------------------------------------------------------- transforms
def recording_bounds(subj, adl):
    change = np.flatnonzero((subj[1:] != subj[:-1]) |
                            (adl[1:] != adl[:-1])) + 1
    return np.concatenate([[0], change, [len(subj)]])


def causal_ema(P, alpha, bounds):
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


def _recurrence(P, bounds, step):
    """Apply per-step recurrence step(y_prev, x_t, state) -> (y_t, state).

    State is initialised by step(None, x_start, None) at each
    recording start (all transforms here initialise to first pred).
    """
    P = np.asarray(P, float)
    out = np.empty_like(P)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        seg = P[lo:hi]
        y, state = step(None, seg[0], None)
        out[lo] = y
        for t in range(1, hi - lo):
            y, state = step(y, seg[t], state)
            out[lo + t] = y
    return out


def slew(P, vmax, bounds):
    def step(y, x, state):
        if y is None:
            return x.copy(), None
        return y + np.clip(x - y, -vmax, vmax), None
    return _recurrence(P, bounds, step)


def capped_ema(P, alpha, vmax, bounds):
    def step(y, x, state):
        if y is None:
            return x.copy(), None
        return y + np.clip(alpha * (x - y), -vmax, vmax), None
    return _recurrence(P, bounds, step)


def alpha_beta(P, alpha, beta, bounds):
    def step(y, x, state):
        if y is None:
            return x.copy(), np.zeros_like(x)
        pred = y + state
        r = x - pred
        return pred + alpha * r, state + beta * r
    return _recurrence(P, bounds, step)


def causal_median(P, k, bounds):
    P = np.asarray(P, float)
    out = np.empty_like(P)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        seg = P[lo:hi]
        pad = np.vstack([np.repeat(seg[:1], k - 1, axis=0), seg])
        windows = np.stack([pad[i:i + len(seg)] for i in range(k)],
                           axis=0)
        out[lo:hi] = np.median(windows, axis=0)
    return out


def ema_lead(P, alpha, c, bounds):
    E = causal_ema(P, alpha, bounds)
    out = np.empty_like(E)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        seg = E[lo:hi]
        d = np.vstack([np.zeros((1, seg.shape[1])), np.diff(seg, axis=0)])
        out[lo:hi] = seg + c * d
    return out


# ------------------------------------------------------- candidate specs
# Each spec: name, family, lti (bool), apply(P, bounds, gm_rows).
def build_specs():
    specs = []

    def add(name, family, lti, fn):
        specs.append({"name": name, "family": family, "lti": lti,
                      "apply": fn})

    add("raw", "raw", True, lambda P, b, gm: P.copy())
    for a in (0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7):
        add(f"ema_{a}", "ema", True,
            lambda P, b, gm, a=a: causal_ema(P, a, b))
    for a in (0.4, 0.45, 0.5, 0.6):
        add(f"ema2_{a}", "ema_cascade", True,
            lambda P, b, gm, a=a: causal_ema(causal_ema(P, a, b), a, b))
    for a in (0.15, 0.2, 0.25, 0.3):
        for target_ms in (100.0, 150.0):
            c = (1 - a) / a - target_ms / STRIDE_MS
            if c <= 0:
                continue
            add(f"ema{a}_lead_to{int(target_ms)}ms", "ema_lead", True,
                lambda P, b, gm, a=a, c=c: ema_lead(P, a, c, b))
    for alpha in (0.25, 0.3, 0.4, 0.5, 0.6):
        for beta in (0.005, 0.01, 0.02, 0.05):
            add(f"alphabeta_a{alpha}_b{beta}", "alpha_beta", True,
                lambda P, b, gm, al=alpha, be=beta:
                alpha_beta(P, al, be, b))
    for amp in (0.7, 0.8, 0.85, 0.9, 0.95):
        add(f"global_shrink_a{amp}", "global_shrink", True,
            lambda P, b, gm, amp=amp: gm + amp * (P - gm))
    for amp in (0.8, 0.85, 0.9, 0.95):
        for a in (0.25, 0.3, 0.4, 0.5):
            add(f"ema{a}_global_shrink_a{amp}", "shrink_ema", True,
                lambda P, b, gm, amp=amp, a=a:
                gm + amp * (causal_ema(P, a, b) - gm))
    for s in (0.05, 0.1, 0.2):
        for amp in (0.5, 0.7, 0.85):
            def slow_shrink(P, b, gm, s=s, amp=amp):
                slow = causal_ema(P, s, b)
                return slow + amp * (P - slow)
            add(f"slow_shrink_s{s}_a{amp}", "slow_shrink", True,
                slow_shrink)
    for amp in (0.7, 0.85):
        for a in (0.3, 0.5):
            def ema_slow_shrink(P, b, gm, amp=amp, a=a):
                slow = causal_ema(P, 0.1, b)
                return slow + amp * (causal_ema(P, a, b) - slow)
            add(f"ema{a}_slow_shrink_s0.1_a{amp}", "shrink_ema", True,
                ema_slow_shrink)
    add("median3", "median", False,
        lambda P, b, gm: causal_median(P, 3, b))
    add("median5", "median", False,
        lambda P, b, gm: causal_median(P, 5, b))
    for a in (0.4, 0.5, 0.6, 0.7):
        add(f"median3_ema{a}", "median_ema", False,
            lambda P, b, gm, a=a:
            causal_ema(causal_median(P, 3, b), a, b))
    add("median5_ema0.7", "median_ema", False,
        lambda P, b, gm: causal_ema(causal_median(P, 5, b), 0.7, b))
    for v in (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0):
        add(f"slew_v{v}", "slew", False,
            lambda P, b, gm, v=v: slew(P, v, b))
    for a in (0.25, 0.3, 0.4, 0.5):
        for v in (1.5, 2.0, 2.5, 3.0, 3.5):
            add(f"capped_ema_a{a}_v{v}", "capped_ema", False,
                lambda P, b, gm, a=a, v=v: capped_ema(P, a, v, b))
    for v in (1.5, 2.0, 3.0):
        for a in (0.5, 0.7):
            add(f"slew_v{v}_ema{a}", "slew_ema", False,
                lambda P, b, gm, v=v, a=a:
                causal_ema(slew(P, v, b), a, b))
    return specs


# ------------------------------------------------------------ lag probes
def lag_metadata(spec):
    """Numeric lag probes on synthetic single-channel inputs.

    Step probe: x = 0 then S from t=1; centroid of output increments
    (steps since the step first appears in the output). Impulse
    probe: x = unit impulse at t=1 after a zero start; centroid and
    |impulse|-weighted centroid (LTI families only)."""
    n = 4000
    bounds = np.array([0, n])
    gm = np.zeros((n, 1))
    meta = {}
    for S in (10.0, 20.0, 40.0):
        x = np.zeros((n, 1))
        x[1:] = S
        y = spec["apply"](x, bounds, gm)[:, 0]
        dy = np.diff(y)                       # dy[t-1] = y[t]-y[t-1]
        steps = np.arange(len(dy), dtype=float)
        meta[f"step{int(S)}_centroid_ms"] = float(
            (steps * dy).sum() / dy.sum() * STRIDE_MS)
        if S == 20.0:
            reached = np.flatnonzero(y >= 0.9 * S)
            meta["step20_t90_ms"] = float(reached[0] - 1) * STRIDE_MS \
                if len(reached) else None
            meta["step20_overshoot_frac"] = float(y.max() / S - 1.0)
    if spec["lti"]:
        x = np.zeros((n, 1))
        x[1] = 1.0
        h = spec["apply"](x, bounds, gm)[:, 0][1:]
        steps = np.arange(len(h), dtype=float)
        meta["impulse_centroid_ms"] = float(
            (steps * h).sum() / h.sum() * STRIDE_MS)
        meta["impulse_abs_centroid_ms"] = float(
            (steps * np.abs(h)).sum() / np.abs(h).sum() * STRIDE_MS)
    else:
        meta["impulse_centroid_ms"] = None
        meta["impulse_abs_centroid_ms"] = None
    eps = 0.5
    if spec["lti"]:
        meta["tier_strict"] = bool(
            meta["impulse_abs_centroid_ms"] <= BUDGET_MS + eps)
        meta["tier_typical"] = bool(
            meta["tier_strict"]
            and meta["step10_centroid_ms"] <= BUDGET_MS + eps)
    else:
        meta["tier_strict"] = bool(
            meta["step20_centroid_ms"] <= BUDGET_MS + eps)
        meta["tier_typical"] = bool(
            meta["step10_centroid_ms"] <= BUDGET_MS + eps)
    return meta


# ---------------------------------------------------------------- metrics
class Scorer:
    """Per-participant MAE / R2 (all joints) + index R2_within/corr."""

    def __init__(self, Y, subj, adl, participants):
        self.Y = Y
        self.participants = participants
        self.pcode = np.array([participants.index(s) for s in subj])
        self.counts = np.bincount(
            self.pcode, minlength=len(participants)).astype(float)
        keys = sorted(set(zip(subj.tolist(), adl.tolist())))
        kidx = {k: i for i, k in enumerate(keys)}
        self.rcode = np.array([kidx[k] for k in zip(subj.tolist(),
                                                    adl.tolist())])
        self.n_rec = len(keys)
        self.Yc = self._demean(Y[:, INDEX])
        self.ss_within = np.array([
            np.bincount(self.pcode, weights=self.Yc[:, j] ** 2,
                        minlength=len(participants))
            for j in range(2)]).T
        self.ss_tot = np.empty((len(participants), Y.shape[1]))
        for i, s in enumerate(participants):
            Ys = Y[subj == s]
            self.ss_tot[i] = ((Ys - Ys.mean(0)) ** 2).sum(0)

    def _demean(self, A):
        out = np.empty_like(np.asarray(A, float))
        for j in range(A.shape[1]):
            sums = np.bincount(self.rcode, weights=A[:, j],
                               minlength=self.n_rec)
            ns = np.bincount(self.rcode, minlength=self.n_rec)
            out[:, j] = A[:, j] - (sums / ns)[self.rcode]
        return out

    def score(self, P):
        """Per-participant arrays: mae (n,8), r2 (n,8),
        r2_within (n,2), corr_within (n,2)."""
        n_part = len(self.participants)
        mae = np.empty((n_part, 8))
        r2 = np.empty((n_part, 8))
        for j in range(8):
            mae[:, j] = np.bincount(
                self.pcode, weights=np.abs(P[:, j] - self.Y[:, j]),
                minlength=n_part) / self.counts
            ss_res = np.bincount(
                self.pcode, weights=(P[:, j] - self.Y[:, j]) ** 2,
                minlength=n_part)
            r2[:, j] = 1.0 - ss_res / self.ss_tot[:, j]
        Pc = self._demean(P[:, INDEX])
        r2w = np.empty((n_part, 2))
        corrw = np.empty((n_part, 2))
        for j in range(2):
            ss_res = np.bincount(
                self.pcode, weights=(Pc[:, j] - self.Yc[:, j]) ** 2,
                minlength=n_part)
            r2w[:, j] = 1.0 - ss_res / self.ss_within[:, j]
            sxy = np.bincount(self.pcode,
                              weights=Pc[:, j] * self.Yc[:, j],
                              minlength=n_part)
            sxx = np.bincount(self.pcode, weights=Pc[:, j] ** 2,
                              minlength=n_part)
            with np.errstate(invalid="ignore", divide="ignore"):
                corrw[:, j] = sxy / np.sqrt(sxx * self.ss_within[:, j])
        return {"mae": mae, "r2": r2, "r2_within": r2w,
                "corr_within": corrw}


def per_participant_metrics(sc):
    return {
        "overall_mae": sc["mae"].mean(1),
        "index_mae": sc["mae"][:, INDEX].mean(1),
        "mean_index_r2_within": sc["r2_within"].mean(1),
    }


def summarise(sc):
    pp = per_participant_metrics(sc)
    out = {
        "overall_mae_deg_macro": float(pp["overall_mae"].mean()),
        "index_mae_deg_macro": float(pp["index_mae"].mean()),
        "mean_index_r2_within_macro":
            float(pp["mean_index_r2_within"].mean()),
        "per_joint": {},
    }
    for j, joint in enumerate(JOINTS):
        entry = {"mae_deg_macro": float(sc["mae"][:, j].mean()),
                 "r2_macro": float(sc["r2"][:, j].mean())}
        if j in INDEX:
            entry["r2_within_macro"] = float(
                sc["r2_within"][:, j].mean())
            entry["corr_within_macro"] = float(
                sc["corr_within"][:, j].mean())
        out["per_joint"][joint] = entry
    return out, pp


def bootstrap_delta(vals, raw_vals, better_sign, n_boot=4000):
    d = np.asarray(vals, float) - np.asarray(raw_vals, float)
    rng = np.random.default_rng(BASE_SEED)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {"delta": float(d.mean()),
            "ci95": [float(np.percentile(means, 2.5)),
                     float(np.percentile(means, 97.5))],
            "participants_better": int((d * better_sign > 0).sum())}


def nested_pipeline(cand_scores, allowed, objective):
    """Select on other 16 participants, evaluate held, rotate.

    objective: key into per_participant_metrics; minimised except
    mean_index_r2_within which is maximised."""
    names = [n for n in cand_scores if n in allowed]
    assert names
    n_part = len(DEV)
    assembled = {k: np.empty_like(v) for k, v in
                 cand_scores[names[0]].items()}
    selections = {}
    sign = +1 if objective == "mean_index_r2_within" else -1
    pp = {n: per_participant_metrics(cand_scores[n]) for n in names}
    for i, s in enumerate(DEV):
        others = [j for j in range(n_part) if j != i]
        best = max(names, key=lambda n:
                   sign * pp[n][objective][others].mean())
        selections[str(s)] = best
        for k in assembled:
            assembled[k][i] = cand_scores[best][k][i]
    return assembled, selections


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
    gru3 = np.mean([d3[f"preds_seed{i}"].astype(float)
                    for i in range(3)], axis=0)
    bases["ens50"] = 0.5 * bases["gru7_seed0"] + 0.5 * gru3

    # Exclude-self global mean rows (all joints).
    gm_all = np.empty_like(Y)
    for s in DEV:
        gm_all[subj == s] = Y[subj != s].mean(0)

    specs = build_specs()
    lag = {spec["name"]: lag_metadata(spec) for spec in specs}
    tiers = {
        tier: {n for n, m in lag.items() if m[f"tier_{tier}"]}
        for tier in ("strict", "typical")}
    print(f"{len(specs)} candidates; strict tier "
          f"{len(tiers['strict'])}, typical tier "
          f"{len(tiers['typical'])}")

    scorer = Scorer(Y, subj, adl, DEV)
    out_bases = {}
    for base_name, P in bases.items():
        out_bases[base_name] = {}
        for scope in ("index_only", "all_joint"):
            cols = INDEX if scope == "index_only" else list(range(8))
            gm = gm_all[:, cols]
            cand_scores = {}
            fixed = {}
            for spec in specs:
                Q = P.copy()
                Q[:, cols] = spec["apply"](P[:, cols], bounds, gm)
                sc = scorer.score(Q)
                cand_scores[spec["name"]] = sc
                summ, _ = summarise(sc)
                summ["family"] = spec["family"]
                summ["lag"] = lag[spec["name"]]
                fixed[spec["name"]] = summ
            raw_summ, raw_pp = summarise(cand_scores["raw"])

            objectives = ("index_mae", "mean_index_r2_within") \
                if scope == "index_only" else ("overall_mae",)
            pipelines = {}
            for tier in ("strict", "typical"):
                for objective in objectives:
                    tag = f"nested_{tier}_by_{objective}"
                    assembled, selections = nested_pipeline(
                        cand_scores, tiers[tier], objective)
                    summ, pp = summarise(assembled)
                    summ["delta_vs_raw_participant_bootstrap"] = {
                        "overall_mae": bootstrap_delta(
                            pp["overall_mae"], raw_pp["overall_mae"], -1),
                        "index_mae": bootstrap_delta(
                            pp["index_mae"], raw_pp["index_mae"], -1),
                        "mean_index_r2_within": bootstrap_delta(
                            pp["mean_index_r2_within"],
                            raw_pp["mean_index_r2_within"], +1),
                    }
                    summ["selections_per_held_participant"] = selections
                    summ["selection_counts"] = dict(
                        Counter(selections.values()))
                    summ["selected_lag"] = {
                        n: lag[n] for n in set(selections.values())}
                    pipelines[tag] = summ
                    dd = summ["delta_vs_raw_participant_bootstrap"]
                    print(
                        f"{base_name} {scope} {tag}: overall "
                        f"{summ['overall_mae_deg_macro']:.3f} "
                        f"({dd['overall_mae']['delta']:+.3f} "
                        f"[{dd['overall_mae']['ci95'][0]:+.3f},"
                        f"{dd['overall_mae']['ci95'][1]:+.3f}]) index "
                        f"{summ['index_mae_deg_macro']:.3f} "
                        f"({dd['index_mae']['delta']:+.3f}) R2w "
                        f"{summ['mean_index_r2_within_macro']:+.3f} "
                        f"({dd['mean_index_r2_within']['delta']:+.3f}) "
                        f"sel {summ['selection_counts']}")
            # Best fixed candidate per tier on all dev (exploratory).
            best_fixed = {}
            for tier in ("strict", "typical"):
                pool = [n for n in tiers[tier]]
                key = "index_mae_deg_macro" if scope == "index_only" \
                    else "overall_mae_deg_macro"
                best_fixed[tier] = min(pool, key=lambda n: fixed[n][key])
            out_bases[base_name][scope] = {
                "raw": raw_summ,
                "fixed_candidates_exploratory": fixed,
                "best_fixed_on_all_dev_exploratory": best_fixed,
                "pipelines": pipelines,
            }
            print(f"{base_name} {scope} raw: overall "
                  f"{raw_summ['overall_mae_deg_macro']:.3f} index "
                  f"{raw_summ['index_mae_deg_macro']:.3f} R2w "
                  f"{raw_summ['mean_index_r2_within_macro']:+.3f}; "
                  f"best fixed strict {best_fixed['strict']}, "
                  f"typical {best_fixed['typical']}")

    anchors = {
        "gru7_overall_mae_deg":
            out_bases["gru7_seed0"]["all_joint"]["raw"]
            ["overall_mae_deg_macro"],
        "gru7_published_deg": 15.485,
        "ens50_overall_mae_deg":
            out_bases["ens50"]["all_joint"]["raw"]
            ["overall_mae_deg_macro"],
        "ens50_published_deg": 15.073,
        "ens50_ema0.3_all_joint_overall_mae_deg":
            out_bases["ens50"]["all_joint"]
            ["fixed_candidates_exploratory"]["ema_0.3"]
            ["overall_mae_deg_macro"],
        "ens50_ema0.3_published_deg": 14.63,
    }
    assert abs(anchors["gru7_overall_mae_deg"] - 15.485) < 0.01
    assert abs(anchors["ens50_overall_mae_deg"] - 15.073) < 0.01
    assert abs(anchors["ens50_ema0.3_all_joint_overall_mae_deg"]
               - 14.63) < 0.01

    # Alpha-beta centroid trap diagnostic: best excluded alpha-beta.
    ab_excluded = {
        n: m for n, m in lag.items()
        if n.startswith("alphabeta") and not m["tier_typical"]}
    out = {
        "protocol": (
            "Dev LOSO only (17 participants, 85,465 windows, 441 "
            "recordings, 50 ms stride). Causal post-processing of "
            "saved predictions with <=150 ms added lag, candidate "
            "chosen by nested participant CV (tune on 16, evaluate "
            "held participant, rotate), index-only and all-joint "
            "scopes. Post-hoc-layer nesting only (base preds of "
            "other participants come from models trained including "
            "the held participant). Test participants [5, 14, 15, "
            "18, 20] never loaded."),
        "lag_accounting": {
            "stride_ms": STRIDE_MS,
            "added_lag_budget_ms": BUDGET_MS,
            "existing_pipeline_delay": (
                "Prediction at t uses EMG from [t-300 ms, t-100 ms] "
                "(200 ms trailing window, 100 ms lag; "
                "results/latency_results.json), so effective delay "
                "is ~100 ms + compute + added post-processing lag. "
                "The 150 ms budget here is added lag only."),
            "lti_rule": (
                "|impulse|-weighted centroid <= 150 ms. Plain "
                "centroid is gameable: alpha-beta velocity "
                "extrapolation makes it exactly 0 ms at any "
                "smoothing strength (see alphabeta_excluded)."),
            "nonlinear_rule_strict":
                "20 deg step-response centroid <= 150 ms.",
            "nonlinear_rule_typical": (
                "10 deg step-response centroid <= 150 ms; 20/40 "
                "deg step lag may exceed budget (reported per "
                "candidate), so typical tier is not a worst-case "
                "latency guarantee."),
            "ema_mean_lag_formula": "(1-alpha)/alpha * 50 ms; "
                                    "alpha=0.25 is exactly 150 ms.",
        },
        "participants": DEV,
        "candidate_count": len(specs),
        "tier_counts": {t: len(s) for t, s in tiers.items()},
        "alphabeta_excluded_by_abs_centroid": ab_excluded,
        "reproduction_anchors": anchors,
        "caveats": [
            "Candidate grid and objectives designed after seeing "
            "rounds 6-8 dev results; nested selection removes "
            "per-participant selection bias, not design-level dev "
            "adaptation. Freezing one pipeline and evaluating once "
            "on held-out participants is the only route to a claim; "
            "not run here.",
            "R2_within demeaning uses each recording's full mean "
            "(future included): diagnostic, not deployable.",
            "Slew/capped-EMA lag is amplitude-dependent and "
            "unbounded for large fast movements; typical-tier "
            "numbers must travel with their 20/40 deg step lag.",
            "GRU7 is seed 0 only; ens50 mixes 7ch GRU with the "
            "clean 3ch seed ensemble (not a 3-sensor result).",
            "Dev-only and exploratory: no held-out test claim, no "
            "real-time claim (ground truth was zero-phase filtered "
            "upstream).",
        ],
        "bases": out_bases,
    }
    path = ROOT / "results" / "index_latency150.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
