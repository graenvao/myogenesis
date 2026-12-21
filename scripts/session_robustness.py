"""Simulated electrode-reattachment robustness proxy, dev only.

IMPORTANT HONESTY BOUNDARY
--------------------------
KIN-MUS UJI has ONE session per participant (docs/DATASET_CARD.md:
"one lab, one session ... electrode re-donning untested"). True
session-to-session / re-donning generalisation is therefore NOT
measurable from this dataset, and nothing in this script measures it.
What is measured is a *simulated proxy*: synthetic perturbations that
mimic some physical consequences of removing and re-attaching forearm
electrodes (per-channel gain change from placement/skin contact,
additive noise floor, a dead channel, adjacent channels swapped or
rotated as an armband would be), applied to the held-out participant's
features only, with NO recalibration unless a condition says so.

Models / protocol
-----------------
Primary (unbiased) lane: leave-one-participant-out ridge, identical
architecture to the frozen v1 model (alpha=100, log10 RMS/MAV/WL
features, train-only standardisation, 7ch and best-3ch spots
[2, 3, 6]). The held participant is perturbed; the other 16 train
clean. This estimates "new participant + simulated re-donning
perturbation, no recalibration", which is the strongest proxy the
data supports.

Secondary lane (labelled in-sample): the shipped frozen weights
(models/frozen_ridge{7,3}.npz) applied to the same dev features.
Those weights were trained on all 17 dev participants, so their clean
dev MAE is in-sample and optimistic; only the *degradation pattern*
is shown, never as a generalisation estimate. Mechanically the
weights are compatible (21/9 inputs, 18 outputs; primary joints are
columns [5, 6, 7, 8, 10, 11, 14, 15] and the cached Y is exactly
those 8), but training-set overlap makes them the wrong primary tool.

Feature layout (src/features.py): X = log10([RMS(7), MAV(7), WL(7)]
+ 1e-5), trailing 200 ms window, 100 ms lag. Perturbations are
applied in the linear amplitude domain where that is well defined
(gain, dropout, swap/shift are exact at feature level; a raw-signal
gain g scales RMS/MAV/WL by exactly g). Additive noise is simulated
two ways, both labelled approximations because summary features do
not determine the exact raw-noise response:
  * log_noise: iid Gaussian noise added to log10 features (dex).
    A 200 ms window averages raw noise, so iid feature noise likely
    OVERSTATES window-to-window jitter.
  * noise_floor: deterministic inflation of each summary statistic
    by an additive raw noise floor sigma = k * (participant's median
    RMS in that channel): RMS' = sqrt(RMS^2 + sigma^2),
    MAV' ~ sqrt(MAV^2 + (sqrt(2/pi) sigma)^2),
    WL' ~ sqrt(WL^2 + (2/sqrt(pi) sigma)^2). Quadrature forms are
    approximations for Gaussian noise.

One perturbation draw per participant per seed, applied to all of
that participant's windows (a re-donning is a session-level event,
not per-window). Participant is the statistical unit: macro MAE over
17 participants, paired participant-bootstrap 95% CIs for the delta
vs clean (seed conditions average over seeds within participant
first; seed SD of the macro is reported separately).

Mitigation conditions (transductive, labelled): after a G=2 gain
perturbation, replace the training standardisation with the held
participant's own perturbed-feature mean (shift correction) or
mean+SD (full re-standardisation), computed over their whole
session including future activities. That is an upper-bound
session-calibration diagnostic, not a causal/deployable procedure.

Dev only: test participants [5, 14, 15, 18, 20] are never loaded
(asserted). Output: results/session_robustness.json. No commit.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEV = [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 19, 21, 22]
TEST = [5, 14, 15, 18, 20]
PRIMARY_COLS = [5, 6, 7, 8, 10, 11, 14, 15]
JOINTS = ["MCP2_F", "PIP2_F", "MCP3_F", "PIP3_F",
          "MCP4_F", "PIP4_F", "MCP5_F", "PIP5_F"]
EPS = 1e-5
FLOOR = float(np.log10(EPS))          # -5.0, dead-channel amplitude
ALPHA = 100.0
N_SEEDS = 20
BASE_SEED = 20261222
CHANNEL_SETS = {"ridge7": list(range(7)), "ridge3": [2, 3, 6]}


# ------------------------------------------------------------- transforms
# All transforms take X (n, 21) log10 features and return a perturbed
# copy. Channel c occupies columns c, 7 + c, 14 + c (RMS, MAV, WL).
def _amp(X):
    return np.maximum(10.0 ** X - EPS, 0.0)


def _log(A):
    return np.log10(np.maximum(A, 0.0) + EPS)


def apply_gain(X, gains):
    """Per-channel amplitude gain (exact: RMS/MAV/WL all scale by g)."""
    A = _amp(X)
    for c, g in enumerate(gains):
        for b in range(3):
            A[:, b * 7 + c] *= g
    return _log(A)


def apply_log_noise(X, sigma_dex, rng):
    """iid Gaussian noise on log10 features (approximation, see header)."""
    return X + rng.normal(0.0, sigma_dex, X.shape)


def apply_noise_floor(X, k, median_rms):
    """Deterministic summary-statistic inflation from a raw noise floor.

    median_rms: (7,) participant median linear RMS per channel.
    sigma_c = k * median_rms[c]. Quadrature approximations for
    additive Gaussian raw noise (see header)."""
    A = _amp(X)
    sigma = k * np.asarray(median_rms, float)
    coef = [1.0, np.sqrt(2.0 / np.pi), 2.0 / np.sqrt(np.pi)]
    for b in range(3):
        A[:, b * 7:(b + 1) * 7] = np.sqrt(
            A[:, b * 7:(b + 1) * 7] ** 2 + (coef[b] * sigma) ** 2)
    return _log(A)


def apply_dropout(X, channel, fill=None):
    """Dead channel: amplitude -> 0 (log floor), or fill values (21,)
    e.g. training-mean imputation for that channel's 3 features."""
    out = X.copy()
    for b in range(3):
        j = b * 7 + channel
        out[:, j] = FLOOR if fill is None else fill[j]
    return out


def apply_swap(X, a, b):
    out = X.copy()
    for blk in range(3):
        i, j = blk * 7 + a, blk * 7 + b
        out[:, [i, j]] = X[:, [j, i]]
    return out


def apply_channel_permutation(X, perm):
    """New channel c receives old channel perm[c]'s features."""
    out = X.copy()
    for blk in range(3):
        out[:, blk * 7:(blk + 1) * 7] = X[:, blk * 7 + np.asarray(perm)]
    return out


def apply_shift(X, k):
    """Cyclic channel rotation by k (armband rotated one spot)."""
    return apply_channel_permutation(X, [(c - k) % 7 for c in range(7)])


# ----------------------------------------------------------------- models
def _cols(channels):
    return [b * 7 + c for b in range(3) for c in channels]


class RidgeModel:
    """Standardised ridge in the 21-feature layout; predicts 8 primary."""

    def __init__(self, channels, mu21, sd21, W, y_mu):
        self.channels = list(channels)
        self.cols = _cols(channels)
        self.mu21, self.sd21 = mu21, sd21      # full 21-layout stats
        self.W, self.y_mu = W, y_mu            # W: (len(cols), 8)

    def predict(self, X, recalibration=None):
        Xc = X[:, self.cols]
        if recalibration == "shift":
            mu, sd = Xc.mean(0), self.sd21[self.cols]
        elif recalibration == "full":
            mu, sd = Xc.mean(0), Xc.std(0)
            sd = np.where(sd < 1e-9, 1.0, sd)
        elif recalibration is None:
            mu, sd = self.mu21[self.cols], self.sd21[self.cols]
        else:
            raise ValueError(recalibration)
        return ((Xc - mu) / sd) @ self.W + self.y_mu


def fit_ridge_gram(stats, channels, alpha=ALPHA):
    """Closed-form ridge from sufficient statistics (exact, fast).

    stats: dict with n, sx (21,), sy (8,), sxx (21,21), sxy (21,8)
    over the training rows. Population SD, as in src/decoder.py."""
    cols = _cols(channels)
    n = stats["n"]
    mu = stats["sx"] / n
    var = np.diag(stats["sxx"]) / n - mu ** 2
    sd = np.sqrt(np.maximum(var, 0.0))
    sd = np.where(sd < 1e-9, 1.0, sd)
    y_mu = stats["sy"] / n
    cov_xx = stats["sxx"] / n - np.outer(mu, mu)
    cov_xy = stats["sxy"] / n - np.outer(mu, y_mu)
    G = cov_xx[np.ix_(cols, cols)] / np.outer(sd[cols], sd[cols]) * n
    C = cov_xy[cols] / sd[cols][:, None] * n
    W = np.linalg.solve(G + alpha * np.eye(len(cols)), C)
    return RidgeModel(channels, mu, sd, W, y_mu)


def participant_stats(X, Y, subj, participants):
    stats = {}
    for s in participants:
        m = subj == s
        stats[s] = {"n": int(m.sum()), "sx": X[m].sum(0), "sy": Y[m].sum(0),
                    "sxx": X[m].T @ X[m], "sxy": X[m].T @ Y[m]}
    return stats


def subtract_stats(total, part):
    return {k: total[k] - part[k] for k in total}


def total_stats(stats):
    tot = None
    for st in stats.values():
        tot = dict(st) if tot is None else {k: tot[k] + st[k] for k in tot}
    return tot


def frozen_model(name, channels):
    f = np.load(ROOT / "models" / f"frozen_{name}.npz")
    assert list(f["channels"]) == list(channels)
    mu21 = np.zeros(21)
    sd21 = np.ones(21)
    mu21[_cols(channels)] = f["mu"]
    sd21[_cols(channels)] = f["sd"]
    return RidgeModel(channels, mu21, sd21,
                      f["W"][:, PRIMARY_COLS], f["y_mu"][PRIMARY_COLS])


# -------------------------------------------------------------- evaluation
def _rng(seed, participant):
    return np.random.default_rng(
        np.random.SeedSequence([BASE_SEED, seed, participant]))


def evaluate(models_by_participant, X, Y, subj, participants,
             perturb=None, seeds=(0,), recalibration=None):
    """Per-participant primary + index MAE, averaged over seeds.

    perturb(participant, X_block, rng, model) -> perturbed X_block.
    One draw per participant per seed (session-level)."""
    per_part = {s: [] for s in participants}
    per_part_index = {s: [] for s in participants}
    macro_per_seed = []
    for seed in seeds:
        seed_maes = []
        for s in participants:
            m = subj == s
            model = models_by_participant[s]
            Xt = X[m] if perturb is None else perturb(
                s, X[m], _rng(seed, s), model)
            P = model.predict(Xt, recalibration=recalibration)
            mae = float(np.abs(P - Y[m]).mean())
            per_part[s].append(mae)
            per_part_index[s].append(
                float(np.abs(P[:, :2] - Y[m][:, :2]).mean()))
            seed_maes.append(mae)
        macro_per_seed.append(float(np.mean(seed_maes)))
    return {
        "per_participant_mae_deg": {str(s): float(np.mean(per_part[s]))
                                    for s in participants},
        "per_participant_index_mae_deg":
            {str(s): float(np.mean(per_part_index[s])) for s in participants},
        "macro_mae_deg": float(np.mean(macro_per_seed)),
        "macro_index_mae_deg": float(np.mean(
            [np.mean(per_part_index[s]) for s in participants])),
        "seed_sd_macro_deg": float(np.std(macro_per_seed))
        if len(seeds) > 1 else None,
        "n_seeds": len(seeds),
    }


def bootstrap_delta(per_part, clean_per_part, participants, n_boot=4000):
    """Paired participant-bootstrap CI for macro delta vs clean."""
    d = np.array([per_part[str(s)] - clean_per_part[str(s)]
                  for s in participants])
    rng = np.random.default_rng(BASE_SEED)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {"delta_macro_deg": float(d.mean()),
            "delta_ci95_deg": [float(np.percentile(means, 2.5)),
                               float(np.percentile(means, 97.5))],
            "participants_worse": int((d > 0).sum()),
            "n_participants": len(participants)}


def condition_entry(result, clean, participants):
    entry = {k: result[k] for k in
             ("macro_mae_deg", "macro_index_mae_deg", "seed_sd_macro_deg",
              "n_seeds", "per_participant_mae_deg",
              "per_participant_index_mae_deg")}
    entry.update(bootstrap_delta(result["per_participant_mae_deg"],
                                 clean["per_participant_mae_deg"],
                                 participants))
    return entry


# ------------------------------------------------------------------- main
def main():
    d = np.load(ROOT / "data" / "v1_dev_ridge_features.npz")
    X, Y, meta = d["X"].astype(float), d["Y"].astype(float), d["meta"]
    subj = meta[:, 0].astype(int)
    assert sorted(set(subj.tolist())) == DEV
    assert not set(subj.tolist()) & set(TEST), "TEST LEAK"
    assert X.shape == (85465, 21) and Y.shape == (85465, 8)

    stats = participant_stats(X, Y, subj, DEV)
    tot = total_stats(stats)
    median_rms = {s: np.median(_amp(X[subj == s])[:, :7], axis=0)
                  for s in DEV}

    lanes = {}
    for name, chans in CHANNEL_SETS.items():
        loso = {s: fit_ridge_gram(subtract_stats(tot, stats[s]), chans)
                for s in DEV}
        froz = frozen_model(name, chans)
        lanes[f"{name}_loso"] = loso
        lanes[f"{name}_frozen_in_sample"] = {s: froz for s in DEV}

    # Perturbation factories. Each returns perturb(s, Xb, rng, model).
    def gain_factory(G):
        def f(s, Xb, rng, model):
            gains = np.exp(rng.uniform(-np.log(G), np.log(G), 7))
            return apply_gain(Xb, gains)
        return f

    def global_gain_factory(g):
        return lambda s, Xb, rng, model: apply_gain(Xb, np.full(7, g))

    def log_noise_factory(sigma):
        return lambda s, Xb, rng, model: apply_log_noise(Xb, sigma, rng)

    def noise_floor_factory(k):
        return lambda s, Xb, rng, model: apply_noise_floor(
            Xb, k, median_rms[s])

    def dropout_factory(c, impute):
        def f(s, Xb, rng, model):
            return apply_dropout(Xb, c, fill=model.mu21 if impute else None)
        return f

    def combined_factory(G, sigma, drop_random):
        def f(s, Xb, rng, model):
            gains = np.exp(rng.uniform(-np.log(G), np.log(G), 7))
            Xt = apply_log_noise(apply_gain(Xb, gains), sigma, rng)
            if drop_random:
                Xt = apply_dropout(Xt, int(rng.integers(0, 7)))
            return Xt
        return f

    seed20 = tuple(range(N_SEEDS))
    # (key, perturb, seeds, recalibration, description)
    conditions = [("clean", None, (0,), None, "no perturbation")]
    for G in (1.25, 1.5, 2.0, 3.0):
        conditions.append((
            f"gain_per_channel_G{G}", gain_factory(G), seed20, None,
            f"per-channel gain log-uniform in [1/{G}, {G}], one draw "
            "per participant-session"))
    for g in (0.5, 0.75, 1.5, 2.0):
        conditions.append((
            f"gain_global_{g}", global_gain_factory(g), (0,), None,
            f"all channels scaled by {g}"))
    for sigma in (0.05, 0.1, 0.2, 0.3):
        conditions.append((
            f"log_noise_sigma{sigma}", log_noise_factory(sigma), seed20,
            None, f"iid Gaussian noise on log10 features, sigma={sigma} dex"))
    for k in (0.25, 0.5, 1.0, 2.0):
        conditions.append((
            f"noise_floor_k{k}", noise_floor_factory(k), (0,), None,
            f"additive raw noise floor sigma={k} x participant median "
            "RMS per channel (quadrature approximation)"))
    for c in range(7):
        conditions.append((
            f"dropout_floor_ch{c}", dropout_factory(c, False), (0,), None,
            f"channel {c} (spot {c + 1}) dead, amplitude -> 0"))
        conditions.append((
            f"dropout_impute_ch{c}", dropout_factory(c, True), (0,), None,
            f"channel {c} (spot {c + 1}) replaced by training mean"))
    for a in range(6):
        conditions.append((
            f"swap_adjacent_{a}_{a + 1}",
            lambda s, Xb, rng, model, a=a: apply_swap(Xb, a, a + 1),
            (0,), None, f"channels {a} and {a + 1} swapped"))
    for k in (1, -1):
        conditions.append((
            f"shift_{k:+d}", lambda s, Xb, rng, model, k=k:
            apply_shift(Xb, k), (0,), None,
            f"cyclic channel rotation by {k:+d} spot (armband rotated)"))
    conditions.append((
        "random_permutation",
        lambda s, Xb, rng, model: apply_channel_permutation(
            Xb, rng.permutation(7)),
        seed20, None, "channels randomly permuted (extreme misplacement)"))
    conditions.append((
        "combined_mild", combined_factory(1.5, 0.05, False), seed20, None,
        "gain G=1.5 + log-noise sigma=0.05"))
    conditions.append((
        "combined_severe", combined_factory(2.0, 0.1, True), seed20, None,
        "gain G=2 + log-noise sigma=0.1 + one random dead channel"))
    conditions.append((
        "gain_G2.0_recal_shift", gain_factory(2.0), seed20, "shift",
        "gain G=2, then TRANSDUCTIVE shift correction: held "
        "participant's own perturbed-feature mean replaces training "
        "mean (whole session, future included; upper-bound diagnostic)"))
    conditions.append((
        "gain_G2.0_recal_full", gain_factory(2.0), seed20, "full",
        "gain G=2, then TRANSDUCTIVE full re-standardisation with held "
        "participant's own perturbed-feature mean+SD (whole session; "
        "upper-bound diagnostic)"))

    out_lanes = {}
    for lane_name, models in lanes.items():
        clean = evaluate(models, X, Y, subj, DEV)
        entries = {}
        for key, perturb, seeds, recal, desc in conditions:
            res = clean if key == "clean" else evaluate(
                models, X, Y, subj, DEV, perturb, seeds, recal)
            entry = condition_entry(res, clean, DEV)
            entry["description"] = desc
            entries[key] = entry
        out_lanes[lane_name] = {
            "clean_macro_mae_deg": clean["macro_mae_deg"],
            "conditions": entries,
        }
        print(f"\n{lane_name} clean {clean['macro_mae_deg']:.3f} deg")
        for key, *_ in conditions:
            e = entries[key]
            print(f"  {key:28s} MAE {e['macro_mae_deg']:7.3f}  "
                  f"delta {e['delta_macro_deg']:+7.3f} "
                  f"[{e['delta_ci95_deg'][0]:+.3f}, "
                  f"{e['delta_ci95_deg'][1]:+.3f}]  "
                  f"index {e['macro_index_mae_deg']:.3f}  "
                  f"worse {e['participants_worse']}/17")

    # Reproduction anchors: LOSO clean must match published dev numbers.
    anchors = {
        "ridge7_loso_clean_deg": out_lanes["ridge7_loso"]["clean_macro_mae_deg"],
        "ridge7_loso_published_deg": 16.667,
        "ridge3_loso_clean_deg": out_lanes["ridge3_loso"]["clean_macro_mae_deg"],
        "ridge3_loso_published_deg": 16.857,
    }
    assert abs(anchors["ridge7_loso_clean_deg"] - 16.667) < 0.01
    assert abs(anchors["ridge3_loso_clean_deg"] - 16.857) < 0.01

    out = {
        "protocol": (
            "SIMULATED reattachment proxy, dev only (17 participants, "
            "85,465 windows). KIN-MUS UJI has one session per "
            "participant, so true session/re-donning generalisation is "
            "NOT measurable and is not claimed. Perturbations applied "
            "to the held participant only, one draw per "
            "participant-session, no recalibration except labelled "
            "transductive conditions. Primary lane: LOSO ridge "
            "(alpha=100). Frozen lane: shipped weights trained on all "
            "17 dev participants, applied in-sample; degradation "
            "pattern only. Test participants [5, 14, 15, 18, 20] "
            "never loaded."),
        "feature_layout": "X = log10([RMS(7), MAV(7), WL(7)] + 1e-5); "
                          "channel c at columns c, 7+c, 14+c",
        "participants": DEV,
        "n_windows": int(len(Y)),
        "n_seeds_random_conditions": N_SEEDS,
        "base_seed": BASE_SEED,
        "channel_sets_0based": CHANNEL_SETS,
        "reproduction_anchors": anchors,
        "caveats": [
            "Simulated proxy only: real re-donning also changes which "
            "muscles each spot sees (spatial mixing), skin impedance "
            "spectra, and fatigue state; none of that is in the data.",
            "Gain/dropout/swap/shift are exact at feature level; "
            "additive-noise conditions are approximations (iid "
            "log-feature noise likely overstates jitter; noise-floor "
            "quadrature forms approximate the summary-statistic "
            "response).",
            "Perturbation magnitudes are chosen, not measured from "
            "re-donning data; curves show sensitivity, not expected "
            "real-world degradation.",
            "Frozen-weight lane is in-sample on dev (trained on these "
            "17 participants); its clean MAE is optimistic.",
            "Recalibration conditions are transductive (whole held "
            "session incl. future activities): upper-bound diagnostic, "
            "not a deployable causal procedure.",
            "Dev-only and exploratory: no held-out test claim.",
        ],
        "lanes": out_lanes,
    }
    path = ROOT / "results" / "session_robustness.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
