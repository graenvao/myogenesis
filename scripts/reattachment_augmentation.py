"""Reattachment-gap mitigation by training augmentation (dev LOSO).

Question: does augmenting the TRAINING participants with simulated
electrode-reattachment perturbations (per-channel gain, fractional
index-neighbour mixing / misplacement, log-feature noise, occasional
adjacent swap, occasional dead channel fed as a constant) make the
ridge decoder degrade less on a held-out participant who is then
perturbed the same ways -- and what does it cost on clean data?

HONESTY BOUNDARY (same as scripts/session_robustness.py and
scripts/reattachment_proxy.py): KIN-MUS UJI has ONE session per
participant, so true re-donning generalisation is NOT measurable and
is not claimed. Both the augmentation distribution and the evaluation
perturbations are chosen simulations, and they deliberately overlap
(gain G<=2, mixing w<=0.5 are in-distribution for the augmented arms),
so improvements on those conditions show the model can be made
insensitive to THIS proxy family, not that it survives real
reattachment. Out-of-distribution probes are included for exactly
that reason: gain G=3 (train G=2), full rotation (train w<=0.5),
Monte-Carlo severe w~U[0,1], log-noise sigma=0.1 (train 0.05), and
adjacent swap for the arms that never train on swaps. Recipe
constants (R, weights, probabilities) were fixed before running and
all arms are reported, but this is still exploratory dev analysis:
no arm was selected on test data (test participants are never
loaded) and no fresh-participant claim follows.

Protocol / leakage controls
---------------------------
- LOSO over the 17 dev participants, ridge alpha=100 baseline,
  identical features/channel sets to the frozen v1 model
  (ridge7 all channels, ridge3 spots 3+4+7 = channels [2, 3, 6]).
- Augmentation is applied to TRAINING participants only. Each
  training participant contributes the clean block (weight 1) plus
  R=8 session-level replicas (weight 0.25 each, so augmented weight
  is 2x clean, total 3x): one perturbation draw per replica applied
  to that participant's whole block, because a re-donning is a
  session-level event, not per-window. Replica sufficient statistics
  are precomputed per participant, and a fold's training statistics
  sum only the other 16 participants' clean+replica statistics --
  the held participant's replicas exist in memory but are never
  summed into their own fold (asserted in tests by perturbing the
  held participant's statistics and checking the fold is unchanged).
- Standardisation (mu/sd) comes from the augmented training pool,
  as it would for a shipped augmented model. Dead-channel imputation
  at evaluation uses each model's own training mu.
- Alpha is scaled by the total weight multiplier (100 * 3 = 300 for
  augmented arms) so the per-sample ridge penalty matches the
  baseline; without this, replicating data would silently weaken
  regularisation 3x and confound the comparison. A sensitivity arm
  (gain+shift, alpha=100 unscaled) is reported to show the size of
  that confound.
- Evaluation draws are paired: the same perturbed held-out blocks
  (same seeds, same gain/shift/noise draws, session-level) are fed
  to every arm, and random-condition gain draws reuse the v1/v2 RNG
  stream so baseline anchors reproduce exactly. Participant is the
  statistical unit: macro MAE over 17, paired participant-bootstrap
  95% CIs for augmented-minus-baseline per condition (seeds averaged
  within participant first).

Arms (incremental ablation; identical component draws across arms,
each arm applies a subset):
  baseline          clean training only
  aug_gain          + per-channel gain, log-uniform G=2
  aug_gain_shift    + fractional mixing w~U[0, 0.5], random direction
  aug_gain_shift_noise
                    + iid log-feature noise sigma=0.05 dex per window
  aug_full          + swap event p=0.2 (random adjacent pair) and
                      dead event p=0.2 (one channel set to that
                      training participant's own clean channel mean,
                      i.e. a constant, teaching the model a constant
                      channel carries no information; at evaluation
                      the constant is the training-pool mean)

Transform order inside a replica: shift -> swap -> gain -> noise ->
dead-fill (last, so the dead channel stays exactly constant).

Output: results/reattachment_augmentation.json. No commit.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import reattachment_proxy as rp  # noqa: E402
import session_robustness as sr  # noqa: E402

DEV = sr.DEV
N_SEEDS = sr.N_SEEDS
R_REPLICAS = 8
REPLICA_WEIGHT = 0.25
TOTAL_WEIGHT_MULT = 1.0 + R_REPLICAS * REPLICA_WEIGHT   # 3.0
TRAIN_GAIN_G = 2.0
TRAIN_W_MAX = 0.5
TRAIN_NOISE_SIGMA = 0.05
SWAP_P = 0.2
DEAD_P = 0.2
AUG_SEED_TAG = 777001

# arm -> (components applied, alpha multiplier)
ARMS = {
    "baseline": (frozenset(), 1.0),
    "aug_gain": (frozenset({"gain"}), TOTAL_WEIGHT_MULT),
    "aug_gain_shift": (frozenset({"gain", "shift"}), TOTAL_WEIGHT_MULT),
    "aug_gain_shift_noise": (frozenset({"gain", "shift", "noise"}),
                             TOTAL_WEIGHT_MULT),
    "aug_full": (frozenset({"gain", "shift", "noise", "swap", "dead"}),
                 TOTAL_WEIGHT_MULT),
    # Sensitivity: same data as aug_gain_shift, alpha NOT scaled.
    "aug_gain_shift_alpha100": (frozenset({"gain", "shift"}), 1.0),
}


# ------------------------------------------------------- augmentation draws
def draw_components(rng, n_windows):
    """All replica perturbation components, drawn in a fixed order so
    every arm sees identical draws and applies its subset."""
    return {
        "gains": np.exp(rng.uniform(-np.log(TRAIN_GAIN_G),
                                     np.log(TRAIN_GAIN_G), 7)),
        "toward": 1 if rng.random() < 0.5 else -1,
        "w": float(rng.uniform(0.0, TRAIN_W_MAX)),
        "swap_event": bool(rng.random() < SWAP_P),
        "swap_pair": int(rng.integers(0, 6)),
        "dead_event": bool(rng.random() < DEAD_P),
        "dead_channel": int(rng.integers(0, 7)),
        "noise": rng.normal(0.0, TRAIN_NOISE_SIGMA, (n_windows, 21)),
    }


def apply_replica(X, comp, components, participant_clean_mean):
    """One augmented replica of a training participant's block.

    participant_clean_mean: (21,) that participant's own clean feature
    mean, used as the constant fill for a dead channel (training-side
    quantity only; never the held participant's)."""
    Xt = X
    if "shift" in components:
        Xt = rp.apply_fractional_shift(Xt, comp["w"], comp["toward"])
    if "swap" in components and comp["swap_event"]:
        a = comp["swap_pair"]
        Xt = sr.apply_swap(Xt, a, a + 1)
    if "gain" in components:
        Xt = sr.apply_gain(Xt, comp["gains"])
    if "noise" in components:
        Xt = Xt + comp["noise"]
    if "dead" in components and comp["dead_event"]:
        Xt = sr.apply_dropout(Xt, comp["dead_channel"],
                              fill=participant_clean_mean)
    return Xt


def _replica_rng(participant, replica):
    return np.random.default_rng(np.random.SeedSequence(
        [sr.BASE_SEED, AUG_SEED_TAG, participant, replica]))


def participant_augmented_stats(X, Y, subj, participants, components):
    """Per-participant weighted sufficient statistics: clean (w=1)
    plus R replicas (w=REPLICA_WEIGHT each). Returns {s: stats}.
    For the baseline arm (no components) replicas would be exact
    clean copies, so only clean stats are returned."""
    out = {}
    for s in participants:
        m = subj == s
        Xb, Yb = X[m], Y[m]
        stats = sr.participant_stats(Xb, Yb, np.full(len(Yb), s), [s])[s]
        if components:
            clean_mean = Xb.mean(0)
            for r in range(R_REPLICAS):
                comp = draw_components(_replica_rng(s, r), len(Yb))
                Xt = apply_replica(Xb, comp, components, clean_mean)
                rs = sr.participant_stats(
                    Xt, Yb, np.full(len(Yb), s), [s])[s]
                for k in stats:
                    stats[k] = stats[k] + REPLICA_WEIGHT * rs[k]
        out[s] = stats
    return out


def fold_training_stats(aug_stats, held, participants):
    """Sum training statistics over everyone except `held`. The held
    participant's clean and replica statistics are excluded by
    construction."""
    tot = None
    for s in participants:
        if s == held:
            continue
        tot = (dict(aug_stats[s]) if tot is None
               else {k: tot[k] + aug_stats[s][k] for k in tot})
    return tot


def fit_arm_models(X, Y, subj, participants):
    """{arm: {lane: {held: RidgeModel}}} for all arms and lanes."""
    models = {}
    for arm, (components, alpha_mult) in ARMS.items():
        aug_stats = participant_augmented_stats(
            X, Y, subj, participants, components)
        models[arm] = {}
        for lane, chans in sr.CHANNEL_SETS.items():
            models[arm][lane] = {
                s: sr.fit_ridge_gram(
                    fold_training_stats(aug_stats, s, participants),
                    chans, alpha=sr.ALPHA * alpha_mult)
                for s in participants}
    return models


# ---------------------------------------------------------------- evaluation
def _bootstrap_ci(values, n_boot=4000):
    v = np.asarray(values, float)
    rng = np.random.default_rng(sr.BASE_SEED)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return [float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5))]


def evaluate_conditions(models, X, Y, subj, participants, conditions):
    """Paired evaluation: each condition's perturbed blocks are built
    once per (seed, participant) and fed to every arm/lane model.

    conditions: list of (key, perturb, seeds, description) where
    perturb(s, Xb, rng) -> Xb' or ("dead_impute", channel) /
    ("dead_raw", channel) markers resolved per model (imputation
    fill is each model's own training mean)."""
    # results[arm][lane][key] = per-participant MAE dict + seed macros
    results = {arm: {lane: {} for lane in sr.CHANNEL_SETS}
               for arm in models}
    for key, perturb, seeds, _desc in conditions:
        per_part = {arm: {lane: {s: [] for s in participants}
                          for lane in sr.CHANNEL_SETS} for arm in models}
        macro_seed = {arm: {lane: [] for lane in sr.CHANNEL_SETS}
                      for arm in models}
        for seed in seeds:
            blocks = {}
            for s in participants:
                Xb = X[subj == s]
                blocks[s] = Xb if perturb is None else perturb(
                    s, Xb, sr._rng(seed, s))
            for arm in models:
                for lane in sr.CHANNEL_SETS:
                    maes = []
                    for s in participants:
                        model = models[arm][lane][s]
                        Xt = blocks[s]
                        if isinstance(Xt, tuple):
                            kind, c = Xt
                            Xt = sr.apply_dropout(
                                X[subj == s], c,
                                fill=model.mu21
                                if kind == "dead_impute" else None)
                        P = model.predict(Xt)
                        mae = float(np.abs(P - Y[subj == s]).mean())
                        per_part[arm][lane][s].append(mae)
                        maes.append(mae)
                    macro_seed[arm][lane].append(float(np.mean(maes)))
        for arm in models:
            for lane in sr.CHANNEL_SETS:
                pp = {str(s): float(np.mean(per_part[arm][lane][s]))
                      for s in participants}
                results[arm][lane][key] = {
                    "macro_mae_deg": float(np.mean(macro_seed[arm][lane])),
                    "seed_sd_macro_deg": (
                        float(np.std(macro_seed[arm][lane]))
                        if len(seeds) > 1 else None),
                    "n_seeds": len(seeds),
                    "per_participant_mae_deg": pp,
                }
    return results


def summarise(results, conditions, participants):
    """Add delta vs own clean and delta vs baseline (paired CIs)."""
    out = {}
    for arm in results:
        out[arm] = {}
        for lane in sr.CHANNEL_SETS:
            clean = results[arm][lane]["clean"]["per_participant_mae_deg"]
            base_clean = results["baseline"][lane]["clean"][
                "per_participant_mae_deg"]
            entries = {}
            for key, _p, _seeds, desc in conditions:
                e = dict(results[arm][lane][key])
                pp = e["per_participant_mae_deg"]
                d_own = [pp[str(s)] - clean[str(s)] for s in participants]
                base_pp = results["baseline"][lane][key][
                    "per_participant_mae_deg"]
                d_base = [pp[str(s)] - base_pp[str(s)]
                          for s in participants]
                e["delta_vs_own_clean_deg"] = float(np.mean(d_own))
                e["delta_vs_baseline_deg"] = float(np.mean(d_base))
                e["delta_vs_baseline_ci95_deg"] = _bootstrap_ci(d_base)
                e["participants_better_than_baseline"] = int(
                    (np.asarray(d_base) < 0).sum())
                e["description"] = desc
                entries[key] = e
            out[arm][lane] = {
                "clean_macro_mae_deg": results[arm][lane]["clean"][
                    "macro_mae_deg"],
                "clean_delta_vs_baseline_deg": float(np.mean(
                    [clean[str(s)] - base_clean[str(s)]
                     for s in participants])),
                "conditions": entries,
            }
    return out


def build_conditions():
    seed20 = tuple(range(N_SEEDS))

    def gain_factory(G):
        # Gains drawn first from the v1 RNG stream: paired with v1/v2.
        return lambda s, Xb, rng: sr.apply_gain(
            Xb, np.exp(rng.uniform(-np.log(G), np.log(G), 7)))

    def shift_factory(w, toward):
        return lambda s, Xb, rng: rp.apply_fractional_shift(Xb, w, toward)

    def mc_factory(w_hi, G):
        def f(s, Xb, rng):
            gains = np.exp(rng.uniform(-np.log(G), np.log(G), 7))
            toward = 1 if rng.random() < 0.5 else -1
            w = rng.uniform(0.0, w_hi)
            return sr.apply_gain(
                rp.apply_fractional_shift(Xb, w, toward), gains)
        return f

    conditions = [("clean", None, (0,), "no perturbation")]
    for G in (1.5, 2.0, 3.0):
        tag = " (OOD: train G=2)" if G > TRAIN_GAIN_G else ""
        conditions.append((
            f"gain_G{G}", gain_factory(G), seed20,
            f"per-channel gain log-uniform [1/{G}, {G}]{tag}"))
    for w in (0.25, 0.5):
        for toward in (1, -1):
            conditions.append((
                f"frac_shift_w{w}_toward{toward:+d}",
                shift_factory(w, toward), (0,),
                f"fractional mixing w={w} toward c{toward:+d}"))
    for toward in (1, -1):
        conditions.append((
            f"rotation_toward{toward:+d}", shift_factory(1.0, toward),
            (0,), f"full rotation toward c{toward:+d} (OOD: train w<=0.5)"))
    # Adjacent swap: every pair, summarised by mean/worst in main().
    for a in range(6):
        conditions.append((
            f"swap_adjacent_{a}_{a + 1}",
            lambda s, Xb, rng, a=a: sr.apply_swap(Xb, a, a + 1), (0,),
            f"channels {a} and {a + 1} swapped"))
    conditions.append((
        "mc_moderate", mc_factory(0.5, 2.0), seed20,
        "Monte-Carlo reattachment: direction random, w~U[0,0.5], G=2 "
        "(matches aug_gain_shift training distribution)"))
    conditions.append((
        "mc_severe", mc_factory(1.0, 2.0), seed20,
        "Monte-Carlo severe: w~U[0,1], G=2 (OOD w>0.5 half the draws)"))
    for sigma in (0.05, 0.1):
        tag = " (OOD: train sigma=0.05)" if sigma > TRAIN_NOISE_SIGMA else ""
        conditions.append((
            f"log_noise_sigma{sigma}",
            lambda s, Xb, rng, sigma=sigma: sr.apply_log_noise(
                Xb, sigma, rng),
            seed20, f"iid log-feature noise sigma={sigma} dex{tag}"))
    for c in range(7):
        conditions.append((
            f"dead_impute_ch{c}",
            lambda s, Xb, rng, c=c: ("dead_impute", c), (0,),
            f"channel {c} dead, replaced by model's training mean "
            "(handled)"))
    for c in range(7):
        conditions.append((
            f"dead_raw_ch{c}",
            lambda s, Xb, rng, c=c: ("dead_raw", c), (0,),
            f"channel {c} dead fed raw at log floor (unhandled "
            "diagnostic)"))
    return conditions


def aggregate_channel_conditions(summary, participants):
    """Mean/worst over swap pairs and dead channels, per arm/lane,
    from per-participant MAEs (mean over channels within participant
    first, then macro; worst = worst channel macro)."""
    groups = {
        "swap_adjacent_mean": [f"swap_adjacent_{a}_{a + 1}"
                               for a in range(6)],
        "dead_impute_mean": [f"dead_impute_ch{c}" for c in range(7)],
        "dead_raw_mean": [f"dead_raw_ch{c}" for c in range(7)],
    }
    agg = {}
    for arm in summary:
        agg[arm] = {}
        for lane in sr.CHANNEL_SETS:
            ent = summary[arm][lane]["conditions"]
            agg[arm][lane] = {}
            for gname, keys in groups.items():
                pp_mean = {str(s): float(np.mean(
                    [ent[k]["per_participant_mae_deg"][str(s)]
                     for k in keys])) for s in participants}
                base = summary["baseline"][lane]["conditions"]
                base_pp = {str(s): float(np.mean(
                    [base[k]["per_participant_mae_deg"][str(s)]
                     for k in keys])) for s in participants}
                d = [pp_mean[str(s)] - base_pp[str(s)]
                     for s in participants]
                worst_key = max(keys, key=lambda k: ent[k]["macro_mae_deg"])
                agg[arm][lane][gname] = {
                    "macro_mae_deg": float(np.mean(list(pp_mean.values()))),
                    "delta_vs_baseline_deg": float(np.mean(d)),
                    "delta_vs_baseline_ci95_deg": _bootstrap_ci(d),
                    "worst_channel_condition": worst_key,
                    "worst_macro_mae_deg": ent[worst_key]["macro_mae_deg"],
                    "per_participant_mae_deg": pp_mean,
                }
    return agg


def main():
    d = np.load(ROOT / "data" / "v1_dev_ridge_features.npz")
    X, Y, meta = d["X"].astype(float), d["Y"].astype(float), d["meta"]
    subj = meta[:, 0].astype(int)
    assert sorted(set(subj.tolist())) == DEV
    assert not set(subj.tolist()) & set(sr.TEST), "TEST LEAK"
    assert X.shape == (85465, 21) and Y.shape == (85465, 8)

    models = fit_arm_models(X, Y, subj, DEV)
    conditions = build_conditions()
    results = evaluate_conditions(models, X, Y, subj, DEV, conditions)
    summary = summarise(results, conditions, DEV)
    agg = aggregate_channel_conditions(summary, DEV)

    # Baseline anchors vs v1/v2 published numbers (paired draws).
    anchors = {}
    expected = {("ridge7", "clean"): 16.666758218671717,
                ("ridge3", "clean"): 16.85702476588339,
                ("ridge7", "gain_G2.0"): 17.217736148807564,
                ("ridge3", "gain_G2.0"): 17.355597221011585,
                ("ridge7", "rotation_toward+1"): 18.916613663602106,
                ("ridge7", "rotation_toward-1"): 19.150898869966333}
    for (lane, key), exp in expected.items():
        got = summary["baseline"][lane]["conditions"][key]["macro_mae_deg"]
        anchors[f"{lane}_{key}"] = {"this_run_deg": got,
                                    "published_deg": exp,
                                    "abs_diff_deg": abs(got - exp)}
        assert abs(got - exp) < 0.01, (lane, key, got, exp)

    headline_keys = ["clean", "gain_G1.5", "gain_G2.0", "gain_G3.0",
                     "frac_shift_w0.25_toward+1", "frac_shift_w0.5_toward-1",
                     "rotation_toward+1", "rotation_toward-1",
                     "mc_moderate", "mc_severe",
                     "log_noise_sigma0.05", "log_noise_sigma0.1"]
    for lane in sr.CHANNEL_SETS:
        print(f"\n=== {lane} (macro MAE deg; delta vs baseline [CI]) ===")
        for key in headline_keys:
            row = []
            for arm in ARMS:
                e = summary[arm][lane]["conditions"][key]
                row.append(f"{arm}={e['macro_mae_deg']:.3f} "
                           f"({e['delta_vs_baseline_deg']:+.3f})")
            print(f"{key:28s} " + "  ".join(row))
        for gname in ("swap_adjacent_mean", "dead_impute_mean",
                      "dead_raw_mean"):
            row = []
            for arm in ARMS:
                e = agg[arm][lane][gname]
                row.append(f"{arm}={e['macro_mae_deg']:.3f} "
                           f"({e['delta_vs_baseline_deg']:+.3f}, "
                           f"worst {e['worst_macro_mae_deg']:.2f})")
            print(f"{gname:28s} " + "  ".join(row))

    out = {
        "protocol": (
            "Training-augmentation mitigation of the SIMULATED "
            "reattachment proxy, dev LOSO only (17 participants, "
            "85,465 windows). KIN-MUS UJI has one session per "
            "participant: true re-donning generalisation is NOT "
            "measurable and not claimed. Augmentation applied to "
            "training participants only (clean weight 1 + 8 session-"
            "level replicas weight 0.25 each); held participant "
            "excluded from fold statistics; alpha scaled by total "
            "weight (300) except the labelled sensitivity arm. "
            "Evaluation perturbations paired across arms, 20 seeds "
            "for random conditions. Test participants [5, 14, 15, "
            "18, 20] never loaded."),
        "recipe": {
            "replicas_per_training_participant": R_REPLICAS,
            "replica_weight": REPLICA_WEIGHT,
            "clean_weight": 1.0,
            "total_weight_multiplier": TOTAL_WEIGHT_MULT,
            "train_gain_G": TRAIN_GAIN_G,
            "train_w_uniform": [0.0, TRAIN_W_MAX],
            "train_noise_sigma_dex": TRAIN_NOISE_SIGMA,
            "swap_event_p": SWAP_P,
            "dead_event_p": DEAD_P,
            "dead_fill_training": "training participant's own clean "
                                  "channel mean (constant)",
            "dead_fill_evaluation": "model's training-pool mean",
            "alpha_baseline": sr.ALPHA,
            "alpha_augmented_scaled": sr.ALPHA * TOTAL_WEIGHT_MULT,
            "arms": {arm: {"components": sorted(comp),
                           "alpha": sr.ALPHA * mult}
                     for arm, (comp, mult) in ARMS.items()},
        },
        "participants": DEV,
        "n_windows": int(len(Y)),
        "n_seeds_random_conditions": N_SEEDS,
        "base_seed": sr.BASE_SEED,
        "channel_sets_0based": sr.CHANNEL_SETS,
        "reproduction_anchors_baseline": anchors,
        "caveats": [
            "Simulated proxy only, both sides: augmentation and "
            "evaluation perturbations are the same chosen family, so "
            "in-distribution gains (gain G<=2, w<=0.5, sigma=0.05) "
            "show insensitivity to the proxy, not to real "
            "reattachment. OOD probes (G=3, rotation, mc_severe, "
            "sigma=0.1, swap for non-swap arms) bound transfer "
            "within the proxy family only.",
            "Channel-index adjacency is not anatomical adjacency; "
            "fractional mixing is an abstract spatial-mixing proxy.",
            "iid log-feature noise likely overstates window jitter; "
            "training with it is partly extra shrinkage.",
            "Dead-channel training fill (participant's own mean) "
            "differs from evaluation fill (training-pool mean); both "
            "are constants, which is the property being taught. "
            "Augmentation does not replace dead-channel detection/"
            "imputation: see dead_raw conditions.",
            "Exploratory dev analysis; recipe fixed before running "
            "and all arms reported, but no arm is validated for "
            "fresh participants and nothing here touches the frozen "
            "model or the preregistration.",
        ],
        "arms": summary,
        "channel_aggregates": agg,
    }
    path = ROOT / "results" / "reattachment_augmentation.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
