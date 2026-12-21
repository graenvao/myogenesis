"""Electrode-reattachment proxy v2: shift/rotation x gain combinations.

Extends scripts/session_robustness.py (gain, noise, dropout, swap,
full rotation, random permutation, gain+noise, transductive
mitigation) with the combination space that script did not cover:

  * fractional displacement: each channel's amplitude features are
    convex-mixed toward an index-neighbour channel,
    A'_c = (1-w) A_c + w A_{c+toward}, w in {0.1, 0.25, 0.5}.
    w=0 is identity; w=1 is a full one-spot rotation. This is the
    partial-misplacement regime between "perfectly replaced" and
    "rotated a whole spot", which the v1 proxy only sampled at the
    endpoints.
  * factorial combinations of fractional shift x per-channel gain
    and full rotation x per-channel gain, with an explicit
    interaction term (delta_combo - delta_shift - delta_gain,
    paired per participant) so super-/sub-additivity is measured,
    not assumed.
  * single-electrode displacement: one channel is replaced by a
    copy of its index neighbour (that electrode landed on the
    neighbouring spot; its own spot is unrecorded and the neighbour
    is duplicated). Distinct from v1's swap (both spots recorded,
    exchanged) and from dropout (nothing recorded).
  * Monte-Carlo reattachment draws: direction, mixing weight and
    per-channel gains drawn per participant-session at mild /
    moderate / severe settings, including a per-electrode jitter
    variant (each electrode displaced by a different amount).
  * the 3-channel minus 7-channel MAE gap D under perturbation,
    against the preregistration H1 non-inferiority margin of
    +0.50 deg (docs/PREREGISTRATION.md Section 9): does simulated
    reattachment widen the 3ch cost past the margin, even though
    the clean dev gap is ~+0.19 deg?

HONESTY BOUNDARY (same as v1, restated because combinations invite
over-reading): KIN-MUS UJI has ONE session per participant, so true
re-donning generalisation is NOT measurable here and is not claimed.
Channel-index adjacency is NOT known anatomical adjacency: the 7
spots are skin zones (docs/DATASET.md) and their index order is not
a circumferential order around the forearm, so "mixing toward
channel c+1" is an abstract spatial-mixing proxy, not a simulated
centimetre displacement toward a named muscle. Mixing is convex in
the amplitude domain for all three summary features (RMS/MAV/WL);
a real displaced electrode's summary statistics would not mix
exactly this way. Gain is applied after mixing (contact gain of
the reattached electrode). Magnitudes are chosen, not measured
from re-donning data: results are sensitivity, not expected
real-world degradation.

Protocol: LOSO ridge only (alpha=100, identical to v1 primary
lane; no frozen in-sample lane). Held participant perturbed, other
16 train clean, no recalibration. One draw per participant per
seed; 20 seeds for random conditions. Gain draws are paired with
v1: the same per-(seed, participant) RNG stream and the gains are
drawn first, so gain-only, shift+gain and rotation+gain conditions
at the same G see identical gain vectors. Clean / gain-only /
rotation-only anchors are asserted against
results/session_robustness.json. Note the direction convention:
toward=+1 means channel c mixes toward source channel c+1, so at
w=1 it equals v1's shift_-1 (and toward=-1 equals v1's shift_+1);
the anchor assertion checks exactly that mapping.

Dev only: test participants [5, 14, 15, 18, 20] are never loaded
(asserted via the cached dev features). Dead-channel handling is
out of scope here (docs/DEAD_CHANNEL.md). Output:
results/reattachment_proxy.json. No commit.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import session_robustness as sr  # noqa: E402

DEV = sr.DEV
N_SEEDS = sr.N_SEEDS
H1_MARGIN_DEG = 0.50


# ------------------------------------------------------------- transforms
def _neighbour(c, toward, cyclic):
    src = c + toward
    if cyclic:
        return src % 7
    return src if 0 <= src < 7 else c   # edge channel: no neighbour, pure


def apply_fractional_shift(X, w, toward, cyclic=True, w_per_channel=None):
    """Convex amplitude mixing toward an index-neighbour channel.

    A'_c = (1-w_c) A_c + w_c A_{c+toward} for each feature block
    (RMS/MAV/WL). w=0 identity, w=1 (cyclic) full rotation.
    Non-cyclic: the edge channel with no index neighbour in the
    toward direction is left pure (index artefact, sensitivity
    condition only)."""
    if toward not in (1, -1):
        raise ValueError(toward)
    weights = (np.full(7, float(w)) if w_per_channel is None
               else np.asarray(w_per_channel, float))
    if np.any((weights < 0) | (weights > 1)):
        raise ValueError(weights)
    A = sr._amp(X)
    out = A.copy()
    for c in range(7):
        src = _neighbour(c, toward, cyclic)
        for b in range(3):
            j, k = b * 7 + c, b * 7 + src
            out[:, j] = (1.0 - weights[c]) * A[:, j] + weights[c] * A[:, k]
    return sr._log(out)


def apply_displacement(X, channel, toward):
    """One electrode displaced onto its neighbour's spot: channel
    `channel` is replaced by a copy of channel+toward (cyclic);
    every other channel unchanged. The neighbour is duplicated and
    the displaced spot is unrecorded."""
    if toward not in (1, -1):
        raise ValueError(toward)
    src = (channel + toward) % 7
    out = X.copy()
    for b in range(3):
        out[:, b * 7 + channel] = X[:, b * 7 + src]
    return out


def _draw_gains(rng, G):
    # Drawn first in every random factory so conditions at the same
    # G share identical gain vectors per (seed, participant), paired
    # with the v1 gain-only conditions.
    return np.exp(rng.uniform(-np.log(G), np.log(G), 7))


# -------------------------------------------------------------- statistics
def _bootstrap_mean_ci(values, n_boot=4000):
    v = np.asarray(values, float)
    rng = np.random.default_rng(sr.BASE_SEED)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return [float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5))]


def interaction_entry(combo, shift, gain, clean, participants):
    """delta_combo - delta_shift - delta_gain, paired per participant
    (seed-averaged MAEs). >0 super-additive, <0 sub-additive."""
    vals = []
    for s in participants:
        k = str(s)
        vals.append((combo[k] - clean[k]) - (shift[k] - clean[k])
                    - (gain[k] - clean[k]))
    return {"interaction_deg": float(np.mean(vals)),
            "interaction_ci95_deg": _bootstrap_mean_ci(vals),
            "per_participant_interaction_deg":
                {str(s): float(v) for s, v in zip(participants, vals)}}


def gap_entry(cond7, cond3, clean7, clean3, participants):
    """D = MAE(ridge3) - MAE(ridge7) per participant under one
    perturbation, vs clean D and vs the H1 margin (+0.50 deg)."""
    D = np.array([cond3[str(s)] - cond7[str(s)] for s in participants])
    D_clean = np.array([clean3[str(s)] - clean7[str(s)]
                        for s in participants])
    return {
        "mean_D_deg": float(D.mean()),
        "mean_D_ci95_deg": _bootstrap_mean_ci(D),
        "delta_D_vs_clean_deg": float((D - D_clean).mean()),
        "delta_D_ci95_deg": _bootstrap_mean_ci(D - D_clean),
        "participants_D_above_margin": int((D > H1_MARGIN_DEG).sum()),
        "n_participants": len(participants),
        "h1_margin_deg": H1_MARGIN_DEG,
        "per_participant_D_deg":
            {str(s): float(v) for s, v in zip(participants, D)},
    }


# ------------------------------------------------------------------- main
def main():
    d = np.load(ROOT / "data" / "v1_dev_ridge_features.npz")
    X, Y, meta = d["X"].astype(float), d["Y"].astype(float), d["meta"]
    subj = meta[:, 0].astype(int)
    assert sorted(set(subj.tolist())) == DEV
    assert not set(subj.tolist()) & set(sr.TEST), "TEST LEAK"
    assert X.shape == (85465, 21) and Y.shape == (85465, 8)

    stats = sr.participant_stats(X, Y, subj, DEV)
    tot = sr.total_stats(stats)
    lanes = {name: {s: sr.fit_ridge_gram(
                        sr.subtract_stats(tot, stats[s]), chans)
                    for s in DEV}
             for name, chans in sr.CHANNEL_SETS.items()}

    # Perturbation factories: perturb(s, Xb, rng, model).
    def shift_factory(w, toward, cyclic=True):
        return lambda s, Xb, rng, model: apply_fractional_shift(
            Xb, w, toward, cyclic=cyclic)

    def gain_factory(G):
        return lambda s, Xb, rng, model: sr.apply_gain(
            Xb, _draw_gains(rng, G))

    def shift_gain_factory(w, toward, G):
        def f(s, Xb, rng, model):
            gains = _draw_gains(rng, G)
            return sr.apply_gain(
                apply_fractional_shift(Xb, w, toward), gains)
        return f

    def mc_factory(w_lo, w_hi, G, jitter_sd=0.0):
        def f(s, Xb, rng, model):
            gains = _draw_gains(rng, G)
            toward = 1 if rng.random() < 0.5 else -1
            w = rng.uniform(w_lo, w_hi)
            if jitter_sd:
                w_pc = np.clip(w + rng.normal(0.0, jitter_sd, 7), 0.0, 1.0)
                Xt = apply_fractional_shift(Xb, w, toward,
                                            w_per_channel=w_pc)
            else:
                Xt = apply_fractional_shift(Xb, w, toward)
            return sr.apply_gain(Xt, gains)
        return f

    seed20 = tuple(range(N_SEEDS))
    # (key, perturb, seeds, description)
    conditions = [("clean", None, (0,), "no perturbation")]
    for w in (0.1, 0.25, 0.5):
        for toward in (1, -1):
            conditions.append((
                f"frac_shift_w{w}_toward{toward:+d}",
                shift_factory(w, toward), (0,),
                f"fractional displacement: amplitude mixing w={w} "
                f"toward index neighbour c{toward:+d} (cyclic)"))
    for G in (1.5, 2.0):
        conditions.append((
            f"gain_per_channel_G{G}", gain_factory(G), seed20,
            f"per-channel gain log-uniform in [1/{G}, {G}] "
            "(rerun of v1 condition, paired gains, for interaction)"))
    for w in (0.25, 0.5):
        for toward in (1, -1):
            for G in (1.5, 2.0):
                conditions.append((
                    f"frac_shift_w{w}_toward{toward:+d}_gain_G{G}",
                    shift_gain_factory(w, toward, G), seed20,
                    f"fractional shift w={w} toward c{toward:+d}, then "
                    f"per-channel gain G={G} (contact gain after mixing)"))
    for toward in (1, -1):
        conditions.append((
            f"rotation_toward{toward:+d}", shift_factory(1.0, toward),
            (0,), f"full one-spot rotation, channel c receives "
                  f"c{toward:+d} (= v1 shift_{-toward:+d}; anchor rerun)"))
        for G in (1.5, 2.0):
            conditions.append((
                f"rotation_toward{toward:+d}_gain_G{G}",
                shift_gain_factory(1.0, toward, G), seed20,
                f"full rotation toward c{toward:+d}, then per-channel "
                f"gain G={G}"))
    for toward in (1, -1):
        for c in range(7):
            conditions.append((
                f"displace_ch{c}_toward{toward:+d}",
                lambda s, Xb, rng, model, c=c, toward=toward:
                    apply_displacement(Xb, c, toward),
                (0,), f"electrode {c} (spot {c + 1}) displaced onto "
                      f"spot {(c + toward) % 7 + 1}: channel {c} "
                      "replaced by a copy of its neighbour"))
    for w in (0.25, 0.5):
        for toward in (1, -1):
            conditions.append((
                f"frac_shift_noncyclic_w{w}_toward{toward:+d}",
                shift_factory(w, toward, cyclic=False), (0,),
                f"non-cyclic edge sensitivity: w={w} toward "
                f"c{toward:+d}, edge channel left pure"))
    conditions += [
        ("mc_mild", mc_factory(0.0, 0.25, 1.5), seed20,
         "Monte-Carlo reattachment, mild: direction random, "
         "w~U[0,0.25], per-channel gain G=1.5"),
        ("mc_moderate", mc_factory(0.0, 0.5, 2.0), seed20,
         "Monte-Carlo reattachment, moderate: direction random, "
         "w~U[0,0.5], per-channel gain G=2"),
        ("mc_moderate_jitter", mc_factory(0.0, 0.5, 2.0, jitter_sd=0.1),
         seed20,
         "Monte-Carlo moderate with per-electrode displacement "
         "jitter: w_c = clip(w + N(0,0.1), 0, 1)"),
        ("mc_severe", mc_factory(0.0, 1.0, 2.0), seed20,
         "Monte-Carlo reattachment, severe: direction random, "
         "w~U[0,1] (w=1 is full rotation), per-channel gain G=2"),
    ]

    out_lanes = {}
    for lane_name, models in lanes.items():
        clean = sr.evaluate(models, X, Y, subj, DEV)
        entries = {}
        for key, perturb, seeds, desc in conditions:
            res = clean if key == "clean" else sr.evaluate(
                models, X, Y, subj, DEV, perturb, seeds)
            entry = sr.condition_entry(res, clean, DEV)
            entry["description"] = desc
            entries[key] = entry
        out_lanes[lane_name] = {
            "clean_macro_mae_deg": clean["macro_mae_deg"],
            "conditions": entries,
        }
        print(f"\n{lane_name} clean {clean['macro_mae_deg']:.3f} deg")
        for key, *_ in conditions:
            e = entries[key]
            print(f"  {key:42s} MAE {e['macro_mae_deg']:7.3f}  "
                  f"delta {e['delta_macro_deg']:+7.3f} "
                  f"[{e['delta_ci95_deg'][0]:+.3f}, "
                  f"{e['delta_ci95_deg'][1]:+.3f}]  "
                  f"worse {e['participants_worse']}/17")

    # Interaction terms for every shift/rotation x gain combination.
    interactions = {}
    for lane_name in lanes:
        ent = out_lanes[lane_name]["conditions"]
        clean_pp = ent["clean"]["per_participant_mae_deg"]
        lane_int = {}
        for w in (0.25, 0.5, 1.0):
            for toward in (1, -1):
                shift_key = (f"rotation_toward{toward:+d}" if w == 1.0
                             else f"frac_shift_w{w}_toward{toward:+d}")
                for G in (1.5, 2.0):
                    combo_key = (f"rotation_toward{toward:+d}_gain_G{G}"
                                 if w == 1.0 else
                                 f"frac_shift_w{w}_toward{toward:+d}"
                                 f"_gain_G{G}")
                    lane_int[combo_key] = interaction_entry(
                        ent[combo_key]["per_participant_mae_deg"],
                        ent[shift_key]["per_participant_mae_deg"],
                        ent[f"gain_per_channel_G{G}"]
                           ["per_participant_mae_deg"],
                        clean_pp, DEV)
        interactions[lane_name] = lane_int
        print(f"\n{lane_name} interactions (combo - shift - gain):")
        for k, v in lane_int.items():
            print(f"  {k:42s} {v['interaction_deg']:+.3f} "
                  f"[{v['interaction_ci95_deg'][0]:+.3f}, "
                  f"{v['interaction_ci95_deg'][1]:+.3f}]")

    # Single-electrode displacement summary across displaced channel.
    displacement_summary = {}
    for lane_name in lanes:
        ent = out_lanes[lane_name]["conditions"]
        displacement_summary[lane_name] = {}
        for toward in (1, -1):
            deltas = {c: ent[f"displace_ch{c}_toward{toward:+d}"]
                          ["delta_macro_deg"] for c in range(7)}
            worst = max(deltas, key=deltas.get)
            displacement_summary[lane_name][f"toward{toward:+d}"] = {
                "delta_by_channel_deg": {str(c): deltas[c]
                                         for c in range(7)},
                "mean_delta_across_channels_deg":
                    float(np.mean(list(deltas.values()))),
                "worst_channel": worst,
                "worst_delta_deg": deltas[worst],
            }

    # 3ch-7ch gap D under perturbation (all conditions).
    e7 = out_lanes["ridge7"]["conditions"]
    e3 = out_lanes["ridge3"]["conditions"]
    gaps = {key: gap_entry(e7[key]["per_participant_mae_deg"],
                           e3[key]["per_participant_mae_deg"],
                           e7["clean"]["per_participant_mae_deg"],
                           e3["clean"]["per_participant_mae_deg"], DEV)
            for key, *_ in conditions}
    print("\ngap D = ridge3 - ridge7 (clean "
          f"{gaps['clean']['mean_D_deg']:+.3f} deg, H1 margin +0.50):")
    for key, *_ in conditions:
        g = gaps[key]
        print(f"  {key:42s} D {g['mean_D_deg']:+.3f} "
              f"[{g['mean_D_ci95_deg'][0]:+.3f}, "
              f"{g['mean_D_ci95_deg'][1]:+.3f}]  "
              f"deltaD {g['delta_D_vs_clean_deg']:+.3f}  "
              f"above margin {g['participants_D_above_margin']}/17")

    # Reproduction anchors vs v1 (results/session_robustness.json).
    v1 = json.loads((ROOT / "results" / "session_robustness.json")
                    .read_text())["lanes"]
    anchors = {}
    for lane_name in lanes:
        v1c = v1[f"{lane_name}_loso"]["conditions"]
        ent = out_lanes[lane_name]["conditions"]
        checks = {
            "clean": (ent["clean"]["macro_mae_deg"],
                      v1c["clean"]["macro_mae_deg"]),
            "gain_G1.5": (ent["gain_per_channel_G1.5"]["macro_mae_deg"],
                          v1c["gain_per_channel_G1.5"]["macro_mae_deg"]),
            "gain_G2.0": (ent["gain_per_channel_G2.0"]["macro_mae_deg"],
                          v1c["gain_per_channel_G2.0"]["macro_mae_deg"]),
            # toward=+1 at w=1 == v1 shift_-1, and vice versa.
            "rotation_toward+1_vs_v1_shift_-1": (
                ent["rotation_toward+1"]["macro_mae_deg"],
                v1c["shift_-1"]["macro_mae_deg"]),
            "rotation_toward-1_vs_v1_shift_+1": (
                ent["rotation_toward-1"]["macro_mae_deg"],
                v1c["shift_+1"]["macro_mae_deg"]),
        }
        anchors[lane_name] = {
            k: {"this_run_deg": a, "v1_deg": b, "abs_diff_deg": abs(a - b)}
            for k, (a, b) in checks.items()}
        for k, v in anchors[lane_name].items():
            assert v["abs_diff_deg"] < 0.01, (lane_name, k, v)

    out = {
        "protocol": (
            "SIMULATED electrode-reattachment proxy v2, dev only "
            "(17 participants, 85,465 windows), extending "
            "scripts/session_robustness.py with fractional "
            "index-neighbour mixing (partial displacement), "
            "shift/rotation x per-channel-gain factorial "
            "combinations with interaction terms, single-electrode "
            "displacement (neighbour duplication), Monte-Carlo "
            "reattachment draws, and the ridge3-ridge7 gap vs the "
            "preregistration H1 margin. KIN-MUS UJI has one session "
            "per participant, so true re-donning generalisation is "
            "NOT measurable and is not claimed. LOSO ridge "
            "(alpha=100), held participant perturbed, no "
            "recalibration. Test participants [5, 14, 15, 18, 20] "
            "never loaded."),
        "feature_layout": "X = log10([RMS(7), MAV(7), WL(7)] + 1e-5); "
                          "channel c at columns c, 7+c, 14+c",
        "direction_convention": "toward=+1: channel c mixes toward "
                                "source channel c+1 (cyclic); at w=1 "
                                "this equals v1 shift_-1. toward=-1 "
                                "equals v1 shift_+1 at w=1.",
        "participants": DEV,
        "n_windows": int(len(Y)),
        "n_seeds_random_conditions": N_SEEDS,
        "base_seed": sr.BASE_SEED,
        "channel_sets_0based": sr.CHANNEL_SETS,
        "reproduction_anchors_vs_v1": anchors,
        "caveats": [
            "Simulated proxy only: real re-donning also changes "
            "which muscles each spot sees in ways a convex mix of "
            "summary features does not capture, plus skin-impedance "
            "spectra and fatigue state; none of that is in the data.",
            "Channel-index adjacency is not anatomical adjacency: "
            "the 7 spots are skin zones and index order is not a "
            "circumferential order, so fractional mixing is an "
            "abstract spatial-mixing proxy, not a simulated "
            "physical displacement distance.",
            "Convex amplitude mixing of RMS/MAV/WL is an "
            "approximation; a real displaced electrode's summary "
            "statistics would not mix exactly this way.",
            "Perturbation magnitudes (w, G, MC ranges) are chosen, "
            "not measured from re-donning data; curves show "
            "sensitivity, not expected real-world degradation.",
            "Gain is applied after mixing (contact gain of the "
            "reattached electrode); the reverse order is a "
            "different, untested proxy.",
            "Gap D vs the +0.50 deg H1 margin is a dev sensitivity "
            "diagnostic; it does not predict the fresh-participant "
            "H1 outcome and must not be quoted as one.",
            "Dev-only and exploratory: no held-out test claim.",
        ],
        "lanes": out_lanes,
        "interactions": interactions,
        "displacement_summary": displacement_summary,
        "gap_ridge3_minus_ridge7": gaps,
    }
    path = ROOT / "results" / "reattachment_proxy.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
