"""Synthetic tests for scripts/reattachment_augmentation.py.

Hand-checkable cases: component draws are deterministic and shared
across arms (an arm applies only its subset), the dead fill is an
exact constant applied last, fold training statistics exclude the
held participant (changing the held participant's statistics cannot
change the fold -- the leakage control), replica weighting scales
the effective sample size by the stated multiplier, and alpha
scaling is wired as documented.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sr = _load("session_robustness")
ra = _load("reattachment_augmentation")


def _X(n=30):
    rng = np.random.default_rng(0)
    return -1.6 + 0.3 * rng.normal(size=(n, 21))


def test_draw_components_deterministic_and_bounded():
    a = ra.draw_components(np.random.default_rng(5), 10)
    b = ra.draw_components(np.random.default_rng(5), 10)
    assert np.array_equal(a["gains"], b["gains"])
    assert a["toward"] == b["toward"] and a["w"] == b["w"]
    assert np.all(a["gains"] >= 1.0 / ra.TRAIN_GAIN_G)
    assert np.all(a["gains"] <= ra.TRAIN_GAIN_G)
    assert 0.0 <= a["w"] <= ra.TRAIN_W_MAX
    assert a["noise"].shape == (10, 21)


def test_arm_applies_only_its_subset_with_shared_draws():
    X = _X()
    comp = ra.draw_components(np.random.default_rng(5), len(X))
    mean = X.mean(0)
    # Gain-only replica is exactly the gain transform with drawn gains.
    Xt = ra.apply_replica(X, comp, frozenset({"gain"}), mean)
    assert np.allclose(Xt, sr.apply_gain(X, comp["gains"]))
    # No components is the identity (baseline replicas are not built,
    # but the transform itself must be a no-op).
    assert np.array_equal(ra.apply_replica(X, comp, frozenset(), mean), X)
    # Adding shift changes the result (w>0 for this seed) but the gain
    # draws are the same ones, so shift-then-gain reconstructs it.
    Xs = ra.apply_replica(X, comp, frozenset({"gain", "shift"}), mean)
    manual = sr.apply_gain(
        ra.rp.apply_fractional_shift(X, comp["w"], comp["toward"]),
        comp["gains"])
    assert np.allclose(Xs, manual)


def test_dead_fill_is_exact_constant_applied_last():
    X = _X()
    comp = ra.draw_components(np.random.default_rng(5), len(X))
    comp["dead_event"] = True
    comp["dead_channel"] = 6
    mean = X.mean(0)
    Xt = ra.apply_replica(
        X, comp, frozenset({"gain", "shift", "noise", "dead"}), mean)
    for b in range(3):
        # Constant despite gain and per-window noise: fill is last.
        assert np.all(Xt[:, b * 7 + 6] == mean[b * 7 + 6])
    # With the event off, dead component changes nothing.
    comp["dead_event"] = False
    Xa = ra.apply_replica(X, comp, frozenset({"gain", "dead"}), mean)
    Xb = ra.apply_replica(X, comp, frozenset({"gain"}), mean)
    assert np.array_equal(Xa, Xb)


def test_fold_stats_exclude_held_participant():
    rng = np.random.default_rng(1)
    parts = [1, 2, 3]
    X = _X(90)
    Y = rng.normal(size=(90, 8))
    subj = np.repeat(parts, 30)
    aug = ra.participant_augmented_stats(
        X, Y, subj, parts, frozenset({"gain", "shift"}))
    fold_before = ra.fold_training_stats(aug, held=2, participants=parts)
    # Corrupt the held participant's statistics: fold must not move.
    aug[2] = {k: v * 1000.0 for k, v in aug[2].items()}
    fold_after = ra.fold_training_stats(aug, held=2, participants=parts)
    for k in fold_before:
        assert np.array_equal(fold_before[k], fold_after[k])
    # And the fold is exactly participants 1+3.
    manual = {k: aug[1][k] + aug[3][k] for k in aug[1]}
    for k in manual:
        assert np.allclose(fold_before[k], manual[k])


def test_replica_weighting_scales_effective_n():
    parts = [1, 2]
    X = _X(60)
    Y = np.zeros((60, 8))
    subj = np.repeat(parts, 30)
    clean = ra.participant_augmented_stats(X, Y, subj, parts, frozenset())
    aug = ra.participant_augmented_stats(
        X, Y, subj, parts, frozenset({"gain"}))
    for s in parts:
        assert clean[s]["n"] == 30
        assert aug[s]["n"] == 30 * ra.TOTAL_WEIGHT_MULT
    assert ra.TOTAL_WEIGHT_MULT == 1.0 + ra.R_REPLICAS * ra.REPLICA_WEIGHT


def test_alpha_scaling_wiring():
    # Augmented arms scale alpha by total weight; baseline and the
    # labelled sensitivity arm do not.
    assert ra.ARMS["baseline"][1] == 1.0
    assert ra.ARMS["aug_gain_shift"][1] == ra.TOTAL_WEIGHT_MULT
    assert ra.ARMS["aug_gain_shift_alpha100"][1] == 1.0
    # Same components for the sensitivity arm as its scaled twin.
    assert (ra.ARMS["aug_gain_shift"][0]
            == ra.ARMS["aug_gain_shift_alpha100"][0])
