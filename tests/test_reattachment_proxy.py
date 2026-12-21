"""Synthetic tests for scripts/reattachment_proxy.py transforms.

Hand-checkable cases: fractional mixing endpoints (w=0 identity,
w=1 full rotation, matching v1 shift direction mapping), amplitude
convexity at w=0.5, non-cyclic edge channel left pure, single-
electrode displacement duplicates the neighbour, gain-after-mixing
order, interaction arithmetic, and gap-vs-margin counting.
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
rp = _load("reattachment_proxy")


def _X(n=4):
    rng = np.random.default_rng(0)
    return -1.6 + 0.3 * rng.normal(size=(n, 21))


def test_fractional_shift_endpoints_and_direction_mapping():
    X = _X()
    assert np.allclose(rp.apply_fractional_shift(X, 0.0, 1), X)
    # w=1 toward +1: channel c receives c+1 == v1 shift_-1.
    assert np.allclose(rp.apply_fractional_shift(X, 1.0, 1),
                       sr.apply_shift(X, -1))
    assert np.allclose(rp.apply_fractional_shift(X, 1.0, -1),
                       sr.apply_shift(X, 1))


def test_fractional_shift_is_convex_in_amplitude():
    X = _X(20)
    Xt = rp.apply_fractional_shift(X, 0.5, 1)
    A = np.maximum(10 ** X - sr.EPS, 0)
    At = np.maximum(10 ** Xt - sr.EPS, 0)
    for c in range(7):
        src = (c + 1) % 7
        for b in range(3):
            assert np.allclose(
                At[:, b * 7 + c],
                0.5 * A[:, b * 7 + c] + 0.5 * A[:, b * 7 + src],
                rtol=1e-9)


def test_fractional_shift_per_channel_weights_and_validation():
    X = _X()
    w = np.zeros(7)
    w[2] = 1.0
    Xt = rp.apply_fractional_shift(X, 0.0, 1, w_per_channel=w)
    for b in range(3):
        assert np.array_equal(Xt[:, b * 7 + 2], X[:, b * 7 + 3])
        keep = [j for j in range(21) if j % 7 != 2]
        assert np.array_equal(Xt[:, keep], X[:, keep])
    for bad in (-0.1, 1.1):
        try:
            rp.apply_fractional_shift(X, bad, 1)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)


def test_noncyclic_edge_channel_left_pure():
    X = _X()
    Xt = rp.apply_fractional_shift(X, 0.5, 1, cyclic=False)
    for b in range(3):
        assert np.array_equal(Xt[:, b * 7 + 6], X[:, b * 7 + 6])
    Xt = rp.apply_fractional_shift(X, 0.5, -1, cyclic=False)
    for b in range(3):
        assert np.array_equal(Xt[:, b * 7 + 0], X[:, b * 7 + 0])


def test_displacement_duplicates_neighbour_only():
    X = _X()
    Xt = rp.apply_displacement(X, 6, 1)   # wraps to channel 0
    for b in range(3):
        assert np.array_equal(Xt[:, b * 7 + 6], X[:, b * 7 + 0])
        keep = [j for j in range(21) if j % 7 != 6]
        assert np.array_equal(Xt[:, keep], X[:, keep])
    Xt = rp.apply_displacement(X, 2, -1)
    for b in range(3):
        assert np.array_equal(Xt[:, b * 7 + 2], X[:, b * 7 + 1])


def test_gain_after_mixing_scales_mixed_amplitude():
    X = _X(20)
    gains = np.array([0.5, 1.0, 2.0, 1.5, 0.75, 3.0, 1.25])
    mixed = rp.apply_fractional_shift(X, 0.25, -1)
    Xt = sr.apply_gain(mixed, gains)
    A_mixed = np.maximum(10 ** mixed - sr.EPS, 0)
    At = np.maximum(10 ** Xt - sr.EPS, 0)
    for c in range(7):
        for b in range(3):
            assert np.allclose(At[:, b * 7 + c],
                               A_mixed[:, b * 7 + c] * gains[c],
                               rtol=1e-9)


def test_interaction_arithmetic():
    parts = [1, 2, 3]
    clean = {"1": 10.0, "2": 20.0, "3": 30.0}
    shift = {"1": 12.0, "2": 21.0, "3": 33.0}    # deltas 2, 1, 3
    gain = {"1": 10.5, "2": 20.5, "3": 30.5}     # deltas .5 each
    combo = {"1": 13.0, "2": 21.5, "3": 33.0}    # deltas 3, 1.5, 3
    out = rp.interaction_entry(combo, shift, gain, clean, parts)
    # interactions: 3-2-.5=.5, 1.5-1-.5=0, 3-3-.5=-.5 -> mean 0
    assert out["interaction_deg"] == 0.0
    assert out["per_participant_interaction_deg"] == {
        "1": 0.5, "2": 0.0, "3": -0.5}
    lo, hi = out["interaction_ci95_deg"]
    assert lo <= 0.0 <= hi


def test_gap_entry_margin_counting():
    parts = [1, 2, 3]
    clean7 = {"1": 10.0, "2": 10.0, "3": 10.0}
    clean3 = {"1": 10.2, "2": 10.2, "3": 10.2}
    cond7 = {"1": 12.0, "2": 12.0, "3": 12.0}
    cond3 = {"1": 12.4, "2": 12.6, "3": 13.0}    # D = .4, .6, 1.0
    out = rp.gap_entry(cond7, cond3, clean7, clean3, parts)
    assert abs(out["mean_D_deg"] - 2.0 / 3.0) < 1e-12
    assert out["participants_D_above_margin"] == 2
    assert abs(out["delta_D_vs_clean_deg"] - (2.0 / 3.0 - 0.2)) < 1e-12
    assert out["h1_margin_deg"] == 0.50
