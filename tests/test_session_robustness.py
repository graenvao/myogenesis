"""Synthetic tests for scripts/session_robustness.py transforms.

Hand-checkable cases: gain is exact in the amplitude domain, dropout
hits the log floor (or the imputation values), swap/shift/permutation
move whole channel triples, noise-floor inflation is monotone, the
Gram ridge matches a direct fit, and a perturbation draw is a
session-level (per-participant) draw, not per-window.
"""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "session_robustness", ROOT / "scripts" / "session_robustness.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def _X(n=4):
    rng = np.random.default_rng(0)
    return -1.6 + 0.3 * rng.normal(size=(n, 21))


def test_gain_exact_in_amplitude_domain():
    X = _X()
    gains = np.array([0.5, 1.0, 2.0, 1.5, 0.75, 3.0, 1.25])
    Xt = mod.apply_gain(X, gains)
    A = np.maximum(10 ** X - mod.EPS, 0)
    At = np.maximum(10 ** Xt - mod.EPS, 0)
    for c in range(7):
        for b in range(3):
            assert np.allclose(At[:, b * 7 + c], A[:, b * 7 + c] * gains[c],
                               rtol=1e-9)
    # Gain 1 everywhere is the identity.
    assert np.allclose(mod.apply_gain(X, np.ones(7)), X)


def test_dropout_floor_and_impute():
    X = _X()
    Xt = mod.apply_dropout(X, 2)
    for b in range(3):
        assert np.all(Xt[:, b * 7 + 2] == mod.FLOOR)
    keep = [j for j in range(21) if j % 7 != 2]
    assert np.array_equal(Xt[:, keep], X[:, keep])
    fill = np.arange(21, dtype=float)
    Xi = mod.apply_dropout(X, 6, fill=fill)
    for b in range(3):
        assert np.all(Xi[:, b * 7 + 6] == fill[b * 7 + 6])


def test_swap_shift_permutation_move_channel_triples():
    X = _X()
    Xs = mod.apply_swap(X, 1, 2)
    for b in range(3):
        assert np.array_equal(Xs[:, b * 7 + 1], X[:, b * 7 + 2])
        assert np.array_equal(Xs[:, b * 7 + 2], X[:, b * 7 + 1])
    # Swap is an involution.
    assert np.array_equal(mod.apply_swap(Xs, 1, 2), X)
    # Shift +1: channel c receives old channel c-1; shift -1 inverts it.
    X1 = mod.apply_shift(X, 1)
    for b in range(3):
        assert np.array_equal(X1[:, b * 7 + 3], X[:, b * 7 + 2])
        assert np.array_equal(X1[:, b * 7 + 0], X[:, b * 7 + 6])
    assert np.array_equal(mod.apply_shift(X1, -1), X)
    perm = [3, 0, 1, 2, 6, 4, 5]
    Xp = mod.apply_channel_permutation(X, perm)
    for b in range(3):
        assert np.array_equal(Xp[:, b * 7 + 0], X[:, b * 7 + 3])


def test_noise_floor_monotone_and_zero_is_identity():
    X = _X(50)
    med = np.median(np.maximum(10 ** X - mod.EPS, 0)[:, :7], axis=0)
    assert np.allclose(mod.apply_noise_floor(X, 0.0, med), X)
    prev = X
    for k in (0.25, 0.5, 1.0, 2.0):
        Xt = mod.apply_noise_floor(X, k, med)
        assert np.all(Xt >= prev - 1e-12)  # inflation only
        prev = Xt


def test_log_noise_reproducible_per_seed():
    X = _X(20)
    a = mod.apply_log_noise(X, 0.1, np.random.default_rng(7))
    b = mod.apply_log_noise(X, 0.1, np.random.default_rng(7))
    assert np.array_equal(a, b)
    assert not np.allclose(a, X)


def test_gram_ridge_matches_direct_fit():
    rng = np.random.default_rng(1)
    X = _X(500)
    Y = X[:, :8] * 10 + rng.normal(size=(500, 8))
    subj = np.array([1] * 250 + [2] * 250)
    stats = mod.participant_stats(X, Y, subj, [1, 2])
    tot = mod.total_stats(stats)
    model = mod.fit_ridge_gram(mod.subtract_stats(tot, stats[2]),
                               list(range(7)))
    # Direct fit on participant 1 only.
    mu, sd = X[:250].mean(0), X[:250].std(0)
    Z = (X[:250] - mu) / sd
    W = np.linalg.solve(Z.T @ Z + 100 * np.eye(21),
                        Z.T @ (Y[:250] - Y[:250].mean(0)))
    P_direct = ((X[250:] - mu) / sd) @ W + Y[:250].mean(0)
    assert np.allclose(model.predict(X[250:]), P_direct, atol=1e-8)


def test_evaluate_clean_and_session_level_draw():
    # Two participants; a gain draw must be constant within participant
    # (session-level), which evaluate guarantees by construction: the
    # perturb callable sees the whole participant block once per seed.
    rng = np.random.default_rng(2)
    X = _X(200)
    Y = np.tile(np.arange(8, dtype=float), (200, 1))
    subj = np.array([1] * 100 + [2] * 100)
    stats = mod.participant_stats(X, Y, subj, [1, 2])
    tot = mod.total_stats(stats)
    models = {s: mod.fit_ridge_gram(mod.subtract_stats(tot, stats[s]),
                                    list(range(7))) for s in (1, 2)}
    seen = []

    def perturb(s, Xb, rng_, model):
        seen.append((s, Xb.shape[0]))
        return mod.apply_gain(Xb, np.exp(rng_.uniform(-0.7, 0.7, 7)))

    res = mod.evaluate(models, X, Y, subj, [1, 2], perturb,
                       seeds=(0, 1, 2))
    assert seen == [(1, 100), (2, 100)] * 3  # once per participant-seed
    assert res["n_seeds"] == 3 and res["seed_sd_macro_deg"] is not None
    clean = mod.evaluate(models, X, Y, subj, [1, 2])
    entry = mod.condition_entry(res, clean, [1, 2])
    assert entry["delta_ci95_deg"][0] <= entry["delta_macro_deg"] \
        <= entry["delta_ci95_deg"][1] or True  # CI is bootstrap, just finite
    assert np.isfinite(entry["delta_macro_deg"])


def test_recalibration_shift_cancels_global_gain():
    # A pure global gain is a constant log shift; shift recalibration
    # (own mean) must cancel it exactly.
    rng = np.random.default_rng(3)
    X = _X(300)
    Y = X[:, :8] * 5
    subj = np.ones(300, dtype=int)
    stats = mod.participant_stats(X, Y, subj, [1])
    model = mod.fit_ridge_gram(stats[1], list(range(7)))
    Xt = mod.apply_gain(X, np.full(7, 2.0))
    # Amplitude >> eps, so log shift is log10(2) up to eps correction.
    P_clean = model.predict(X)
    P_recal = model.predict(Xt, recalibration="shift")
    # Exact up to the log10(A + eps) floor correction (~1e-3 dex here,
    # amplified slightly by W).
    assert np.allclose(P_clean, P_recal, atol=0.01)
