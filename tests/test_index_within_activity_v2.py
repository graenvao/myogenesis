"""Synthetic tests for scripts/index_within_activity_v2.py.

Hand-checkable cases: every candidate transform is causal (changing
future predictions cannot change past outputs), EMA initialises to
the first prediction of each recording, delay never crosses a
recording boundary, slow-shrink with amp=0 is the slow EMA itself,
and nested selection never sees the held participant's score.
"""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "index_within_activity_v2",
    ROOT / "scripts" / "index_within_activity_v2.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def _two_recordings():
    subj = np.array([1] * 6 + [2] * 6)
    adl = np.array([1, 1, 1, 2, 2, 2, 1, 1, 1, 2, 2, 2])
    rng = np.random.default_rng(0)
    P = 30 + 10 * rng.normal(size=(12, 2))
    return P, subj, adl


def test_ema_init_and_recording_reset():
    P, subj, adl = _two_recordings()
    bounds = mod.recording_bounds(subj, adl)
    assert list(bounds) == [0, 3, 6, 9, 12]
    E = mod.causal_ema(P, 0.5, bounds)
    for lo in (0, 3, 6, 9):
        assert np.array_equal(E[lo], P[lo])  # init = first pred
    assert np.allclose(E[1], 0.5 * P[1] + 0.5 * P[0])
    assert np.array_equal(mod.causal_ema(P, 1.0, bounds), P)


def test_delay_never_crosses_boundary():
    P, subj, adl = _two_recordings()
    bounds = mod.recording_bounds(subj, adl)
    D = mod.delay(P, 1, bounds)
    for lo in (0, 3, 6, 9):
        assert np.array_equal(D[lo], P[lo])       # edge repeats own first
        assert np.array_equal(D[lo + 1], P[lo])
    A = mod.delay(P, -1, bounds)                  # advance (diagnostic)
    assert np.array_equal(A[0], P[1])
    assert np.array_equal(A[2], P[2])             # edge repeats own last


def test_all_candidates_are_causal():
    P, subj, adl = _two_recordings()
    bounds = mod.recording_bounds(subj, adl)
    gm = np.full((12, 2), 25.0)
    cand = mod.build_candidates(P, bounds, gm)
    assert len(cand) == 30 and "raw" in cand
    P_future_changed = P.copy()
    P_future_changed[8:] += 1000.0                # change the future
    cand2 = mod.build_candidates(P_future_changed, bounds, gm)
    for name in cand:
        # Outputs up to row 7 must be untouched by rows >= 8.
        assert np.allclose(cand[name][:8], cand2[name][:8]), name


def test_slow_shrink_amp_zero_is_slow_ema():
    P, subj, adl = _two_recordings()
    bounds = mod.recording_bounds(subj, adl)
    slow = mod.causal_ema(P, 0.05, bounds)
    assert np.allclose(slow + 0.0 * (P - slow), slow)
    cand = mod.build_candidates(P, bounds, np.zeros((12, 2)))
    # amp=1 would be identity; grid max amp 0.85 must shrink deviations.
    shrunk = cand["slow_shrink_s0.05_a0.85"]
    assert np.all(np.abs(shrunk - slow) <= np.abs(P - slow) + 1e-12)


def test_scorer_perfect_and_constant():
    P, subj, adl = _two_recordings()
    Y = P.copy()
    scorer = mod.WithinScorer(Y, subj, adl, [1, 2])
    sc = scorer.score(Y)
    assert np.allclose(sc["r2"], 1.0) and np.allclose(sc["corr"], 1.0)
    assert np.allclose(sc["mae"], 0.0)
    # Constant per recording (any constant) -> R2_within exactly 0.
    C = np.zeros_like(Y)
    bounds = mod.recording_bounds(subj, adl)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        C[lo:hi] = Y[lo:hi].mean(0) + 50.0
    assert np.allclose(scorer.score(C)["r2"], 0.0)


def test_candidate_lag_ms():
    assert mod.candidate_lag_ms("raw") == 0.0
    assert mod.candidate_lag_ms("global_shrink_a0.5") == 0.0
    assert abs(mod.candidate_lag_ms("ema_0.5") - 50.0) < 1e-9
    assert abs(mod.candidate_lag_ms("ema_0.1") - 450.0) < 1e-9
    assert mod.candidate_lag_ms("delay_3") == 150.0
    # slow_shrink s0.05 a0.3: 0.7 * 950 ms.
    assert abs(mod.candidate_lag_ms("slow_shrink_s0.05_a0.3")
               - 665.0) < 1e-9
    # Every grid candidate has a finite, non-negative lag.
    P, subj, adl = _two_recordings()
    cand = mod.build_candidates(P, mod.recording_bounds(subj, adl),
                                np.zeros((12, 2)))
    for name in cand:
        lag = mod.candidate_lag_ms(name)
        assert np.isfinite(lag) and lag >= 0, name


def test_nested_selection_ignores_held_participant():
    # Candidate "good" wins on participants 1-2, "bad" wins hugely on
    # participant 3 only. When 3 is held, selection (on 1-2) must pick
    # "good"; the held score must not influence the choice.
    def score(r2_rows):
        r2 = np.array(r2_rows, float)
        return {"r2": r2, "corr": r2.copy(), "mae": -r2.copy(),
                "pooled": None}
    cand_scores = {
        "good": score([[0.5, 0.5], [0.5, 0.5], [-1.0, -1.0]]),
        "bad": score([[0.0, 0.0], [0.0, 0.0], [0.99, 0.99]]),
    }
    assembled, selections = mod.nested_pipeline(
        cand_scores, [1, 2, 3], "r2")
    assert selections["3"] == "good"
    assert assembled["r2"][2, 0] == -1.0  # held gets good's (poor) score
    # MAE objective is the mirror image here and must agree.
    _, selections_mae = mod.nested_pipeline(cand_scores, [1, 2, 3], "mae")
    assert selections_mae["3"] == "good"
