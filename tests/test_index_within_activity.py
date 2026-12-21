"""Synthetic tests for scripts/index_within_activity.py metrics.

Hand-checkable cases: recording offsets must vanish under demeaning, a
constant-per-recording prediction must score R2_within = 0, step
differences must never cross recording boundaries, and the
activity-known median must exclude the participant it predicts.
"""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "index_within_activity", ROOT / "scripts" / "index_within_activity.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def _two_recordings():
    # Participant 1 ADL 1: y = 10,12,14 ; participant 1 ADL 2: y = 50,48,46
    # Participant 2 ADL 1: y = 20,22,24 ; participant 2 ADL 2: y = 0,2,4
    subj = np.array([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2])
    adl = np.array([1, 1, 1, 2, 2, 2, 1, 1, 1, 2, 2, 2])
    Y = np.array([10, 12, 14, 50, 48, 46, 20, 22, 24, 0, 2, 4],
                 float).reshape(-1, 1)
    return Y, subj, adl, [1, 2]


def test_perfect_shape_with_recording_offset_scores_one():
    Y, subj, adl, parts = _two_recordings()
    P = Y + np.array([5, 5, 5, -7, -7, -7, 3, 3, 3, 9, 9, 9],
                     float).reshape(-1, 1)
    w = mod.within_metrics(P, Y, subj, adl, parts)["MCP2_F"]
    assert w["r2_within_pooled"] == 1.0
    assert w["r2_within_participant_macro"] == 1.0
    assert abs(w["corr_within_pooled"] - 1.0) < 1e-12
    # ...even though raw MAE is large: demeaning removes the offset.
    assert np.abs(P - Y).mean() > 5


def test_constant_per_recording_scores_zero_r2():
    Y, subj, adl, parts = _two_recordings()
    codes, keys = mod.group_codes(subj, adl)
    P = np.zeros_like(Y)
    for g in range(len(keys)):
        P[codes == g] = Y[codes == g].mean() + 100.0  # any constant
    w = mod.within_metrics(P, Y, subj, adl, parts)["MCP2_F"]
    assert w["r2_within_pooled"] == 0.0
    assert w["r2_within_participant_macro"] == 0.0
    assert w["corr_within_pooled"] is None  # constant pred: undefined


def test_reversed_within_recording_scores_negative():
    Y, subj, adl, parts = _two_recordings()
    codes, keys = mod.group_codes(subj, adl)
    Yc = mod.demean_by_group(Y, codes, len(keys))
    P = Y - 2 * Yc  # mirror image inside every recording
    w = mod.within_metrics(P, Y, subj, adl, parts)["MCP2_F"]
    # pred_c = -y_c -> SS_res = sum((2y_c)^2) = 4 SS_tot -> R2 = -3
    assert w["r2_within_pooled"] == -3.0
    assert abs(w["corr_within_pooled"] + 1.0) < 1e-12


def test_step_corr_ignores_recording_boundaries():
    Y, subj, adl, parts = _two_recordings()
    # Steps inside recordings: +2,+2,-2,-2,+2,+2,+2,+2 (8 pairs).
    # Boundary jumps (14->50, 46->20, 24->0) must not be counted.
    start, end = mod.step_pairs(subj, adl, lag=1)
    assert len(start) == 8
    assert list(Y[end, 0] - Y[start, 0]) == [2, 2, -2, -2, 2, 2, 2, 2]
    s = mod.step_metrics(Y.copy(), Y, subj, adl, parts)["MCP2_F"]
    assert s["step_corr_pooled"] == 1.0
    s_rev = mod.step_metrics(-Y, Y, subj, adl, parts)["MCP2_F"]
    assert s_rev["step_corr_pooled"] == -1.0
    # lag-2 pairs stay inside recordings too: 1 per 3-window recording.
    start2, _ = mod.step_pairs(subj, adl, lag=2)
    assert len(start2) == 4


def test_activity_known_median_excludes_own_participant():
    Y, subj, adl, parts = _two_recordings()
    O = mod.activity_known_median(Y, subj, adl, parts)
    # S1 ADL1 predicted from S2 ADL1 only: median(20,22,24) = 22.
    assert list(O[:3, 0]) == [22, 22, 22]
    # S1 ADL2 from S2 ADL2: median(0,2,4) = 2.
    assert list(O[3:6, 0]) == [2, 2, 2]
    # S2 ADL1 from S1 ADL1: median(10,12,14) = 12; S2 ADL2: 48.
    assert list(O[6:9, 0]) == [12, 12, 12]
    assert list(O[9:, 0]) == [48, 48, 48]
    # An extreme own value cannot move its own oracle prediction.
    Y2 = Y.copy()
    Y2[0, 0] = 10000.0
    O2 = mod.activity_known_median(Y2, subj, adl, parts)
    assert list(O2[:3, 0]) == [22, 22, 22]


def test_beating_oracle_fraction():
    Y, subj, adl, parts = _two_recordings()
    O = mod.activity_known_median(Y, subj, adl, parts)
    perfect = mod.beating_oracle(Y.copy(), O, Y, subj, adl,
                                 parts)["MCP2_F"]
    assert perfect["adls_beating_oracle_count"] == 2
    assert perfect["adls_beating_oracle_fraction"] == 1.0
    assert perfect["recordings_beating_oracle_fraction"] == 1.0
    awful = mod.beating_oracle(Y + 1000.0, O, Y, subj, adl,
                               parts)["MCP2_F"]
    assert awful["adls_beating_oracle_count"] == 0
    assert awful["recordings_beating_oracle_count"] == 0
