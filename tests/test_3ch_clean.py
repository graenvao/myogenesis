"""Anti-leak tests for the clean 3ch rerun.

The withdrawn 15.79 deg result subset features that were normalised by
the 7-channel trace. These tests pin the replacement: features must be
provably independent of the 4 unselected channels, and the covariance /
trace quantities must be the 3-channel ones.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from extract_v2_3ch_clean_features import (  # noqa: E402
    CH3, N_FEATURES, _cov_feats_batch, cov_feats_3ch, recording_features,
)


def _synthetic_recording(seed=0, seconds=6):
    rng = np.random.default_rng(seed)
    raw = rng.normal(0, 0.01, (seconds * 1000, 7))
    kin_time = np.arange(1, seconds * 100 + 1) / 100.0
    return raw, kin_time


def test_channels_are_3_4_7_1based():
    assert CH3 == [2, 3, 6]
    assert [c + 1 for c in CH3] == [3, 4, 7]
    assert N_FEATURES == 30


def test_features_independent_of_unselected_channels():
    raw, kin_time = _synthetic_recording()
    X1, idx1, _ = recording_features(raw, kin_time)
    corrupted = raw.copy()
    others = [c for c in range(7) if c not in CH3]
    corrupted[:, others] = 1000.0  # obliterate the other 4 channels
    X2, idx2, _ = recording_features(corrupted, kin_time)
    assert np.array_equal(idx1, idx2)
    assert X1.shape[1:] == (8, 30)
    assert np.array_equal(X1, X2)  # zero 7ch information, bit for bit


def test_features_depend_on_selected_channels():
    raw, kin_time = _synthetic_recording()
    X1, _, _ = recording_features(raw, kin_time)
    changed = raw.copy()
    changed[:, CH3[0]] *= 3.0
    X2, _, _ = recording_features(changed, kin_time)
    assert not np.allclose(X1, X2)


def test_cov_feats_use_3ch_trace_only():
    rng = np.random.default_rng(1)
    seg = rng.normal(size=(25, 3))
    feats = cov_feats_3ch(seg)
    cov = np.cov(seg.T)
    tr3 = np.trace(cov)
    iu = np.triu_indices(3)
    assert np.allclose(feats[:6], cov[iu] / (tr3 + 1e-12))
    assert np.isclose(feats[6], np.log10(tr3 + 1e-12 + 1e-12))
    # diagonal entries of the normalised covariance sum to ~1
    assert np.isclose(feats[0] + feats[3] + feats[5], 1.0, atol=1e-9)


def test_cov_batch_matches_reference_loop():
    rng = np.random.default_rng(2)
    segs = rng.normal(size=(4, 8, 25, 3))
    batch = _cov_feats_batch(segs)
    for i in range(4):
        for k in range(8):
            assert np.allclose(batch[i, k], cov_feats_3ch(segs[i, k]),
                               rtol=1e-10, atol=1e-12)


def test_clean_results_file_if_present():
    path = ROOT / "results" / "v2_3ch_clean_results.json"
    if not path.exists():
        return  # training not run yet; nothing to pin
    d = json.loads(path.read_text())
    assert d["channels_0based"] == [2, 3, 6]
    assert d["n_features_per_subwindow"] == 30
    assert len(d["per_seed"]) >= 1
    for seed_res in d["per_seed"].values():
        assert len(seed_res["per_participant_mae_deg"]) == 17
        assert 5 not in [int(s) for s in
                         seed_res["per_participant_mae_deg"]]
    assert d["paired_vs_gru_7ch"]["mean_over_seeds"]["n_participants"] == 17
    assert d["paired_vs_ridge_3ch"]["mean_over_seeds"]["n_participants"] == 17
