import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import DEV_SUBJECTS, TEST_SUBJECTS, draw_test_subjects
from decoder import RidgeDecoder, joint_metrics
from features import window_features


def test_split_frozen_and_disjoint():
    assert draw_test_subjects() == TEST_SUBJECTS == [5, 14, 15, 18, 20]
    assert len(DEV_SUBJECTS) == 17
    assert not set(DEV_SUBJECTS) & set(TEST_SUBJECTS)


def test_features_causal_trailing():
    rng = np.random.default_rng(0)
    raw = rng.normal(0, 0.01, (5000, 7))
    t = np.arange(1, 5001) / 1000.0
    X1, v1 = window_features(raw, t, np.array([2.0, 3.0]))
    raw2 = raw.copy(); raw2[3000:] = 10.0  # future corruption after 3.0s
    X2, _ = window_features(raw2, t, np.array([2.0, 3.0]))
    assert v1.all() and np.allclose(X1, X2)  # no future leakage


def test_features_invalid_without_full_window():
    raw = np.zeros((1000, 7)); t = np.arange(1, 1001) / 1000.0
    _, v = window_features(raw, t, np.array([0.05, 0.5]))
    assert v.tolist() == [False, True]


def test_ridge_recovers_linear_map_and_channel_subset():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 21))
    Y = X[:, :7] @ rng.normal(size=(7, 8)) + 5
    p = RidgeDecoder(alpha=1.0).fit(X[:400], Y[:400]).predict(X[400:])
    assert np.abs(p - Y[400:]).mean() < 0.5
    p3 = RidgeDecoder(alpha=1.0, channels=(0, 2, 4)).fit(X[:400], Y[:400]).predict(X[400:])
    assert p3.shape == (100, 8)


def test_metrics_negative_r2_retained():
    y = np.zeros((10, 2)); p = np.ones((10, 2)) * 5
    mae, rmse, r2 = joint_metrics(y, p)
    assert mae[0] == 5 and r2[0] < 0


def test_thumb_cmc_labels_neutral_unverified():
    from config import ANGLE_NAMES
    assert ANGLE_NAMES[0] == "CMC1_col0_unverified"
    assert ANGLE_NAMES[1] == "CMC1_col1_unverified"


def test_v2_3ch_result_flagged_withdrawn():
    import json
    root = Path(__file__).resolve().parent.parent
    d = json.loads((root / "results" / "v2_dev_results.json").read_text())
    assert d["configs"]["gru_riem_3ch"]["status"] == "withdrawn_invalid"
    assert d["configs"]["gru_riem_3ch"]["valid"] is False
    assert d["paired_3minus7"]["valid"] is False
    assert d["configs"]["gru_riem_7ch"]["macro_primary_mae_deg"] > 15


def test_demo_v2_gru_export_aligned_and_honest():
    import json
    root = Path(__file__).resolve().parent.parent
    demo = json.loads((root / "demo" / "data" / "demo.json").read_text())
    v2 = json.loads((root / "demo" / "data" / "v2-gru7.json").read_text())
    assert "NOT the held-out test set" in v2["source"]
    assert "primary 8 joints only" in v2["protocol"]
    cols = [3, 4, 6, 7, 9, 10, 12, 13]  # primary joints in demo rows
    assert [t["id"] for t in v2["trials"]] == [t["id"] for t in demo["trials"]]
    for dt, vt in zip(demo["trials"], v2["trials"]):
        measured = np.array(dt["angles_measured"])[:, cols]
        pred = np.array(vt["angles_primary8"])
        assert pred.shape == measured.shape
        mae = float(np.abs(pred - measured).mean())
        assert abs(mae - vt["primary_mae_deg"]) < 0.01
