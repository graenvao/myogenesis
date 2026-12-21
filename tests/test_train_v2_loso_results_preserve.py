"""Retrain rewrites must never drop withdrawn v2 metadata.

scripts/train_v2_loso.py only recomputes gru_riem_7ch; its results writer
must merge-preserve the withdrawn_invalid 15.79 deg gru_riem_3ch entry
(valid: false + withdrawal reason), the withdrawn paired_3minus7
comparison, and the withdrawal line in limits, verbatim from the existing
results/v2_dev_results.json. These tests simulate that rewrite; no
training is run. Plain assert functions (pytest-compatible, no fixtures)
so they also run where pytest/torch are unavailable.
"""
import copy
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "v2_dev_results.json"


def _load_train_module():
    # The merge/write helpers are pure stdlib+numpy; stub torch only if it
    # is not installed, so these tests run outside the training env. The
    # stub only needs to satisfy class Model(nn.Module) at import time.
    try:
        import torch  # noqa: F401
    except ImportError:
        torch_stub = types.ModuleType("torch")
        nn_stub = types.ModuleType("torch.nn")

        class _Module:
            pass

        nn_stub.Module = _Module
        torch_stub.nn = nn_stub
        sys.modules.setdefault("torch", torch_stub)
        sys.modules.setdefault("torch.nn", nn_stub)
    spec = importlib.util.spec_from_file_location(
        "train_v2_loso", ROOT / "scripts" / "train_v2_loso.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train = _load_train_module()


def _existing():
    return json.loads(RESULTS.read_text())


def _fresh_retrain():
    """What main() builds on a 7ch-only retrain: no withdrawn entries."""
    return {
        "protocol": "v2 dev LOSO only; test [5,14,15,18,20] never "
                    "loaded/evaluated",
        "gpu": "NVIDIA GeForce RTX 4050 Laptop GPU",
        "configs": {
            "gru_riem_7ch": {
                "macro_primary_mae_deg": 15.40,  # new value, must win
                "per_participant_mae_deg": {"1": 15.0},
                "per_joint": {},
                "runtime_s": 1.0,
                "n_features": 108,
            },
        },
    }


def _assert_withdrawn_preserved(merged, existing):
    withdrawn = merged["configs"]["gru_riem_3ch"]
    assert withdrawn == existing["configs"]["gru_riem_3ch"]  # verbatim
    assert withdrawn["status"] == "withdrawn_invalid"
    assert withdrawn["valid"] is False
    assert round(withdrawn["macro_primary_mae_deg"], 2) == 15.79
    assert "do not quote 15.79" in withdrawn["withdrawal_reason"]
    assert merged["paired_3minus7"] == existing["paired_3minus7"]
    assert merged["paired_3minus7"]["status"] == "withdrawn_invalid"
    assert merged["paired_3minus7"]["valid"] is False
    assert withdrawn["withdrawal_reason"] in merged["limits"]
    assert set(existing["limits"]) <= set(merged["limits"])  # none dropped


def test_tombstone_constants_match_results_file():
    # Guards drift between the script's fallback tombstones and the file.
    existing = _existing()
    withdrawn = existing["configs"]["gru_riem_3ch"]
    assert train.WITHDRAWAL_REASON == withdrawn["withdrawal_reason"]
    assert (train._WITHDRAWN_CONFIG_TOMBSTONE["macro_primary_mae_deg"]
            == withdrawn["macro_primary_mae_deg"])
    assert (train._WITHDRAWN_PAIRED_TOMBSTONE["mean_deg"]
            == existing["paired_3minus7"]["mean_deg"])


def test_merge_preserves_withdrawn_verbatim_and_fresh_7ch_wins():
    existing, fresh = _existing(), _fresh_retrain()
    existing_before, fresh_before = copy.deepcopy(existing), copy.deepcopy(fresh)
    merged = train.merge_preserve_withdrawn(fresh, existing)
    _assert_withdrawn_preserved(merged, existing)
    assert merged["configs"]["gru_riem_7ch"]["macro_primary_mae_deg"] == 15.40
    assert existing == existing_before and fresh == fresh_before  # no mutation


def test_simulated_rewrite_of_results_file_twice():
    existing = _existing()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v2_dev_results.json"
        path.write_text(json.dumps(existing, indent=2))
        for macro in (15.40, 15.41):  # two successive retrain rewrites
            fresh = _fresh_retrain()
            fresh["configs"]["gru_riem_7ch"]["macro_primary_mae_deg"] = macro
            written = train.write_results(fresh, str(path))
            on_disk = json.loads(path.read_text())
            assert on_disk == written
            _assert_withdrawn_preserved(on_disk, existing)
            assert on_disk["configs"]["gru_riem_7ch"][
                "macro_primary_mae_deg"] == macro


def test_fresh_write_without_existing_file_inserts_tombstones():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v2_dev_results.json"
        train.write_results(_fresh_retrain(), str(path))
        on_disk = json.loads(path.read_text())
    withdrawn = on_disk["configs"]["gru_riem_3ch"]
    assert withdrawn["status"] == "withdrawn_invalid"
    assert withdrawn["valid"] is False
    assert round(withdrawn["macro_primary_mae_deg"], 2) == 15.79
    assert withdrawn["withdrawal_reason"] == train.WITHDRAWAL_REASON
    assert on_disk["paired_3minus7"]["valid"] is False
    assert train.WITHDRAWAL_REASON in on_disk["limits"]


def test_fresh_entry_cannot_resurrect_withdrawn_3ch():
    existing, fresh = _existing(), _fresh_retrain()
    fresh["configs"]["gru_riem_3ch"] = {
        "status": "ok", "valid": True, "macro_primary_mae_deg": 15.79}
    fresh["paired_3minus7"] = {"valid": True, "mean_deg": 0.30}
    merged = train.merge_preserve_withdrawn(fresh, existing)
    _assert_withdrawn_preserved(merged, existing)


def test_any_withdrawn_entry_is_preserved_not_just_known_keys():
    existing = _existing()
    existing["configs"]["future_withdrawn"] = {
        "status": "withdrawn_invalid", "valid": False,
        "withdrawal_reason": "leak"}
    existing["future_paired"] = {"valid": False, "mean_deg": 1.0}
    merged = train.merge_preserve_withdrawn(_fresh_retrain(), existing)
    assert merged["configs"]["future_withdrawn"]["valid"] is False
    assert merged["future_paired"] == {"valid": False, "mean_deg": 1.0}


def test_corrupt_existing_results_refused_and_left_untouched():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v2_dev_results.json"
        path.write_text("{not json, withdrawn entry inside")
        before = path.read_bytes()
        try:
            train.write_results(_fresh_retrain(), str(path))
        except RuntimeError:
            pass
        else:
            raise AssertionError("corrupt existing results must be refused")
        assert path.read_bytes() == before


def test_preds_rewrite_preserves_withdrawn_3ch_array():
    rng = np.random.default_rng(0)
    Y, meta = rng.normal(size=(10, 8)), rng.normal(size=(10, 2))
    withdrawn = rng.normal(size=(10, 8))
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "v2_dev_preds.npz")
        np.savez_compressed(path, Y=Y, meta=meta,
                            gru_riem_7ch=np.zeros_like(Y),
                            gru_riem_3ch=withdrawn)
        new_7ch = np.ones_like(Y)
        train.save_preds_preserving_withdrawn(
            path, Y, meta, {"gru_riem_7ch": new_7ch})
        with np.load(path) as saved:
            assert np.array_equal(saved["gru_riem_3ch"], withdrawn)
            assert np.array_equal(saved["gru_riem_7ch"], new_7ch)
            assert np.array_equal(saved["Y"], Y)


def test_preds_withdrawn_array_not_carried_if_shape_misaligned():
    Y, meta = np.zeros((10, 8)), np.zeros((10, 2))
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "v2_dev_preds.npz")
        np.savez_compressed(path, Y=np.zeros((9, 8)), meta=meta,
                            gru_riem_3ch=np.zeros((9, 8)))
        train.save_preds_preserving_withdrawn(
            path, Y, meta, {"gru_riem_7ch": np.ones_like(Y)})
        with np.load(path) as saved:
            assert "gru_riem_3ch" not in saved
