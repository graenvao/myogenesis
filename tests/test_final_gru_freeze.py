"""Final GRU freeze artefacts: manifest, hashes, ensemble forward."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "results" / "final_gru_freeze.json"


def load_manifest():
    assert MANIFEST.exists(), "run scripts/train_final_gru.py on GPU"
    return json.loads(MANIFEST.read_text())


def test_freeze_protocol():
    m = load_manifest()
    assert m["val_participant"] == 22
    assert 22 not in m["train_participants"]
    assert len(m["train_participants"]) == 16
    assert not set(m["train_participants"]) & {5, 14, 15, 18, 20}
    assert m["seeds"] == [0, 1, 2]
    assert m["ensemble_development_performance_claimed"] is False
    assert set(m["models"]) == {"gru7", "gru3_clean"}


def test_weight_hashes_and_shapes():
    m = load_manifest()
    for name, entry in m["models"].items():
        for seed, s in entry["seeds"].items():
            p = ROOT / s["file"]
            if not p.exists():
                pytest.skip(f"weights not on this machine: {s['file']}")
            assert hashlib.sha256(p.read_bytes()).hexdigest() == s["sha256"]
            d = np.load(p)
            assert d["mu"].shape == (entry["d_in"],)
            assert d["ymu"].shape == (8,)
            assert any(k.startswith("weight::") for k in d.files)


def test_ensemble_forward_shape():
    torch = pytest.importorskip("torch")
    if not hasattr(torch.nn, "Sequential"):
        pytest.skip("torch install incomplete on this machine")
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_final_gru import Model
    m = load_manifest()
    for name, entry in m["models"].items():
        preds = []
        for seed, s in entry["seeds"].items():
            p = ROOT / s["file"]
            if not p.exists():
                pytest.skip("weights not on this machine")
            d = np.load(p)
            model = Model(entry["d_in"])
            model.load_state_dict({k[8:]: torch.tensor(d[k])
                                   for k in d.files
                                   if k.startswith("weight::")})
            model.eval()
            x = np.random.default_rng(0).normal(
                size=(4, 8, entry["d_in"])).astype(np.float32)
            with torch.no_grad():
                out = model(torch.tensor((x - d["mu"]) / d["sd"])).numpy()
            preds.append(out * d["ysd"] + d["ymu"])
        ens = np.mean(preds, axis=0)
        assert ens.shape == (4, 8) and np.isfinite(ens).all()
