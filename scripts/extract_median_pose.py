#!/usr/bin/env python3
"""Extract the frozen median-pose baseline vector (dev participants only).

Replicates exactly what scripts/evaluate_test.py computed inline for the
one-shot test run: per-joint median of build_dataset Y over the 17
development participants at the frozen lag. Writes the tracked, verifiable
results/median_pose.json (vector + provenance) and the git-ignored
models/median_pose.npz release-asset copy. Test participants are never
loaded.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from config import ANGLE_NAMES, DEV_SUBJECTS  # noqa: E402
from features import build_dataset  # noqa: E402
from loader import load_recordings  # noqa: E402


def main():
    cfg = json.loads((ROOT / "results" / "frozen_config.json").read_text())
    recs, _ = load_recordings(subjects=set(DEV_SUBJECTS))
    assert {r.subject for r in recs} == set(DEV_SUBJECTS)
    ds = build_dataset(recs, lag_ms=cfg["lag_ms"])
    median_pose = np.median(ds["Y"], axis=0)
    assert median_pose.shape == (18,)
    out = {
        "definition": "per-joint median of build_dataset Y over the 17 "
                      "development participants at frozen lag; identical "
                      "computation to the inline baseline in "
                      "scripts/evaluate_test.py one-shot run",
        "dev_subjects": DEV_SUBJECTS,
        "lag_ms": cfg["lag_ms"],
        "n_windows": int(len(ds["Y"])),
        "angle_names": ANGLE_NAMES,
        "median_pose_deg": [float(v) for v in median_pose],
        "vector_sha256_float64_le": hashlib.sha256(
            median_pose.astype("<f8").tobytes()).hexdigest(),
        "test_participants_loaded": False,
    }
    (ROOT / "results" / "median_pose.json").write_text(
        json.dumps(out, indent=2) + "\n")
    (ROOT / "models").mkdir(exist_ok=True)
    np.savez(ROOT / "models" / "median_pose.npz", median_pose=median_pose)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
