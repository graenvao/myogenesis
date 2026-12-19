#!/usr/bin/env python3
"""Export v2 GRU (7 ch, dev LOSO) predictions for the 6 demo trials.

The GRU predicts only the 8 primary joints (index..pinky MCP/PIP flexion),
while the demo renders 18 joints. This export therefore ships ONLY those
8 columns per frame (`demo/data/v2-gru7.json`); the demo composites them
over the ridge-7 prediction for thumb / wrist / palm and labels that
hybrid on screen. DIP joints are derived as 0.67 * PIP, as in run_dev.py.

Alignment is asserted, not assumed: each demo trial is matched to
results/v2_dev_preds.npz by participant + ADL, and the full measured
primary-joint sequence must agree frame-for-frame (demo rows are rounded
to 3 decimals, so tolerance is 0.01 deg). The 3-channel GRU predictions
in the npz are the withdrawn leaky run and are never read here.
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# Demo-row columns of the 8 primary joints, in PRIMARY_NAMES order
# (MCP2_F, PIP2_F, MCP3_F, PIP3_F, MCP4_F, PIP4_F, MCP5_F, PIP5_F).
DEMO_PRIMARY_COLS = [3, 4, 6, 7, 9, 10, 12, 13]
PRIMARY_NAMES = ["index_mcp", "index_pip", "middle_mcp", "middle_pip",
                 "ring_mcp", "ring_pip", "pinky_mcp", "pinky_pip"]


def main():
    demo = json.loads((ROOT / "demo" / "data" / "demo.json").read_text())
    z = np.load(ROOT / "results" / "v2_dev_preds.npz")
    meta, y_true, pred = z["meta"], z["Y"], z["gru_riem_7ch"]
    assert pred.shape[1] == 8 and y_true.shape[1] == 8

    trials = []
    for t in demo["trials"]:
        m = re.fullmatch(r"dev-s(\d+)-adl(\d+)", t["id"])
        assert m, f"unexpected demo trial id {t['id']}"
        subject, adl = int(m.group(1)), int(m.group(2))
        measured = np.array(t["angles_measured"])[:, DEMO_PRIMARY_COLS]
        rows = np.where((meta[:, 0] == subject) & (meta[:, 1] == adl))[0]
        assert len(rows) == len(measured), (
            f"{t['id']}: {len(rows)} v2 rows vs {len(measured)} demo frames")
        # Frame-for-frame identity of the measured sequence (rounding only).
        max_diff = float(np.abs(y_true[rows] - measured).max())
        assert max_diff < 0.01, f"{t['id']}: sequence mismatch {max_diff} deg"
        # Rows must be one contiguous, time-ordered run.
        assert np.all(np.diff(rows) == 1), f"{t['id']}: v2 rows not contiguous"
        assert np.all(np.diff(meta[rows, 3]) > 0), f"{t['id']}: time not increasing"
        p = pred[rows]
        mae = float(np.abs(p - measured).mean())
        trials.append({
            "id": t["id"],
            "frames": len(measured),
            "primary_mae_deg": round(mae, 3),
            "angles_primary8": np.round(p, 2).tolist(),
        })
        print(f"{t['id']}: {len(measured)} frames, GRU7 primary MAE {mae:.2f} deg, "
              f"alignment max diff {max_diff:.4f} deg")

    out = {
        "source": "v2 GRU-Riemannian 7-channel, dev LOSO predictions "
                  "(participant held out); NOT the held-out test set",
        "protocol": "primary 8 joints only (index..pinky MCP/PIP flexion); "
                    "demo composites over ridge-7 for thumb/wrist/palm and "
                    "derives DIP = 0.67 * PIP",
        "dev_loso_macro_primary_mae_deg": 15.49,
        "ridge7_dev_loso_macro_primary_mae_deg": 16.67,
        "joint_names": PRIMARY_NAMES,
        "trials": trials,
    }
    path = ROOT / "demo" / "data" / "v2-gru7.json"
    path.write_text(json.dumps(out))
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KiB, {len(trials)} trials)")


if __name__ == "__main__":
    main()
