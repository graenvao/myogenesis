"""Missing predictions in the demo must never become ground truth / 0 error.

Runs the pure helper (demo/missing-prediction.js) under Node and checks
the UI wiring in demo/app.js + demo/index.html statically, so a future
edit cannot quietly reintroduce a measured-copy fallback.
"""
import json
import pathlib
import shutil
import subprocess


ROOT = pathlib.Path(__file__).resolve().parents[1]
HELPER = ROOT / "demo" / "missing-prediction.js"
APP = (ROOT / "demo" / "app.js").read_text()
INDEX = (ROOT / "demo" / "index.html").read_text()

NODE_CASES = r"""
const MP = require(process.argv[1]);
const assert = require("assert");
const COLS = [3, 4, 6, 7, 9, 10, 12, 13];
const NAMES = ["index MCP","index PIP","middle MCP","middle PIP",
               "ring MCP","ring PIP","pinky MCP","pinky PIP"];
const row18 = (v) => new Array(18).fill(v);

// 1. Sanitising: only finite numbers survive; a real 0 stays 0.
assert.strictEqual(MP.sanitiseValue(0), 0);
assert.strictEqual(MP.sanitiseValue(12.5), 12.5);
for (const bad of [null, undefined, NaN, Infinity, -Infinity, "12", {}, []])
  assert.strictEqual(MP.sanitiseValue(bad), null, String(bad));

// 2. Absent / short prediction arrays pad with missing rows and are
//    never backfilled from measured (here measured would be 40s).
const measured = [row18(40), row18(40), row18(40)];
for (const absent of [null, undefined, "nope", []]) {
  const rows = MP.sanitiseRows(absent, 3, 18);
  assert.deepStrictEqual(rows, [row18(null), row18(null), row18(null)]);
}
const short = MP.sanitiseRows([row18(10)], 3, 18);
assert.deepStrictEqual(short[0], row18(10));
assert.deepStrictEqual(short[1], row18(null));
assert.deepStrictEqual(short[2], row18(null));
// Null/NaN cells inside a present row become missing, neighbours intact.
const mixed = MP.sanitiseRows([[1, null, NaN, 4]], 1, 4);
assert.deepStrictEqual(mixed, [[1, null, null, 4]]);

// 3. Interpolation never coerces missing toward 0 or across a gap.
assert.deepStrictEqual(MP.interpRow([[10], [null]], 0.5, 1), [null]);
assert.deepStrictEqual(MP.interpRow([[null], [10]], 0.5, 1), [null]);
assert.deepStrictEqual(MP.interpRow([[10], [null]], 0, 1), [10]);
assert.deepStrictEqual(MP.interpRow([[10], [null]], 1, 1), [null]);
assert.deepStrictEqual(MP.interpRow([[10], [20]], 0.5, 1), [15]);
assert.deepStrictEqual(MP.interpRow(null, 0, 3), [null, null, null]);
assert.deepStrictEqual(MP.interpRow([[NaN]], 0, 1), [null]);

// 4. Frame stats: missing excluded; all-missing mean is null, not 0;
//    a genuine perfect prediction is a true, scored 0.
let st = MP.primaryErrorStats(row18(40), row18(null), COLS);
assert.strictEqual(st.mean, null); assert.strictEqual(st.worst, null);
assert.strictEqual(st.count, 0); assert.strictEqual(st.missing, 8);
st = MP.primaryErrorStats(row18(40), row18(40), COLS);
assert.strictEqual(st.mean, 0); assert.strictEqual(st.count, 8);
const partial = row18(30); partial[3] = null; partial[4] = NaN;
st = MP.primaryErrorStats(row18(40), partial, COLS);
assert.strictEqual(st.mean, 10); assert.strictEqual(st.count, 6);
assert.strictEqual(st.missing, 2); assert.strictEqual(st.errors[0], null);
// Missing ground truth is excluded too, not scored against 0.
const measGap = row18(40); measGap[3] = null;
st = MP.primaryErrorStats(measGap, row18(30), COLS);
assert.strictEqual(st.mean, 10); assert.strictEqual(st.count, 7);

// 5. Trial MAE: denominator is scored values only; absent model -> null.
let mae = MP.trialPrimaryMAE(measured, null, COLS, COLS);
assert.strictEqual(mae.mae, null); assert.strictEqual(mae.count, 0);
assert.strictEqual(mae.missing, 24);
mae = MP.trialPrimaryMAE(measured, [row18(30), row18(null), row18(50)], COLS, COLS);
assert.strictEqual(mae.mae, 10); assert.strictEqual(mae.count, 16);
assert.strictEqual(mae.missing, 8);
mae = MP.trialPrimaryMAE(measured, measured, COLS, COLS);
assert.strictEqual(mae.mae, 0); assert.strictEqual(mae.count, 24);
// 8-wide GRU rows (predCols omitted).
mae = MP.trialPrimaryMAE(measured, [new Array(8).fill(30)], COLS, null);
assert.strictEqual(mae.mae, 10); assert.strictEqual(mae.count, 8);

// 6. Joint stats: series has a null gap, per-joint MAE can be null.
const js = MP.jointStats(measured, [row18(30), row18(null), row18(50)], COLS, COLS);
assert.deepStrictEqual(js.series, [10, null, 10]);
assert.deepStrictEqual(js.jointMAE, new Array(8).fill(10));
assert.deepStrictEqual(js.jointMissing, new Array(8).fill(1));
assert.strictEqual(js.worstMean, 10);
const jsNone = MP.jointStats(measured, null, COLS, COLS);
assert.deepStrictEqual(jsNone.series, [null, null, null]);
assert.deepStrictEqual(jsNone.jointMAE, new Array(8).fill(null));
assert.strictEqual(jsNone.worstMean, null); assert.strictEqual(jsNone.worstFrame, -1);

// 7. GRU composite: missing GRU primary overwrites borrowed ridge with
//    null (ridge/measured never stand in); DIP missing when PIP is;
//    borrowed thumb survives; absent GRU -> all primary missing.
const borrowed = row18(99);
let comp = MP.compositeGruRow(borrowed, [1, null, 3, 4, 5, 6, 7, 8], COLS);
assert.strictEqual(comp[3], 1);
assert.strictEqual(comp[4], null);          // not borrowed 99
assert.strictEqual(comp[5], null);          // DIP derived from missing PIP
assert.ok(Math.abs(comp[8] - 0.67 * 4) < 1e-9);
assert.strictEqual(comp[0], 99);            // borrowed thumb, labelled as such
comp = MP.compositeGruRow(borrowed, null, COLS);
for (const c of COLS) assert.strictEqual(comp[c], null);
for (const dip of [5, 8, 11, 14]) assert.strictEqual(comp[dip], null);
comp = MP.compositeGruRow(row18(null), [1, 2, 3, 4, 5, 6, 7, 8], COLS);
assert.strictEqual(comp[0], null);          // borrowed missing stays missing
assert.strictEqual(comp[3], 1);

// 8. Finger mapping: missing stays missing, no neighbour/zero fill.
let fingers = MP.angleRowToFingers(row18(null), null);
assert.deepStrictEqual(fingers, Array.from({length: 5}, () => [null, null, null]));
const oneGap = row18(20); oneGap[4] = null;  // index PIP
fingers = MP.angleRowToFingers(oneGap, null);
assert.strictEqual(fingers[1][0], 20);
assert.strictEqual(fingers[1][1], null);     // not 0.7 * neighbour
assert.strictEqual(fingers[1][2], 20);
fingers = MP.angleRowToFingers([null, 10, 10, 10, 10], null);
assert.deepStrictEqual(fingers[0], [null, null, null]);

// 9. Labels / formatting distinguish missing from a real 0.
assert.deepStrictEqual(
  MP.missingPrimaryNames(partial, COLS, NAMES), ["index MCP", "index PIP"]);
assert.strictEqual(MP.formatAngle(null), "missing");
assert.strictEqual(MP.formatAngle(NaN), "missing");
assert.strictEqual(MP.formatAngle(0), "0°");
assert.strictEqual(MP.formatMaeStats({mae: null, missing: 24}), "missing");
assert.strictEqual(MP.formatMaeStats({mae: 0, missing: 0}), "0.0°");
assert.strictEqual(MP.formatMaeStats({mae: 10, missing: 8}), "10.0° (8 missing)");

console.log("all missing-prediction cases passed");
"""


def test_missing_prediction_helper_logic():
    if shutil.which("node") is None:
        raise AssertionError("node is required to verify the demo helper")
    proc = subprocess.run(
        ["node", "-e", NODE_CASES, str(HELPER)],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "all missing-prediction cases passed" in proc.stdout


def test_no_measured_or_cross_model_fallback_in_app():
    # The original bug: absent predictions copied measured / other model.
    for forbidden in (
        "angles_pred7 || t.angles_measured",
        "angles_pred3 || t.angles_pred7",
        "angles_pred3 || t.angles_measured",
        "(t.angles_pred7 || t.angles_measured)",
        "(t.angles_pred3 || t.angles_measured)",
    ):
        assert forbidden not in APP, forbidden
    # Normalisation sanitises/pads instead of copying.
    assert "MP.sanitiseRows(rows, len, n, scale)" in APP
    assert "angles_pred7: conv(t.angles_pred7)" in APP
    assert "angles_pred3: conv(t.angles_pred3)" in APP


def test_missing_ui_wiring():
    # Helper loads before app.js; explicit missing label exists.
    assert INDEX.index("missing-prediction.js") < INDEX.index("app.js")
    assert 'id="predMissing"' in INDEX
    assert "never shown as ground truth or as 0" in INDEX
    # Render path: no ring / no headline 0 / ledger "missing" for gaps.
    assert "MP.errorOrNull(mF[m.finger][m.joint], pF[m.finger][m.joint])" in APP
    assert 'stats.mean === null ? "—"' in APP
    assert '"Prediction missing — no error scored"' in APP
    assert 'e === null ? "missing"' in APP
    assert "MP.compositeGruRow(" in APP
    assert "MP.primaryErrorStats(measured, predicted, PRIMARY_COLS)" in APP
    assert "MP.jointStats(" in APP


def test_real_demo_data_has_no_missing_predictions():
    """Guard the other direction: current shipped data is fully scored,
    so the missing path must not change today's numbers."""
    demo = json.loads((ROOT / "demo" / "data" / "demo.json").read_text())
    gru = json.loads((ROOT / "demo" / "data" / "v2-gru7.json").read_text())
    gru_by_id = {t["id"]: t["angles_primary8"] for t in gru["trials"]}
    for trial in demo["trials"]:
        frames = len(trial["angles_measured"])
        for key in ("angles_pred7", "angles_pred3"):
            rows = trial[key]
            assert len(rows) == frames
            assert all(isinstance(v, (int, float)) for r in rows for v in r)
        rows = gru_by_id[trial["id"]]
        assert len(rows) == frames
        assert all(isinstance(v, (int, float)) for r in rows for v in r)
