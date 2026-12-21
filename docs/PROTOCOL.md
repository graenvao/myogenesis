# MyoGenesis protocol (worker A: data + decoder, 2026-12-19)

## Data provenance (verified first-hand)
- Zenodo record 3469380, DOI 10.5281/zenodo.3469380, version 1.0,
  licence field read via Zenodo API: **`cc-by-4.0`**. Descriptor:
  Jarque-Bou et al., *Scientific Data* 6, 270 (2019),
  doi:10.1038/s41597-019-0285-1.
- Downloaded to `data/` (gitignored, not redistributed):
  `KIN_MUS_UJI.mat` 86,661,263 B md5 `4fc49241d6a887f6f1e9dbbcfc6aef12` ✓,
  `RAW_EMG.mat` 127,723,110 B md5 `c0045aac1480480c265501a7c6f3192c` ✓
  (both match Zenodo checksums). Videos not downloaded.
- Structure: KIN = 1,716 phase records (572 recordings × 3 phases),
  18 angles @100 Hz (degrees, flat-hand zero) + processed EMG envelope
  @100 Hz. RAW = 572 recordings, 7 ch raw sEMG @1000 Hz (device units,
  max |value| ≈ 1.2–2.8 by channel, no NaNs), same recording clock;
  KIN phase times are a trimmed subset. Loader: `src/loader.py`.
- Audit: subject 21/ADL 25 kinematics lost (NaN placeholder + absent
  phases; raw EMG present, no labels → excluded, never zero-filled).
  Subject 22/ADL 25 is present in the file with extra NaN placeholders.
  The descriptor paper says subject 22 lost ADL 25 — **file and paper
  disagree; we follow the file and log it.** Usable recordings: 571/572.
  WRIST_F cable artefact (extreme extension, esp. ADL 7/11) confirmed in
  data: WRIST_F range −156°…+116°.

## Leakage disclosures (no calibration-free claim)
- Processed EMG envelope is normalised per subject by the maximum over
  7 MVCs **and all 26 ADLs** and smoothed non-causally. It is **not used**
  for decoding. Primary decoder uses **raw EMG only**, causal trailing
  windows, feature normalisation fit on training participants only.
- Ground-truth angles were two-way (zero-phase) filtered upstream, so
  targets contain future information; offline error is optimistic
  relative to a causal real-time system, not a demonstration of real-time
  performance.
- Same 26 ADLs in train/test: interpolation inside a fixed task set,
  novel grasps untested. Single trial per ADL, fixed order.

## Split (before any fitting, asserted in code)
- Test participants drawn once: `default_rng(20261219).choice(1..22, 5)`
  → **test = [5, 14, 15, 18, 20]**, development = other 17.
  Split by participant **before windowing**; zero overlap asserted.
  Test set was **not loaded** by the dev pipeline and not evaluated.
  `scripts/evaluate_test.py` refuses to run without
  `--i-confirm-frozen`; coordinator runs it once after freeze.
- n=5 test: report all per-participant paired differences + effect size
  + participant-bootstrap CI. Wilcoxon minimum two-sided p = 0.0625, so
  p<0.05 is impossible; **no equivalence claim** for 3 vs 7 channels.

## Decoder
- Trailing 200 ms windows, prediction every 50 ms, lag tuned on inner
  validation only. Features/channel: RMS, MAV, waveform length
  (log10), 21 total (7 ch) / 9 (3 ch). Multi-output ridge, closed form,
  no sklearn. Primary targets: 8 non-thumb MCP/PIP flexion angles
  (cols 5,6,7,8,10,11,14,15); all-18 reported secondarily.
- Angle column order is **inferred** from column statistics/correlation
  (descriptor Table 2 not machine-readable in fetched text; see
  `src/config.py`). MCP/PIP pairing is unambiguous; thumb/abduction/
  palmar labels must be verified against Table 2 before public claims.
- Lag/alpha tuned by inner participant-grouped 4-fold CV on dev only
  (7 ch): froze **lag 100 ms, alpha 100**. Same lag/alpha/budget for
  7 vs 3; triplets **retrained**, never zero-masked. All 35 triplets
  evaluated by dev LOSO; best frozen without touching test.
- Baselines: median pose, mean pose, persistence (angle 200 ms earlier;
  oracle reference, not available to a real decoder), shuffled-EMG
  control (train pairing permuted). Kalman / deep matched-budget models
  deferred to v2 (1D-CNN+GRU or GRU+multi-band Riemannian); temporal CNN
  not run: ridge barely beats baseline cross-participant, so a deep model
  was not allowed to delay/replace the honest baseline. Laptop GPU not used.
- Metrics: MAE/RMSE/R² per joint and per participant, macro-averaged
  over participants (participant = statistical unit), negative R²
  retained, MAE/range (p5–p95) per joint, participant-bootstrap CIs.

## Development results (LOSO, 17 participants, 85,465 windows)
Full numbers: `results/dev_results.json`. Primary 8-joint MAE (deg):

| model | macro MAE | 95% participant-bootstrap CI |
|---|---|---|
| median pose | 18.48 | — |
| mean pose | 18.51 | — |
| shuffled-EMG ridge (control) | 18.51 | — |
| ridge 7 ch | **16.67** | [16.15, 17.23] |
| ridge best 3 ch (spots 3,4,7) | **16.86** | [16.39, 17.39] |
| persistence (oracle) | 4.08 | — |

- Best triplet spots **3+4+7** (digit flexion, thumb ext/abd, wrist ext
  radial; 0-based [2,3,6]); worst 2+5+6 at 17.69°. All 35 ranked in JSON.
- Paired 3−7 diff: mean +0.19°, CI [−0.00, +0.36], per-participant
  diffs −0.75…+0.76° (3 ch better for 3/17 participants). This is a
  development estimate under selection pressure (best of 35), not evidence
  of equivalence.
- Honest headline: cross-participant raw-EMG ridge beats median pose by
  only ~1.8° (~10%) on finger flexion; several non-primary joints
  (thumb CMC abduction, abductions, wrist) are at or below baseline with
  negative macro R². WRIST_F MAE 30.7° on ADL 7/11 vs 25.5° elsewhere.
- Diagnostics (not headline): within-participant random-window ridge
  15.0° vs median 17.7° (leaky split, signal-existence check only);
  scale-invariant relative-pattern features gave no inner-CV gain.

## Demo data
`results/demo_dev.json` + `demo/data/demo.json`: 6 median-error dev
trials (distinct participants), LOSO predictions (participant held out of
the predicting model), measured/pred7/pred3 18-row angles at 20 Hz,
raw-EMG RMS traces, per-joint errors. DIP rows are derived (0.67×PIP)
and named `*_dip_derived`. **Not test data**; selection method stated in
the JSON. Final demo should be regenerated from the frozen test run only
if the coordinator decides that is within the one-shot evaluation.

## Reproduce
Python 3.12.3, numpy 1.26.4, scipy 1.11.4 (actual environment).
`python3 scripts/run_dev.py` (~55 s). Tests: `tests/test_pipeline.py`
(5 tests, plain asserts; pytest not installed in this VM).
Frozen artefacts: `results/frozen_config.json`, `models/frozen_*.npz`
(gitignored).
