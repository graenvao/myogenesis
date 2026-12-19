# MyoGenesis

**Can three muscle sensors reconstruct a moving hand?**

MyoGenesis decodes human hand movement from forearm surface EMG and asks a
practical wearable question: how much accuracy is lost when you drop from
seven EMG channels to three?

An articulated 3D hand shows the measured pose (ivory) next to the pose
predicted from muscle signals alone (cyan). Joints glow amber where the
prediction error rises. Switch between ridge on 3 or 7 channels and the
v2 GRU on 7 channels and watch what breaks.

> Status: research prototype. The frozen held-out evaluation was run once
> on 2026-12-19; v1 numbers below are from `results/dev_results.json` and
> `results/test_results.json`, v2 numbers from `results/v2_dev_results.json`
> and `results/v2_3ch_clean_results.json` (development LOSO only).

## Results

Primary metric: mean absolute error (deg) over 8 non-thumb MCP/PIP flexion
angles, macro-averaged over participants (participant = statistical unit).
All 35 three-channel combinations were compared by leave-one-participant-out
(LOSO) cross-validation on 17 development participants; the best triplet,
**electrode spots 3 + 4 + 7** (0-based channels [2, 3, 6]), and all other
settings (trailing 200 ms windows, 100 ms lag, ridge alpha 100) were frozen
before the 5 reserved test participants [5, 14, 15, 18, 20] were evaluated
exactly once. Full protocol: [`docs/PROTOCOL.md`](docs/PROTOCOL.md).

### Development (LOSO, 17 participants, 85,465 windows)

| Model | Primary MAE (deg) | 95% participant-bootstrap CI |
|---|---|---|
| Median pose (baseline) | 18.48 | — |
| Mean pose / shuffled-EMG control | 18.51 / 18.51 | — |
| Ridge, 7 channels | **16.67** | [16.15, 17.23] |
| Ridge, best 3 channels (spots 3+4+7) | **16.86** | [16.39, 17.39] |
| Persistence, angle 200 ms earlier (oracle, not a decoder) | 4.08 | — |

Paired 3 − 7 difference on dev: mean +0.19°, CI [−0.00, +0.36], per-participant
range −0.75…+0.76° (3 channels better for 3 of 17). This is the best of 35
triplets, so it carries selection pressure.

### Held-out test (5 participants, 25,266 windows, evaluated once)

| Model | Primary MAE (deg) | vs median pose | All-18 MAE (deg) |
|---|---|---|---|
| Median pose (dev median, baseline) | 18.24 | — | 14.44 |
| Ridge, 7 channels | **17.08** | −1.15° (−6.3%) | 13.80 |
| Ridge, 3 channels (spots 3+4+7) | **17.34** | −0.89° (−4.9%) | 14.03 |
| Cost of 7 → 3 channels | **+0.26°** | — | +0.23° |
| Persistence (oracle reference) | 4.01 | — | 3.11 |

**Honest headline: the gain over a median pose is modest.** Cross-participant
raw-EMG ridge beats the baseline by only about 1.2° (7 ch) / 0.9° (3 ch) on
finger flexion, and for one test participant (S18) the 7-channel model only
ties the median pose while the 3-channel model is slightly worse than it.
Dropping to 3 channels cost +0.26° on test (paired per-participant differences
below; mean +0.26°, participant-bootstrap 95% CI [+0.09, +0.46], effect size
dz = 1.07). With n = 5 the smallest possible two-sided Wilcoxon p is 0.0625,
so no p < 0.05 claim is possible, and **this is not evidence of equivalence**
between 3 and 7 channels — it is a small, consistently non-negative cost in
4 of 5 participants (the fifth, S15, differed by −0.0002°, a tie).

| Participant | Median | 7 ch | 3 ch | 3 − 7 | All-18, 7 ch | All-18, 3 ch |
|---|---|---|---|---|---|---|
| S5 | 14.97 | 14.04 | 14.25 | +0.21 | 11.92 | 12.07 |
| S14 | 18.85 | 17.23 | 17.58 | +0.35 | 15.08 | 15.52 |
| S15 | 18.40 | 17.85 | 17.85 | -0.00 | 13.76 | 13.71 |
| S18 | 18.80 | 18.79 | 18.90 | +0.11 | 13.86 | 13.99 |
| S20 | 20.16 | 17.51 | 18.13 | +0.62 | 14.39 | 14.86 |

Per-joint test results (macro over the 5 participants; \* = primary joint).
Several non-primary joints are at or below the median-pose baseline with
negative R² — notably thumb CMC column 1 (CMC1_col1_unverified; flexion/
abduction assignment unverified, see caveat below), thumb MCP (MCP1_F), and
wrist flexion (WRIST_F, which also carries the known cable artefact). The
decoder's real signal is mostly in MCP flexion of digits 3–5.

| Joint | Median MAE | 7 ch MAE | 3 ch MAE | 7 ch RMSE | 3 ch RMSE | 7 ch R² | 3 ch R² |
|---|---|---|---|---|---|---|---|
| CMC1_col0_unverified | 3.92 | 3.51 | 3.59 | 4.34 | 4.42 | -0.065 | -0.133 |
| CMC1_col1_unverified | 15.26 | 16.36 | 16.54 | 19.70 | 19.82 | -1.325 | -1.315 |
| MCP1_F | 7.18 | 7.35 | 7.28 | 9.16 | 9.08 | -0.290 | -0.266 |
| IP1_F | 13.17 | 13.16 | 12.97 | 17.97 | 17.85 | -0.141 | -0.101 |
| MCP2-3_A | 6.20 | 6.14 | 6.09 | 8.11 | 8.10 | 0.010 | 0.011 |
| MCP2_F * | 15.98 | 14.72 | 14.74 | 19.01 | 19.19 | -0.009 | -0.033 |
| PIP2_F * | 18.01 | 17.89 | 18.16 | 22.31 | 22.72 | -0.135 | -0.177 |
| MCP3_F * | 20.60 | 18.37 | 18.34 | 22.72 | 22.87 | 0.106 | 0.094 |
| PIP3_F * | 14.41 | 14.41 | 14.86 | 17.85 | 18.17 | -0.067 | -0.108 |
| MCP3-4_A | 4.97 | 4.84 | 4.89 | 6.23 | 6.26 | -0.228 | -0.246 |
| MCP4_F * | 20.80 | 18.31 | 18.39 | 22.10 | 22.29 | 0.146 | 0.135 |
| PIP4_F * | 17.35 | 17.29 | 17.82 | 21.29 | 21.63 | -0.049 | -0.081 |
| CMC5_F | 17.21 | 16.71 | 17.15 | 18.48 | 18.82 | -5.399 | -5.299 |
| MCP4-5_A | 4.38 | 4.11 | 4.18 | 5.26 | 5.33 | 0.013 | -0.013 |
| MCP5_F * | 22.31 | 19.78 | 20.05 | 23.84 | 24.16 | 0.136 | 0.114 |
| PIP5_F * | 16.43 | 15.89 | 16.37 | 19.63 | 20.02 | -0.105 | -0.151 |
| WRIST_F | 24.97 | 23.66 | 25.24 | 29.05 | 30.20 | -0.403 | -0.545 |
| WRIST_D | 16.68 | 15.90 | 15.89 | 18.56 | 18.67 | -0.897 | -0.864 |

Caveats that bound every number above: angle column order is **inferred**
from column statistics/correlation (the descriptor's Table 2 was not
machine-readable; MCP/PIP pairing is unambiguous, but thumb/abduction/palmar
labels must be verified against Table 2 before public per-joint claims.
The two thumb CMC columns are therefore labelled neutrally
(CMC1_col0/col1_unverified): column 0 is abduction-like and column 1
flexion-like by column statistics, the reverse of the original assignment,
but that assignment remains unverified and is not asserted);
ground-truth angles were two-way (zero-phase) filtered upstream, so targets
contain future information and offline error is an upper bound on real-time
performance; the same 26 ADLs appear in train and test, so this is
interpolation inside a fixed task set, with novel grasps untested. The demo
plays back 6 median-error **development** trials with LOSO predictions — not
test data. Its on-screen error is the primary-joint metric above
(8 MCP/PIP joints, DIP derived and unscored), shown for ridge 3 ch,
ridge 7 ch and the v2 GRU 7 ch on the same trials.

## What this is, and what it is not

- **EMG is muscle electrical activity, not mind-reading.** The decoder
  maps forearm surface-EMG patterns to joint angles. It does not read
  intent or neural signals, and it only works because muscles were
  already activated to move the hand.
- **Recorded playback is not real-time hardware.** All results are
  offline decoding of recordings made in 2019 in someone else's lab. No
  live sensor, latency measurement, or closed-loop control is claimed.
- **No prosthetic, clinical, or rehabilitation claims.** Participants
  were 22 healthy right-handed adults; nothing here shows this works for
  amputees or any clinical population.
- **Measured vs estimated DOFs.** The dataset measures 18 anatomical
  angles. Anything rendered beyond those 18 (e.g. DIP joints, wrist
  pronation/supination, hand position) is derived by the visualisation
  and labelled as such, never presented as decoded.
- A negative result (3 channels are not enough) is still a result, and it
  will be reported as one.

Full rules and evaluation traps: [`docs/HONESTY.md`](docs/HONESTY.md).
Dataset facts, artefacts, and citations: [`docs/DATASET.md`](docs/DATASET.md).

## Data

[KIN-MUS UJI](https://zenodo.org/records/3469380) — 22 participants,
26 activities of daily living, 7 forearm surface-EMG channels synchronised
with 18 calibrated hand anatomical angles from a CyberGlove.
Licence: CC BY 4.0 (licence field `cc-by-4.0` verified via the Zenodo API
for record 3469380). Raw data is not redistributed in this repository;
download it from Zenodo.

Jarque-Bou, N. J., Vergara, M., Sancho-Bru, J. L., Gracia-Ibáñez, V. &
Roda-Sales, A. A calibrated database of kinematics and EMG of the forearm
and hand during activities of daily living. *Scientific Data* 6, 270
(2019). https://doi.org/10.1038/s41597-019-0285-1
Dataset (Version 1.0, Zenodo): https://doi.org/10.5281/zenodo.3469380

Known dataset caveats that affect interpretation (details in
`docs/DATASET.md`): one recording's kinematics are lost — the paper says
subject 22 / ADL 25, but the downloaded file shows **subject 21 / ADL 25**
lost (NaN placeholder, raw EMG present without labels) while subject 22 /
ADL 25 is present with extra NaN placeholders; we follow the file, so 571
usable recordings of 572. The wrist-flexion sensor has a known cable
artefact with extreme extension values, especially in ADL 7 and 11. The
dataset's processed EMG envelope is normalised by each subject's maximum
across MVCs *and* all ADLs and smoothed non-causally, so it is **not used**
for decoding; the decoder uses raw EMG only. Released angles were smoothed
with a non-causal filter, so offline error is an upper bound on real-time
performance, not a demonstration of it.

## Method (summary)

Raw sEMG only (the processed envelope is not used, see above). Trailing
200 ms windows every 50 ms, 100 ms lag; per channel RMS, mean absolute
value, and log waveform length (21 features at 7 channels, 9 at 3).
Multi-output ridge regression (closed form, alpha 100), feature
normalisation fit on training participants only, triplets retrained rather
than zero-masked, identical lag/alpha/budget for 7 vs 3 channels. Baselines:
median pose, mean pose, shuffled-EMG control, and persistence as an oracle
reference. No deep model was run for v1: ridge barely beats baseline
cross-participant, so the deep model (v2, below) was kept separate rather
than allowed to replace the honest baseline. Environment that produced the
frozen results: Python 3.12.3, numpy 1.26.4, scipy 1.11.4
(`requirements.txt` is pinned to these).

## How to run

1. Download `KIN_MUS_UJI.mat` and `RAW_EMG.mat` from
   https://zenodo.org/records/3469380 into `data/` (not redistributed
   here; CC BY 4.0, cite the authors).
2. `pip install -r requirements.txt`
3. Development pipeline (LOSO, triplet ranking, frozen config/models,
   demo data): `python3 scripts/run_dev.py`
4. Tests: `python3 -m pytest tests/` if pytest is installed, or run the
   plain-assert test functions in `tests/test_pipeline.py` directly.
5. Demo (recorded dev trials in `demo/data/demo.json`):
   `cd demo && python3 -m http.server 8000`, then open
   http://localhost:8000

`scripts/evaluate_test.py --i-confirm-frozen` is the one-shot held-out
evaluation. It has already been run once against the frozen configuration;
do not re-run it to tune anything.

## Repository layout

```
src/        data loading, features, decoders, evaluation
results/    frozen evaluation outputs (JSON)
docs/       DATASET.md, HONESTY.md, protocol, launch checklist
demo/       interactive 3D hand (measured vs predicted pose)
data/       downloaded dataset (git-ignored, not redistributed)
```

## Licence

Code: MIT (see `LICENSE`). Dataset: CC BY 4.0, credited above.

## V2 deep model (development LOSO only, 2026-12-19; clean 3 ch rerun 2026-12-20)

GRU over multi-band covariance sequences (8 x 25 ms subwindows, causal
20-60/60-150/150-450 Hz bands, trace-normalised covariance upper triangle +
log trace + RMS/MAV/WL; Riemannian-inspired, not full tangent-space mapping),
Huber loss, dropout 0.25, early stop on a held-out dev participant per fold,
trained on Revo's RTX 4050 Laptop GPU. **Development LOSO only (17
participants): the 5 test participants were evaluated once for v1 and were
not loaded, tuned on, or evaluated for v2. No test claim is made for v2.**

| Model (dev LOSO) | Primary MAE (deg) | vs ridge paired |
|---|---|---|
| Ridge 7 ch (v1) | 16.67 | — |
| GRU-Riemannian 7 ch (v2) | **15.49** | -1.19 deg, better in 17/17 participants |
| Ridge 3 ch spots 3+4+7 (v1) | 16.86 | — |
| GRU-Riemannian 3 ch spots 3+4+7 (v2, clean rerun, 3 seeds) | **15.72 ± 0.05** | -1.14 deg vs ridge 3 ch, better in 17/17 participants |

Correction history: the first v2 3-channel run (2026-12-19) divided
covariance entries by the 7-channel trace and reused the 7-channel
log-trace feature, so its 15.79 deg result and +0.30 deg 7-to-3 cost were
not valid 3-sensor results and were withdrawn. The clean rerun above
(2026-12-20) recomputes every feature from the 3 selected channels only:
channels are sliced before filtering, the 3x3 covariance is normalised by
the 3-channel trace, and an anti-leak test
(`tests/test_3ch_clean.py`) verifies the features are bit-identical when
the other 4 channels are obliterated. Clean cost of dropping 7 to 3
channels in v2: **+0.23 deg** (participant-bootstrap 95% CI
[+0.10, +0.38]; 3 channels better for 4 of 17 participants; seed-0-only
difference +0.29 deg). Against ridge 3 ch the clean GRU is -1.14 deg
(CI [-1.48, -0.81]). The v1 comparisons stand as before: +0.19 deg on
development LOSO and +0.26 deg on the held-out test. No held-out test
claim is made for either v2 configuration.

Limits: the 7-channel GRU is a single seed (the clean 3-channel rerun is
3 seeds, 15.68-15.77 deg), so the paired +0.23 deg CI is a
participant-bootstrap interval and does not include 7-channel seed
variance; early-stop participant excluded from each fold's
training (15 train participants vs ridge's 16, so v2 wins despite less
training data); per-joint R2 remains near zero for index MCP/PIP. The demo
includes a GRU v2 mode: `scripts/export_v2_demo.py` exports the GRU's
primary-8 predictions for the 6 demo trials (alignment asserted), and the
demo composites them over ridge-7 for thumb/wrist/palm, labelled on
screen; on those six median-ridge-error trials the GRU trial MAE ranges
15.29–18.19° and is not always better than ridge.
The demo shows the GRU 7-channel mode only; the clean 3-channel result
above is reported here and in `results/v2_3ch_clean_results.json`, not
rendered in the demo. Reproduce: `scripts/extract_v2_features.py`, then
`scripts/train_v2_loso.py` on a CUDA machine; clean 3 ch:
`scripts/extract_v2_3ch_clean_features.py`, then
`scripts/train_v2_3ch_clean_loso.py`.
