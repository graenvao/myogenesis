# MyoGenesis

**Can three muscle sensors reconstruct a moving hand?**

MyoGenesis decodes finger flexion from forearm surface EMG (sEMG) and asks a
practical wearable question: how much accuracy is lost when you drop from
seven EMG channels to three — on people the model has never seen?

**Short answer, with the caveats attached:** on 5 held-out participants, a
ridge decoder went from **17.08°** mean absolute error (7 channels) to
**17.34°** (best 3 channels), a cost of **+0.26°**. A GRU model does better
in development cross-validation (15.50 ± 0.07° at 7 channels, 15.72 ± 0.05° at 3, 3 seeds each), but it
has **no held-out test result** and is not claimed to. The gain over simply
predicting a median pose is modest, several joints are not decoded at all,
and nothing here is real-time, clinical, or calibration-free. Read
[Limitations](#limitations-read-this-before-quoting-any-number) before
quoting any number.

- **Live demo:** https://graenvao.github.io/myogenesis/demo/ — measured hand
  (ivory) beside the hand predicted from EMG alone (cyan), recorded
  development trials, ridge 3 ch / ridge 7 ch / GRU 7 ch.
- **Repository:** https://github.com/graenvao/myogenesis
- **Dataset:** [KIN-MUS UJI](https://zenodo.org/records/3469380) (CC BY 4.0),
  22 participants, 26 activities of daily living, 7 forearm sEMG channels
  synchronised with 18 calibrated hand anatomical angles.

> Status: research prototype, offline decoding of 2019 recordings.
> The frozen held-out evaluation (v1 ridge) was run exactly once on
> 2026-12-19. v2 GRU numbers are development leave-one-participant-out
> (LOSO) only; the 5 test participants were never loaded for v2.

## Results (current valid numbers only)

Primary metric: mean absolute error (deg) over 8 non-thumb MCP/PIP flexion
angles, macro-averaged over participants (participant = statistical unit).
The 3-channel set is electrode spots **3 + 4 + 7** (0-based channels
[2, 3, 6]), selected as the best of all 35 triplets on development
participants only, then frozen before the test set was touched.

### Held-out test — v1 ridge, evaluated once (n = 5 participants, 25,266 windows)

| Model | Primary MAE (deg) | vs median pose | All-18 MAE (deg) |
|---|---|---|---|
| Median pose (dev median, baseline) | 18.24 | — | 14.44 |
| Ridge, 7 channels | **17.08** | −1.15° (−6.3%) | 13.80 |
| Ridge, 3 channels (spots 3+4+7) | **17.34** | −0.89° (−4.9%) | 14.03 |
| Cost of 7 → 3 channels | **+0.26°** | — | +0.23° |
| Persistence, angle 200 ms earlier (oracle, not a decoder) | 4.01 | — | 3.11 |

Paired 3 − 7 difference: mean +0.26°, participant-bootstrap 95% CI
[+0.09, +0.46], effect size dz = 1.07, non-negative in 4 of 5 participants
(the fifth differed by −0.0002°, a tie). With n = 5 the smallest possible
two-sided Wilcoxon p is 0.0625, so no p < 0.05 claim is possible, and
**this is not evidence of equivalence** between 3 and 7 channels — it is a
small, consistently non-negative cost in a very small sample. For one test
participant (S18) the 7-channel model only tied the median pose and the
3-channel model was slightly worse than it. Per-participant and per-joint
breakdowns: [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md).

### Development LOSO — 17 participants, 85,465 windows (model selection lives here)

| Model | Primary MAE (deg) | Notes |
|---|---|---|
| Median pose (baseline) | 18.48 | mean pose / shuffled-EMG control: 18.51 / 18.51 |
| Ridge, 7 channels (v1) | 16.67 | 95% participant-bootstrap CI [16.15, 17.23] |
| Ridge, best 3 channels (v1) | 16.86 | CI [16.39, 17.39]; best of 35 triplets, so selection pressure applies |
| GRU, 7 channels (v2) | **15.50 ± 0.07** | 3 seeds (15.45–15.58); −1.16° vs ridge 7 ch, better in 17/17 participants |
| GRU, clean 3 channels (v2) | **15.72 ± 0.05** | 3 seeds (15.68–15.77); −1.14° vs ridge 3 ch, better in 17/17 |
| Persistence (oracle reference) | 4.08 | not available to a real decoder |

Clean v2 cost of dropping 7 → 3 channels, seed-matched over 3 seeds each:
**+0.21°** (participant-bootstrap 95% CI [+0.06, +0.37]; 3 channels better
for 4 of 17 participants). **No held-out test claim is made for either v2
configuration.**

> **Correction / withdrawn result.** The first v2 3-channel run
> (2026-12-19) reported 15.79°. That number is **withdrawn and invalid**:
> its covariance features were trace-normalised by the 7-channel trace and
> reused the 7-channel log-trace feature, so it was not a 3-sensor result.
> It is kept in `results/v2_dev_results.json` only as an audit trail,
> flagged `withdrawn_invalid`. The clean rerun (15.72 ± 0.05°, above)
> recomputes every feature from the 3 selected channels only, with an
> anti-leak test (`tests/test_3ch_clean.py`) verifying the features are
> bit-identical when the other 4 channels are obliterated. Do not quote
> 15.79° or its +0.30° cost.

Source files for every number above: `results/dev_results.json`,
`results/test_results.json`, `results/v2_dev_results.json`,
`results/v2_3ch_clean_results.json`,
`results/v2_7ch_multiseed_results.json`, `results/unseen_activity_results.json`. A test
(`tests/test_docs_consistency.py`) checks that the headline numbers in
this README and the docs still match those files.

### Generalisation, latency, error structure

- **Unseen activities (participants seen on other activities):**
  leave-activity-group-out GRU 7ch **16.52 ± 0.12°** (3 seeds) and clean
  GRU 3ch **16.68 ± 0.12°** (cost +0.16°, 3ch better for 5 of 17) vs
  median pose 19.32° and ridge 7ch 17.53° / ridge 3ch 17.69°. Both GRUs
  beat the median pose for all 17 participants. Double holdout (unseen
  participant × unseen activity group, ridge/median only) ridge 7ch
  **17.80°** vs median 19.38°. Absolute error rises ~1.0° vs LOSO, so
  generalisation to new activities is real but partial; held-out groups
  still share grasp primitives with training activities.
  Source: `results/unseen_activity_results.json`.
- **Latency (offline compute benchmark only):** end-to-end raw window →
  8 angles, GRU 7ch 7.61 ms CPU / 5.46 ms RTX 4050; ridge 7ch 0.115 ms
  CPU, measured on recorded windows on one laptop (GRU weights random-init,
  timing only; no sensor acquisition, OS scheduling, or rendering). A
  streaming-style replay of the **frozen** models (batch=1, 1,000 real
  dev windows, VM CPU, numpy GRU forward, dead-channel detection
  included in the ridge pipelines) gives median compute 0.36 ms
  (ridge7), 0.28 ms (ridge3), 3.10 ms (GRU7 3-seed ensemble),
  2.96 ms (GRU3 ensemble) per window against the 50 ms stride, with
  a latency budget of 200 ms window + 100 ms lag + compute; tail
  figures on the shared VM are contention-dominated and reported as
  such in the JSON. That compute fits the stride does **not** make
  this a real-time system: algorithmic latency dominates and no live
  sensor or closed loop has been run. The same frozen-model replay on
  one laptop (Lenovo 83DV, i7-13650HX, CPU numpy, RTX 4050 not used,
  Balanced/AC, normal desktop load; 5 repeats × 1,000 windows, 5,000
  timed calls/pipeline) gives median compute 5.135 ms (ridge7),
  2.768 ms (ridge3), 5.293 ms (GRU7 ensemble), 5.064 ms (GRU3
  ensemble); p95 ≤ 6.23 ms, p99 ≤ 7.26 ms, max ≤ 11.72 ms and
  **zero deadline misses (>50 ms) for every pipeline**. Ridge medians
  include the round-12 gain-drop sample mask and are not comparable
  to the older VM ridge medians. Still offline compute only.
  Sources: `results/latency_results.json`, `results/e2e_latency.json`,
  `results/e2e_latency_laptop.json`.
- **Reattachment augmentation (simulated proxy, dev only):** training
  ridge LOSO with session-level gain (G=2) + fractional channel-mixing
  (w≤0.5) replicas costs +0.13°/+0.15° clean (ridge7/ridge3), breaks
  even at mild simulated error, and cuts moderate/severe proxy
  degradation (Monte-Carlo moderate −0.41°/−0.37°, severe
  −0.66°/−0.68°, gain G=3 −0.91°/−0.73° vs baseline). Augmentation
  and evaluation share the chosen proxy family, so this shows
  insensitivity to the proxy, not real reattachment; dead-raw remains
  catastrophic without detection+imputation. Source:
  `results/reattachment_augmentation.json`,
  `docs/SESSION_ROBUSTNESS.md`.
- **Dead-channel robustness (simulated, dev only):** one whole-session
  dead channel costs +16.03° (ridge7) / +29.60° (ridge3) unhandled;
  automatic detection + sensor-scoped imputation caps it at +0.27° /
  +0.55°. Intermittent 50–150 ms dropouts (periodic, up to 15% duty
  cycle) are invisible to whole-window detection; sample-level
  masking + live-sample features cap the residual at ≤ +0.02° for
  pinned zero/offset/NaN modes and ≤ +0.02° for ×0.01 attenuated
  bursts (round-12 gain-drop arm; was ≤ +0.10°), vs up to +1.53° / +29.60° unhandled. Simulated failures on
  recorded signal only — no real dead electrode, reattachment, or
  field failure has been measured. Sources:
  `results/dead_detection_validation.json`,
  `results/intermittent_dropout_validation.json`,
  `docs/DEAD_CHANNEL.md`.
- **Error structure:** GRU 3ch seed-ensemble 15.60° dev LOSO; index finger
  R² ≈ 0 / negative even for GRU 7ch raw; predictions compressed (SD ratio
  0.59–0.74); only 26% of windows under 10° mean error.
  Source: `results/error_analysis.json`, `docs/ERROR_ANALYSIS.md`.
- **Seed variance:** both v2 configurations now run 3 seeds; seed SD is
  small (0.07° at 7ch, 0.05° at 3ch) but estimated from only 3 seeds, so
  it is itself noisy.

### Index finger: three separate exploratory results (dev LOSO only, do not merge)

These are three different questions with three different answers; none
is a headline claim, none was evaluated on held-out participants, and
the ensemble results are **not 3-sensor results** (they mix the
7-channel GRU with the clean 3-channel ensemble). Full detail:
`docs/INDEX_JOINT.md`.

1. **Overall index R² (jitter):** root cause is prediction jitter
   (~3× the true per-step movement). A 7ch+3ch ensemble with causal
   EMA smoothing (α=0.3, ~117 ms added lag) reaches 14.63° dev
   LOSO with index MCP/PIP R² +0.083/+0.082, better in 17/17
   participants. Pipeline designed on dev data.
   Source: `results/index_joint_experiment.json`.
2. **Within-activity tracking (weak):** after removing each
   recording's mean pose, index correlation is only r ≈ 0.30 (MCP2_F)
   / 0.35 (PIP2_F) for GRU 7ch seed 0 with negative demeaned R², no
   model beats an activity-known median pose (oracle diagnostic, true
   ADL label given) at the index, and 50 ms step (velocity)
   correlation is ≤ 0.015 — the decoder mostly recognises
   activity-like pose, it does not track fine index movement.
   Source: `results/index_within_activity.json`.
3. **Practical latency budget (≤150 ms added lag):** plain causal
   EMA α=0.25 (exactly 150 ms mean lag) already captures nearly
   all of it: GRU7 index MAE −0.50° index-only / overall −0.79°
   all-joint, ens50 −0.34 / −0.51°, better in 17/17 participants,
   nested participant selection. Fancier filters (lead compensation,
   alpha-beta, slew limits) buy ≤0.01–0.12°, the last only by
   accepting amplitude-dependent lag, so they are not a worst-case
   latency guarantee. Still offline, still on top of the 200 ms
   window + 100 ms feature lag; not a real-time claim.
   Source: `results/index_latency150.json`.

## Limitations (read this before quoting any number)

- **EMG is muscle electrical activity, not mind-reading.** The decoder maps
  forearm sEMG patterns to joint angles. It does not read intent, thoughts,
  or neural signals; it works only because muscles were already activated
  to move the hand.
- **Recorded playback is not real-time hardware.** All results are offline
  decoding of recordings made in 2019 in someone else's lab. The only
  latency numbers are an offline compute benchmark on recorded windows;
  no live sensor or closed-loop control has been demonstrated or is
  claimed.
- **No prosthetic, clinical, or rehabilitation claims.** Participants were
  22 healthy right-handed adults. Nothing here shows this works for
  amputees, stroke patients, or any clinical population, and nothing here
  is a medical device.
- **The gain over baseline is modest and uneven.** Cross-participant ridge
  beats a median pose by only ~1.2° (7 ch) / ~0.9° (3 ch) on the test set.
  Several non-primary joints (thumb CMC column 1, thumb MCP, wrist) are at
  or below the median-pose baseline with negative R². The decoder's real
  signal is mostly in MCP flexion of digits 3–5. See
  [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md).
- **Same 26 tasks in train and test.** This is interpolation inside a fixed
  task set; novel grasps, new sessions, and electrode re-donning are
  untested. One trial per activity per participant, fixed order.
- **Targets contain future information.** Ground-truth angles were two-way
  (zero-phase) filtered upstream, so offline error is optimistic relative
  to a causal real-time system, not a demonstration of real-time
  performance. The dataset's processed
  EMG envelope is normalised by each subject's maximum across MVCs *and*
  all activities and smoothed non-causally, so it is **not used**; the
  decoder uses raw EMG only, with scaling fit on training participants.
- **Angle labels are partly inferred.** The MCP/PIP pairing is unambiguous,
  but thumb/abduction/palmar column labels must be verified against the
  descriptor's Table 2 before public per-joint claims; the two thumb CMC
  columns are therefore labelled neutrally (`CMC1_col0_unverified`,
  `CMC1_col1_unverified`).
- **Measured vs estimated DOFs.** The dataset measures 18 anatomical
  angles. Anything rendered beyond those 18 (DIP joints, wrist
  pronation/supination, hand position) is derived by the visualisation and
  labelled as such, never presented as decoded.
- **Small samples.** Test n = 5 participants; development n = 17. The
  best-of-35 triplet carries selection pressure. A negative or null result
  would have been reported the same way.

Full rules and evaluation traps: [`docs/HONESTY.md`](docs/HONESTY.md).

## Method (summary)

**v1 ridge.** Raw sEMG only. Trailing 200 ms windows every 50 ms, 100 ms
lag; per channel RMS, mean absolute value, and log waveform length
(21 features at 7 channels, 9 at 3). Multi-output ridge regression
(closed form, alpha 100), feature normalisation fit on training
participants only, triplets retrained rather than zero-masked, identical
lag/alpha/budget for 7 vs 3 channels. Baselines: median pose, mean pose,
shuffled-EMG control, persistence as an oracle reference.

**v2 GRU.** GRU over multi-band covariance sequences (8 × 25 ms subwindows,
causal 20–60 / 60–150 / 150–450 Hz bands, trace-normalised covariance upper
triangle + log trace + RMS/MAV/WL; Riemannian-inspired, not full
tangent-space mapping), Huber loss, dropout 0.25, early stop on a held-out
development participant per fold (so 15 training participants per fold vs
ridge's 16). Development LOSO only.

Details: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md),
[`docs/PROTOCOL.md`](docs/PROTOCOL.md),
[`docs/BENCHMARK.md`](docs/BENCHMARK.md).

## Documentation

| Document | What it covers |
|---|---|
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | Intended use, out-of-scope use, training/evaluation, caveats per model |
| [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md) | Datasheet-style summary of KIN-MUS UJI as used here |
| [`docs/DATASET.md`](docs/DATASET.md) | Verified dataset facts, artefacts, electrode zones, citations |
| [`docs/BENCHMARK.md`](docs/BENCHMARK.md) | Task/metric/split definition and literature context (no cross-dataset ranking) |
| [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md) | Per-joint/per-participant errors, negative R², failure modes |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | Environments, commands, seeds, checksums, what CI does and does not verify |
| [`docs/PROTOCOL.md`](docs/PROTOCOL.md) | Frozen split, leakage disclosures, development protocol |
| [`docs/HONESTY.md`](docs/HONESTY.md) | Claim rules and evaluation traps |
| [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) | Draft preregistration for independent validation on fresh participants (no data collected; not yet registered; §4.2 final GRU freeze completed 2026-12-22) |
| [`docs/PREREGISTRATION_PACKAGE.md`](docs/PREREGISTRATION_PACKAGE.md) | Externally timestampable preregistration package (OSF/Zenodo routes; package alone is not registration) |
| [`docs/SESSION_ROBUSTNESS.md`](docs/SESSION_ROBUSTNESS.md) | Simulated electrode-reattachment proxy robustness incl. v2 shift/rotation × gain combinations and training-augmentation mitigation (single-session data; not session generalisation) |

## How to run

1. Download `KIN_MUS_UJI.mat` and `RAW_EMG.mat` from
   https://zenodo.org/records/3469380 into `data/` (not redistributed
   here; CC BY 4.0, cite the authors). Checksums are in
   [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).
2. `pip install -r requirements.txt`
3. Development pipeline (LOSO, triplet ranking, frozen config/models,
   demo data): `python3 scripts/run_dev.py`
4. Tests: `python3 -m pytest tests/`
5. Demo locally: `cd demo && python3 -m http.server 8000`, then open
   http://localhost:8000 (or use the live demo linked above).

`scripts/evaluate_test.py --i-confirm-frozen` is the one-shot held-out
evaluation. It has already been run once against the frozen configuration;
do not re-run it to tune anything. v2 reproduction commands (GPU) are in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

The demo plays back 6 median-error **development** trials with LOSO
predictions — not test data. Its on-screen error is the primary-joint
metric above (8 MCP/PIP joints, DIP derived and unscored), shown for ridge
3 ch, ridge 7 ch, and the v2 GRU 7 ch on the same trials. The clean
3-channel GRU result is reported in the docs, not rendered in the demo.

## Repository layout

```
src/        data loading, features, decoders, evaluation
scripts/    dev pipeline, one-shot test evaluation, v2 feature/training, demo export
results/    frozen evaluation outputs (JSON)
docs/       model/dataset cards, benchmark, error analysis, protocol, honesty rules
demo/       interactive 3D hand (measured vs predicted pose)
tests/      pipeline, anti-leak, and docs-consistency tests
data/       downloaded dataset (git-ignored, not redistributed)
```

## Citation

If you use this software, please cite it (see `CITATION.cff`) and the
dataset:

> Alrasyid, M. R. A. *MyoGenesis: decoding finger flexion from forearm
> surface EMG, 7 vs 3 channels.* Software, version 0.1.0 (2026).
> https://github.com/graenvao/myogenesis

> Jarque-Bou, N. J., Vergara, M., Sancho-Bru, J. L., Gracia-Ibáñez, V. &
> Roda-Sales, A. A calibrated database of kinematics and EMG of the forearm
> and hand during activities of daily living. *Scientific Data* 6, 270
> (2019). https://doi.org/10.1038/s41597-019-0285-1
>
> Dataset (Version 1.0, Zenodo): https://doi.org/10.5281/zenodo.3469380

## Licence

Code: MIT (see `LICENSE`). Dataset: CC BY 4.0, credited above; raw data is
not redistributed in this repository.
