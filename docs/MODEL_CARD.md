# Model card — MyoGenesis decoders

This card covers the two model families in this repository. Both decode
finger-flexion angles from forearm surface EMG (sEMG) recordings in the
KIN-MUS UJI dataset. Neither is a deployed product, a medical device, or a
real-time system.

| | v1 ridge | v2 GRU |
|---|---|---|
| Role | Frozen, honestly-baselined reference decoder; the only model with a held-out test result | Development-stage deep model; **no held-out test result** |
| Input | Raw sEMG, trailing 200 ms windows every 50 ms, 100 ms lag; per-channel RMS, mean absolute value, log waveform length (21 features at 7 ch, 9 at 3 ch) | Raw sEMG as 8 × 25 ms subwindow sequences; per subwindow, causal 20–60 / 60–150 / 150–450 Hz band covariance (trace-normalised upper triangle + log trace) + log RMS/MAV/WL |
| Output | 18 anatomical angles (primary metric uses the 8 non-thumb MCP/PIP flexion angles) | 8 primary MCP/PIP flexion angles only |
| Training | Multi-output ridge, closed form, alpha 100; feature normalisation fit on training participants only | GRU, Huber loss, dropout 0.25, early stop on a held-out development participant per fold |
| Channel sets | 7 channels, and best 3 (spots 3+4+7; 0-based [2, 3, 6]), retrained per set, never zero-masked | 7 channels (3 seeds); clean 3 channels spots 3+4+7 (3 seeds), features recomputed from the 3 channels only |
| Evaluation | Development LOSO (17 participants) + one frozen held-out test run (5 participants) | Development LOSO only (17 participants); test participants never loaded |

## Intended use

- Research and education: studying how much cross-participant decoding
  accuracy is lost when forearm sEMG is reduced from 7 channels to 3,
  inside one fixed set of 26 recorded activities of daily living.
- A worked example of leakage-aware evaluation: participant-level splits,
  frozen configuration, one-shot test evaluation, negative results and
  corrections reported in place.
- Offline visualisation of measured vs predicted hand pose on recorded
  development trials (the demo).

## Out-of-scope use

- **No prosthetic, clinical, rehabilitation, or diagnostic use.** Training
  participants were 22 healthy right-handed adults. There is no evidence
  for amputees, stroke patients, or any clinical population.
- **No real-time or closed-loop control claims.** No live sensor or
  closed-loop measurement exists in this project; the latency figures in
  `results/latency_results.json` and `results/e2e_latency.json`
  (streaming-style replay of the frozen models on recorded windows,
  median compute ≤3.10 ms/window vs the 50 ms stride, on top of the
  200 ms window + 100 ms algorithmic lag) are offline compute
  benchmarks only. Offline error against zero-phase-filtered targets
  is optimistic relative to a causal real-time system.
- **No intent/thought decoding.** The models map muscle electrical activity
  to joint angles; they do not read neural signals or intent.
- **No calibration-free or generalisation claims** beyond the tested
  setting: same 26 tasks in train and test, one session, one trial per
  task, electrodes placed by the original lab. Novel grasps, new sessions,
  electrode re-donning, left hand, and other hardware are untested.
- **No per-joint claims for unverified labels.** Thumb CMC column
  assignment (`CMC1_col0_unverified` / `CMC1_col1_unverified`) and other
  non-primary labels are inferred, not verified against the descriptor's
  Table 2.

## Training data

KIN-MUS UJI (Jarque-Bou et al., *Scientific Data* 6, 270, 2019; Zenodo DOI
10.5281/zenodo.3469380, CC BY 4.0): 22 right-handed healthy adults
(12 male, 10 female, mean age 35 ± 9), 26 simulated activities of daily
living, 7 forearm sEMG channels at 1000 Hz, 18 CyberGlove anatomical
angles at 100 Hz. 571 of 572 recordings usable (subject 21 / ADL 25
kinematics lost in the released file; see
[`DATASET_CARD.md`](DATASET_CARD.md)).

Only **raw** EMG is used. The dataset's processed envelope is normalised
by each subject's maximum across MVCs and all activities and smoothed
non-causally, which leaks test-activity scale; it is excluded from
decoding. Ground-truth angles were two-way filtered upstream, so targets
contain future information — disclosed wherever numbers appear.

Split, fixed before any fitting: test participants [5, 14, 15, 18, 20]
(drawn once, seed 20261219), development = the other 17. Split by
participant before windowing; zero overlap asserted in code.

## Evaluation and headline results

Primary metric: MAE (deg) over the 8 non-thumb MCP/PIP flexion angles,
macro-averaged over participants. Full definition in
[`BENCHMARK.md`](BENCHMARK.md); breakdowns in
[`ERROR_ANALYSIS.md`](ERROR_ANALYSIS.md).

| Setting | Model | Primary MAE (deg) |
|---|---|---|
| Held-out test, n = 5, evaluated once | Median pose baseline | 18.24 |
| Held-out test, n = 5, evaluated once | Ridge 7 ch | **17.08** |
| Held-out test, n = 5, evaluated once | Ridge 3 ch (spots 3+4+7) | **17.34** (+0.26 vs 7 ch) |
| Development LOSO, n = 17 | Median pose baseline | 18.48 |
| Development LOSO, n = 17 | Ridge 7 ch / best 3 ch | 16.67 / 16.86 |
| Development LOSO, n = 17 | GRU 7 ch (3 seeds) | **15.50 ± 0.07** |
| Development LOSO, n = 17 | GRU clean 3 ch (3 seeds) | **15.72 ± 0.05** |

Interpretation limits that travel with these numbers:

- The ridge gain over a median pose is modest (~1.2° / ~0.9° on test) and
  uneven across participants and joints; several joints sit at or below
  baseline with negative R² (see error analysis).
- n = 5 on test: no p < 0.05 is attainable (minimum two-sided Wilcoxon
  p = 0.0625) and **equivalence of 3 and 7 channels is not claimed**.
- The 3-channel set is the best of 35 triplets on development data, so it
  carries selection pressure; all 35 development scores are in
  `results/dev_results.json`.
- Both GRU configurations run 3 seeds (7ch 15.50 ± 0.07°, clean 3ch
  15.72 ± 0.05°); the seed-matched +0.21° paired difference CI is a
  participant bootstrap over seed-averaged per-participant differences.
  GRU folds train on 15 participants
  (early-stop participant excluded) vs ridge's 16.
- The GRU feature set is Riemannian-*inspired* (trace-normalised covariance
  upper triangle), not full tangent-space mapping; do not describe it as
  a Riemannian-geometry method without that qualifier.

## Correction history

- **2026-12-19, withdrawn:** first v2 3-channel GRU result, 15.79°
  (and +0.30° 7→3 cost). Invalid: covariance entries were trace-normalised
  by the 7-channel trace and the log-trace feature was the 7-channel
  trace, leaking the 4 supposedly removed channels. Flagged
  `withdrawn_invalid` in `results/v2_dev_results.json`; kept only as an
  audit trail. Never quote it as a result.
- **2026-12-20, clean rerun:** 15.72 ± 0.05° over 3 seeds, features
  recomputed from channels 3+4+7 only (sliced before filtering), guarded
  by `tests/test_3ch_clean.py` (features bit-identical when the other
  4 channels are obliterated).
- Thumb CMC labels were neutralised to `CMC1_col0/col1_unverified` after
  column statistics suggested the original flexion/abduction assignment
  may be reversed; neither assignment is asserted.

## Ethical and fairness considerations

- Training data covers 22 healthy right-handed adults from one lab and one
  session each. Performance for other ages, body types, skin/electrode
  conditions, handedness, or clinical populations is unknown and should
  be assumed worse until measured.
- sEMG amplitude depends on anatomy, skin, electrode placement, and
  fatigue; cross-person decoding is exactly where this model is weakest,
  which the modest margin over a median pose reflects.
- The demo shows recorded trials from consenting dataset participants as
  released under CC BY 4.0; no new human data was collected for this
  project.

## Reproducibility

Environments, commands, seeds, and artefact locations:
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). Claim rules:
[`HONESTY.md`](HONESTY.md).
