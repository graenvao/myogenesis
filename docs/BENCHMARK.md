# Benchmark definition and literature context

This document defines the MyoGenesis evaluation precisely enough to
reproduce or challenge it, and places it next to the published
EMG-to-kinematics literature **without ranking numbers across datasets**.
Different datasets differ in channels, electrode placement, joint sets,
tasks, calibration, label quality, and split protocol; a degree of MAE in
one is not a degree of MAE in another. No state-of-the-art claim is made,
and no published result on KIN-MUS UJI is reproduced or compared against
here — if you know of a directly comparable published number (same
dataset, participant-held-out, joint-angle MAE), it belongs in this file
with its protocol differences spelled out.

## Task

Given trailing forearm surface-EMG windows from a participant the model
has never seen, predict finger-flexion angles during recorded activities
of daily living (ADLs), and measure what is lost when the input drops from
7 EMG channels to the best 3.

- **Input:** raw sEMG only (the dataset's processed, whole-session-
  normalised envelope is excluded; see [`DATASET_CARD.md`](DATASET_CARD.md)).
  Trailing 200 ms windows, prediction every 50 ms, 100 ms lag.
- **Primary output / metric:** MAE in degrees over 8 non-thumb MCP/PIP
  flexion angles (MCP2–5_F, PIP2–5_F), macro-averaged over participants.
  The participant, not the window, is the statistical unit: overlapping
  windows are autocorrelated and must not be pooled as independent.
- **Secondary:** all-18-angle MAE, per-joint MAE/RMSE/R² (negative R²
  retained), MAE relative to each joint's p5–p95 range, paired
  per-participant differences, participant-bootstrap 95% CIs.
- **Channel sets:** 7 channels vs spots 3+4+7 (0-based [2, 3, 6]), the
  best of all 35 triplets by development LOSO, frozen before test.
  Triplets are retrained, never zero-masked; lag/alpha/budget identical.

## Split protocol (the part that makes the numbers mean anything)

- Split **by participant before windowing**: test [5, 14, 15, 18, 20]
  drawn once (seed 20261219), development = other 17. Zero overlap
  asserted in code.
- All model/channel/hyperparameter selection on development participants
  only (LOSO + inner participant-grouped CV). Configuration frozen in
  `results/frozen_config.json`.
- Held-out test evaluated **exactly once** for v1 ridge
  (`scripts/evaluate_test.py --i-confirm-frozen`). v2 GRU models were
  developed afterwards on development LOSO only; test participants were
  never loaded for v2, so v2 has no test number and must not be given one
  by re-running the test set.
- Baselines reported alongside every headline: median pose (training
  median per joint), mean pose, shuffled-EMG control, and persistence
  (angle 200 ms earlier) as an oracle reference that no real decoder can
  use. The shuffled control landing on the mean-pose number (18.51° dev)
  is the sanity check that the pipeline is not leaking label information.
- n = 5 on test caps what statistics can say: minimum two-sided Wilcoxon
  p = 0.0625, so significance at 0.05 is unattainable and equivalence of
  3 vs 7 channels is not claimed. All per-participant differences are
  reported instead.

## Results under this protocol

| Setting | Model | Primary MAE (deg) |
|---|---|---|
| Held-out test (n = 5, once) | Median pose | 18.24 |
| Held-out test (n = 5, once) | Ridge 7 ch | **17.08** |
| Held-out test (n = 5, once) | Ridge 3 ch (spots 3+4+7) | **17.34** (+0.26) |
| Development LOSO (n = 17) | Median pose | 18.48 |
| Development LOSO (n = 17) | Ridge 7 ch / best 3 ch | 16.67 / 16.86 |
| Development LOSO (n = 17) | GRU 7 ch, 3 seeds | **15.50 ± 0.07** |
| Development LOSO (n = 17) | GRU clean 3 ch, 3 seeds | **15.72 ± 0.05** |

Withdrawn and invalid: the first v2 3-channel GRU run (15.79°) leaked
7-channel trace information into its features. It is retained in
`results/v2_dev_results.json` flagged `withdrawn_invalid` as an audit
trail only. Breakdowns: [`ERROR_ANALYSIS.md`](ERROR_ANALYSIS.md).

## Literature context (qualitative, cited, not a leaderboard)

**The dataset.** KIN-MUS UJI [1] was released to link hand kinematics with
forearm muscle activity during goal-oriented ADLs: 22 participants, 26
ADLs, 7 sEMG channels over representative forearm skin zones [2], 18
calibrated CyberGlove angles. Its design choices define this benchmark's
ceiling: one trial per ADL, fixed order, healthy right-handed adults,
zero-phase-filtered angle targets, and a processed EMG envelope whose
whole-session normalisation MyoGenesis deliberately avoids by using raw
EMG. The 7 zones themselves come from clustering 30 forearm spots into 7
muscular-anatomically coherent groups [2] — so "7 channels" here already
means 7 zone representatives, and dropping to 3 removes whole functional
zones (the retained spots are associated with digit flexion, thumb
extension/abduction, and wrist extension with radial deviation).

**The wider field.** Continuous EMG-to-kinematics regression is a
long-standing problem distinct from discrete gesture classification:
models must estimate joint angles over time, and cross-subject
generalisation is the recognised hard part because anatomy, electrode
placement, and task context shift the EMG-to-pose mapping. Early work
estimated simultaneous finger kinematics from multi-channel sEMG with
muscle-activation models and neural/Gaussian-process regressors, largely
within-subject [3]. The Ninapro database [4] became the standard
benchmark resource for sEMG hand-movement recognition and prosthetics
research, with glove kinematics alongside sEMG in intact and amputated
participants — but its tasks, channel layout (electrodes around the
forearm plus flexor/extensor spots), and commonly reported metrics differ
from KIN-MUS UJI's ADL protocol, so errors are not interchangeable.
More recently, emg2pose [5] scaled the problem up: 16-channel wrist sEMG
at 2 kHz with motion-capture pose labels for 193 users over 370 hours,
with held-out-user, held-out-placement, and held-out-stage tasks. That
scale is the context for MyoGenesis's modesty: 22 participants, 7
channels, and one trial per ADL is a small-data regime, and a ~15–17°
cross-participant MAE with a small margin over a median pose is what this
regime honestly yields here. It should not be read as a bound on what
larger datasets, more channels, per-user calibration, or within-subject
training can do — the literature's stronger numbers generally come from
exactly those easier or larger settings, which is why this document
reports no cross-dataset ranking.

**Where MyoGenesis sits.** Its contribution is not accuracy; it is a
leakage-audited channel-reduction measurement (7 → 3) with a frozen
one-shot test, all-35-triplet development scores, per-joint failure
reporting including negative R², and a published correction when a
feature pipeline leaked. Anyone extending it should keep the participant
split and the median-pose baseline, and treat any improvement that
removes either as a different, easier benchmark.

## References

1. Jarque-Bou, N. J., Vergara, M., Sancho-Bru, J. L., Gracia-Ibáñez, V. &
   Roda-Sales, A. A calibrated database of kinematics and EMG of the
   forearm and hand during activities of daily living. *Scientific Data*
   6, 270 (2019). https://doi.org/10.1038/s41597-019-0285-1 — dataset:
   https://doi.org/10.5281/zenodo.3469380
2. Jarque-Bou, N. J., Vergara, M., Sancho-Bru, J. L., Roda-Sales, A. &
   Gracia-Ibáñez, V. Identification of forearm skin zones with similar
   muscle activation patterns during activities of daily living.
   *J NeuroEngineering Rehabil* 15, 91 (2018).
   https://doi.org/10.1186/s12984-018-0437-0
3. Ngeo, J. G., Tamei, T. & Shibata, T. Continuous and simultaneous
   estimation of finger kinematics using inputs from an EMG-to-muscle
   activation model. *J NeuroEngineering Rehabil* 11, 122 (2014).
   https://doi.org/10.1186/1743-0003-11-122
4. Atzori, M. et al. Electromyography data for non-invasive
   naturally-controlled robotic hand prostheses. *Scientific Data* 1,
   140053 (2014). https://doi.org/10.1038/sdata.2014.53
5. Salter, S. et al. emg2pose: A Large and Diverse Benchmark for Surface
   Electromyographic Hand Pose Estimation. *NeurIPS 2024 Datasets and
   Benchmarks Track*. https://arxiv.org/abs/2412.02725
