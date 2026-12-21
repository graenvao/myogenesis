# Index joint experiment (dev LOSO only)

Can honest post-hoc steps fix the index finger's negative macro R² (GRU 7ch seed 0: MCP2_F −0.014, PIP2_F −0.037)? Everything here is development LOSO (17 participants, 85,465 windows); the held-out test participants were never loaded and no test claim is made. Script: `scripts/index_joint_experiment.py`; full numbers: `results/index_joint_experiment.json`.

## Short answer

Yes on dev, mostly by removing jitter, not by finding new index signal. Raw predictions step ~3× more per 50 ms than the actual angles (MCP2_F mean |step| 3.23° predicted vs 1.08° actual), so causal smoothing and ensembling both help every joint, index included. Affine calibration helps R² (it shrinks overshooting extremes) but trades against MAE. The catch is lag: smoothing is causal but delays the output, and these pipelines were designed after seeing dev results, so the numbers are exploratory until frozen and run once on held-out data.

## Numbers (macro over 17 dev participants)

| variant | MAE° | MCP2 MAE° | MCP2 R² | PIP2 MAE° | PIP2 R² |
|---|---|---|---|---|---|
| GRU 7ch seed 0 (saved) | 15.49 | 13.98 | -0.014 | 16.42 | -0.037 |
| clean GRU 3ch seed ensemble (saved) | 15.60 | 14.18 | -0.040 | 16.04 | +0.030 |
| equal mean, 4 saved seeds (1×7ch + 3×3ch) | 15.23 | 13.84 | +0.017 | 15.88 | +0.049 |
| 0.5·GRU7 + 0.5·3ch-ensemble | 15.07 | 13.68 | +0.040 | 15.89 | +0.044 |
| ensemble weight, participant-nested selection | 15.07 | 13.68 | +0.040 | 15.89 | +0.044 |
| ens50 + causal EMA α=0.5 (~50 ms lag) | 14.83 | 13.52 | +0.064 | 15.72 | +0.065 |
| ens50 + causal EMA α=0.3 (~117 ms lag) | 14.63 | 13.39 | +0.083 | 15.59 | +0.082 |
| ens50 + causal EMA α=0.15 (~283 ms lag) | 14.43 | 13.26 | +0.104 | 15.47 | +0.099 |
| ens50 + EMA α, participant-nested selection | 14.43 | 13.26 | +0.104 | 15.47 | +0.099 |
| ens50 + EMA α≥0.3, participant-nested selection | 14.63 | 13.39 | +0.083 | 15.59 | +0.082 |
| ens50 + EMA α=0.3 on index joints only | 15.00 | 13.39 | +0.083 | 15.59 | +0.082 |
| GRU7 + affine calibration λ=0.5 (exploratory, layer B) | 15.45 | 13.89 | +0.020 | 16.30 | +0.012 |
| GRU7 + affine calibration λ=1.0 (exploratory, layer B) | 15.65 | 14.03 | +0.026 | 16.45 | +0.025 |
| ens50 + EMA α=0.3 + affine λ=0.5 (exploratory, layer B) | 14.70 | 13.51 | +0.072 | 15.68 | +0.079 |
| ridge 7ch v1 LOSO (layer C base) | 16.67 | 14.72 | -0.047 | 16.66 | +0.023 |
| ridge7 + EMA α=0.3 (fully nested) | 16.39 | 14.58 | -0.026 | 16.49 | +0.044 |
| ridge7 + affine λ=0.5, inner-fitted (fully nested) | 16.68 | 14.72 | -0.042 | 16.67 | +0.024 |
| ridge7 + nested-selected post-hoc (fully nested) | 16.07 | 14.54 | -0.016 | 16.33 | +0.056 |
| ridge7/3 ensemble + nested post-hoc (fully nested) | 16.08 | 14.51 | -0.014 | 16.28 | +0.061 |
| ridge v2-mean108 + nested α/post-hoc (fully nested) | 15.36 | 13.96 | +0.055 | 15.94 | +0.085 |

## How honest is each layer?

- **Fixed transforms (ensembles, smoothing).** Each participant's predictions are out-of-fold and the transform uses only their own past predictions, so a fixed pipeline is a valid LOSO estimate. But the weight/α values were chosen after looking at dev, so treat them as exploratory. Participant-nested selection sizes that effect: the ensemble weight chosen on the other 16 participants was [0.5] in every outer fold, and EMA α was [0.15] in every outer fold, so within dev the gain is not a selection artifact. It is still dev-selected as a design.
- **Affine calibration on GRU preds (layer B)** is fitted on the other 16 participants' OOF predictions. That is participant-nested at the post-hoc layer but not fully nested: those base models were trained including the held participant. Slopes are <1 (predictions overshoot extremes relative to E[actual|pred]), so calibration shrinks toward the mean: R² improves, MAE gets worse at λ=1 and is roughly neutral at λ=0.5. It does not create index signal.
- **Fully nested ridge (layer C)** is the clean estimate: outer LOSO, inner LOSO generates the calibration/selection data, the outer participant is in no fit. Smoothing gains survive there too, on a weaker base (affine calibration alone does not help ridge MAE), which is the evidence that the post-hoc effect is real and not an artifact of reusing OOF predictions.

## Caveats that must travel with these numbers

- **Lag.** EMA α=0.15/0.3/0.5 adds ~283/117/50 ms mean lag on top of the 200 ms trailing window and 100 ms lag. The α=0.15 row is an offline number, not a real-time claim. Even α=0.5 (total effective delay well over 200 ms) buys most of the index R² fix.
- **Not a 3-sensor result.** ens50 mixes the 7-channel GRU with the clean 3-channel ensemble; the 7ch multi-seed predictions were not saved, so there is no pure 7ch seed ensemble to report.
- **Index is still the weakest finger.** Even smoothed, index R² (~+0.08–0.10) trails digits 3–5 MCP. A few participants have strongly negative index R² and dominate the macro mean; per-participant values are in the JSON.
- **Dev-selected design.** Freezing one pipeline (e.g. ens50 + EMA α=0.3) and evaluating it once on held-out participants is the only way to turn this into a claim. That evaluation was not run here.

Paired participant-bootstrap comparisons (vs GRU7 raw / ridge7 raw) are in the JSON under `paired_comparisons_participant_bootstrap`; e.g. ens50 + EMA α=0.3 vs GRU7 raw: MAE diff -0.86° (95% CI -0.94 to -0.77), better in 17/17 participants.
