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

## Within-activity tracking (round 6, dev LOSO only)

Does the decoder track index movement *inside* one activity, or mostly recognise the activity-like pose? Script: `scripts/index_within_activity.py`; full numbers for all 8 primary joints: `results/index_within_activity.json`. Actual and predicted angles are demeaned by each participant × ADL recording's own mean (441 recordings), so R²_within = 0 is exactly "predict this recording's own mean pose" and negative is worse than that constant. Correlation is amplitude-blind. Step r is the correlation of consecutive 50 ms differences within recordings. The activity-known median (other 16 participants' median in the same ADL; macro 13.79°, MCP2_F 11.70°, PIP2_F 14.27°) is an oracle diagnostic — the decoder never gets the true ADL label — not a competitor. Ridge7 here is recomputed LOSO from cached v1 features (anchored 16.67°); the `ridge7` array in `results/unseen_activity_preds.npz` is leave-activity-group-out, not LOSO, and was not used.

| model / joint | MAE° | vs oracle° | ADLs beating oracle | R²_within pooled | R²_within macro | corr pooled | corr macro | step r pooled | step r macro |
|---|---|---|---|---|---|---|---|---|---|
| GRU7 seed0 MCP2_F | 13.98 | +2.27 | 8/26 | -0.146 | -0.181 | +0.304 | +0.301 | +0.015 | +0.016 |
| GRU7 seed0 PIP2_F | 16.42 | +2.15 | 4/26 | -0.026 | -0.034 | +0.353 | +0.356 | +0.014 | +0.014 |
| GRU3 clean ens MCP2_F | 14.18 | +2.48 | 8/26 | -0.017 | -0.040 | +0.307 | +0.295 | +0.004 | +0.004 |
| GRU3 clean ens PIP2_F | 16.04 | +1.77 | 8/26 | +0.096 | +0.080 | +0.388 | +0.381 | +0.008 | +0.007 |
| ridge7 LOSO MCP2_F | 14.72 | +3.02 | 5/26 | +0.029 | +0.003 | +0.258 | +0.267 | -0.003 | -0.004 |
| ridge7 LOSO PIP2_F | 16.66 | +2.39 | 7/26 | +0.115 | +0.104 | +0.354 | +0.359 | -0.006 | -0.007 |

Reading: there is real within-activity direction signal — demeaned correlation is positive for all 17 participants at both index joints for every model — but it is modest (r ≈ 0.30/0.35–0.39), and for the raw GRU7 the amplitude/jitter error more than eats it (R²_within negative; only 7/17 participants positive). The smoother models score better on R²_within at similar or lower correlation (ridge step SD ratio 1.05/0.91 vs GRU7 2.37/2.11), so the R²_within gap is calibration/jitter, not direction. At the 50 ms step scale there is essentially no velocity tracking anywhere: step r ≤ 0.027 for every primary joint and model (index ≤ 0.015); even 500 ms displacement correlation is only ~0.09 at the index for GRU7 (full lag table in the JSON). Context: digits 3–5 PIP joints track best within activity (corr ~0.52–0.54, GRU3-ensemble R²_within macro +0.169 PIP3_F / +0.155 PIP4_F); index MCP is the weakest. Within-recording variation is 44% (MCP2_F) / 52% (PIP2_F) of within-participant variance, so this is not a small residual being measured.

Caveats: demeaning uses each recording's full mean (future included) — a diagnostic decomposition, not a causal or deployable metric, and not comparable to headline MAE. GRU7 is seed 0 only while GRU3 is a 3-seed ensemble, so part of its within-recording advantage is ensembling, not channel count. One trial per ADL in fixed order confounds activity with time/fatigue. No held-out test claim.

## Within-activity post-processing, second attempt (nested selection, dev LOSO only)

Can causal post-processing of the saved predictions recover within-activity index tracking, with the transform chosen without seeing the evaluated participant? Script: `scripts/index_within_activity_v2.py`; full numbers: `results/index_within_activity_v2.json`. Thirty causal candidates per base (identity; EMA α=0.1–0.7; shrinkage of fast deviations around a slow causal EMA level, amp 0.3–0.85 — an activity-mean-free amplitude rescaling; shrinkage toward other participants' mean angle; 1–3 window delays; combinations), index joints only, other joints untouched. Selection is nested participant CV: choose on the other 16 participants, evaluate the held one, rotate. For GRU bases this is nested at the post-hoc layer only (the other 16 base predictions come from models trained including the held participant, as in layer B above); ridge7 is also run fully nested (inner LOSO regenerated per outer fold) and gives the same answer. `results/unseen_activity_preds.npz` was inspected and not used: its ridge7 is leave-activity-group-out, a different split.

| base / pipeline (nested selection) | mean index R²_within | Δ vs raw [95% CI] | MCP2 R²w / corr | PIP2 R²w / corr | index MAE° (Δ) | overall MAE° (Δ) | selected |
|---|---|---|---|---|---|---|---|
| GRU7 seed0 raw | -0.108 | — | -0.181 / +0.301 | -0.034 / +0.356 | 15.20 | 15.49 | — |
| GRU7 nested, by R²_within | +0.148 | +0.256 [+0.200, +0.312] | +0.129 / +0.387 | +0.167 / +0.422 | 14.56 (-0.64) | 15.32 (-0.16) | slow-shrink s0.05 a0.3, 17/17 |
| GRU7 nested, by index MAE | +0.146 | +0.254 [+0.205, +0.305] | +0.125 / +0.395 | +0.167 / +0.430 | 14.48 (-0.72) | 15.30 (-0.18) | EMA α=0.1, 17/17 |
| GRU7 nested, lag ≤150 ms | +0.095 | +0.203 [+0.140, +0.267] | — | — | 15.26 (+0.07) | 15.50 (+0.02) | global-shrink a0.5, 17/17 |
| GRU7 nested, lag ≤300 ms | +0.120 | +0.228 [+0.187, +0.270] | — | — | 14.51 (-0.69) | 15.31 (-0.17) | EMA α=0.15, 17/17 |
| ens50 raw | +0.051 | — | +0.009 / +0.333 | +0.094 / +0.394 | 14.78 | 15.07 | — |
| ens50 nested, by R²_within | +0.189 | +0.138 [+0.111, +0.165] | +0.172 / +0.423 | +0.206 / +0.459 | 14.37 (-0.41) | 14.97 (-0.10) | EMA α=0.1, 17/17 |
| ens50 nested, lag ≤150 ms | +0.136 | +0.085 [+0.076, +0.095] | — | — | 14.49 (-0.29) | 15.00 (-0.07) | EMA α=0.3, 17/17 |
| ridge7 raw | +0.053 | — | +0.003 / +0.267 | +0.104 / +0.359 | 15.69 | 16.67 | — |
| ridge7 fully nested, by R²_within | +0.128 | +0.075 [+0.043, +0.116] | — | — | 15.45 (-0.24) | 16.61 (-0.06) | EMA α=0.1, 17/17 |

Reading: yes, within-activity R² is recoverable on dev, and nested selection does not shrink the gain (the same candidate wins in essentially every outer fold; best-fixed-on-all-dev equals the nested number). But the mechanism is almost entirely heavy smoothing, not new index signal: the winners sit at the heavy end of the grid (EMA α=0.1 is ~450 ms mean added lag; slow-shrink s0.05/a0.3 is ~665 ms), on top of the 200 ms window + 100 ms feature lag. Correlation rises too (GRU7 MCP2 0.30→0.39), because jitter was masking direction, and the optimal amplitude slope moves from 0.38/0.48 (raw, heavily over-dispersed within recording) toward ~0.8. Pure amplitude shrinkage without smoothing (global-shrink) buys R²_within but *costs* MAE, as the lag-≤150 ms GRU7 row shows; delay alone is nearly useless (+0.006–0.015 R²_within for 1–3 windows), and the non-causal advance diagnostic is worse than raw, so there is no timing-misalignment fix hiding here — predictions do not lead the actual angles. At a ≤300 ms added-lag budget most of the gain survives (EMA α=0.15); at ≤150 ms roughly half to two-thirds survives depending on base. Even after all this, index R²_within (~+0.13–0.21) only reaches the raw level of digits 3–5 PIP joints, and these are offline numbers at lags no real-time controller would accept. The grid and objectives were designed after seeing round-6 dev results, so this remains dev-adapted design; freezing one pipeline (e.g. ens50 + EMA α=0.15 on index joints) and evaluating once on held-out participants is the only route to a claim, and it was not run.
