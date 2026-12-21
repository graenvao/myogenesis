# Error analysis

Where the decoder works, where it does not, and what the failures mean.
Headline numbers are taken from the existing result files
(`results/test_results.json`, `results/dev_results.json`,
`results/v2_7ch_multiseed_results.json`,
`results/v2_3ch_clean_results.json`). The index-joint section below adds
development-only analyses from cached out-of-fold predictions and cached
ridge features (no retraining, no GPU); the held-out test participants
were not loaded for those analyses and no test claim is made from them.
Primary metric: MAE (deg) over 8 non-thumb MCP/PIP flexion angles,
macro-averaged over participants.

## The headline, honestly

Cross-participant ridge decoding beats a median pose by only ~1.2°
(7 ch) / ~0.9° (3 ch) on the 5 held-out participants (17.08° / 17.34° vs
18.24°), and by ~1.8° / ~1.6° in development LOSO (16.67° / 16.86° vs
18.48°). The GRU improves development LOSO to 15.50 ± 0.07° (7 ch, 3 seeds)
and 15.72 ± 0.05° (clean 3 ch, 3 seeds) — better in 17/17 participants
against the matching ridge — but has no test result. Meanwhile the
persistence oracle (predicting the angle from 200 ms ago, unavailable to
a real decoder) sits at 4.01° test / 4.08° dev: hand pose is smooth, EMG
decoding here captures only a fraction of that structure, and the gap
between 17° and 4° is the honest scale of what is *not* being decoded.

## Per-participant (held-out test, v1 ridge)

| Participant | Median | 7 ch | 3 ch | 3 − 7 | All-18, 7 ch | All-18, 3 ch |
|---|---|---|---|---|---|---|
| S5 | 14.97 | 14.04 | 14.25 | +0.21 | 11.92 | 12.07 |
| S14 | 18.85 | 17.23 | 17.58 | +0.35 | 15.08 | 15.52 |
| S15 | 18.40 | 17.85 | 17.85 | −0.00 | 13.76 | 13.71 |
| S18 | 18.80 | 18.79 | 18.90 | +0.11 | 13.86 | 13.99 |
| S20 | 20.16 | 17.51 | 18.13 | +0.62 | 14.39 | 14.86 |

Failure mode 1 — **the decoder can fail to beat doing nothing.** For S18
the 7-channel model only ties the median pose (18.79 vs 18.80) and the
3-channel model is worse than it (18.90). S15 gains only ~0.55°. The
mean improvement is carried by S5, S14, and S20. Any deployment-flavoured
reading must start from "for some new people, this is no better than a
fixed pose," not from the average.

Failure mode 2 — **the 7→3 cost is small but consistent, not zero.**
+0.26° mean, non-negative in 4/5 (S15 is a −0.0002° tie), largest +0.62°
(S20). Development LOSO shows the same sign (+0.19°, 3 ch better for only
3/17), and the seed-matched clean GRU comparison agrees (+0.21°, 3 ch
better for 4/17). Three protocols, same direction: three channels lose a little.
None of this is evidence of equivalence, and with n = 5 no p < 0.05 is
attainable.

## Per-joint (held-out test, v1 ridge, macro over 5 participants)

\* = primary joint. R² is the mean of per-participant R²; negative values
are retained, not clipped.

| Joint | Median MAE | 7 ch MAE | 3 ch MAE | 7 ch RMSE | 3 ch RMSE | 7 ch R² | 3 ch R² |
|---|---|---|---|---|---|---|---|
| CMC1_col0_unverified | 3.92 | 3.51 | 3.59 | 4.34 | 4.42 | −0.065 | −0.133 |
| CMC1_col1_unverified | 15.26 | 16.36 | 16.54 | 19.70 | 19.82 | −1.325 | −1.315 |
| MCP1_F | 7.18 | 7.35 | 7.28 | 9.16 | 9.08 | −0.290 | −0.266 |
| IP1_F | 13.17 | 13.16 | 12.97 | 17.97 | 17.85 | −0.141 | −0.101 |
| MCP2-3_A | 6.20 | 6.14 | 6.09 | 8.11 | 8.10 | 0.010 | 0.011 |
| MCP2_F \* | 15.98 | 14.72 | 14.74 | 19.01 | 19.19 | −0.009 | −0.033 |
| PIP2_F \* | 18.01 | 17.89 | 18.16 | 22.31 | 22.72 | −0.135 | −0.177 |
| MCP3_F \* | 20.60 | 18.37 | 18.34 | 22.72 | 22.87 | 0.106 | 0.094 |
| PIP3_F \* | 14.41 | 14.41 | 14.86 | 17.85 | 18.17 | −0.067 | −0.108 |
| MCP3-4_A | 4.97 | 4.84 | 4.89 | 6.23 | 6.26 | −0.228 | −0.246 |
| MCP4_F \* | 20.80 | 18.31 | 18.39 | 22.10 | 22.29 | 0.146 | 0.135 |
| PIP4_F \* | 17.35 | 17.29 | 17.82 | 21.29 | 21.63 | −0.049 | −0.081 |
| CMC5_F | 17.21 | 16.71 | 17.15 | 18.48 | 18.82 | −5.399 | −5.299 |
| MCP4-5_A | 4.38 | 4.11 | 4.18 | 5.26 | 5.33 | 0.013 | −0.013 |
| MCP5_F \* | 22.31 | 19.78 | 20.05 | 23.84 | 24.16 | 0.136 | 0.114 |
| PIP5_F \* | 16.43 | 15.89 | 16.37 | 19.63 | 20.02 | −0.105 | −0.151 |
| WRIST_F | 24.97 | 23.66 | 25.24 | 29.05 | 30.20 | −0.403 | −0.545 |
| WRIST_D | 16.68 | 15.90 | 15.89 | 18.56 | 18.67 | −0.897 | −0.864 |

### Reading the negative R² values

Negative macro R² means that, for the average participant, the decoder's
predictions explain less variance than predicting that participant's own
mean angle — even when MAE beats the (different) median-pose baseline.
Both can be true: MAE rewards being near the typical pose; R² punishes
predicting movement that is not there, or with the wrong amplitude/phase,
for a specific person. This is the signature of a cross-participant model
that has learned the *average* EMG-to-pose mapping: directionally right
for the population, miscalibrated for individuals.

- **Only 3 of 18 joints have clearly positive test R² at 7 ch**
  (MCP3_F 0.106, MCP4_F 0.146, MCP5_F 0.136), plus two abduction columns
  at ~0.01. The real signal is MCP flexion of digits 3–5. PIP joints,
  index MCP, thumb, abductions, palmar arch, and wrist are at or below
  baseline in R² terms, several also in MAE (CMC1_col1_unverified
  16.36 vs median 15.26; MCP1_F 7.35 vs 7.18; PIP2_F 3 ch 18.16 vs
  18.01; WRIST_F 3 ch 25.24 vs 24.97).
- **CMC5_F R² ≈ −5.4 is not a decoder-specific catastrophe.** The median
  pose itself scores ≈ −5.1 on the same macro-R² definition: palmar-arch
  angle has low within-participant variance for some participants, so the
  R² denominator is tiny and any constant-offset prediction explodes
  negative. It does mean CMC5_F is not being decoded in any
  variance-explaining sense; it does not mean predictions are 5× worse
  than baseline in degrees (MAE 16.71 vs median 17.21). Quote MAE and R²
  together, never R² alone for low-variance joints.
- **Thumb labels are unverified.** `CMC1_col0/col1_unverified` are neutral
  labels because column order is inferred; column statistics suggest
  col0 is abduction-like and col1 flexion-like, the reverse of the
  original assignment. Whichever is which, one thumb CMC column is decoded
  worse than the median pose. No anatomical claim should be hung on these
  two rows until Table 2 of the descriptor is checked.
- **WRIST_F carries a known artefact.** Extreme extension values from
  glove cables, especially ADL 7/11. Development sensitivity: ridge-7
  WRIST_F MAE 30.71° on ADL 7/11 vs 25.54° on other ADLs. Wrist error is
  partly label noise, and because extrinsic finger muscles cross the
  wrist, some finger-decoding signal may be a wrist proxy — independent
  finger control is not established by this data.

## Development per-joint pattern (v2 GRU, LOSO, primary 8)

Per-joint values are means over the 3 seeds in
`results/v2_7ch_multiseed_results.json` and
`results/v2_3ch_clean_results.json` (not single-seed values).

| Joint | GRU 7 ch MAE | GRU 7 ch R² | Clean GRU 3 ch MAE | Clean GRU 3 ch R² |
|---|---|---|---|---|
| MCP2_F | 14.00 | −0.022 | 14.28 | −0.055 |
| PIP2_F | 16.45 | −0.039 | 16.13 | 0.019 |
| MCP3_F | 16.36 | 0.088 | 16.64 | 0.064 |
| PIP3_F | 13.46 | 0.124 | 13.41 | 0.135 |
| MCP4_F | 15.32 | 0.201 | 15.51 | 0.190 |
| PIP4_F | 15.55 | 0.184 | 16.07 | 0.152 |
| MCP5_F | 16.54 | 0.226 | 16.69 | 0.234 |
| PIP5_F | 16.34 | 0.157 | 17.03 | 0.120 |

The GRU improves MAE everywhere against ridge and lifts most primary
joints to positive R², but **index finger (MCP2_F/PIP2_F) R² remains
≈ 0 or negative** even for the GRU. That is consistent across ridge test,
ridge dev, and GRU dev: index flexion is the hardest primary joint to
decode cross-participant from these zones, while digits 3–5 MCP flexion
carries the signal. A demo or figure that shows a convincing index finger
is showing the model's weakest joint — check the per-joint error colouring
rather than the silhouette.

## Index joint, further dev-only attempts (MCP2_F / PIP2_F)

Round 3 (`docs/INDEX_JOINT.md`) already showed ensembling + causal EMA
smoothing lifts index macro R² from −0.014/−0.037 (GRU 7 ch seed 0) to
+0.083/+0.082 (ens50 + EMA α=0.3, MAE 13.39°/15.59°, macro 14.63°), at
the cost of ~117 ms added lag. The analyses below ask whether anything
else honest helps, using only cached dev LOSO predictions
(17 participants, 85,465 windows) and cached v1 ridge features.
Reproduction anchors matched the existing files exactly before any new
number was computed (GRU 7 ch seed 0 macro 15.485°, ens50 + EMA α=0.3
14.630°, ridge 7 ch 16.667°, LOSO median pose 18.475°).

**The macro R² hides a participant split.** For GRU 7 ch seed 0, median
per-participant R² is +0.069 (MCP2_F) / +0.045 (PIP2_F), but 4/17 and
7/17 participants are negative, worst −1.03 (S12, MCP2_F) and −0.67
(S6, PIP2_F). Smoothing does not remove this: ens50 + EMA α=0.3 still
has 4/17 and 5/17 negative (S12 MCP2_F −0.98). Negative macro R² is a
few-participant failure, not a uniform one — and it is not fixed for
those participants by post-hoc transforms tried so far.

**Per-activity: most index "gain" is between-activity pose, not
within-activity tracking.** Against a LOSO global median pose
(MCP2_F 15.52° / PIP2_F 17.83°), GRU 7 ch gains most exactly where the
activity's index pose is far from the global median (correlation across
26 ADLs between gain and |ADL median − global median|: r = 0.86 MCP2_F,
0.70 PIP2_F). Largest gains: ADL 26 (+8.89°/+10.61°; within-ADL index
SD only ~5°), ADL 22 (+7.94°/+13.25°), ADL 11 MCP2_F (+6.99°). Where
the index sits near the global median, the raw GRU is often *worse*
than the median pose (MCP2_F: ADL 6 −3.18°, ADL 3 −1.92°, ADL 7 −1.84°,
ADL 13 −1.14°, ADL 19 −1.11°; PIP2_F worst ADL 4 −2.40°, ADL 14
−1.65°, where PIP2_F MAE is 32.50°). An oracle diagnostic makes the
point sharply: a LOSO median pose *conditioned on the true activity
label* (median of the other 16 participants within the same ADL; the
label is not available to the decoder, so this is not a competitor)
scores macro 13.79°, MCP2_F 11.70° (R² +0.313), PIP2_F 14.27°
(R² +0.189) — better than ens50 + EMA α=0.3 (14.63°; 13.39°/+0.083;
15.59°/+0.082). The raw GRU beats that activity-known median in only
8/26 ADLs (MCP2_F) and 4/26 (PIP2_F); smoothed, 8/26 and 12/26. By
phase, raw GRU index error is worse than the global median while
reaching (MCP2_F 13.54° vs 12.29°; PIP2_F 16.72° vs 15.48°), better
during manipulation (15.19°/17.54° vs 16.44°/18.39°), and much better
while releasing (8.76°/11.34° vs 12.61°/16.51°). Reading: the decoder
largely recognises which activity-like pose the hand is in; fine
within-activity index tracking, especially at movement onset, is weak.
Single trial per ADL in fixed order means activity identity is also
confounded with time/fatigue, so even the between-activity part should
not be read as pure EMG pose decoding.

**Within-activity tracking, quantified (round 6).** Demeaning actual
and predicted angles by each participant × ADL recording's own mean
(441 recordings; R²_within = 0 is "predict this recording's own mean
pose") separates direction from amplitude. Index direction signal is
real but modest: demeaned correlation pooled/macro is +0.304/+0.301
(MCP2_F) and +0.353/+0.356 (PIP2_F) for GRU 7 ch seed 0, positive in
17/17 participants, similar for the clean 3 ch ensemble
(+0.307/+0.295; +0.388/+0.381) and lower for ridge7 LOSO
(+0.258/+0.267; +0.354/+0.359). But raw GRU7 jitter makes
R²_within negative (−0.146/−0.181 pooled/macro MCP2_F;
−0.026/−0.034 PIP2_F; 7/17 participants positive), while the smoother
3 ch ensemble (−0.017/−0.040; +0.096/+0.080) and ridge7
(+0.029/+0.003; +0.115/+0.104) do better at similar/lower correlation
— the gap is amplitude/jitter, not direction. Against the
activity-known LOSO median oracle above (13.79° macro; 11.70°/14.27°
index), every model loses at the index by +1.77° to +3.02° and beats
it in only 4–8 of 26 ADLs. Velocity tracking at the prediction stride
is essentially absent: 50 ms step correlation ≤ 0.015 at the index and
≤ 0.027 for any primary joint/model; 500 ms displacement correlation
is ~0.09 (GRU7 index). Demeaning uses the full recording mean (future
included), so this is a diagnostic, not a causal metric. Full
all-primary-joint table: `results/index_within_activity.json`,
`docs/INDEX_JOINT.md`.

**Timing: predictions lead the kinematics, but delay alone does not
fix the index.** Delaying cached predictions within each recording
(50 ms/window; delay is causal but adds latency) improves macro MAE up
to ~+6 windows (+300 ms) for raw GRU 7 ch (15.49° → 15.18°; participant-
nested delay selection chose +6 in 17/17 folds, same 15.18°) and ridge
7 ch (16.67° → 16.45° at +6), on a common window set as well as each
delay's own set; a persistence sanity check worsens monotonically with
delay, so the sign is not an artefact. But index gains are tiny
(GRU MCP2_F 13.98°/−0.014 → 13.99°/+0.000; PIP2_F 16.42°/−0.037 →
16.33°/−0.019 at +6): the delay gain is carried by digits 3–5. On top
of ens50 + EMA α=0.3, nested-selected delay (+4 windows in 16/17
folds) gives macro 14.52°, MCP2_F 13.44°/+0.089, PIP2_F 15.56°/+0.089
— R² slightly up, index MAE slightly worse than EMA alone, for another
200 ms of latency on top of the 200 ms window, 100 ms feature lag and
~117 ms EMA lag. That is an offline diagnostic (the frozen feature lag
grid stopped at its 100 ms boundary; a larger-lag retrain would need
nested dev selection), not a real-time improvement claim.

**Shrinkage to the mean: helps the raw GRU, redundant after
ensembling/smoothing.** For `pred' = μ + α(pred − μ)` with μ the other
16 participants' mean angle and α selected per joint on the other 16
participants' out-of-fold predictions (same not-fully-nested caveat as
affine calibration in `docs/INDEX_JOINT.md`): on raw GRU 7 ch,
MAE-selected α ≈ 0.76/0.75 (MCP2_F/PIP2_F; digits 3–5 α ≈ 0.85–0.91)
gives 13.86°/+0.030 and 16.31°/+0.017, macro 15.41° — comparable to
affine calibration, slightly better MAE. R²-selected α is smaller
(≈0.61/0.56) and trades MAE away (13.95°/+0.039; 16.39°/+0.034; macro
15.61°). On ens50, MAE-selected α ≈ 0.91/0.93 no longer helps the
index (13.68° → 13.72°; 15.89° → 15.94°), and on ens50 + EMA α=0.3 the
MAE-selected α is > 1 (expansion, ≈1.05) and still worsens index MAE
(13.39° → 13.45°; 15.59° → 15.62°) while macro MAE barely moves
(14.63° → 14.61°, carried by other joints). Jitter removal already did
the shrinkage job; stacking shrinkage on top is not supported.

**Channels: no spot carries the index, and no linear leftover was
found.** Ridge LOSO ablation from cached v1 features (frozen α=100;
all-7 reproduces 16.667°, spots 3+4+7 reproduce 16.857° ≈ the published
16.86°): dropping any single spot changes MCP2_F MAE by −0.08° to
+0.17° (worst drops: spot1 wrist-flex-ulnar and spot4 thumb-ext-abd,
both 14.72° → 14.89°) and PIP2_F by −0.06° to +0.27° (worst: spot7
wrist-ext-radial, 16.66° → 16.93°). Single-spot ridge is at or below
median-pose level for MCP2_F for every spot (best spot1, 15.00° vs
median 15.52°; spot3 "digit flexion" alone 15.48°, R² −0.114, despite
its name). Within-participant demeaned correlation of spot RMS with
MCP2_F angle is at most r = 0.157 (spot7) and ≈0.001 for spot3;
PIP2_F at most r = 0.262 (spot7). Correlation of spot RMS with the GRU
index residual is |r| ≤ 0.047 for every spot, i.e. no obvious linear
signal was left unused. Caveat: this ablates v1 ridge features, not the
GRU's covariance features; a GRU channel ablation needs retraining and
was not run.

**Net:** no new index signal was found. The honest dev picture is
unchanged in kind: ensembling + causal smoothing (and, for the raw
model, shrinkage) remove jitter/overshoot and lift index R² slightly
positive on average, a few participants remain strongly negative,
within-activity index tracking remains weaker than an activity-known
median pose, and every gain above is dev-selected until one frozen
pipeline is evaluated once on held-out participants.

## Other failure modes and traps already observed

- **Feature leakage masquerading as a result.** The withdrawn v2
  3-channel run (15.79°) looked like a *smaller* 7→3 cost (+0.30°) than
  the clean rerun's protocol would suggest, because 7-channel trace
  information leaked into "3-channel" features. Lesson encoded in tests:
  channel-reduction claims need bit-level independence checks
  (`tests/test_3ch_clean.py`), not just column subsetting.
- **Selection pressure.** Spots 3+4+7 are the best of 35 triplets on
  development data; their development number (16.86°) is optimistic
  relative to a pre-registered triplet. The frozen test number (17.34°)
  is the unbiased one, and all 35 development scores are published in
  `results/dev_results.json` so the spread is visible.
- **Demo ≠ typical.** The demo shows 6 median-error development trials;
  on those trials the GRU 7 ch trial MAE ranges 15.29–18.19° and is not
  always better than ridge. Median-error selection is stated on screen;
  best-trial selection would flatter every model.
- **Within-participant numbers would look much better and mean less.**
  A leaky random-window within-participant diagnostic during development
  gave ~15.0° vs median 17.7°; it is a signal-existence check only and is
  never quoted as performance. Window-level splits leak autocorrelated
  near-duplicates across train/test.
- **Amplitude/domain shift is untested.** One session, lab-placed
  electrodes, fixed task order, single trial per ADL. Re-donning, fatigue,
  sweat, new tasks, and new hardware would all be expected to worsen
  error; none is measured here.

## What would change these conclusions

- A larger held-out participant set (the test n = 5 caps every claim).
- Verified angle-column labels (descriptor Table 2) for thumb/abduction
  rows.
- More seeds for both GRU configurations (3 seeds each is a coarse
  seed-variance estimate), and a GRU double holdout (unseen participant ×
  unseen activity), which currently exists for ridge/median only.
- New-session / re-donning data, novel grasps, or per-user calibration —
  each a different, explicitly-labelled benchmark, not a silent upgrade
  of this one.
