# Dead-channel detection + imputation (dev only)

## Why

[`SESSION_ROBUSTNESS.md`](SESSION_ROBUSTNESS.md) found the decoder's one
catastrophic fragility: a single dead channel fed in raw (amplitude 0,
log₁₀ floor −5, ~8 SD below the training feature mean) costs +4 to
+61° primary MAE depending on channel and model, while imputing that
channel's features caps the cost below ~+2°. That made dead-channel
handling a deployment requirement. This document describes the
implemented handling and measures the shipped imputation under the
same protocol. Script: `scripts/dead_channel_robustness.py`; full
numbers incl. per-participant values and bootstrap CIs:
`results/dead_channel_robustness.json`.

## What is implemented

`src/dead_channel.py`:

- **Detection**, per channel per window (`detect_dead_windows`,
  vectorised), per segment (`detect_dead_segment`), and per recording
  (`detect_dead_recording`: dead fraction over non-overlapping windows
  + persistent mask, so a channel dying mid-recording is visible). A
  channel is flagged if any arm fires, with a reason bitmask
  (nonfinite / flat / near_zero / saturated):
  - any NaN/Inf sample in the window;
  - flat: within-window SD ≤ 1e-5 (catches a pinned channel, including
    a non-zero offset or an ADC rail);
  - near-zero: RMS ≤ 2e-4, or RMS ≤ 0.02 × median RMS across channels
    in that window and ≤ 1e-3 (the ceiling stops the relative arm
    flagging a merely-quiet channel when neighbours are huge; all
    channels equally quiet at rest does not flag);
  - saturated: ≥ 2% of samples with |x| ≥ 1.0 (configurable;
    `saturation_abs=None` disables it).
- **Imputation** (`impute_dead_features`): per window and per feature
  block (RMS/MAV/WL separately), a dead channel gets the median of the
  live channels' **amplitudes**, converted back to log₁₀(x + 1e-5).
  Amplitude domain, not log domain (a median of log features is biased
  low). Live channels are never modified; no-dead windows are
  bit-identical; all-channels-dead windows get the log floor and an
  all-True mask (nothing to impute from — drop them).

Threshold provenance: in the cached dev features (85,465 windows) the
quietest clean channel-window RMS is ~9e-4 and the smallest
channel/median RMS ratio is ~0.07, so the defaults sit well inside the
clean margin. They are still heuristics in device units, **not**
measured from real dead-electrode data (none exists in this dataset):
recalibrate `saturation_abs` to the actual ADC rail and re-check the
absolute thresholds on different hardware/gain. Nothing is fitted, so
there is no train/test leakage surface.

Integration (`src/features.py`): `window_features(...,
dead_channel=True, sensor_channels=[2, 3, 6])` returns
`(feats, valid, dead_mask)`; with `sensor_channels` given, detection
(including its cross-channel relative arm) and imputation see only
those sensors, so a 3-sensor deployment never reads the other four
channels. It sanitises
nonfinite raw samples before the cumulative sums (one NaN would
otherwise poison every later window), imputes flagged channels, and
marks all-dead windows invalid. `build_dataset(...,
dead_channel=True)` additionally returns the aligned `dead_mask`.
**Default is off, and with the flag on but no dead channel the
features/valid are bit-identical to the original path** (unit-tested,
`tests/test_dead_channel.py`). Existing callers and frozen results are
unaffected unless they opt in.

Intermittent dropouts (round 11): whole-window statistics cannot see
a 50–150 ms dropout inside a 200 ms window, so `dead_sample_mask`
also masks dead **samples** — any nonfinite sample, any
constant-value run of ≥25 ms (pinned zero/offset/rail; the longest
clean constant run in dev recordings is ~20 ms, because raw sEMG is
quantised and exact-zero runs up to ~16 ms occur naturally), and any
25 ms block flagged flat / near-zero / majority-saturated (block
saturation requires a majority at the rail: at 25 ms the
whole-window 2% arm is a single sample, and single spikes are live
EMG). With `dead_partial=True` (default when `dead_channel=True`) a
partially-dead channel's features are computed over its live samples
only (RMS/MAV over live samples, WL over live adjacent pairs), and
imputation is reserved for windows >75% dead (<50 ms live), which
includes every whole-session failure mode. `dead_mask` then flags
imputed channels; `partial_dead_mask` / `dead_fraction` (via
`return_partial=True` or `build_dataset`) report any dead sample.
`dead_partial=False` reproduces the round-9/10 whole-window
behaviour exactly, and channels with no dead sample in a window keep
bit-identical features either way.

## Robustness rerun protocol

Cached dev features only (`data/v1_dev_ridge_features.npz`); test
participants asserted absent, never loaded. LOSO ridge (α=100,
train-only standardisation), clean training folds, held participant
perturbed for their whole session: exactly one channel killed at
feature level (amplitude → 0, exact for a raw channel at 0), with vs
without the shipped median-of-live imputation. Every channel 0–6 ×
both models (ridge7; ridge3 = frozen best-3 spots [2, 3, 6]).
Participant-macro primary MAE over 17; per-participant values and
paired bootstrap 95% CIs in the JSON. Clean anchors reproduce the
published dev numbers (16.67° / 16.86°, asserted in the script).

**Detection is not exercised by this rerun** — the cache has no raw
signal, so the mask is the known simulated one. Automatic detection
is validated separately, end to end on raw recordings, in the next
section.

## Results (LOSO, participant-macro primary MAE°; delta vs clean)

Clean: ridge7 **16.67°**, ridge3 **16.86°**.

### ridge7, one dead channel

| dead ch (spot) | no imputation | imputed |
|---|---|---|
| 0 (wrist flex ulnar) | 35.13 (+18.47) | 17.08 (+0.42) |
| 1 (wrist flex radial) | 20.83 (+4.16) | 16.72 (+0.05) |
| 2 (digit flexion) | 33.99 (+17.32) | 17.10 (+0.43) |
| 3 (thumb ext/abd) | 27.77 (+11.10) | 17.10 (+0.43) |
| 4 (finger extension) | 25.12 (+8.45) | 16.65 (−0.02) |
| 5 (wrist ext ulnar) | 20.95 (+4.28) | 16.78 (+0.11) |
| 6 (wrist ext radial) | 65.12 (+48.45) | 17.13 (+0.47) |
| **mean over channels** | **32.70 (+16.03)** | **16.94 (+0.27)** |

### ridge3 (channels [2, 3, 6]), one dead channel

Dead channels outside [2, 3, 6] are exact no-ops for this model
(16.86°, delta 0) and are reported as such in the JSON; the honest
aggregate is over model-used channels only. Imputation is scoped to
the sensor set: a dead ridge3 channel is imputed from the other two
sensors only. **Correction (round 10):** the first run of this table
imputed ridge3 from the median of all six live channels of the
7-channel recording -- sensors a 3-sensor deployment does not have.
Those ridge3 imputed numbers (17.17/17.42/17.38°, mean 17.32°) are
withdrawn; the table above is the sensor-only rerun. The leak was
worth ~0.08° on the mean and up to 0.26° on channel 6.

| dead ch (spot) | no imputation | imputed |
|---|---|---|
| 2 (digit flexion) | 24.71 (+7.85) | 17.20 (+0.34) |
| 3 (thumb ext/abd) | 37.22 (+20.36) | 17.38 (+0.52) |
| 6 (wrist ext radial) | 77.45 (+60.59) | 17.64 (+0.78) |
| **mean over used channels** | **46.46 (+29.60)** | **17.40 (+0.55)** |

## Reading

- Imputation turns a catastrophic failure into a small information
  loss: worst single channel +0.47° (ridge7) / +0.78° (ridge3),
  channel-averaged +0.27° / +0.55°, vs +16.03° / +29.60° raw. The
  residual is real: median-of-live tracks overall effort but cannot
  recover the dead spot's muscle-specific signal. (Channel 4 imputed
  lands −0.02° vs clean — noise-level, not a benefit claim.)
- Median-of-live beats the training-mean imputation measured in
  `SESSION_ROBUSTNESS.md` under the same protocol/cache (ridge7
  +0.01…+1.59° → −0.02…+0.47°; ridge3 +0.35/+0.73/+2.06° →
  +0.34/+0.52/+0.78°), because it is contemporaneous: it follows the
  participant's current effort instead of a population constant. It
  needs no training statistics, so it also works for a frozen model
  on a new participant with no calibration.
- ridge3 remains the more fragile model per used channel (each of its
  3 channels is more load-bearing), even after imputation.

## Automatic detection validation (round 10, dev only)

Script: `scripts/dead_detection_validation.py`; full numbers:
`results/dead_detection_validation.json`. Whole-session failure
injected into one **raw** channel of real dev recordings (zero /
flat offset 0.02 / NaN / saturated at rail 1.0; every channel x
mode), features built with `dead_channel=True` and
`sensor_channels` scoped to the model (ridge3's detector never sees
the four non-sensor channels), LOSO ridge trained on cached clean
features with window alignment asserted. Arms: raw (no handling),
**auto** (shipped detector's mask), known (oracle mask, same
sensor-scoped imputation).

| model | clean MAE° | clean FP rate | TPR (all 4 modes) | auto, mean over used ch | known-mask | raw |
|---|---|---|---|---|---|---|
| ridge7 | 16.668 | 0.065% of channel-windows | 1.000 | 16.94 (+0.27) | 16.94 (+0.27) | +16.03 (zero) to +90.00 (saturated) |
| ridge3 | 16.858 | 0.016% | 1.000 | 17.41 (+0.55) | 17.40 (+0.55) | +29.60 (zero) to +134.54 (saturated) |

Reading: automatic detection costs ~0.001° against the oracle mask
in every mode — the known-mask numbers above are not an oracle
artifact. False positives on clean recordings are rare and nearly
free (clean MAE with handling on: 16.668/16.858 vs 16.667/16.857
anchors). Honest limits: failures are simulated on clean recorded
signal, so this validates the detector against the failure modes it
was designed for, not field failures (drift, crackle, mains hum are
not in this dataset); thresholds were chosen against dev clean
margins, so the clean FP rate is in-sample for the thresholds.

## Intermittent dropout validation (round 11, dev only)

Script: `scripts/intermittent_dropout_validation.py`; full numbers:
`results/intermittent_dropout_validation.json`. Periodic bursts
(50/100/150 ms, period 1000 ms, odd deterministic phase) injected
into one raw channel ([2, 3, 6] only; ridge7 aggregates are over
these three channels, not all seven), modes zero / flat offset /
NaN / saturated / attenuated (×0.01 gain, no exact signature).
Arms: raw (no handling), legacy (whole-window, `dead_partial=False`),
new (sample mask + live-sample features). LOSO ridge as above,
participant-macro primary MAE, delta vs clean-with-new-handling
(ridge7 16.668°, ridge3 16.857°; round-12 gain-drop arm: clean
partial false-positive rate 2.6% / 4.3% of channel-windows
containing a masked 5 ms block, clean sample false-positive rate
0.11% / 0.24% on channel 2, clean MAE cost ≤0.001°).

| mode, 150 ms bursts | ridge7 raw | legacy | new | ridge3 raw | legacy | new |
|---|---|---|---|---|---|---|
| zero | +0.253 | +0.255 | **+0.018** | +0.385 | +0.386 | **+0.019** |
| flat offset | +1.380 | +1.381 | **+0.016** | +1.533 | +1.534 | **+0.017** |
| NaN | +25.621 | +0.153 | **+0.018** | +29.599 | +0.191 | **+0.020** |
| saturated | +8.369 | +0.173 | **+0.032** | +9.108 | +0.218 | **+0.037** |
| attenuated ×0.01 | +0.240 | +0.241 | **+0.018** | +0.364 | +0.364 | **+0.018** |

50/100 ms bursts scale down roughly with duty cycle (full table in
the JSON; worst new-handling delta at 50 ms is +0.016°). Reading:

- The legacy whole-window detector is blind to zero / flat-offset /
  attenuated bursts (window recall ≈ 0, MAE identical to raw) and
  over-reacts to NaN / saturated bursts by imputing the whole
  channel for every affected window. The new sample mask flags
  100% of burst-affected windows for pinned modes (attenuated:
  97–98% with the round-12 causal gain-drop arm, was 68–87%). Live-sample features beat
  both legacy behaviours: residual cost ≤ +0.02° for pinned modes
  even at 15% duty cycle. On burst-affected windows only, 150 ms
  flat-offset bursts cost 20.67° / 21.31° raw vs 16.76° / 16.97°
  handled (ridge7 / ridge3).
- Sample-level detection (channel 2): recall ≥ 0.999 for pinned
  modes and 1.000 for NaN at all durations; precision ≥ 0.994
  except saturated (0.90–0.96), where majority-saturated blocks
  straddling burst edges also mask up to ~12 live samples per edge —
  discarding live samples, not corrupting features.
- Attenuated bursts: round-11 sample recall was only
  0.50 / 0.71 / 0.77 at 50/100/150 ms. Round 12 adds a causal,
  sensor-scoped gain-drop arm (5 ms blocks, ratio to other sensors
  vs own preceding 500 ms baseline, near-rail neighbours excluded
  from the reference): sample recall 0.92–0.97, window recall
  0.97–0.98, residual ≤ +0.018° at all durations/models, at the
  clean FP cost stated above. Limits: no detection in first
  125 ms, sustained attenuation self-releases into the baseline,
  common-mode attenuation of all sensors is invisible, and a
  muscle switching off looks the same within the FP budget.

## Caveats

- Simulated, one channel, clean training, no recalibration.
  Whole-session (feature-level) and intermittent periodic bursts
  (raw-level) are measured; multiple simultaneous dead channels,
  aperiodic/longer dropouts, and dead-during-training are not.
- Detection thresholds are heuristics in device units, validated
  end to end only against simulated failures on recorded signal,
  never on a real dead electrode; the saturation arm's default rail
  (1.0) is a guess to recalibrate per device.
- Dev-only and exploratory; no held-out test claim. The flag defaults
  off, so no published number changes; enabling it in a frozen
  pipeline is a protocol change that should be recorded as such.
