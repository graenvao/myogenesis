# Session / electrode-reattachment robustness (simulated proxy, dev only)

## The honest boundary first

KIN-MUS UJI has **one session per participant** ([`DATASET_CARD.md`](DATASET_CARD.md):
"one lab, one session … electrode re-donning untested"). True
session-to-session or re-donning generalisation is therefore **not
measurable from this dataset, and nothing here measures it**. What this
analysis does is the strongest supported proxy: synthetic perturbations
that mimic some physical consequences of taking forearm electrodes off
and putting them back on — per-channel gain change (placement/contact),
an additive noise floor, a dead channel, adjacent channels swapped or
the whole set rotated one spot — applied to a held-out participant's
features with **no recalibration** (except two labelled transductive
mitigation conditions). The perturbation magnitudes are chosen, not
measured from re-donning data, so the curves show *sensitivity*, not
expected real-world degradation. Real re-donning also changes which
muscles each spot sees (spatial mixing), skin-impedance spectra, and
fatigue state; none of that is in the data.

Script: `scripts/session_robustness.py`; full numbers:
`results/session_robustness.json`.

## Protocol

- **Primary lane (unbiased):** leave-one-participant-out ridge, identical
  architecture to the frozen v1 model (α=100, log₁₀ RMS/MAV/WL features,
  train-only standardisation; 7ch and best-3ch spots 3+4+7). The held
  participant is perturbed, the other 16 train clean: "new participant +
  simulated re-donning, no recalibration". Clean anchors reproduce the
  published dev numbers (ridge7 16.67°, ridge3 16.86°).
- **Frozen lane (labelled in-sample):** the shipped
  `models/frozen_ridge{7,3}.npz` weights are mechanically compatible with
  the cached dev features (21/9 inputs, 18 outputs, primary joints are
  the cached 8), but they were **trained on all 17 dev participants**, so
  their clean dev MAE (16.29° / 16.65°) is in-sample and optimistic. They
  are reported in the JSON for the degradation pattern only (it closely
  matches LOSO: e.g. gain G=2 delta +0.57° frozen vs +0.55° LOSO) and are
  never a generalisation estimate.
- One perturbation draw per participant per seed, applied to all of that
  participant's windows (a re-donning is a session-level event). Random
  conditions: 20 seeds. Participant is the statistical unit: macro MAE
  over 17, paired participant-bootstrap 95% CIs for delta vs clean
  (seeds averaged within participant first).
- Gain / dropout / swap / shift are **exact** at feature level (a raw
  gain g scales RMS/MAV/WL by exactly g). Additive noise is simulated two
  ways, both approximations because summary features don't determine the
  exact raw-noise response: iid Gaussian noise on log₁₀ features
  (likely *overstates* jitter — a 200 ms window averages raw noise), and
  a deterministic noise-floor inflation of each summary statistic
  (quadrature forms, σ = k × participant median RMS per channel).
- Dev only; test participants were never loaded. No test claim.

## Results (LOSO, participant-macro primary MAE; delta vs clean)

Clean: ridge7 **16.67°**, ridge3 **16.86°**.

### Per-channel gain (log-uniform in [1/G, G], 20 seeds)

| G | ridge7 MAE° | delta° [95% CI] | ridge3 MAE° | delta° [95% CI] |
|---|---|---|---|---|
| 1.25 | 16.72 | +0.06 [+0.04, +0.08] | 16.91 | +0.05 [+0.03, +0.07] |
| 1.5 | 16.85 | +0.19 [+0.15, +0.23] | 17.03 | +0.17 [+0.13, +0.21] |
| 2.0 | 17.22 | +0.55 [+0.46, +0.65] | 17.36 | +0.50 [+0.41, +0.59] |
| 3.0 | 18.04 | +1.37 [+1.19, +1.57] | 18.09 | +1.24 [+1.04, +1.44] |

Gain sensitivity is mild and graceful: even independent per-channel
gains anywhere in 0.5–2× cost only ~0.5°. A *global* gain (all channels
×0.5 or ×2) costs just +0.14°/+0.11° (ridge7; CIs include ~0 at ×2) —
the log features turn gain into an additive shift the ridge partly
absorbs. Seed SD of the macro at G=2 is 0.15°.

### Additive noise

| condition | ridge7 delta° [95% CI] | ridge3 delta° |
|---|---|---|
| log-noise σ=0.05 dex | +0.53 [+0.51, +0.56] | +0.46 |
| log-noise σ=0.10 dex | +2.07 [+1.98, +2.15] | +1.78 |
| log-noise σ=0.20 dex | +7.36 [+7.13, +7.57] | +6.43 |
| noise floor k=0.25 | +0.07 [−0.11, +0.22] | +0.18 |
| noise floor k=0.5 | +0.51 [+0.25, +0.73] | +0.62 |
| noise floor k=1.0 | +1.23 [+0.90, +1.53] | +1.26 |
| noise floor k=2.0 | +1.90 [+1.51, +2.27] | +1.87 |

The two noise simulations bracket very different severities — that gap
is itself the finding: iid feature noise is far more damaging than a
physically-averaged noise floor, and which one resembles a real
re-donning is unknown without re-donning data. Do not quote either as
"the" noise robustness.

### Dead channel, swap, rotation (deterministic)

| condition | ridge7 delta° | ridge3 delta° |
|---|---|---|
| one channel dead → amplitude 0 | **+4.2 to +48.4** (worst: ch6/spot7) | +7.8 / +20.4 / **+60.6** (its 3 channels) |
| one channel dead → training-mean imputation | +0.01 to +1.59 | +0.35 / +0.73 / +2.06 |
| adjacent pair swapped | +0.29 to +1.39 | 0.00 to +1.81 |
| all channels rotated ±1 spot | +2.48 / +2.25 | +3.40 / +1.97 |
| random permutation (20 seeds) | +2.85 [+2.52, +3.18] | +2.59 |

The dead-channel row is the fragility that matters. A channel at zero
amplitude sits at log₁₀(10⁻⁵) = −5, roughly 8 SD below the training
feature mean, so the linear model extrapolates wildly (ridge7 MAE
65.1° with spot 7 dead; ridge3 77.5° — fewer channels, each more
load-bearing). This is a *missing-input-handling* failure, not a signal
failure: replacing the dead channel's features with the training mean
caps the cost at +1.59° (ridge7) / +2.06° (ridge3), and most channels
cost <0.7°. Any deployment of this decoder needs dead-channel detection
+ imputation; without it, one bad electrode destroys the output.
Swaps/rotation (misplacement proxies) cost ~0.3–3.4° — worse than gain,
better than dropout, and ridge3 is not systematically safer than ridge7
(it wins on gain/noise, loses on rotation and dropout).

### Combined and mitigation

| condition | ridge7 delta° [95% CI] | ridge3 delta° |
|---|---|---|
| mild: gain G=1.5 + log-noise 0.05 | +0.72 [+0.67, +0.77] | +0.63 |
| severe: gain G=2 + log-noise 0.1 + 1 random dead channel | +16.84 [+15.27, +18.33] | +12.90 |
| gain G=2 + transductive shift correction | −0.08 [−0.20, +0.02] | −0.07 |
| gain G=2 + transductive full re-standardisation | −0.14 [−0.29, −0.01] | −0.15 |

The severe combination is dominated by the dead channel (seed SD 3.5°
because *which* channel dies matters more than everything else).
Transductive re-standardisation — replacing the training mean (or
mean+SD) with the held participant's own perturbed-session statistics —
fully cancels per-channel gain (in log space gain *is* a per-channel
shift; seed SD ≈ 0.0002° confirms the cancellation is exact) and even
lands slightly *below* clean MAE, i.e. it is also unsupervised
participant adaptation. But it uses the whole session including future
activities: an upper-bound diagnostic for session calibration, not a
causal/deployable procedure, and it would need a labelled-free
calibration segment design before any real claim.

## Verdict

Under simulated re-donning, this decoder degrades gracefully to gain
and misplacement (≤~0.5° at 0.5–2× per-channel gain, ~1–3° for
swap/rotation) and catastrophically to a dead channel fed in raw
(+4 to +61°), which training-mean imputation mostly fixes. That is a
statement about this model's sensitivity to chosen perturbations on
dev data — **not** evidence about real session-to-session performance,
which this single-session dataset cannot support either way. The
actionable outputs are engineering requirements (dead-channel
detection/imputation; consider per-session feature re-standardisation
from a calibration segment), each needing real re-donning data to
validate.
