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
`results/session_robustness.json`. The combination space
(fractional shift × gain, rotation × gain, single-electrode
displacement, Monte-Carlo reattachment draws, 3ch−7ch gap) is in
`scripts/reattachment_proxy.py` /
`results/reattachment_proxy.json`, documented in the v2 section
below under the same honesty boundary.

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

## Reattachment proxy v2: shift/rotation × gain combinations

Added 2026-12-22 (`scripts/reattachment_proxy.py`,
`results/reattachment_proxy.json`; LOSO ridge only, same protocol
and clean anchors — clean, gain-only and rotation-only conditions
reproduce the v1 numbers exactly, abs. diff 0.000°). The v1 proxy
sampled misplacement only at its endpoints (perfect, swapped,
rotated a whole spot, permuted) and combined gain only with noise.
v2 fills the space between: **fractional displacement** — each
channel's amplitude features convex-mixed toward an index-neighbour
channel, A′_c = (1−w)A_c + wA_{c+toward} — alone and factorially
combined with per-channel gain (gain applied after mixing, as
contact gain of the reattached electrode; gain draws paired with
v1), **single-electrode displacement** (one channel replaced by a
copy of its neighbour: that spot unrecorded, neighbour duplicated),
**Monte-Carlo reattachment draws** (direction, w and gains drawn
per participant-session), and the **ridge3−ridge7 gap D** against
the preregistration H1 margin (+0.50°).

Extra caveats specific to v2: channel-index adjacency is **not**
anatomical adjacency (the 7 spots are skin zones; index order is
not a circumferential order), so "toward c+1" is an abstract
spatial-mixing direction, not a physical displacement toward a
named muscle, and direction asymmetries below say which zones
substitute for which, not that one physical direction is safer.
Convex mixing of RMS/MAV/WL is an approximation of a displaced
electrode's summary statistics. Non-cyclic edge sensitivity
(edge channel left pure instead of wrapping) changes deltas by
≤ 0.21°, so the wrap is not driving the results.

### Fractional shift, and shift × gain (delta° vs clean, LOSO)

| condition | ridge7 delta° | ridge3 delta° |
|---|---|---|
| w=0.1, either direction | +0.03 to +0.06 | +0.02 |
| w=0.25, either direction | +0.21 to +0.28 | +0.19 to +0.29 |
| w=0.5, either direction | +0.69 to +0.77 | +0.64 to +1.02 |
| w=0.25 + gain G=2 | +0.73 to +0.80 | +0.65 to +0.71 |
| w=0.5 + gain G=2 | +1.18 to +1.26 | +1.06 to +1.37 |
| full rotation + gain G=2 | +2.70 to +2.90 | +2.35 to +3.64 |

Partial displacement degrades gracefully and roughly linearly in
w up to 0.5, then steepens toward full rotation (+1.97 to +3.40°
at w=1). Combinations are consistently **sub-additive**: the
interaction term (delta_combo − delta_shift − delta_gain, paired
per participant) is negative in all 24 shift/rotation × gain
combinations (−0.01 to −0.13° ridge7, −0.02 to −0.26° ridge3;
19/24 bootstrap CIs exclude 0) — once placement is off, extra
contact-gain error adds less than it would alone. Summing v1's
single-perturbation deltas would overstate combined degradation.

### Monte-Carlo reattachment draws (20 seeds, delta° [95% CI])

| draw | ridge7 | ridge3 |
|---|---|---|
| mild: w~U[0,0.25], G=1.5 | +0.28 [+0.20, +0.35] | +0.23 [+0.17, +0.28] |
| moderate: w~U[0,0.5], G=2 | +0.84 [+0.70, +0.96] | +0.75 [+0.65, +0.83] |
| moderate + per-electrode w jitter | +0.89 [+0.75, +1.00] | +0.79 [+0.70, +0.87] |
| severe: w~U[0,1], G=2 | +1.42 [+1.27, +1.57] | +1.39 [+1.25, +1.53] |

Direction-averaged, ridge3 loses slightly *less* than ridge7
under random reattachment draws at every severity — the opposite
of its worst-case direction below.

### Single-electrode displacement

Mean delta across the 7 displaced channels: ridge7 +0.46°/+0.47°
(toward +1/−1), ridge3 +0.27°/+0.44° — but ridge3's mean is
flattered by construction: displacing a non-sensor channel costs
it exactly 0 because that channel is never read, which is
sensor-set logic, not robustness. On its own sensor channels
ridge3 costs +0.41 to +1.81°. Worst single electrode for both
models is spot 7 (ch6) displaced toward spot 6: ridge7 +1.62°,
ridge3 +1.81° — one badly placed load-bearing electrode costs
more than the moderate Monte-Carlo draw for the whole set.
Compare v1: displacement (neighbour duplicated) is far cheaper
than the same channel dead-and-fed-raw (+4 to +61°) and in the
same range as swap, because the model still receives a plausible
forearm signal, just from the wrong zone.

### The 3ch−7ch gap D vs the H1 margin

Clean dev D = +0.19°. Under direction-averaged Monte-Carlo draws
D *narrows* (mild +0.13°, moderate +0.10°, severe +0.16°; 1/17
participants above +0.50° in each) and under gain alone
(G=2: +0.14°). But D is direction-sensitive: fractional shift
w=0.5 toward c−1 (sensor channels 2/3/6 receiving zones 1/2/5)
gives D = +0.52° [+0.39, +0.64], 9/17 above the margin, and full
rotation toward c−1 gives D = +1.10° [+0.96, +1.23], 17/17 above
— while rotation toward c+1 gives D = −0.09°. Read honestly:
whether simulated reattachment threatens the +0.50° margin
depends entirely on which zones end up substituting for the three
sensor spots, which this index-based proxy cannot map to a
physical re-donning direction. It is a dev sensitivity diagnostic
for the fresh-participant study design (placement of spots 3/4/7
deserves the tightest landmarking), **not** a prediction of the
H1 outcome.

## Verdict

Under simulated re-donning, this decoder degrades gracefully to gain
and misplacement (≤~0.5° at 0.5–2× per-channel gain, ~1–3° for
swap/rotation) and catastrophically to a dead channel fed in raw
(+4 to +61°), which training-mean imputation mostly fixes. The v2
combinations add: partial displacement is near-linear in mixing
weight, shift × gain is sub-additive (never worse than the sum of
its parts), direction-averaged Monte-Carlo reattachment costs
+0.23 to +1.42° and slightly favours ridge3, but one displaced
spot-7 electrode (+1.62°/+1.81°) or an unlucky substitution
direction for the three sensor spots (gap D up to +1.10°) can
dominate everything else. That is a
statement about this model's sensitivity to chosen perturbations on
dev data — **not** evidence about real session-to-session performance,
which this single-session dataset cannot support either way. The
actionable outputs are engineering requirements (dead-channel
detection/imputation; consider per-session feature re-standardisation
from a calibration segment), each needing real re-donning data to
validate.
