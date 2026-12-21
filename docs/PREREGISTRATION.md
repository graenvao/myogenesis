# Preregistration: independent validation on fresh participants

**Status: DRAFT v1.0, written 2026-12-22. No fresh-participant data have
been collected, accessed, or simulated for this validation, and no
recruitment has started.** This file becomes a preregistration only when
(1) every bracketed placeholder below is filled in, (2) institutional
ethics approval is in place, and (3) the completed document is
timestamped in an external registry (e.g. OSF) or an equivalent
immutable, independently timestamped record **before the first fresh
participant is recorded**. A file sitting in this repository, uncommitted
or committed, is not by itself a preregistration.

Repository state at writing: commit
`9ee3a59d91f856ef0eee9f80205ee7bb6322444f`. Prior results cited below are
from [`BENCHMARK.md`](BENCHMARK.md) / `results/*.json`; claim rules in
[`HONESTY.md`](HONESTY.md) apply to every report of this study.

Repository state at the 2026-12-22 hash-correction amendment (Section 13):
commit `f28f9f622cfab8488415b14ed5f64227c0dfed92`, the commit that added
this document. The amendment corrects one stale hash in Section 3 and
changes no hypothesis, endpoint, margin, or procedure; the document is
still an unregistered draft and no fresh-participant data exist.

### Placeholder disposition (2026-12-22)

The original draft carried 9 bracketed placeholders. Each was
reviewed on 2026-12-22 and disposed of exactly one of three ways:
**filled** with a design default this protocol can honestly set
itself, **partially filled** with a default rule while the
device-/institution-specific fact stays bracketed, or left
**bracketed and tagged** because only Revo, a supervisor, the
ethics committee, or the actual hardware can supply it. No ethics
approval, device, recruitment population, compensation amount, or
funding statement has been invented. 7 bracketed placeholders
remain, so the protocol is still not registrable and
`scripts/package_preregistration.py --strict` must still refuse
to build a registration bundle.

| # | Item (section) | Disposition |
|---|---|---|
| 1 | Device-instructions exclusions (§5) | Partially filled: transcription rule set; actual items await the actual device |
| 2 | Recruitment population/source (§5) | REVO/SUPERVISOR-ONLY: no default assumed; the source chosen bounds every claim |
| 3 | Kinematics glove device (§6) | Partially filled: default device class + equivalence criteria set; actual unit awaited |
| 4 | Ethics committee name/approval number (§11) | ETHICS-ONLY: no approval exists as of writing; never fill by assumption |
| 5 | Session length in consent (§11) | Filled: planned 90 minutes, hard cap 120, dry-run check before ethics submission |
| 6 | Compensation amount/terms (§11) | Partially filled: pro-rated, non-contingent structure set; amount is REVO/FUNDER/ETHICS-ONLY |
| 7 | Roles with access to code key/consent forms (§11) | Filled: named principal investigator + data manager only; names go in the ethics application |
| 8 | Storage location, retention, applicable law (§11) | Partially filled: security floor set; location/retention/law are INSTITUTION/ETHICS-ONLY |
| 9 | Funding, conflicts, author contributions (§13) | REVO-ONLY: "unfunded / no conflicts" is not asserted until Revo confirms it in writing |

## 1. Question and hypotheses

MyoGenesis decodes 8 non-thumb MCP/PIP flexion angles from forearm
surface EMG (sEMG) and measures the accuracy cost of dropping from
7 EMG channels to 3 (electrode spots 3+4+7, 0-based channels [2, 3, 6]).
All existing numbers come from one 2019 dataset (KIN-MUS UJI,
22 healthy right-handed adults, 26 activities of daily living, ADLs):
development leave-one-participant-out (LOSO) on 17 participants, plus
one frozen held-out evaluation of the v1 ridge decoder on the other
5 participants (ridge 7 ch 17.08°, ridge 3 ch 17.34°, median pose
18.24° primary MAE). The v2 GRU decoders (development LOSO only:
7 ch 15.50 ± 0.07°, clean 3 ch 15.72 ± 0.05°, 3 seeds each) have
**no held-out result of any kind**.

This study asks whether those findings transport to **fresh
participants** — people who are not in KIN-MUS UJI, recorded in a new
session, with electrodes placed by this study's operators — under a
configuration frozen before any fresh data exist.

Predeclared hypotheses, in gatekeeping order (Section 9):

- **H1 (primary, non-inferiority):** the 3-channel ridge decoder's
  primary MAE is not worse than the 7-channel ridge decoder's by
  0.50° or more, paired within participant.
- **H2 (key secondary, gatekept):** the 7-channel ridge decoder beats
  the frozen median-pose baseline, paired within participant.
- **H3 (key secondary, gatekept):** the 3-channel ridge decoder beats
  the frozen median-pose baseline, paired within participant.
- **H4 (secondary family, conditional):** the same three comparisons
  for the v2 GRU decoders, plus GRU 7 ch vs ridge 7 ch superiority.
  H4 is confirmatory **only if** the GRU freeze in Section 4.2 is
  completed and timestamped before recruitment opens; otherwise every
  GRU number from this study is exploratory and must be labelled so.

## 2. What "untouched" does and does not mean here

Stated precisely, because the loose version would be false:

- The KIN-MUS UJI test participants [5, 14, 15, 18, 20] are **not**
  untouched in absolute terms: the frozen v1 ridge configuration was
  evaluated on them exactly once, on 2026-12-19
  (`results/test_results.json`). They will not be re-evaluated, tuned
  on, or used for any decision in this study.
- Those 5 participants were never loaded for v2 GRU development, and
  they must not be used to train, early-stop, or select the GRU
  artefacts for this study either (Section 4.2).
- The fresh cohort in this protocol is a genuinely new test set: no
  fresh participant's data may influence training, normalisation
  statistics, channel selection, hyperparameters, early stopping,
  exclusion thresholds, or the analysis code. Any such influence
  reclassifies the affected result as development, not validation
  ([`HONESTY.md`](HONESTY.md) rule 12), and must be disclosed as such.
- This protocol was written **after** seeing the development and
  one-shot test results above; it is a preregistration for the fresh
  cohort, not a claim of blindness to prior data. The non-inferiority
  margin and sample size are anchored to those prior numbers, openly
  (Sections 8–9).

## 3. Frozen configuration and hashes

SHA-256 hashes computed 2026-12-22 over the files as they exist at the
commit above, with one correction the same day: the
`scripts/train_v2_loso.py` hash originally listed was that of the
pre-amendment commit `9ee3a59`, but the file changed in `f28f9f6`, the
commit that added this document, so the table below now lists the
`f28f9f6` hash (amendment log, Section 13). Every other hash was
re-verified against the `f28f9f6` tree on 2026-12-22 and matched. The
same hashes are recorded machine-readably in `results/SHA256SUMS` and
checked by `scripts/verify_checksums.py` (see
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)). Before registration,
recompute every hash; if any file has changed, record the new hash and
the reason in the amendment log (Section 13) — a changed hash with no
log entry invalidates the freeze.

| File | SHA-256 |
|---|---|
| `results/frozen_config.json` | `46bc7345222a6f3655c6b86dd80404e938824cbf2d7c0eedf34dd152e7d3b2ec` |
| `src/config.py` | `a1437d4f9e47836ecba11fdddbe68eefe6b5452c698baf10ed6601c4434035a0` |
| `src/features.py` | `10268cf164d759524c7ae3861e0960b62d57535711cbb8ace83fad97c2f551e6` |
| `src/decoder.py` | `81f048455447a7c5fa0182e650466f5abef67bc37f89b6bcc70a21984f799259` |
| `src/loader.py` | `d78451876a0b84bae5b2ae20c66233c29310c6464dc4eb47e0da4cea5c321459` |
| `scripts/run_dev.py` | `fc4ec86a3f1e5ec3fab4086994d6812f10752edecbdc54354da1abcab1dbb082` |
| `scripts/extract_v2_features.py` | `1f87d6346502d856e5f34a5d3e2f20962c5fa54a724fe18fd3b7bdcfaf5a5b12` |
| `scripts/extract_v2_3ch_clean_features.py` | `24b2c842c02f5daee3e36ff6b528f7e78d4582f1e515626d367cae4324c4974f` |
| `scripts/train_v2_loso.py` | `2e475eb759bd083bdf6e5c8492618a2dd10b4143dea316477590f062ac0c79c1` |
| `scripts/train_v2_3ch_clean_loso.py` | `cf6402b559ab0e134106dea5f5149b5dcbfe96ddea0a1ed7b9ee20a87c67c412` |
| `scripts/train_v2_7ch_multiseed_loso.py` | `c5f681db812af18d12c9fc578f52c0520df4bdbf6581a70de6ec3c9ce787b738` |
| `requirements.txt` | `4eb537910d9c8d57038c8ebed922f261e6d42d98c173784b63e8983d87b1b372` |
| `models/frozen_ridge7.npz` | `48dfef551fe51e0e0b8b9325c64376a44419facb843f982aeeba7c8247b7da3b` |
| `models/frozen_ridge3.npz` | `ed9eabbf678c5c463e526273bf96f7721484cb2a52007b3e90215f5cde05d90f` |
| `results/dev_results.json` (prior evidence) | `e1ca77eada29e75d8ac05eb6e60cd797bab824779eef8c6737c59c2cb00b7abf` |
| `results/test_results.json` (prior evidence) | `2018ef05b13061138042517a49945b4747d89f319df17f47f5562bd76138c9a0` |
| `results/v2_3ch_clean_results.json` (prior evidence) | `a4f52fbf57cd92b66a91e2789664754f2eb80d02b93d567fe2b7d932c0d7fd5b` |
| `results/v2_7ch_multiseed_results.json` (prior evidence) | `21fc8cff28e87dc398b632df07278b1ccff723d5719a32be806c86b43aeeeb27` |

Frozen values that matter (from `results/frozen_config.json`):
trailing window 200 ms, stride 50 ms, lag 100 ms, ridge alpha 100,
3-channel set [2, 3, 6] (spots 3+4+7), primary angle columns
[5, 6, 7, 8, 10, 11, 14, 15] (MCP2–5_F, PIP2–5_F), development
participants [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 19, 21, 22].

Two known wrinkles, disclosed rather than silently fixed:

- `results/frozen_config.json` still contains `"test_evaluated": false`.
  That field predates the one-shot test run and is **stale**; the test
  set was evaluated once (Section 2). The file is hashed as-is above.
  Correcting the field changes the hash and therefore requires an
  amendment-log entry before registration, not a quiet edit.
- `models/frozen_ridge7.npz` / `frozen_ridge3.npz` are git-ignored.
  Their hashes above are of the local artefacts at writing, and are
  also in the machine-readable manifest `results/SHA256SUMS`
  (`scripts/verify_checksums.py --require-weights` checks them where
  present). A deterministic packaging script,
  `scripts/package_release_assets.py`, builds the release assets
  `myogenesis-frozen-ridge-v1.tar.gz` (+ `.sha256` sidecar) containing
  exactly these weights and the frozen config (plan in
  [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)). As of 2026-12-22 those
  assets have **not** been uploaded anywhere: before registration,
  archive the exact artefact files with the registry record (or a
  DOI-minting archive) so the hashes are verifiable by someone other
  than the author; an unverifiable hash is decoration.

## 4. Models under validation

### 4.1 v1 ridge (primary family; already frozen)

The exact frozen artefacts: multi-output ridge, alpha 100, trained on
all 17 KIN-MUS development participants, features per channel
RMS / mean absolute value / log waveform length over trailing 200 ms
windows every 50 ms at 100 ms lag (21 features at 7 channels, 9 at 3),
feature normalisation fit on the training participants only, 3-channel
model retrained on channels [2, 3, 6] (never zero-masked). No
retraining, recalibration, per-participant adaptation, or
amplitude rescaling fitted on fresh data is permitted in the primary
analysis. The median-pose baseline is the per-joint median over the
17 development participants. Extracted 2026-12-22 by
`scripts/extract_median_pose.py` (identical computation to the inline
baseline in the one-shot test run; test participants never loaded) to
tracked `results/median_pose.json` (SHA-256
`969809ce487d9b67d32b908e1d7762973c91922451c5c7c894024b3becece847`;
vector float64-LE SHA-256
`723b7368370e0df59ad987d9a25194941e91abb779395291f8a1263f2e69f675`)
plus git-ignored `models/median_pose.npz` for the release bundle.
Note the frozen ridge `.npz` files store `y_mu` (mean pose), not this
median. Still open before registration: publish the release bundle so
the `.npz` copy is externally verifiable.

### 4.2 v2 GRU (secondary family; freeze gate)

**Freeze completed 2026-12-22** (amendment log, Section 13): final
GRU artefacts trained exactly as below, weights + normalisation
statistics archived as release assets, SHA-256 per file in
`results/final_gru_freeze.json` and `results/SHA256SUMS`. H4 becomes
confirmatory only once this document is externally timestamped
(docs/PREREGISTRATION_PACKAGE.md) before recruitment opens.

| File | SHA-256 | Epochs | Val-22 MAE (internal diagnostic only) |
|---|---|---|---|
| `models/final_gru/gru7_seed0.npz` | `13ff253cd1ec85d52bfaf2eb33b1ea36836d1b39e35557cea0099ffa6bf356ed` | 12 | 15.921 |
| `models/final_gru/gru7_seed1.npz` | `c89a02f95b1f4cd76f17e76607396a5e16cabced208bd0de2877cd98f88467b3` | 15 | 16.045 |
| `models/final_gru/gru7_seed2.npz` | `77ff89a46e5569e40ba6c281a88c2ca5233febdda7d8d495ad0b0a904c356f78` | 11 | 16.125 |
| `models/final_gru/gru3_clean_seed0.npz` | `fd134abf556e48f3d5d87747e8afac006d55e20ea075a0c2324381c274d162f3` | 11 | 16.497 |
| `models/final_gru/gru3_clean_seed1.npz` | `02ef22e8d1499f57ba8de527e611df1a6baf9c292e1d467a993d31d6768aa414` | 10 | 16.443 |
| `models/final_gru/gru3_clean_seed2.npz` | `2550b2514c8142c843d4c6f5f90f8cc63bfa37d9108ed6bdf87372199da08e56` | 13 | 16.584 |

Training environment: Python 3.11.9, PyTorch 2.5.1+cu121, CUDA 12.1,
NVIDIA GeForce RTX 4050 Laptop GPU. The seed ensemble's development
performance is not claimed; val-22 MAE is the early-stopping diagnostic.

The predeclared recipe that was followed:

1. Train final GRU 7 ch and clean GRU 3 ch models on the 17 KIN-MUS
   development participants only (never the test 5, never fresh data),
   seeds 0, 1, 2 each, with the LOSO scripts' hyperparameters unchanged
   (hidden 96, dropout 0.25, AdamW lr 1e-3 wd 1e-4, cosine schedule
   over 60 epochs, Huber/SmoothL1 beta 0.5 on standardised angles,
   batch 256, grad clip 1.0, early-stop patience 8). The single
   predeclared deviation from the LOSO recipe: early stopping uses
   development participant 22 as the internal validation participant
   for every seed and both channel sets, so final models train on the
   other 16 development participants. Participant 22 is chosen now,
   deterministically, before any fresh data exist.
2. Features exactly as in the extraction scripts: 8 × 25 ms subwindows,
   causal 20–60 / 60–150 / 150–450 Hz band covariance
   (trace-normalised upper triangle + log trace) + log RMS/MAV/WL;
   the 3-channel features recomputed from channels [2, 3, 6] only,
   sliced before filtering (the anti-leak property guarded by
   `tests/test_3ch_clean.py` must hold for the fresh-data feature code
   too, verified on synthetic data before unblinding).
3. Prediction = unweighted mean of the 3 seed models per channel set.
   This seed ensemble is a new predictor whose development performance
   is not claimed; the fresh cohort is its first evaluation.
4. Archive weights + normalisation statistics, record SHA-256 for
   each file, and record the training environment (PyTorch/CUDA/GPU)
   in the amendment.

If any step is incomplete when recruitment opens, H4 is exploratory
for the whole study. There is no mid-study upgrade.

### 4.3 Amplitude units: a hard precondition

The frozen ridge weights were fit on raw EMG in the original device's
units (Biometrics SX230, gain 1000, bandwidth 20–460 Hz; recorded
max |value| ≈ 1.2–2.8 by channel). RMS/MAV/waveform-length features
scale with amplifier gain, so a fresh recording chain with different
gain or units silently breaks the frozen model — and "fixing" it with
a scale factor fit on fresh participants would be calibration on the
test set. Therefore, before recruitment:

- Use the same device model and settings, **or** establish documented
  amplitude-unit equivalence by bench calibration: inject a known
  calibration signal, derive the conversion to original device units,
  and show the converted amplitude matches within a predeclared
  tolerance of ±5% across the working amplitude range. Record the
  calibration data, conversion, and tolerance check in the amendment
  log.
- The conversion, if any, is a fixed constant from bench calibration.
  It must not be estimated from fresh participants' EMG (no
  per-participant, per-session, MVC, or whole-session normalisation
  in the primary analysis — the same leakage the project already
  rejects in the dataset's processed envelope).

If unit equivalence cannot be established, do not recruit under this
protocol. A study with unmatched units is a different
(transportability/calibration) study and needs its own preregistration.

## 5. Participants

Target population mirrors the training data so the validation tests
transport to new people, not a new population: healthy right-handed
adults. This also bounds every claim: nothing here validates use in
amputees, stroke patients, children, left-handed users, or any
clinical population.

**Inclusion:** age 20–65; right-hand dominant (self-report plus a
recorded handedness inventory score); able to give written informed
consent; able to perform the 26 ADLs with the right hand; never a
KIN-MUS UJI participant; not involved in developing MyoGenesis.

**Exclusion:** reported upper-limb pathology, neuromuscular disorder,
or hand/forearm injury within the past 6 months; skin condition,
wound, or allergy (electrode materials, alcohol, adhesives) affecting
the right forearm; any condition the ethics-approved screening form
lists for the specific EMG/glove hardware used. Default rule, set
2026-12-22: no device-specific exclusion is invented here; once the
actual EMG and glove units are known, every contraindication and
warning in their instructions for use is transcribed verbatim into
the screening form, with document version/date recorded, before
registration **[DEVICE-ONLY — fill in from device instructions for
use before registration]**; inability to complete the
session safely.

**Recruitment and description:** recruit from
**[REVO/SUPERVISOR-ONLY — population/source: fill in; no default
source is assumed, and the source chosen bounds the population
every result may claim to describe]**, aiming for an approximately
sex-balanced sample across age
bands 20–34 / 35–49 / 50–65, without quota-based exclusion after
consent. Record age, sex, height, mass, forearm circumference at the
electrode sites, and handedness score for description. Subgroup
analyses by any of these are exploratory only; the study is not
powered for them and no subgroup claim may be made.

## 6. Procedure (primary session)

Replicate the KIN-MUS UJI acquisition as closely as the available
hardware allows, and log every deviation per participant:

- Right forearm, 7 electrode spots at the documented skin zones
  (digit flexion, thumb extension/abduction, wrist extension/radial
  deviation are spots 3, 4, 7; full table in
  [`DATASET.md`](DATASET.md)), placed from the same anatomical
  landmarks, skin shaved and cleaned with alcohol, electrodes
  longitudinal and centred on each spot. Photograph placement
  (forearm only, no face) for the audit record, under the consent
  terms in Section 11.
- Raw sEMG at 1000 Hz, stored unfiltered and unnormalised, with device
  model, gain, bandwidth, and the Section 4.3 unit conversion recorded.
  All 7 channels are always recorded; the 3-channel condition is
  derived in software from channels [2, 3, 6], so both conditions see
  identical movements (paired design, no order effect between
  conditions).
- Hand kinematics: 18 anatomical angles at 100 Hz from a calibrated
  instrumented glove or equivalent. Default, set 2026-12-22: the
  same device class as the original acquisition (CyberGlove, see
  [`DATASET.md`](DATASET.md)); an equivalent is acceptable only if
  it provides the same 18 anatomical angles at ≥ 100 Hz with a
  documented calibration procedure and verifiable primary-joint
  labels. Availability of any unit is **not** asserted here
  **[DEVICE-ONLY — device make/model/unit: fill in before
  registration]**, zeroed at a
  flat-hand reference posture, with the calibration procedure recorded.
  Primary-joint labels (MCP/PIP flexion, digits 2–5) must be verified
  against the device documentation before registration; unverified
  non-primary labels keep neutral names, as in the existing results.
- Tasks: the same 26 ADLs, one trial each, ascending order 1→26 after
  practice, matching the original protocol for comparability (the
  fixed-order/fatigue confound is inherited knowingly and disclosed).
  Phase segmentation (reaching / manipulation / releasing) follows the
  original operator-labelling procedure, done blind to model
  predictions (Section 7).
- Synchronisation between EMG and kinematics verified per session with
  a recorded sync event; estimated offset and uncertainty logged.
- Ground-truth processing, predeclared: primary analysis replicates
  the original target processing as documented (2nd-order two-way
  zero-phase Butterworth low-pass at 5 Hz), knowing this makes offline
  error optimistic relative to a causal real-time system. A sensitivity
  analysis with causal-only target filtering is predeclared in
  Section 10. Neither converts this into a real-time claim.

**Secondary session (predeclared, optional per participant):** a
second session at least 24 hours later, electrodes fully removed and
re-donned (ideally by a different operator), same 26 ADLs. This tests
re-donning/session transport, which the original dataset cannot.
Session 2 is analysed secondarily (Section 9); it is not required for
primary evaluability, and declining it does not affect participation.

## 7. Blinding and analysis freeze

- Participants and operators necessarily know EMG is being recorded;
  they are not told per-trial errors, and no live prediction feedback
  is shown during the primary session (feedback would change the
  movements being measured).
- A data manager who does not run the analysis assigns participant
  codes and holds the code key. The analyst works with coded data,
  blind to identity and demographics, until the primary results table
  is locked.
- Quality-control exclusions (Section 10) are applied by predeclared
  numeric rules, by someone without access to per-participant errors,
  before unblinding. No exclusion may be based on how large a
  participant's error is.
- The analysis code is written and tested **before unblinding**, on
  synthetic data and/or the KIN-MUS development participants only
  (synthetic data are for code testing only, must be labelled as such,
  and must never appear in results). Its SHA-256, the software
  environment, and the random seed for resampling (20261222) are
  recorded in the amendment log before the primary analysis runs.
- Model outputs are labelled A/B (7 ch / 3 ch mapping held by the data
  manager) until the primary table is computed and locked; only then
  is the mapping revealed for interpretation.
- No interim looks at MAE by condition, participant, or subgroup.
  Operational monitoring (recruitment counts, QC pass rates, safety)
  must not include error metrics.

## 8. Sample size

The participant is the statistical unit; windows within a participant
are autocorrelated and never pooled as independent observations.

Assumptions, from prior data (not fresh data): paired 3−7 difference
mean +0.19° in development LOSO (n = 17, 95% CI [−0.00, +0.36]) and
+0.26° on the one-shot test (n = 5, SD of paired differences ≈ 0.24°,
95% CI [+0.09, +0.46]); GRU seed-matched difference +0.21°
(CI [+0.06, +0.37]). Fresh-session, fresh-operator variability will
plausibly be larger, so planning uses SD = 0.40–0.50° for the paired
difference and a true difference of +0.25°. For beating the median
pose, prior paired gains are ~1.8° (development) and ~1.15° (test,
7 ch; SD ≈ 1.0°), planned conservatively as a 0.50–0.75° gain with
SD 1.0°.

Normal-approximation sizes (one-sided α = 0.025 for non-inferiority,
two-sided α = 0.05 for superiority, 90% power unless stated):

| Target | Assumptions | Evaluable n |
|---|---|---|
| H1 non-inferiority, margin 0.50° | true diff +0.25°, SD 0.40° | 27 |
| H1 non-inferiority, margin 0.50° | true diff +0.25°, SD 0.50° | 43 (32 at 80% power) |
| H2/H3 beat median pose | gain 0.75°, SD 1.0° | 19 |
| H2/H3 beat median pose | gain 0.50°, SD 1.0° | 43 |
| Precision of paired diff | 95% CI half-width ≤ 0.15°, SD 0.40° | 28 |

**Decision:** target **40 evaluable participants** (≈88% power for H1
under the conservative SD = 0.50° assumption, >97% under SD = 0.40°;
95% CI half-width ≈ 0.16° at SD = 0.50°). Recruit up to **48
consented participants** to allow for dropout and pre-unblinding QC
exclusions. **Minimum for any confirmatory claim: 32 evaluable.**
Below 32, the study is reported as a pilot with estimates and CIs
only, whatever the point estimates look like.

## 9. Endpoints and success/failure criteria

Per participant, primary MAE = mean absolute error over the 8 primary
joints and all valid windows (trailing 200 ms, stride 50 ms, lag
100 ms), computed identically for every condition on the **same**
valid ADL/window set within participant. Group summaries are
macro-averages over participants. Paired differences are computed
per participant first, then summarised.

**Primary endpoint (H1):** D = MAE(ridge 3 ch) − MAE(ridge 7 ch).
Non-inferiority margin +0.50°, chosen before fresh data as: ≈2.9% of
the 17.08° test MAE, and less than half the 7-channel gain over the
median pose on the test set (1.15°), i.e. passing preserves the
majority of the decoder's (modest) margin over baseline. It is a
research margin, not a clinically validated threshold, and must not
be described as one. **H1 passes iff the upper bound of the two-sided
95% CI for mean D is < +0.50°.**

**Key secondary endpoints (gatekept, in order):** G7 = MAE(median
pose) − MAE(ridge 7 ch), then G3 = MAE(median pose) − MAE(ridge
3 ch). Each **passes iff the lower bound of its two-sided 95% CI
is > 0°.**

**Overall verdict, predeclared:**

- **Validation succeeds** iff H1, H2, and H3 all pass. Only then may
  the report claim the 3-channel cost is within 0.50° on fresh
  participants *and* both decoders beat a median pose there.
- **Validation fails** if H2 or H3 fails (a decoder that does not beat
  a fixed median pose on fresh people is not validated, even if 3 and
  7 channels are similarly poor — H1 passing alone proves nothing),
  or if the CI for D lies entirely above +0.50° (3 channels are worse
  by more than the margin).
- **Inconclusive** if the CI for D straddles +0.50° while H2/H3 pass,
  or if evaluable n < 32. Inconclusive is reported as inconclusive,
  not rounded up to success.

**Secondary endpoints (reported with CIs, no confirmatory claims
unless H4's freeze gate was met):** GRU D, G7, G3 (same margins and
CI rules as H1–H3) and GRU 7 ch − ridge 7 ch paired difference
(superiority iff the upper bound of its two-sided 95% CI is < 0°;
Holm correction within the GRU family if confirmatory); all-18-angle MAE (ridge only; GRU predicts the
primary 8); per-joint MAE/RMSE/R² with negative R² retained and
joints at/below baseline named; per-ADL MAE; proportion of
participants worse than median pose, per condition; proportion of
windows with mean primary error < 10°; session-2 minus session-1 MAE
change per condition (re-donning effect); causal-target sensitivity
(Section 10). Persistence (angle 200 ms earlier) may be reported as
an oracle reference only, never as a decoder result. No real-time,
latency, prosthetic, or clinical endpoint exists in this protocol;
offline compute timing, if measured, is reported as such.

## 10. Analysis plan

- **Evaluability (applied blind, before unblinding):** a participant
  is evaluable for the primary analysis with ≥ 22 of 26 ADLs usable
  in session 1. An ADL is usable only if both channel conditions are
  computable on the same windows and all hold: ≤ 5% of EMG samples
  clipped/saturated on any of the 7 channels; no flatlined channel
  (predeclared variance floor in the frozen QC code); ≤ 1% missing/
  NaN kinematic samples in the primary joints; sync uncertainty
  ≤ 10 ms; phase segmentation present. Thresholds are fixed in the
  frozen QC code before unblinding and must not be tuned after seeing
  errors. Every exclusion is logged with its rule.
- **Primary inference:** paired t-based two-sided 95% CIs for mean D,
  G7, G3 (n ≥ 32 by design). Sensitivities, predeclared: participant
  bootstrap percentile CIs (20,000 resamples, seed 20261222) and
  Wilcoxon signed-rank tests. If sensitivity and primary inferences
  disagree on a pass/fail boundary, report both and describe the
  result as borderline; the t-based rule decides the verdict.
- **Multiplicity:** fixed-sequence gatekeeping H1 → H2 → H3 at the
  stated α; testing stops for confirmatory purposes at the first
  failure (later endpoints still reported as estimates with CIs).
  GRU family, if confirmatory: Holm within the family, tested only
  after the ridge family.
- **Missing data:** no imputation of EMG, angles, ADLs, or
  participants. Sensitivity: ADL-macro-averaged MAE (equal weight per
  ADL within participant) alongside the primary window-pooled MAE.
- **No data fabrication, ever:** no simulated, synthetic, borrowed, or
  "illustrative" participants in any result; no rounding a failed
  criterion into a pass; negative and null results reported with the
  same prominence as positive ones. Sample-size assumptions in
  Section 8 are assumptions, labelled as such wherever quoted.

## 11. Ethics, consent, and data protection

- Approval from **[ETHICS-ONLY — institutional ethics committee:
  name/approval number to fill in from the issued approval; no
  approval exists as of 2026-12-22 and none may be assumed]**
  before any recruitment or recording. This
  protocol does not substitute for that approval, and bracketed items
  must match the approved documents.
- Written informed consent covering, in plain language: purpose
  (research on decoding hand movement from forearm muscle signals —
  explicitly not mind-reading, not a medical device, no diagnostic or
  therapeutic benefit); procedures (skin shaving/cleaning, electrodes,
  glove, 26 everyday tasks, optional second session, optional forearm
  placement photographs); foreseeable risks (skin irritation,
  discomfort, fatigue, time burden: session length is planned at
  90 minutes door-to-door with a hard cap of 120 minutes (same cap
  for the optional second session), and the consent form states
  both numbers; a timed dry run with staff/non-participant
  volunteers before the ethics submission must confirm the cap is
  realistic, and if it is not, the figures are amended before
  registration, never after recruitment opens);
  voluntary participation and withdrawal without penalty, including
  what happens to already-recorded data on withdrawal; compensation
  **[REVO/FUNDER/ETHICS-ONLY — amount/terms: fill in]** on the
  default structure set 2026-12-22: pro-rated for time attended,
  paid in full for a session started even if the participant
  withdraws during it, and not contingent on completing session 2.
- Separate opt-ins for: (a) forearm placement photographs,
  (b) retention of de-identified data for future research,
  (c) public release of de-identified EMG/kinematic data. Refusing
  any opt-in does not affect participation. No face video by default;
  any video requires its own explicit consent and justification.
- Data protection: pseudonymised participant codes; the code key and
  consent forms stored separately from research data, access limited
  to the named principal investigator and the data manager only
  (default set 2026-12-22; the analyst works on coded data without
  the key, Section 7; the two names are recorded in the ethics
  application, and any change of person is a protocol amendment).
  Security floor, also set 2026-12-22: encrypted institutional
  storage with access logging; no personal cloud drives, personal
  email, or unencrypted removable media for identifiable data.
  Storage location, retention period, and
  applicable law (e.g. GDPR / local equivalent)
  **[INSTITUTION/ETHICS-ONLY — fill in from the approved data
  management plan]**. EMG and
  kinematics are biometric-adjacent data: treat re-identification risk
  seriously in any data release, and do not release raw data under an
  opt-in that did not clearly cover it.
- Safety stopping for an individual: pain, skin reaction, dizziness,
  device fault, or participant request ends the session immediately.
  Adverse events logged and reported per ethics-committee rules.
- Incidental findings: none are expected and the setup is not
  diagnostic; consent materials must say so, so participants do not
  mistake recording for a health check.

## 12. Stopping rules (study level)

- **No efficacy or futility interim analysis.** Nobody looks at error
  metrics until recruitment closes and the analysis freeze is locked.
  Optional stopping based on results is prohibited.
- Recruitment stops at the first of: 40 evaluable participants,
  48 consented participants, or 12 months after first enrolment.
  Replacement enrolment is allowed only for pre-unblinding dropout/QC
  exclusion, within the 48 cap, never based on results.
- Stop/pause the study for: ethics approval lapsing or being
  withdrawn; a safety signal (e.g. repeated skin reactions);
  discovery that amplitude-unit equivalence (Section 4.3) does not
  hold; or loss of the frozen artefacts/code such that the freeze can
  no longer be verified. A study stopped for these reasons is reported
  as stopped, with whatever data exist analysed only as predeclared
  (pilot framing if n < 32).

## 13. Amendments, deviations, and reporting

- Amendments before unblinding: dated, justified, re-timestamped in
  the registry, and appended to the log below — never edited into the
  text silently. Amendments after unblinding cannot change endpoints,
  margins, exclusions, or verdict rules; anything they touch becomes
  exploratory.
- Protocol deviations (hardware substitutions, task changes, sync
  failures, operator errors) logged per participant and summarised in
  the report, with a sensitivity analysis excluding materially
  deviating sessions if any exist.
- Report regardless of outcome, with: participant flow (consented →
  recorded → evaluable, with exclusion rules), per-participant paired
  differences for D/G7/G3 (coded IDs), per-joint table vs median-pose
  baseline, the Section 2 untouched-data statement, the amplitude-unit
  calibration record, and the honesty-box limitations from
  [`HONESTY.md`](HONESTY.md). Headline numbers must name the fresh
  cohort, session, and task set ("on fresh participants, within these
  26 recorded ADLs"), never "generalises to hand movement".
- Funding, conflicts of interest, and author contributions:
  **[REVO-ONLY — fill in before registration; "no external
  funding" and "no conflicts of interest" are not asserted by
  default and may be written here only once Revo confirms each
  statement, with every contributor's role named]**.

### Amendment log

| Date | Change | Reason | Registry timestamp |
|---|---|---|---|
| 2026-12-22 | v1.0 draft written; hashes in Section 3 computed at commit `9ee3a59` | Initial draft; not yet registered, no data collected | — |
| 2026-12-22 | Hash correction only: `scripts/train_v2_loso.py` in Section 3 changed from `7caed730ddecb5de219868b49ddaab028bceeff52d69d6be027558916722ca3b` to `2e475eb759bd083bdf6e5c8492618a2dd10b4143dea316477590f062ac0c79c1`; repository state for the table is now commit `f28f9f6`; machine-readable manifest `results/SHA256SUMS` + `scripts/verify_checksums.py` + release-asset packaging added | The listed hash was stale on arrival: it was computed at `9ee3a59`, but `train_v2_loso.py` changed in `f28f9f6` (the round-4 commit that added this document) to add withdrawal-preservation on results rewrite (`merge_preserve_withdrawn`, so a retrain can never drop the withdrawn-invalid 3-channel entry). Training protocol, hyperparameters, and every other hashed file are unchanged and were re-verified against `f28f9f6`. No hypothesis, endpoint, margin, or procedure changed; still unregistered, no data collected | — |
| 2026-12-22 | Section 4.2 GRU freeze completed: final GRU7 + clean GRU3 seeds 0/1/2 trained on 16 dev participants, val participant 22, weights archived + SHA-256 in `results/final_gru_freeze.json`; session-robustness proxy + index within-activity v2 dev analyses added; preregistration timestamp package builder added | Closes the 4.2 freeze gate artefact step; H4 confirmatory only after external timestamp before recruitment; no hypothesis/endpoint/margin change; still unregistered, no data collected | — |
| 2026-12-22 | Median-pose vector extracted and archived (`results/median_pose.json`, hashes in Section 4.1); index within-activity dev diagnostic added | Closes the Section 4.1 extraction item; no hypothesis/endpoint/margin change; still unregistered, no data collected | — |
| 2026-12-22 | Round 9: `src/features.py` hash updated; optional dead-channel detection+imputation added default-off (bit-identical when off), release provenance gate, index latency<=150ms dev analysis | Deployment robustness; frozen pipeline unchanged unless flag explicitly enabled and recorded; no hypothesis/endpoint/margin change; still unregistered, no data collected | — |
| 2026-12-22 | Round 10: `src/features.py` hash updated; `sensor_channels` scoping added so dead-channel detection+imputation for the 3-sensor model reads only channels [2, 3, 6] (previous ridge3 imputation leaked the four non-sensor channels; those numbers withdrawn and rerun sensor-only, docs/DEAD_CHANNEL.md); automatic detection validated end to end on raw dev recordings | Correctness fix to an opt-in, default-off path; frozen pipeline bit-identical with the flag off (unit-tested); no hypothesis/endpoint/margin change; still unregistered, no data collected | — |
| 2026-12-22 | Round 11: `src/features.py` hash updated; intermittent-dropout handling added to the opt-in dead-channel path (sample-level mask + live-sample features, imputation only >75% dead; `dead_partial=False` reproduces round-9/10 behaviour), intermittent dropout validation (50-150 ms bursts) and streaming-style end-to-end latency replay of the frozen models added as dev analyses | Deployment robustness; frozen pipeline bit-identical with `dead_channel=False` (unit-tested); no hypothesis/endpoint/margin change; still unregistered, no data collected | — |
| 2026-12-22 | Placeholder disposition (Lane B): of the 9 bracketed placeholders, 2 filled with design defaults (session length planned 90 min / hard cap 120 with pre-ethics dry-run check, Section 11; code-key/consent-form access limited to named principal investigator + data manager, Section 11), 4 partially filled with default rules while the specific fact stays bracketed (device-instructions exclusion transcription rule, Section 5; CyberGlove-class default + equivalence criteria for the kinematics glove, Section 6; pro-rated non-contingent compensation structure, Section 11; encrypted institutional storage security floor, Section 11), and 3 left bracketed and explicitly tagged REVO/SUPERVISOR-ONLY, ETHICS-ONLY, or REVO-ONLY (recruitment population/source, Section 5; ethics committee name/approval number, Section 11; funding/conflicts/contributions, Section 13). Disposition table added after the status paragraphs. 7 bracketed placeholders remain | Only defaults this protocol can honestly set itself were filled; no ethics approval, device, population, compensation amount, storage/retention/law, or funding statement was invented, so strict packaging must still refuse. No hypothesis/endpoint/margin change; still unregistered, no data collected | — |
| 2026-12-22 | Electrode-reattachment proxy v2 dev analysis added (`scripts/reattachment_proxy.py`, `results/reattachment_proxy.json`, docs/SESSION_ROBUSTNESS.md v2 section): fractional index-neighbour mixing shift/rotation x per-channel-gain factorial combinations with interaction terms, single-electrode displacement, Monte-Carlo reattachment draws, and ridge3-ridge7 gap vs the Section 9 H1 margin, LOSO ridge on dev participants only | Sensitivity analysis for session-2/re-donning design (placement of spots 3/4/7); simulated proxy on single-session data, not re-donning evidence and not an H1 prediction. No hypothesis/endpoint/margin/procedure change; still unregistered, no data collected | — |
| 2026-12-22 | Round 12: gain-drop attenuated-dropout arm in `src/dead_channel.py` (opt-in path), saturated-neighbour reference exclusion, reattachment proxy v2, preregistration placeholders 9→7 disposition | Opt-in robustness path only; frozen pipeline bit-identical flag-off; no hypothesis/endpoint/margin change; still unregistered, no data collected | — |
