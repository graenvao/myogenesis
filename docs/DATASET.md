# Dataset: KIN-MUS UJI

Verified 2026-12-19 from the Zenodo record and the *Scientific Data*
descriptor paper (sources at the bottom). Facts below are from those
sources, not from memory; anything not confirmed there is marked
**UNVERIFIED**.

## Exact record

| Field | Value |
|---|---|
| Dataset name | KIN-MUS UJI |
| Zenodo title | A calibrated database of kinematics and EMG of the forearm and hand during activities of daily living |
| Zenodo record | https://zenodo.org/records/3469380 |
| Dataset DOI | https://doi.org/10.5281/zenodo.3469380 |
| Version | 1.0, published 16 July 2019 |
| Descriptor paper | Jarque-Bou, N. J., Vergara, M., Sancho-Bru, J. L., Gracia-Ibáñez, V. & Roda-Sales, A. *Scientific Data* **6**, 270 (2019). https://doi.org/10.1038/s41597-019-0285-1 (published 11 Nov 2019; note article number is **270**, not 285) |
| Authors / affiliation | Néstor J. Jarque-Bou, Margarita Vergara, Joaquín L. Sancho-Bru, Verónica Gracia-Ibáñez, Alba Roda-Sales — Department of Mechanical Engineering and Construction, Universitat Jaume I, Castellón, Spain |
| Licence | CC BY 4.0 (see verification note below) |
| Files on Zenodo | `KIN_MUS_UJI.mat` (86.7 MB, md5 `4fc49241d6a887f6f1e9dbbcfc6aef12`), `RAW_EMG.mat` (127.7 MB, md5 `c0045aac1480480c265501a7c6f3192c`), `ADL4.mov` (4.4 MB), `ADL19.mov` (60.7 MB); 279.5 MB total |

### Licence verification (honest status)

- The descriptor paper itself is CC BY 4.0 (stated in its Rights and
  permissions section). That covers the article, not automatically the data.
- The Zenodo record page as fetched on 2026-12-19 did not expose its
  licence field in extracted text, but the licence field was then read
  first-hand via the Zenodo API for record 3469380: **`cc-by-4.0`**
  (see `docs/PROTOCOL.md`). CC BY 4.0 is also corroborated by an
  independent reuse record citing deposit DOI 10.5281/zenodo.3469380
  (source 4 below).
- Regardless of licence, this repository does **not** redistribute the raw
  `.mat` files (see `.gitignore`); users download from Zenodo and cite the
  authors. That keeps us compliant under CC BY 4.0 attribution either way.

### How to cite

> Jarque-Bou, N. J., Vergara, M., Sancho-Bru, J. L., Gracia-Ibáñez, V. &
> Roda-Sales, A. A calibrated database of kinematics and EMG of the forearm
> and hand during activities of daily living. *Sci Data* **6**, 270 (2019).
> https://doi.org/10.1038/s41597-019-0285-1
>
> Dataset: Jarque-Bou, N. et al. (2019). *A calibrated database of
> kinematics and EMG of the forearm and hand during activities of daily
> living* (Version 1.0) [Data set]. Zenodo.
> https://doi.org/10.5281/zenodo.3469380

## Participants and tasks

- 22 right-handed subjects (12 male, 10 female), mean age 35 ± 9 years,
  inclusion age 20–65, no reported upper-limb pathologies, written
  informed consent, Universitat Jaume I ethics committee.
- 26 simulated activities of daily living (ADLs): 20 adapted from the
  Sollerman Hand Function Test (SHFT) plus 6 added (A10, A15, A19, A24,
  A25, A26) based on common-grasp usage. Each ADL performed **once** per
  subject, in ascending order 1→26, after practice. 22 × 26 = **572
  recordings** (the headline count; see missing trial below).
- Each recording is split into phases by operator labelling (contact /
  release events, double-checked against video/kinematics):
  1 = reaching, 2 = manipulation, 3 = releasing. Static head/tail trimmed.
- Right hand / right forearm only. Healthy adults only — no amputee,
  stroke, or clinical population. Any prosthetic/rehabilitation framing is
  extrapolation, not evidence from this data.

## Kinematics: 18 anatomical angles (CyberGlove)

- CyberGlove instrumented glove, 18 strain gauges, sampled at **100 Hz**,
  right hand. Angles obtained by a validated non-linear calibration
  protocol (gains + cross-coupling corrections; cited mean precision error
  4.45° for the protocol), zeroed at a flat-hand reference posture,
  sign criteria per International Society of Biomechanics (ISB).
- Filtered with a 2nd-order **two-way** (zero-phase, i.e. non-causal)
  low-pass Butterworth at 5 Hz. Consequence: the "ground truth" angles
  already contain future information relative to each time step — see
  `docs/HONESTY.md`.
- The 18 angles (set confirmed from descriptor Fig. 5 nomenclature plus the
  same group's synergy paper, which lists the 16 non-wrist angles
  explicitly; digits 1–5 = thumb→little, `_F` flexion, `_A` abduction,
  `_D` deviation):

  | # | Angle | Meaning |
  |---|---|---|
  | 1 | CMC1_F | Thumb carpometacarpal flexion/extension |
  | 2 | CMC1_A | Thumb carpometacarpal abduction/adduction |
  | 3 | MCP1_F | Thumb metacarpophalangeal flexion |
  | 4 | IP1_F | Thumb interphalangeal flexion |
  | 5 | MCP2_F | Index MCP flexion |
  | 6 | PIP2_F | Index proximal interphalangeal flexion |
  | 7 | MCP3_F | Middle MCP flexion |
  | 8 | PIP3_F | Middle PIP flexion |
  | 9 | MCP4_F | Ring MCP flexion |
  | 10 | PIP4_F | Ring PIP flexion |
  | 11 | MCP5_F | Little MCP flexion |
  | 12 | PIP5_F | Little PIP flexion |
  | 13 | MCP2-3_A | Relative abduction, index–middle |
  | 14 | MCP3-4_A | Relative abduction, middle–ring |
  | 15 | MCP4-5_A | Relative abduction, ring–little |
  | 16 | CMC5_F | Palmar arch (5th CMC flexion) |
  | 17 | WRIST_F | Wrist flexion/extension |
  | 18 | WRIST_D | Wrist radial/ulnar deviation |

- **UNVERIFIED: column order in the `.mat` `Angles` matrix.** The
  descriptor says "18 columns … in the following order (Table 2)", but
  Table 2 was not present in the fetched article text, so the table above
  is the confirmed *set*, in a logical grouping — **not** a confirmed
  column order. The data-loading code must verify order against Table 2 /
  Fig. 5 of the descriptor or the `.mat` structure before any per-joint
  claim is published. Do not assume the order above. In particular the two
  thumb CMC columns are labelled neutrally in code/results
  (`CMC1_col0_unverified`, `CMC1_col1_unverified`): column statistics suggest
  column 0 is abduction-like and column 1 flexion-like, the reverse of the
  original assignment, but without Table 2 neither assignment is asserted.
- No DIP (distal interphalangeal) angles: finger pose in any 3D rendering
  must either omit DIP motion or derive it (e.g. coupled to PIP) and label
  it as derived/estimated, never measured. Same for any joint not in the
  list above.

## EMG: 7 forearm surface-EMG channels

- 8-channel Biometrics sEMG device at **1000 Hz**; integral dry reusable
  electrodes (SX230), gain 1000, bandwidth 20–460 Hz, noise < 5 µV.
  Skin shaved and cleaned with alcohol; electrodes longitudinal, centred
  on each spot.
- The 7 spots are **representative skin zones**, not single-muscle
  electrodes. They come from Jarque-Bou et al. 2018 (source 3): sEMG from
  30 grid spots (defined by 5 anatomical landmarks: radial styloid, ulna
  head, medial epicondyle, elbow centre, lateral epicondyle) in 6 subjects
  over 21 SHFT ADLs was clustered into 7 muscular-anatomically coherent
  groups. The authors state ~20 superimposed forearm muscles make isolating
  individual muscles from sEMG practically impossible — so channel labels
  must say "zone associated with …", never "the X muscle signal".
- Spot/group definitions (2018 paper; descriptor confirms spots 5 = finger
  extensors, 6 = wrist extensors, consistent with this ordering; columns
  in the `.mat` are ordered Spot 1→7):

  | Spot | Movement association | Muscles it may mainly record |
  |---|---|---|
  | 1 | Wrist flexion + ulnar deviation | Flexor carpi ulnaris (FCU) |
  | 2 | Wrist flexion + radial deviation | Flexor carpi radialis (FCR), palmaris longus (PL) |
  | 3 | Digit flexion | Flexor digitorum superficialis/profundus (FDS/FDP), flexor pollicis longus (FPL) |
  | 4 | Thumb extension + abduction/adduction | Abductor pollicis longus (APL), extensor pollicis longus/brevis (EPL/EPB) |
  | 5 | Finger extension | Extensor digitorum communis (EDC) |
  | 6 | Wrist extension + ulnar deviation | Extensor carpi ulnaris (ECU) |
  | 7 | Wrist extension + radial deviation | Brachioradialis (BR), pronator teres (PT), extensor carpi radialis longus/brevis (ECRL/ECRB) |

  Caveat: the 2018 text lists original grid spot 3 in both Group 1 and
  Group 4, which looks like a typo in the paper; treat exact grid-spot
  membership as approximate and rely on the movement association.
- Processed "muscle activity" in `KIN_MUS_UJI.mat`: 4th-order bandpass
  25–500 Hz, rectified, 4th-order low-pass at 8 Hz, Gaussian smoothing,
  resampled to 100 Hz to match kinematics, and **normalised per subject
  and spot by the maximum value from any record (7 MVCs and all 26 ADLs)**.
  That normalisation uses the test ADLs' own maxima — a built-in,
  cannot-undo-with-processed-data leakage/scale disclosure (see
  `docs/HONESTY.md`). Note also the descriptor's own warning: for spot 4,
  most subjects' maximum occurred in ADL 11 (unscrewing lids), not in the
  MVCs, so "normalised to MVC" would be a false description.
- `RAW_EMG.mat` provides raw sEMG: unfiltered, not resampled (1000 Hz),
  same 7 spots, timestamps corresponding to the processed structure.
  Using raw EMG with train-only scaling avoids the processed-normalisation
  issue but requires our own documented filtering.

## File structure (`.mat`)

Processed structure fields: `Subject`, `ADL`, `Phase` (1/2/3), `Time`,
`Angles` (18 columns), `Muscle activity` (7 columns, Spot 1→7).
Raw structure fields: `Subject`, `ADL`, `Time`, `Raw EMG data` (7 columns).

## Known artefacts and gaps (from the descriptor's Usage Notes)

1. **Missing trial — file vs paper discrepancy:** the descriptor paper
   says ADL 25 of subject 22 was lost, but in the downloaded files it is
   **subject 21 / ADL 25** whose kinematics are a NaN placeholder with
   absent phases (raw EMG present, no labels); subject 22 / ADL 25 is
   present with extra NaN placeholders. We follow the file, exclude the
   unlabelled recording, and never zero-fill. Usable recordings are 571,
   not 572 (see `docs/PROTOCOL.md`).
2. **Wrist sensor artefact:** wrist sensors fit poorly on some hand sizes;
   an elastic strap was used. `WRIST_F` may give extreme values in
   extension due to cables under the glove, especially in **ADL 7 and
   ADL 11**. Wrist-flexion error must be reported with this caveat, and
   sensitivity analysis excluding WRIST_F (or ADL 7/11) is advisable.
3. **Signal amplitude confounds:** acquisition setup, subject anatomy, and
   fatigue all affect sEMG amplitude (authors' warning). Cross-subject
   amplitude comparisons are fragile.
4. **Single trial per ADL per subject**, fixed ascending order: no
   within-subject repetition to estimate trial-to-trial variability, and
   order/fatigue/learning effects are confounded with ADL identity.
5. **Non-causal preprocessing** (two-way kinematic filter; EMG envelope
   smoothing) and **whole-session normalisation** — see above and
   `docs/HONESTY.md`. Offline playback accuracy is optimistic relative
   to a causal real-time system, not a demonstration of real-time
   performance.
6. Videos of only ADL 4 and ADL 19 are included (privacy); do not imply
   video ground truth for other ADLs.

## Sources

1. Zenodo record 3469380, v1.0 (16 Jul 2019) —
   https://zenodo.org/records/3469380
2. Descriptor paper, *Scientific Data* 6, 270 (2019) —
   https://doi.org/10.1038/s41597-019-0285-1
3. Electrode-zone paper, *J NeuroEngineering Rehabil* 15, 91 (2018) —
   https://pmc.ncbi.nlm.nih.gov/articles/PMC6206932/
   (DOI 10.1186/s12984-018-0437-0)
4. Independent reuse/rights record citing the deposit as CC BY 4.0 —
   https://raw.githubusercontent.com/eliminatenoise/NeuroTranslation/main/docs/RIGHTS.md
5. Same-group synergy paper listing the 16 non-wrist angles,
   *Sensors* 2021 — https://pmc.ncbi.nlm.nih.gov/articles/PMC7913855/
