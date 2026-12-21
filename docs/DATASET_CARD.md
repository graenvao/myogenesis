# Dataset card — KIN-MUS UJI as used in MyoGenesis

Datasheet-style summary of the external dataset this project decodes.
This repository does **not** redistribute the data; download it from the
source and cite the authors. Verified facts, electrode-zone definitions,
and artefact details are in [`DATASET.md`](DATASET.md); this card records
what the data is, how MyoGenesis uses it, and where it can mislead.

## Identity

| Field | Value |
|---|---|
| Name | KIN-MUS UJI |
| Title | A calibrated database of kinematics and EMG of the forearm and hand during activities of daily living |
| Authors | Néstor J. Jarque-Bou, Margarita Vergara, Joaquín L. Sancho-Bru, Verónica Gracia-Ibáñez, Alba Roda-Sales (Universitat Jaume I, Castellón, Spain) |
| Descriptor paper | *Scientific Data* 6, 270 (2019). https://doi.org/10.1038/s41597-019-0285-1 |
| Dataset DOI | https://doi.org/10.5281/zenodo.3469380 (Version 1.0, 16 July 2019) |
| Licence | CC BY 4.0 (Zenodo licence field `cc-by-4.0`, verified via the Zenodo API) |
| Files | `KIN_MUS_UJI.mat` (86.7 MB), `RAW_EMG.mat` (127.7 MB), plus two example videos; checksums in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) |

## Motivation (original creators)

Linking hand kinematics and forearm muscle activity during goal-oriented
activities of daily living, for prosthetics, 3D modelling, and
rehabilitation research. At release it was, to the authors' knowledge, the
largest hand-kinematics + muscle-activity dataset focused on goal-oriented
actions. MyoGenesis uses it for a narrower question: cross-participant
finger-flexion decoding accuracy at 7 vs 3 sEMG channels.

## Composition

- **Participants:** 22 right-handed healthy adults (12 male, 10 female),
  mean age 35 ± 9 years, inclusion age 20–65, no reported upper-limb
  pathologies, written informed consent, Universitat Jaume I ethics
  approval. Right hand / right forearm only.
- **Tasks:** 26 simulated activities of daily living (20 adapted from the
  Sollerman Hand Function Test + 6 added), each performed **once** per
  participant in fixed ascending order after practice. 22 × 26 = 572
  recordings headline count; **571 usable** (see Known issues).
- **Kinematics:** 18 calibrated anatomical angles from a CyberGlove
  instrumented glove at 100 Hz, zeroed at flat hand, non-linear
  calibration protocol (cited mean precision error 4.45°). No DIP angles
  are measured.
- **EMG:** 7 forearm surface-EMG channels. The spots are representative
  skin zones from a prior clustering study (Jarque-Bou et al. 2018), not
  single-muscle electrodes — each zone sits over many superimposed
  muscles. Raw sEMG at 1000 Hz (`RAW_EMG.mat`); processed envelope at
  100 Hz in `KIN_MUS_UJI.mat` (not used here, see below).
- **Phases:** each recording is operator-labelled reaching / manipulation /
  releasing, double-checked against video/kinematics.

## Collection and preprocessing (upstream, affects interpretation)

- Skin shaved and cleaned; integral dry electrodes placed longitudinally
  on each spot; CyberGlove and EMG synchronised.
- Angles filtered with a 2nd-order **two-way (zero-phase)** Butterworth —
  targets contain future information, so offline decoding error is
  optimistic relative to a causal real-time system and does not
  demonstrate real-time performance.
- Processed EMG envelope: bandpass, rectification, low-pass + Gaussian
  smoothing (non-causal), and **normalisation per subject/spot by the
  maximum over 7 MVCs and all 26 ADLs**. That scaling uses every
  activity's own maximum, including any activity later used for testing.
  MyoGenesis therefore decodes from **raw EMG only**, with all scaling fit
  on training participants.
- Wrist-flexion sensor has a known cable artefact with extreme extension
  values, especially in ADL 7 and 11 (`WRIST_F` range in file:
  −156°…+116°).

## How MyoGenesis splits and uses it

- Participant-level split fixed before fitting: test [5, 14, 15, 18, 20],
  development = other 17. Development: 441 recordings, 85,465 windows.
  Test: 25,266 windows, evaluated once for v1 ridge, never loaded for v2.
- Primary targets: 8 non-thumb MCP/PIP flexion angles. All-18 reported
  secondarily. Angle **column order is inferred** from column
  statistics/correlation (descriptor Table 2 was not machine-readable);
  MCP/PIP pairing is unambiguous, thumb/abduction/palmar labels are not
  verified, and the two thumb CMC columns carry neutral
  `*_unverified` labels.
- Demo trials are 6 median-error **development** trials with LOSO
  predictions, never test data; selection method is stated in the demo
  JSON.

## Known issues and biases

1. **Missing trial, file vs paper disagree.** The descriptor says subject
   22 / ADL 25 was lost; the downloaded file shows **subject 21 / ADL 25**
   kinematics lost (NaN placeholder, raw EMG present without labels) while
   subject 22 / ADL 25 is present with extra NaN placeholders. MyoGenesis
   follows the file, excludes the unlabelled recording, never zero-fills:
   571 usable recordings.
2. **Wrist artefact** (above): wrist-flexion error must be reported with
   this caveat; sensitivity numbers are in
   [`ERROR_ANALYSIS.md`](ERROR_ANALYSIS.md).
3. **Single trial, fixed order:** no repetition variability; order,
   fatigue, and learning are confounded with activity identity.
4. **Population narrowness:** healthy, right-handed, one lab, one session.
   No amputee, stroke, paediatric, or older-clinical representation; no
   left-hand data; electrode re-donning untested.
5. **Amplitude confounds:** anatomy, skin, placement, and fatigue affect
   sEMG amplitude (authors' warning); cross-subject amplitude comparison
   is fragile.
6. **Videos** exist for ADL 4 and 19 only (privacy); do not imply video
   ground truth elsewhere.

## Recommended / not-recommended uses (in this project)

Recommended: cross-participant decoding research inside the 26 recorded
ADLs, channel-reduction studies, leakage-aware evaluation examples.
Not supported by this data as used here: clinical or prosthetic efficacy,
real-time control, novel-grasp generalisation, session-to-session or
re-donning robustness, left-hand or clinical-population performance.

## Citation

> Jarque-Bou, N. J., Vergara, M., Sancho-Bru, J. L., Gracia-Ibáñez, V. &
> Roda-Sales, A. A calibrated database of kinematics and EMG of the forearm
> and hand during activities of daily living. *Scientific Data* 6, 270
> (2019). https://doi.org/10.1038/s41597-019-0285-1
>
> Jarque-Bou, N. et al. (2019). *A calibrated database of kinematics and
> EMG of the forearm and hand during activities of daily living*
> (Version 1.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.3469380
>
> Electrode zones: Jarque-Bou, N. J. et al. Identification of forearm skin
> zones with similar muscle activation patterns during activities of daily
> living. *J NeuroEngineering Rehabil* 15, 91 (2018).
> https://doi.org/10.1186/s12984-018-0437-0
