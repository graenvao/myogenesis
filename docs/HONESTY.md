# Honesty rules for MyoGenesis

What we may claim, what we may not, and the evaluation traps that would
silently inflate the numbers. Dataset facts behind these rules are in
`docs/DATASET.md`. A Gemini second-opinion pass (2026-12-19, one prompt)
was used to cross-check the trap list; items it raised are integrated
below in our own words, plus two dataset-specific traps it could not know
(non-causal upstream preprocessing, whole-session normalisation).

## The honesty box (use verbatim in README / posts)

- **EMG is muscle electrical activity, not mind-reading.** The decoder
  maps forearm surface-EMG patterns to joint angles. It does not read
  intent, thoughts, or neural signals, and it only works because muscles
  were already activated to move the hand.
- **Recorded playback is not real-time hardware.** All results are offline
  decoding of recordings made in 2019 in someone else's lab. Latency
  numbers, where quoted, are an offline compute benchmark on recorded
  windows; no live sensor and no closed-loop control has been demonstrated
  by this project.
- **No prosthetic, clinical, or rehabilitation claims.** Participants were
  22 healthy right-handed adults. Nothing here shows the approach works
  for amputees, stroke patients, or any clinical population, and nothing
  here is a medical device.
- **Measured vs estimated DOFs.** The dataset measures 18 anatomical
  angles (see `docs/DATASET.md`). Anything rendered beyond those 18 —
  e.g. DIP joints, finger spread beyond the 3 relative-abduction angles,
  wrist pronation/supination, hand position in space — is derived or
  invented by the visualisation and must be labelled as such, never
  presented as decoded.
- **A negative result is a result.** If 3 channels are much worse than 7,
  or the decoder barely beats a median-pose baseline on held-out people,
  that is the headline, reported plainly.

## Language rules

- Say "decoded / estimated joint angles from forearm sEMG", not "read the
  hand's movement from the brain", "thought-controlled", or "AI hand".
- Say "channel/zone associated with digit flexion", not "the flexor
  digitorum signal" — each electrode records a skin zone over ~20
  superimposed muscles; single-muscle isolation is not possible here.
- Say "on held-out participants, within these 26 recorded ADLs", not
  "generalises to hand movement". Same 26 tasks in train and test means
  interpolation inside a fixed task set; novel grasps are untested.
- Say "normalised by each subject's maximum across MVCs and ADLs" (the
  dataset's own scaling), never "normalised to MVC".
- Never quote a mean error without the per-joint breakdown and the
  median-pose baseline next to it.

## Evaluation traps and required guards

1. **Window leakage across splits.** Overlapping trailing windows are
   highly autocorrelated; random window-level splits put near-duplicates
   of test windows in training. Guard: split by participant (and never
   shuffle windows across the split); report per-participant results
   (n = held-out individuals, each named by ID, not just a pooled mean).
2. **Channel-selection bias.** Choosing the "best 3 of 7" on the test set
   (or on all 22 participants) overfits the comparison itself. Guard:
   select channels only on development participants (participant-grouped
   CV), freeze the choice, evaluate the held-out set once. Report all 35
   combinations' development scores, not only the winner, so the
   selection pressure is visible.
3. **Normalisation leakage — partly built into the dataset.** The
   processed muscle activity is scaled by each subject's maximum over
   MVCs *and all 26 ADLs*, including any ADL later used for testing. This
   cannot be undone from the processed file. Guard: disclose it wherever
   numbers appear; if `RAW_EMG.mat` is used instead, fit all scaling on
   training partitions only and say so. Our own feature normalisation
   must likewise be fit on training data only.
4. **Non-causal preprocessing upstream.** Kinematic angles were filtered
   with a two-way (zero-phase) Butterworth and the EMG envelope was
   low-passed/Gaussian-smoothed before release. Even a strictly causal
   decoder (trailing windows only, no future context, no bidirectional
   models) is therefore evaluated against smoothed, future-informed
   targets. Guard: state this; never convert offline error into a
   real-time latency/accuracy claim.
5. **Mean error hiding dead joints.** Averaging MAE over 18 angles can
   look respectable while abduction, palmar arch, or thumb CMC are at
   baseline. Guard: per-joint MAE table vs per-joint median-pose
   baseline; explicitly name joints the decoder does not beat baseline
   on. Also report error relative to each joint's range of motion —
   10° on wrist deviation is not 10° on MCP flexion.
6. **Baseline choice.** A global mean pose is a straw man; a
   training-median pose per joint is the minimum honest baseline.
   Stronger reference points worth reporting if time allows: per-ADL
   median pose (uses task identity — label it as such, it is not
   available to a real decoder) and previous-frame persistence.
7. **Wrist artefact contamination.** `WRIST_F` has known extreme
   extension values (cables under glove, esp. ADL 7 and 11), and wrist
   motion covaries with finger motion because extrinsic finger muscles
   cross the wrist — a decoder can partly learn a wrist proxy. Guard:
   report wrist angles separately, run a sensitivity check excluding
   WRIST_F (and/or ADL 7/11), and do not claim independent finger control
   from ADL data alone.
8. **Missing trial.** Paper says subject 22 / ADL 25 lost; the file shows subject 21 / ADL 25 kinematics lost (NaN placeholder). Guard: follow the file, log the discrepancy,
   handle explicitly; state usable n (571 recordings) wherever 572 is
   mentioned.
9. **Single trial, fixed order.** One trial per ADL per subject, always
   ascending order: no repetition variability, order/fatigue confounded
   with task. Guard: no claims about stability, repeatability, or
   session-to-session robustness; electrode re-donning is entirely
   untested.
10. **Amplitude confounds.** sEMG amplitude depends on anatomy, skin,
    electrode placement, and fatigue. Cross-person decoding is the hard,
    honest test; within-person numbers (if shown at all) must never be
    the headline.
11. **Demo honesty.** The 3D hand must show measured vs predicted pose
    from real held-out recordings, with the participant/ADL identified,
    error colouring tied to actual per-joint error, and any derived DOF
    (DIP etc.) labelled. No cherry-picked best segment presented as
    typical: state how the shown segment was selected, and prefer a
    median-error segment over the best one.
12. **Frozen evaluation.** Configuration, channel set, and metrics are
    frozen before the held-out set is touched; the held-out set is
    evaluated once. Any post-hoc change reclassifies the result as
    development, not test.

## Claims checklist before anything is posted

- [ ] Every number traceable to a file in `results/` from the frozen run
- [ ] Per-joint and per-participant breakdowns present, baseline included
- [ ] Normalisation + non-causal preprocessing disclosures present
- [ ] Wrist artefact caveat present if wrist angles are quoted/shown
- [ ] No mind-reading / real-time / prosthetic / clinical language
- [ ] Dataset cited (paper + Zenodo DOI), CC BY 4.0 credited
- [ ] Demo segment selection method stated
