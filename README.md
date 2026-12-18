# MyoGenesis

**Can three muscle sensors reconstruct a moving hand?**

MyoGenesis decodes human hand movement from forearm surface EMG and asks a
practical wearable question: how much accuracy is lost when you drop from
seven EMG channels to three?

An articulated 3D hand shows the measured pose (ivory) next to the pose
predicted from muscle signals alone (cyan). Joints glow amber where the
prediction error rises. Toggle 7 channels to 3 and watch what breaks.

> Status: research prototype in active development. Numbers below are filled
> in only after the frozen held-out evaluation. No placeholder metrics.

## Results (held-out participants)

<!-- FILL AFTER FROZEN EVALUATION: do not publish estimates -->
| Configuration | Joint-angle MAE (deg) | vs median-pose baseline |
|---|---|---|
| Median pose (baseline) | _pending_ | — |
| 7-channel decoder | _pending_ | _pending_ |
| Best 3-channel decoder | _pending_ | _pending_ |
| Cost of 7 → 3 channels | _pending_ | — |

Evaluation protocol: 5 of 22 participants reserved as a final test set
before any model fitting; all channel selection done with
participant-grouped cross-validation on the other 17. The test set is
evaluated once, after the configuration is frozen.

## What this is, and what it is not

- EMG is muscle electrical activity. This is signal decoding, not
  mind-reading.
- Playback of recorded data is not proof of real-time hardware performance.
- No clinical, prosthetic-control, or rehabilitation claims.
- A negative result (3 channels are not enough) is still a result, and it
  will be reported as one.

## Data

[KIN-MUS UJI](https://zenodo.org/records/3469380) — 22 participants,
26 activities of daily living, 7 forearm surface-EMG channels synchronised
with 18 calibrated hand anatomical angles from a CyberGlove.
Licence: CC BY 4.0. Raw data is not redistributed in this repository;
download it from Zenodo.

Jarque-Bou, N. J., Vergara, M., Sancho-Bru, J. L., Gracia-Ibáñez, V. &
Roda-Sales, A. A calibrated database of kinematics and EMG of the forearm
and hand during activities of daily living. *Scientific Data* 6, 285
(2019). https://doi.org/10.1038/s41597-019-0285-1
Dataset: https://doi.org/10.5281/zenodo.3469380

## Method (summary)

Trailing 200 ms EMG windows (RMS, mean absolute value, waveform length),
multi-output ridge regression against a training-median-pose baseline,
normalisation fit on training partitions only, per-joint error in degrees.
All 35 three-channel combinations of the 7 channels are compared on the
development set. A lightweight temporal CNN is evaluated the same way.

## Repository layout

```
src/        data loading, features, decoders, evaluation
results/    frozen evaluation outputs (JSON)
docs/       protocol, launch checklist
demo/       interactive 3D hand (added by build lane)
```

## Licence

Code: MIT (see `LICENSE`). Dataset: CC BY 4.0, credited above.
