# MyoGenesis demo

Local instrument demo: measured hand (ivory) beside the hand predicted
from forearm EMG (cyan), amber on the joints predicted worst, 7 synced
EMG traces, 3-vs-7 channel toggle, play / pause / scrub, trial selector.

Nothing here is deployed or published. Run it locally:

```bash
cd ~/workspace/myogenesis/demo
python3 -m http.server 8000
# open http://localhost:8000
```

Serving over HTTP matters: the app fetches `data/demo.json`, which
browsers block from `file://`. Three.js is vendored at
`vendor/three.min.js` (r160, MIT) and there are no external fonts or
CDN calls, so the demo works offline once served.

## Data interface

Drop recorded trials at **`demo/data/demo.json`** (the app also tries
`../data/demo.json` as a fallback). If no file is found, the UI runs on
a clearly labelled synthetic placeholder — the header, trial names, and
footer all say so. Never present the placeholder as recorded data.

```json
{
  "selected_channels_3": [0, 2, 4],
  "trials": [
    {
      "id": "p01-open-fist-01",
      "participant": "P01",
      "activity": "Open → fist",
      "fps": 30,
      "angles_measured": [[8 or 18 floats], "... one row per frame"],
      "angles_pred7":    [[...], "... same shape as angles_measured"],
      "angles_pred3":    [[...], "... same shape as angles_measured"],
      "emg":             [[7 floats], "... one row per frame"],
      "joint_names":     ["thumb_cmc", "thumb_mcp", "..."]
    }
  ]
}
```

### Field rules

- **Frame alignment.** All four arrays are frame-aligned at `fps`.
  Playback interpolates between frames. If lengths differ, the trial
  is truncated to the shortest array.
- **Angle units.** Degrees of flexion (0 = open / extended). If every
  measured value is within ±3.5 the app assumes radians and converts.
  Don't mix units within a file.
- **18-float rows** (preferred): thumb, index, middle, ring, pinky —
  three joints each, base to tip — then `wrist_flexion`,
  `wrist_deviation`, `palm_arch`. Only wrist flexion moves the model;
  the rest count toward the error metrics.
- **8-float rows**: first five values are per-finger total curl
  (thumb → pinky), distributed across the three joints
  45 / 34 / 21 %. Remaining values count toward error metrics only.
- **`joint_names`** (optional but recommended): if names contain a
  finger (`thumb|index|middle|ring|pinky|little`) plus a joint
  (`cmc|mcp|pip|dip|ip` or a trailing `1|2|3`), the app maps joints
  by name instead of position. Names also label the worst joint in
  the headline metric.
- **`emg`**: 7 floats per frame, any consistent scale (raw or
  normalised). Each channel is auto-scaled to its own 98th percentile
  for display, so relative amplitude between channels is *not*
  preserved visually.
- **`selected_channels_3`**: 0-based indices of the 3 channels the
  3-channel model uses; settable per trial or once at top level.
  Defaults to `[0, 2, 4]` (CH1, CH3, CH5). In 3-channel mode the
  other traces are dimmed.
- **Missing predictions**: `angles_pred3` falls back to
  `angles_pred7`, which falls back to `angles_measured` (zero error —
  don't ship that as a result). Missing `emg` renders flat traces.

### Metrics shown

- Headline number: mean absolute error across all joints in the row,
  current frame, for the selected channel count, plus the worst joint.
- Controls row: whole-trial mean absolute error for 3 ch vs 7 ch.
- Amber joint markers fade in from 7° of joint error, full at ~33°.

## Honesty footer (do not remove)

> Recorded EMG playback. Not mind-reading. No clinical claim.

When the synthetic placeholder is active the header additionally reads
"Synthetic placeholder — no recorded data loaded".

## QA hook

`window.__myogenesis` exposes `setFrame(n)`, `setChannels(3|7)`,
`setPlaying(bool)`, and a `state` getter (position, channels,
trial MAEs, synthetic flag) for deterministic screenshots.

## Files

- `index.html`, `style.css`, `app.js` — the app, no build step.
- `vendor/three.min.js` — vendored Three.js r160.
- `data/demo.json` — recorded trials go here (absent = synthetic).
