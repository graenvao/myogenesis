# MyoGenesis — Demo UX + 30s LinkedIn Video Plan

Sources: Gemini API (gemini-3.5-flash-lite, 2026-12-19) + own research.
Gemini output was filtered against Revo's anti-AI-slop rules: its mono-HUD
labels, fake latency readout, and coordinate anchors are rejected below.
What survived: asymmetric 70/30 layout, spatial overlay, instant ablation
toggle, raw traces, 0px radii, no bloom.

## Design references (adapt, never copy)
- Symbionic EMG Studio (alexandersmith.dev/work/symbionic): clinical EMG
  workstation; six lanes on one time axis, decoded output beneath, plain-words
  calibration result. Lesson: signals and decoded result share one timeline;
  honesty in plain words is the premium move.
- BodyParts3D wrist/hand Three.js anatomy (orcuttshortcut.com/anatomy/wrist-3d.html):
  27 hand bones, per-segment skinning. Lesson: segment-level rig reads as
  instrument, not game character. Licence CC BY-SA 2.1 JP if meshes reused;
  procedural segments avoid the licence question entirely.
- Three.js WebXR hand tracking (threejsdemos.com/demos/vr/hand-tracking):
  25-joint skeleton, finger curl from segment angles. Lesson: joint-angle
  driven FK is enough; no IK, no physics.
- Behance Genetic Center (Kateryna Filippova) remains Revo's taste anchor:
  achromatic, oversized light type, whitespace, asymmetry.

## Layout blueprint
Desktop: hand canvas ~70% left, telemetry column ~30% right, separated by a
1px rule. No cards, no pills, 0px radii everywhere.
- Top-left over canvas: oversized light title "MyoGenesis" + one plain line:
  "Hand movement, reconstructed from forearm muscle signals."
- Right column top: participant/activity selector as plain text list.
- Right column middle: 7 EMG lanes, thin traces on one shared time axis,
  playhead line crossing all lanes; dropped channels (3ch mode) shown dimmed
  with strikethrough label, never removed silently.
- Right column bottom: channel toggle as text "7 channels / 3 channels",
  active state underlined. Below it, one plain-words result line, e.g.
  "3 channels cost +X° average joint error on people the model never saw."
  (X only from frozen held-out evaluation.)
- Bottom of canvas: scrub bar, play/pause as text. No timecode cosplay,
  no fake latency, no coordinates.
Mobile: hand 50vh top, toggle + result line immediately below (the story),
traces collapsed under a plain "Signals" disclosure. Touch rotate on canvas.

Palette: near-black background, ivory measured hand (#EAE6DF), predicted
hand as cyan ghost, amber only for error joints. One accent at a time on
screen: cyan is the prediction, amber appears only where error is high.
Type: light-weight grotesk, headline oversized, labels small caps sparingly,
numbers tabular. No mono-label HUD rows.

## Three.js hand rig approach
Procedural segmented hand, not a downloaded skinned mesh:
- Hierarchy of Object3D pivots: wrist -> palm -> per finger MCP -> PIP -> DIP,
  thumb CMC -> MCP -> IP. Each segment a tapered capsule/box with rounded
  ends; joint spheres at pivots double as error indicators.
- FK only: dataset joint angles map directly to pivot rotations. Verify the
  KIN-MUS angle definitions/sign conventions against data before mapping;
  unmeasured DOFs (abduction etc.) stay fixed and are labelled as fixed,
  never fabricated.
- Two instances sharing geometry: measured = matte ivory MeshStandardMaterial
  (roughness ~0.5), predicted = transparent cyan ghost (opacity ~0.35,
  depthWrite off) offset zero — same space, divergence is visible as ghost
  separating from ivory. Wireframe rejected: reads as tech-demo slop.
- Error: joint sphere lerps ivory->amber as |predicted-measured| grows;
  threshold from error distribution (e.g. top quartile), stated in caption.
- Lighting: one key directional + soft fill, no bloom/postprocessing, subtle
  contact shadow only. Camera: slow idle drift until user drags; damped
  OrbitControls with polar limits so the hand never goes upside down.
- Performance: <10k triangles total, traces on 2D canvas (uPlot-style,
  zero-copy buffer, per-lane scaling with clipping so one spike cannot
  flatten a lane — per Symbionic reference). Target 60fps on integrated GPU.
- Playback: precomputed predictions shipped as compact JSON/binary;
  interpolation between 100Hz angle frames, EMG envelope downsampled for
  display, raw trace available on zoom. Deterministic scrub.

## 5-second comprehension
1. Ivory hand moves; cyan ghost tries to follow. Label once, plainly:
   "Ivory: measured. Cyan: predicted from muscle signals."
2. Amber joints = where prediction is wrong. No legend hunt.
3. EMG lanes spike, then fingers move: cause before effect, one timeline.
4. Toggle 7->3: four lanes dim, ghost visibly worsens, result line updates.
   The ablation IS the story; it must work in one click, no loading.

## 30s LinkedIn video storyboard (1080x1920, real held-out data only)
- 0.0-2.5s Hook: black, EMG traces draw in, hand fades up already moving.
  Text: "Your forearm knows what your hand will do."
- 2.5-7s Ivory hand performs a grip; cyan ghost joins, tracking closely.
  Text: "I taught a model to read it. 7 muscle channels."
- 7-12s Amber joints flare on the hardest finger. Text: "Ivory is measured.
  Cyan is predicted. Amber is where it's wrong."
- 12-18s Toggle to 3 channels live; lanes dim, ghost degrades.
  Text: "Now remove 4 channels. How much accuracy survives?"
- 18-24s Split result, plain words, real frozen numbers only:
  "7 channels: X° error. 3 channels: Y°. Tested on 5 people the model
  never saw."
- 24-28s Failure beat: worst held-out participant, ghost clearly off.
  Text: "It fails here. That's in the report too."
- 28-30s End card: "MyoGenesis. Open data, open code." + repo/demo link.
Rules: every text animated, transitions never half-cover text, caption
highlight whole words only, continuous narration in Revo's own voice or
UK/US synthetic, SFX present not loud, 120fps master + 60fps posting,
GPT edits final cut from real screen capture (Revo's proven workflow).
No AI-generated footage. No accuracy % — degrees of joint error only.

## Failure modes to avoid
- Fake telemetry (latency, coordinates, status dots): instrument cosplay.
- Mono HUD rows, pills, badges, card grids, metric bars, gradients, glow.
- Wireframe/neon hand, bloom, particles: game demo, not instrument.
- Smoothed pretty EMG hiding noise; raw jagged traces build trust.
- Hiding dropped channels or failure cases; both are the credibility.
- Fabricated DOFs: if the glove didn't measure it, the hand doesn't move it.
- Accuracy percentages, mind-reading language, prosthetic/clinical claims:
  playback reconstruction on recorded data, stated plainly.
