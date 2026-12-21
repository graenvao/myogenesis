# Reproducibility

What was run, in what environment, with what seeds, and what a fresh
checkout can and cannot verify. Numbers referenced here are defined in
[`BENCHMARK.md`](BENCHMARK.md) and sourced from `results/*.json`.

## Data (not in this repository)

Download from Zenodo record 3469380
(https://zenodo.org/records/3469380, CC BY 4.0) into `data/`:

| File | Size | md5 |
|---|---|---|
| `KIN_MUS_UJI.mat` | 86,661,263 B (86.7 MB) | `4fc49241d6a887f6f1e9dbbcfc6aef12` |
| `RAW_EMG.mat` | 127,723,110 B (127.7 MB) | `c0045aac1480480c265501a7c6f3192c` |

Both checksums were verified against Zenodo when the frozen results were
produced. `data/` is git-ignored; raw data is never redistributed here.
Cite Jarque-Bou et al. 2019 (see [`DATASET_CARD.md`](DATASET_CARD.md)).

## Environments that produced the reported numbers

| Part | Environment |
|---|---|
| v1 ridge (dev + frozen test) | Python 3.12.3, numpy 1.26.4, scipy 1.11.4 (`requirements.txt` is pinned to these; no scikit-learn — ridge is closed-form numpy, scipy is only for `.mat` loading) |
| v2 GRU (dev LOSO) | PyTorch 2.5.1+cu121 on an NVIDIA GeForce RTX 4050 Laptop GPU. `results/v2_dev_results.json` and `results/v2_3ch_clean_results.json` carry `gpu_evidence` (device string printed by training, `nvidia-smi` samples during the run); `results/v2_7ch_multiseed_results.json` and `results/unseen_activity_results.json` record only the GPU device string reported by PyTorch, with no `nvidia-smi` samples stored in the JSON — do not claim sample-level GPU evidence for those two runs |

`requirements.txt` intentionally covers only the v1 pipeline. The v2
scripts additionally need a CUDA PyTorch install; they abort if CUDA is
unavailable rather than silently falling back to CPU, so a CPU-only rerun
fails loudly instead of producing a different-protocol number.

## Commands

```bash
pip install -r requirements.txt

# v1 development pipeline: LOSO, all-35-triplet ranking, frozen
# config/models, demo data. Writes results/dev_results.json etc.
python3 scripts/run_dev.py

# Tests (pipeline, anti-leak, docs consistency). No dataset needed.
python3 -m pytest tests/

# Demo (recorded development trials)
cd demo && python3 -m http.server 8000   # http://localhost:8000
```

v2 (GPU machine, after the data download above):

```bash
python3 scripts/extract_v2_features.py            # 7-channel features
python3 scripts/train_v2_loso.py                  # GRU 7 ch, dev LOSO
python3 scripts/extract_v2_3ch_clean_features.py  # clean 3-channel features
python3 scripts/train_v2_3ch_clean_loso.py        # GRU clean 3 ch, 3 seeds
python3 scripts/train_v2_7ch_multiseed_loso.py    # GRU 7 ch, 3 seeds
python3 scripts/unseen_activity_eval.py           # leave-activity-group-out (+ ridge/median double holdout)
python3 scripts/latency_benchmark.py              # offline compute timing only, not a real-time demo
python3 scripts/error_analysis.py                 # per-joint/per-participant breakdowns from result files
python3 scripts/export_v2_demo.py                 # demo GRU predictions (alignment asserted)
```

### The one-shot test evaluation — do not re-run to tune

```bash
python3 scripts/evaluate_test.py --i-confirm-frozen
```

This was run exactly once (2026-12-19) against the frozen configuration.
The flag exists so it cannot be run casually. Re-running it after changing
anything reclassifies the outcome as development, not test
([`HONESTY.md`](HONESTY.md), rule 12). v2 models must never be evaluated
on the test participants under this protocol.

## Seeds and determinism

- Participant split: `default_rng(20261219).choice(1..22, 5)` →
  test [5, 14, 15, 18, 20]. Asserted in `tests/test_pipeline.py`.
- v1 ridge is closed-form; given the same data files and library versions
  it is deterministic up to floating-point associativity.
- v2 GRU clean 3-channel: seeds 0, 1, 2 → 15.77 / 15.68 / 15.70°
  (mean 15.72 ± 0.05). v2 GRU 7-channel: seeds 0, 1, 2 → 15.49 / 15.45 /
  15.58° (mean 15.50 ± 0.07), recorded in
  `results/v2_7ch_multiseed_results.json`.
- GPU training is not bit-deterministic across hardware/library versions;
  expect small run-to-run variation around the reported v2 means, not
  exact equality. The clean 3-channel feature file used for the reported
  run is recorded in `results/v2_3ch_clean_results.json` (`feature_file`:
  shape [85465, 8, 30], sha256
  `68576dfe22746e060d98b215a290be6780ff080491bec836b7b69f34b80cbbf4`,
  targets/metadata bit-identical to the 7-channel feature file).

## Artefacts

| Artefact | Location | Notes |
|---|---|---|
| Frozen configuration | `results/frozen_config.json` | lag 100 ms, alpha 100, window 200 ms, stride 50 ms, best-3 channels [2, 3, 6], split, primary columns |
| Development results | `results/dev_results.json` | all 35 triplets ranked, baselines, bootstrap CIs, per-joint tables |
| Held-out test results | `results/test_results.json` | the single frozen run; per-participant and per-joint breakdowns |
| v2 GRU results | `results/v2_dev_results.json` | 7 ch valid; 3 ch entry flagged `withdrawn_invalid` (audit trail only) |
| v2 clean 3 ch results | `results/v2_3ch_clean_results.json` | per-seed, per-participant, paired comparisons, GPU evidence |
| v2 GRU 7 ch multi-seed results | `results/v2_7ch_multiseed_results.json` | 3 seeds, seed-matched 3-vs-7 cost; runtime fields are wall-clock, see below |
| Unseen-activity results | `results/unseen_activity_results.json` | leave-activity-group-out GRU 7 ch / clean 3 ch (3 seeds); double holdout ridge/median only |
| Latency benchmark | `results/latency_results.json` | offline compute timing on recorded windows, one laptop; not a real-time system demonstration |
| Error analysis | `results/error_analysis.json` | per-joint/per-participant breakdowns derived from the result files above |
| Frozen ridge models | `models/frozen_ridge7.npz`, `models/frozen_ridge3.npz` | git-ignored; regenerated by `scripts/run_dev.py`; distributed as release assets, see below |
| Checksums manifest | `results/SHA256SUMS` | machine-readable SHA-256 for frozen config, code, results JSON, frozen weights; see below |
| Demo data | `demo/data/demo.json`, `demo/data/v2-gru7.json` | 6 median-error development trials, LOSO predictions; not test data |

## Checksums manifest and frozen-weights release assets

`results/SHA256SUMS` is the machine-readable checksum manifest (GNU
coreutils format, paths relative to the repository root). Its 36
entries cover `results/frozen_config.json`, every tracked
`results/*.json` (11 files), all pipeline code (`src/*.py`,
`scripts/*.py`), `requirements.txt`, and the two git-ignored frozen
ridge weights (`models/frozen_ridge7.npz` 5,278 B, SHA-256
`48dfef55…`; `models/frozen_ridge3.npz` 3,326 B, SHA-256 `ed9eabbf…`;
full hashes in the manifest and in
[`PREREGISTRATION.md`](PREREGISTRATION.md) Section 3, whose table this
manifest mirrors). Verify with the stdlib-only checker:

```bash
python3 scripts/verify_checksums.py                    # weights SKIP if absent
python3 scripts/verify_checksums.py --require-weights  # weights must be present
sha256sum -c results/SHA256SUMS                        # equivalent; fails if weights absent
```

Default mode is for a fresh checkout/CI: tracked files must exist and
match, absent git-ignored weights are reported as `SKIP`, present
weights must match. `--require-weights` is the strict mode to use
before packaging assets or registering the preregistration. Editing
any covered file requires regenerating the manifest
(`python3 scripts/verify_checksums.py --write`, or
`--write --preserve-missing-weights` on a machine without the weights,
which carries the existing `models/` lines over verbatim and never
invents a hash) — and, for files frozen in the preregistration, an
amendment-log entry there. `tests/test_checksums_manifest.py` enforces
manifest/preregistration/code consistency in CI.

### Release-asset plan (frozen weights archive)

The weights stay out of git (`models/` and `*.npz` are git-ignored;
never `git add -f` them). They are archived as release assets with
exactly these names, built deterministically by
`scripts/package_release_assets.py` (stdlib only; sorted entries,
zeroed mtime/uid/gid, fixed modes, gzip mtime 0 — same inputs and git
HEAD give byte-identical output):

```bash
python3 scripts/package_release_assets.py   # writes dist/release/ (git-ignored)
```

| Asset | Contents |
|---|---|
| `myogenesis-frozen-ridge-v1.tar.gz` | `myogenesis-frozen-ridge-v1/` containing `LICENSE`, `MANIFEST.json` (provenance, per-file SHA-256, median-pose status), `SHA256SUMS` (hashes of every other file in the tarball), `models/frozen_ridge7.npz`, `models/frozen_ridge3.npz`, `results/frozen_config.json`, `results/SHA256SUMS`, and `models/median_pose.*` only if that artefact exists (below) |
| `myogenesis-frozen-ridge-v1.tar.gz.sha256` | GNU-format sidecar hash of the tarball |

The builder verifies the weights and frozen config against
`results/SHA256SUMS` before packaging and refuses on any mismatch; it
also refuses an unignored in-repo output directory, so assets cannot
be committed by accident. Provenance: it likewise **refuses to build
from a dirty tracked git tree** (staged, unstaged, deleted or renamed
tracked files anywhere in the repo), so `MANIFEST.json`'s
`git_commit` always names the commit containing the packaged inputs —
commit first, then build; never build pre-commit and commit after.
Untracked files do not block the build but are recorded in
`git_untracked_files` (with `git_tracked_dirty: false` and
`git_provenance: "clean"`). `--allow-dirty` is the explicit escape
hatch; such a bundle is marked in the manifest
(`git_tracked_dirty: true`, `git_allow_dirty: true`,
`git_provenance: "dirty-allowed-by---allow-dirty"`, plus
`git_tracked_dirty_files`) and must not be published as a clean
release. Outside a git checkout, provenance is recorded as unknown,
never clean. Covered by `tests/test_package_release_provenance.py`. Upload step (manual, not done by the
script): attach both files to a GitHub Release tagged
`frozen-ridge-v1` and/or deposit them in a DOI-minting archive (e.g.
Zenodo) referenced from the preregistration registry record; then
verify the download with `sha256sum -c` on the sidecar and, inside
the extracted directory, `sha256sum -c SHA256SUMS`. **Status as of
2026-12-22: the builder exists and produces a ~9.7 KB tarball
locally, but nothing has been uploaded yet**, so the weight hashes
are not yet externally verifiable — that remains a pre-registration
requirement ([`PREREGISTRATION.md`](PREREGISTRATION.md) Section 3).
Final GRU weights (preregistration Section 4.2, frozen 2026-12-22,
seeds 0/1/2, val participant 22) are included when present and
checksum-verified against `results/final_gru_freeze.json`.

Median pose: extracted 2026-12-22 by
`scripts/extract_median_pose.py` (per-joint median over the 17
development participants, 85,465 windows, frozen lag; test participants
never loaded) to tracked `results/median_pose.json` — vector and
provenance publicly verifiable, covered by the checksums manifest —
plus git-ignored `models/median_pose.npz`, which the packager now
includes in the release bundle automatically. The frozen ridge `.npz`
files store `y_mu` (mean pose), not the median; do not confuse them.

## Runtime fields: wall-clock, not compute

Every `runtime_s` / `runtime_s_total` in `results/*.json` is wall-clock
elapsed time (`time.time()` around the run in the training/eval scripts),
not GPU or CPU compute time. It therefore includes any period the laptop
was asleep, suspended, paused, or offline while the process waited to
resume. Never quote these fields as training cost without that qualifier.

The clearest case is `results/v2_7ch_multiseed_results.json`:

| Seed | `runtime_s` (wall-clock) | Total fold epochs |
|---|---|---|
| 0 | 142203.79 s (39.50 h) | 241 |
| 1 | 640.03 s | 261 |
| 2 | 637.99 s | 258 |

Seed 0 is ~222× seeds 1/2 despite running *fewer* epochs, so extra work
cannot explain it. Epoch-adjusted compute expected from seeds 1/2 is
~593 s; the ~141565 s (~39.3 h) excess is consistent with the laptop
sleeping / being offline during 2026-12-20 to 2026-12-21 (the multi-seed
run was pending with the laptop unreachable on 2026-12-20) and the process
resuming afterwards, after which seeds 1/2 ran at normal speed. No lane
log with sleep/resume timestamps was retained in this repository, so the
exact suspend interval is inferred from the runtime/epoch/commit
timeline, not directly documented. `runtime_s_total` (143482.17 s)
inherits the same inflation and is not total compute time; estimated
compute for all 3 seeds is ~1871 s (~31 min: seeds 1+2 measured
1278.02 s plus epoch-adjusted seed 0 ~593 s), an estimate, not a measured
runtime. The original numbers are preserved in the JSON for audit and
annotated in its `runtime_interpretation` field. There is no evidence the
gap affected the MAE: the seed-0 rerun macro MAE (15.485038°) matches the
earlier identical-protocol seed-0 result (15.485043°) to ~5×10⁻⁶°.

Other runtime fields, for scale (all wall-clock): v1 dev pipeline
52.6 s (`dev_results.json`); original v2 single-seed GRU 786.39 s (7 ch)
and 751.95 s (withdrawn 3 ch) (`v2_dev_results.json`); clean 3 ch seeds
529.68 / 551.46 / 489.75 s, total 1571.08 s
(`v2_3ch_clean_results.json`); unseen-activity GRU runs 116.79–200.08 s
per configuration-seed, total 939.35 s (`unseen_activity_results.json`).
None of those shows a sleep-scale anomaly, but they are still wall-clock
on one laptop, not portable compute benchmarks.

## Continuous integration

`.github/workflows/ci.yml` runs `pytest tests/` on Python 3.12 with the
pinned `requirements.txt` on every push and pull request. The test suite
needs no dataset download and no GPU. It verifies:

- the frozen participant split and its disjointness;
- causal (trailing-only) feature windows — future corruption cannot
  change past features;
- ridge/channel-subset behaviour and negative-R² retention in metrics;
- neutral unverified thumb-CMC labels;
- the withdrawn v2 3-channel result staying flagged invalid;
- clean 3-channel anti-leak properties (features bit-identical when the
  other 4 channels are obliterated; 3-channel trace only);
- demo GRU export alignment and honest labelling;
- docs consistency: headline numbers in README/docs match
  `results/*.json`, withdrawn 15.79° appears only with its withdrawal
  context, and internal documentation links resolve
  (`tests/test_docs_consistency.py`);
- checksums manifest consistency: `results/SHA256SUMS` covers the
  frozen config, all `src/`/`scripts/` code, all tracked
  `results/*.json` and the frozen weights; tracked files match their
  hashes, weights match when present (skipped when absent, as in CI),
  the preregistration hash table agrees with the manifest, and the
  release-asset builder is deterministic and refuses unverified
  weights or unignored output paths
  (`tests/test_checksums_manifest.py`).

CI does **not** verify the headline MAEs themselves: that needs the
dataset (v1, ~1 minute of CPU) and a CUDA GPU (v2). Reproducing the
numbers means running the commands above locally; CI guards the protocol
invariants and documentation honesty around them.

## Known reproducibility limits

- Angle column order is inferred (descriptor Table 2 not
  machine-readable); per-joint labels for thumb/abduction/palmar columns
  could change if verified, though the primary 8-joint metric would not.
- Upstream preprocessing (zero-phase angle filtering, whole-session
  envelope normalisation) is baked into the released data and cannot be
  undone; raw-EMG decoding avoids the envelope issue only.
- One trial per ADL and a single session per participant mean
  session-to-session reproducibility is untestable from this dataset.
