# MyoGenesis launch checklist

Status as of 2026-12-22 (round 6). Posting is paused until Revo's
20/10 audit bar is met; nothing here authorises a post or video.

## Done and verified live

- [x] Repo `graenvao/myogenesis` public, topics set, README results
      filled from `results/*.json` only
- [x] .gitignore: data/*.mat, weights (`models/`, `*.npz`), venv,
      node_modules, dist — frozen ridge weights are release assets,
      never committed (see `REPRODUCIBILITY.md`, checksums manifest)
- [x] LICENSE (MIT, code only); CITATION.cff with KIN-MUS UJI reference
- [x] Dataset verified: Zenodo 3469380, DOI 10.5281/zenodo.3469380,
      CC BY 4.0, Jarque-Bou et al., Scientific Data 2019
- [x] Frozen held-out MAE: median 18.24° / 7 ch 17.08° / 3 ch 17.34° /
      7→3 cost +0.26° (ridge, n = 5, run once 2026-12-19)
- [x] Per-participant and per-joint breakdowns in
      `results/test_results.json`
- [x] Inference/latency measured offline (`results/latency_results.json`);
      no real-time claim
- [x] Demo live (GitHub Pages) from recorded development trials, labelled
      as development data, with WebGL fallback
- [x] requirements.txt pinned; CI runs the test suite on push/PR
- [x] Withdrawn 15.79° flagged invalid everywhere it appears

## Still open (do not launch around these)

- [ ] GPT audit at Revo's 20/10 bar (round 6: 9.3/10 = 18.6/20)
- [ ] Frozen-weights release assets actually published + checksums
      verified from the published files (plan in `REPRODUCIBILITY.md`)
- [ ] LinkedIn Projects entry + post — only after the audit bar, with
      caption numbers re-checked against `results/*.json`
- [ ] Portfolio entry (Jan 2027 batch, do not deploy early)
