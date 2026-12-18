# MyoGenesis launch checklist

## Ready now (git/launch lane)
- [x] Repo name `graenvao/myogenesis` checked available (GitHub API 404, 2026-12-19)
- [x] .gitignore: data/*.mat, weights, venv, node_modules, dist
- [x] LICENSE (MIT, code only)
- [x] CITATION.cff with KIN-MUS UJI reference
- [x] README skeleton, honest framing, results table left pending
- [x] Dataset verified: Zenodo 3469380, DOI 10.5281/zenodo.3469380, CC BY 4.0,
      Jarque-Bou et al., Scientific Data 2019

## Waiting on build lane numbers
- [ ] Frozen held-out MAE: median baseline / 7ch / best 3ch / 7->3 cost
- [ ] Per-participant and per-joint MAE (n=5, report individuals)
- [ ] Inference time
- [ ] Demo URL / screenshot / 30s video from real held-out data
- [ ] requirements.txt pinned from actual environment
- [ ] Tests passing, command documented

## Before push (Revo approval)
- [ ] Fill README results table from results/*.json only
- [ ] Confirm no raw .mat / weights staged (git status check)
- [ ] Create GitHub repo graenvao/myogenesis, push main
- [ ] Add repo topics: emg, biomechanics, signal-processing, threejs
- [ ] LinkedIn Projects entry + post (caption after numbers frozen)
- [ ] Portfolio entry (Jan 2027 batch, do not deploy early)
