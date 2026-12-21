#!/usr/bin/env python3
"""Build the frozen-ridge release assets, deterministically.

The frozen ridge weights (``models/frozen_ridge7.npz`` /
``frozen_ridge3.npz``) are git-ignored and must never be force-added
to the repository. They are distributed as release assets instead
(GitHub Release / DOI archive; see docs/REPRODUCIBILITY.md). This
script builds exactly two files:

    myogenesis-frozen-ridge-v1.tar.gz
    myogenesis-frozen-ridge-v1.tar.gz.sha256   (GNU-format sidecar)

Tarball contents (single top-level directory, nothing else):

    myogenesis-frozen-ridge-v1/
      LICENSE
      MANIFEST.json            provenance + per-file SHA-256 + median status
      SHA256SUMS               hashes of every other file in the tarball
      models/frozen_ridge7.npz
      models/frozen_ridge3.npz
      models/median_pose.*     ONLY if present (see below)
      results/frozen_config.json
      results/SHA256SUMS       copy of the repo manifest

Median pose: there is currently NO standalone median-pose artefact.
The frozen .npz files store ``y_mu`` (the mean pose, a ridge
intercept term), not the median, and ``results/frozen_config.json``
does not contain it either; ``scripts/evaluate_test.py`` recomputes
it from the 17 development participants. This script therefore
includes ``models/median_pose.npz`` / ``.json`` if one exists (or a
file given via ``--median-pose``) and otherwise records
``"median_pose": {"status": "absent", ...}`` in MANIFEST.json. It
never fabricates the vector. Extracting and archiving it before
preregistration is still an open item (docs/PREREGISTRATION.md 4.1).

Safety properties:
  * weights + frozen config are verified against results/SHA256SUMS
    before packaging; a mismatch or missing file aborts the build;
  * output inside the repository must be git-ignored (default
    ``dist/release/``; ``dist/`` is in .gitignore). An unignored
    in-repo output directory is refused. Nothing is ever staged,
    committed, or force-added by this script;
  * deterministic: sorted entries, mtime/uid/gid zeroed, fixed modes,
    gzip header mtime 0 and no stored filename. Same inputs (and same
    git HEAD) produce byte-identical assets.

Stdlib only. Uploading the assets is a separate, manual step.
"""
import argparse
import gzip
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_checksums import load_manifest, sha256_file  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ASSET_NAME = "myogenesis-frozen-ridge-v1.tar.gz"
TOP_DIR = "myogenesis-frozen-ridge-v1"
WEIGHT_RELS = ["models/frozen_ridge7.npz", "models/frozen_ridge3.npz"]
CONFIG_REL = "results/frozen_config.json"
MANIFEST_REL = "results/SHA256SUMS"
MEDIAN_CANDIDATES = ["models/median_pose.npz", "models/median_pose.json"]


def _git(root, *args):
    try:
        out = subprocess.run(["git", "-C", str(root), *args],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _check_out_dir(root, out_dir):
    """Refuse an in-repo output dir that git would not ignore."""
    root = Path(root).resolve()
    out_dir = Path(out_dir).resolve()
    try:
        rel = out_dir.relative_to(root)
    except ValueError:
        return  # outside the repo: fine
    ignored = _git(root, "check-ignore", "-q", str(rel / ASSET_NAME))
    if ignored is not None:
        return  # git says ignored (exit 0 handled by _git returning "")
    # git unavailable or path not ignored: only dist/ is known-ignored.
    if rel.parts and rel.parts[0] == "dist" and _git(root, "rev-parse", "HEAD") is None:
        return
    raise SystemExit(
        f"refusing to write release assets to unignored in-repo path "
        f"{rel}/ -- assets must not be committed (never git add -f). "
        f"Use dist/release/ (git-ignored) or a directory outside the repo."
    )


def build(root=ROOT, out_dir=None, median_pose=None):
    """Build the assets. Returns dict with paths, hashes, sizes and
    the median-pose status. Raises SystemExit/ValueError on any
    verification failure; writes nothing in that case."""
    root = Path(root)
    out_dir = Path(out_dir) if out_dir else root / "dist" / "release"
    _check_out_dir(root, out_dir)

    entries = load_manifest(root, MANIFEST_REL)
    payload = {}  # archive-relative path -> source Path
    for rel in WEIGHT_RELS + [CONFIG_REL]:
        src = root / rel
        if not src.is_file():
            raise SystemExit(f"missing required file: {rel}")
        if rel not in entries:
            raise SystemExit(f"{rel} has no entry in {MANIFEST_REL}; refusing")
        actual = sha256_file(src)
        if actual != entries[rel]:
            raise SystemExit(
                f"checksum mismatch for {rel}: manifest {entries[rel]} "
                f"actual {actual}; refusing to package unverified weights")
        payload[rel] = src
    payload[MANIFEST_REL] = root / MANIFEST_REL
    # Final GRU freeze (preregistration 4.2): include if present and
    # every weight verifies against results/final_gru_freeze.json.
    freeze_rel = "results/final_gru_freeze.json"
    gru_status = {"status": "absent"}
    if (root / freeze_rel).is_file():
        freeze = json.loads((root / freeze_rel).read_text())
        for entry in freeze["models"].values():
            for seed in entry["seeds"].values():
                src = root / seed["file"]
                if not src.is_file():
                    raise SystemExit(f"missing frozen GRU weight: {seed['file']}")
                if sha256_file(src) != seed["sha256"]:
                    raise SystemExit(f"checksum mismatch for {seed['file']}")
                payload[seed["file"]] = src
        payload[freeze_rel] = root / freeze_rel
        gru_status = {"status": "included", "freeze_manifest": freeze_rel,
                      "val_participant": freeze["val_participant"],
                      "seeds": freeze["seeds"]}
    if (root / "LICENSE").is_file():
        payload["LICENSE"] = root / "LICENSE"

    # Median pose: include only a real, existing artefact.
    median_src = None
    if median_pose:
        median_src = Path(median_pose)
        if not median_src.is_file():
            raise SystemExit(f"--median-pose file not found: {median_pose}")
        if median_src.suffix not in (".npz", ".json", ".npy"):
            raise SystemExit("--median-pose must be .npz, .json or .npy")
    else:
        for rel in MEDIAN_CANDIDATES:
            if (root / rel).is_file():
                median_src = root / rel
                break
    if median_src is not None:
        median_rel = f"models/median_pose{median_src.suffix}"
        payload[median_rel] = median_src
        median_status = {"status": "included", "path": median_rel,
                         "sha256": sha256_file(median_src)}
    else:
        median_status = {
            "status": "absent",
            "note": ("No standalone median-pose artefact exists. The frozen "
                     ".npz files store y_mu (mean pose), not the median; "
                     "scripts/evaluate_test.py recomputes the median from "
                     "the 17 development participants. Extracting and "
                     "archiving it before preregistration is an open item "
                     "(docs/PREREGISTRATION.md section 4.1)."),
        }

    head = _git(root, "rev-parse", "HEAD")
    dirty = _git(root, "status", "--porcelain", "--",
                 *WEIGHT_RELS, CONFIG_REL, MANIFEST_REL)
    manifest_doc = {
        "asset": ASSET_NAME,
        "contents": "frozen v1 ridge + final GRU weights + frozen config + checksums",
        "final_gru": gru_status,
        "git_commit": head,
        "git_payload_dirty": bool(dirty) if dirty is not None else None,
        "median_pose": median_status,
        "files": {rel: {"sha256": sha256_file(src),
                        "bytes": src.stat().st_size}
                  for rel, src in sorted(payload.items())},
        "verify": ("sha256sum -c myogenesis-frozen-ridge-v1.tar.gz.sha256, "
                   "then inside the extracted directory: sha256sum -c SHA256SUMS"),
        "note": ("Weights are git-ignored in the repository and distributed "
                 "only as this release asset; never force-add them to git. "
                 "Final GRU weights per docs/PREREGISTRATION.md 4.2 are "
                 "included when present and checksum-verified."),
    }
    manifest_bytes = (json.dumps(manifest_doc, indent=2, sort_keys=True)
                      + "\n").encode("utf-8")

    blobs = {rel: src.read_bytes() for rel, src in payload.items()}
    blobs["MANIFEST.json"] = manifest_bytes
    sums = "".join(
        f"{hashlib.sha256(blobs[rel]).hexdigest()}  {rel}\n"
        for rel in sorted(blobs))
    blobs["SHA256SUMS"] = sums.encode("utf-8")

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w",
                      format=tarfile.USTAR_FORMAT) as tar:
        for rel in sorted(blobs):
            data = blobs[rel]
            info = tarfile.TarInfo(f"{TOP_DIR}/{rel}")
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(data))
    gz_buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=gz_buf,
                       compresslevel=9, mtime=0) as gz:
        gz.write(tar_buf.getvalue())
    asset_bytes = gz_buf.getvalue()
    asset_sha = hashlib.sha256(asset_bytes).hexdigest()

    out_dir.mkdir(parents=True, exist_ok=True)
    asset_path = out_dir / ASSET_NAME
    sidecar_path = out_dir / (ASSET_NAME + ".sha256")
    asset_path.write_bytes(asset_bytes)
    sidecar_path.write_text(f"{asset_sha}  {ASSET_NAME}\n", encoding="utf-8")
    return {"asset": str(asset_path), "sidecar": str(sidecar_path),
            "sha256": asset_sha, "bytes": len(asset_bytes),
            "contents": sorted(blobs), "median_pose": median_status,
            "git_commit": head}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out", default=None,
                    help="output directory (default: <root>/dist/release, "
                         "git-ignored)")
    ap.add_argument("--median-pose", default=None,
                    help="path to an extracted median-pose artefact "
                         "(.npz/.json/.npy) to include; default: include "
                         "models/median_pose.npz|.json if present, else "
                         "record it as absent")
    args = ap.parse_args(argv)
    result = build(root=Path(args.root), out_dir=args.out,
                   median_pose=args.median_pose)
    print(f"asset:   {result['asset']} ({result['bytes']} bytes)")
    print(f"sha256:  {result['sha256']}")
    print(f"sidecar: {result['sidecar']}")
    print(f"median_pose: {result['median_pose']['status']}")
    if result["median_pose"]["status"] == "absent":
        print("WARNING: no median-pose artefact included (none exists yet); "
              "see MANIFEST.json in the tarball and "
              "docs/PREREGISTRATION.md section 4.1")
    print("contents:")
    for rel in result["contents"]:
        print(f"  {TOP_DIR}/{rel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
