#!/usr/bin/env python3
"""Verify (or regenerate) the machine-readable SHA-256 manifest.

The manifest is ``results/SHA256SUMS`` in GNU coreutils format
(``<sha256>  <path-relative-to-repo-root>``), so it can also be checked
with ``sha256sum -c results/SHA256SUMS`` from the repository root.
It covers the frozen configuration, all pipeline code in ``src/`` and
``scripts/``, every tracked ``results/*.json``, ``requirements.txt``,
and the git-ignored frozen ridge weights in ``models/``.

Modes (stdlib only, no dataset / GPU needed):

    python3 scripts/verify_checksums.py
        Verify. Tracked files must exist and match. Frozen weights are
        verified if present and reported as SKIP if absent (a fresh
        checkout has no ``models/``; that alone is not a failure).

    python3 scripts/verify_checksums.py --require-weights
        Strict: absent frozen weights are a failure. Use this before
        packaging release assets or registering the preregistration.

    python3 scripts/verify_checksums.py --write
        Regenerate the manifest from EXPECTED_PATHS. Requires every
        file, weights included, to be present. If the weights are not
        on this machine, add ``--preserve-missing-weights`` to carry
        the existing ``models/`` lines over verbatim instead of
        dropping them; that flag never invents a hash.

Editing any covered file without regenerating the manifest (and, for
files frozen in docs/PREREGISTRATION.md section 3, without an
amendment-log entry) makes verification fail. That is the point.
"""
import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_REL = "results/SHA256SUMS"

# Every path the manifest must cover, repo-relative, sorted. Adding a
# script / results JSON without adding it here (and regenerating) is
# caught by tests/test_checksums_manifest.py.
EXPECTED_PATHS = [
    "models/final_gru/gru3_clean_seed0.npz",
    "models/final_gru/gru3_clean_seed1.npz",
    "models/final_gru/gru3_clean_seed2.npz",
    "models/final_gru/gru7_seed0.npz",
    "models/final_gru/gru7_seed1.npz",
    "models/final_gru/gru7_seed2.npz",
    "models/frozen_ridge3.npz",
    "models/frozen_ridge7.npz",
    "requirements.txt",
    "results/dead_channel_robustness.json",
    "results/dead_detection_validation.json",
    "results/demo_dev.json",
    "results/dev_results.json",
    "results/e2e_latency.json",
    "results/e2e_latency_laptop.json",
    "results/error_analysis.json",
    "results/final_gru_freeze.json",
    "results/frozen_config.json",
    "results/index_joint_experiment.json",
    "results/index_latency150.json",
    "results/index_within_activity.json",
    "results/index_within_activity_v2.json",
    "results/intermittent_dropout_validation.json",
    "results/latency_results.json",
    "results/median_pose.json",
    "results/reattachment_augmentation.json",
    "results/reattachment_proxy.json",
    "results/session_robustness.json",
    "results/test_results.json",
    "results/unseen_activity_results.json",
    "results/v2_3ch_clean_results.json",
    "results/v2_7ch_multiseed_results.json",
    "results/v2_dev_results.json",
    "scripts/dead_channel_robustness.py",
    "scripts/dead_detection_validation.py",
    "scripts/e2e_latency.py",
    "scripts/error_analysis.py",
    "scripts/evaluate_test.py",
    "scripts/export_v2_demo.py",
    "scripts/extract_median_pose.py",
    "scripts/extract_v2_3ch_clean_features.py",
    "scripts/extract_v2_features.py",
    "scripts/index_joint_experiment.py",
    "scripts/index_latency150.py",
    "scripts/index_within_activity.py",
    "scripts/index_within_activity_v2.py",
    "scripts/intermittent_dropout_validation.py",
    "scripts/latency_benchmark.py",
    "scripts/package_preregistration.py",
    "scripts/package_release_assets.py",
    "scripts/reattachment_augmentation.py",
    "scripts/reattachment_proxy.py",
    "scripts/run_dev.py",
    "scripts/session_robustness.py",
    "scripts/train_final_gru.py",
    "scripts/train_v2_3ch_clean_loso.py",
    "scripts/train_v2_7ch_multiseed_loso.py",
    "scripts/train_v2_loso.py",
    "scripts/unseen_activity_eval.py",
    "scripts/verify_checksums.py",
    "src/config.py",
    "src/dead_channel.py",
    "src/decoder.py",
    "src/features.py",
    "src/loader.py",
]

WEIGHT_PATHS = [p for p in EXPECTED_PATHS if p.startswith("models/")]

_LINE_RE = re.compile(r"^([0-9a-f]{64})  (\S.*)$")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_manifest(text):
    """Parse GNU-format manifest text -> {path: sha256}. Strict:
    malformed lines, duplicates, absolute paths and ``..`` are errors."""
    entries = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        m = _LINE_RE.match(line)
        if not m:
            raise ValueError(f"manifest line {lineno} malformed: {line!r}")
        digest, rel = m.groups()
        if rel.startswith("/") or ".." in Path(rel).parts:
            raise ValueError(f"manifest line {lineno} unsafe path: {rel!r}")
        if rel in entries:
            raise ValueError(f"manifest line {lineno} duplicate path: {rel!r}")
        entries[rel] = digest
    if not entries:
        raise ValueError("manifest is empty")
    return entries


def load_manifest(root=ROOT, manifest_rel=MANIFEST_REL):
    path = Path(root) / manifest_rel
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    return parse_manifest(path.read_text(encoding="utf-8"))


def verify(root=ROOT, manifest_rel=MANIFEST_REL, require_weights=False):
    """Return (ok, skipped, failures): lists of repo-relative paths /
    failure strings. Weights absent -> skipped, unless require_weights.
    Every other absent or mismatched file is a failure, as is a
    manifest whose path set differs from EXPECTED_PATHS."""
    root = Path(root)
    entries = load_manifest(root, manifest_rel)
    ok, skipped, failures = [], [], []
    if sorted(entries) != sorted(EXPECTED_PATHS):
        missing = sorted(set(EXPECTED_PATHS) - set(entries))
        extra = sorted(set(entries) - set(EXPECTED_PATHS))
        failures.append(
            f"manifest path set != EXPECTED_PATHS (missing={missing} extra={extra})"
        )
    for rel in sorted(entries):
        path = root / rel
        if not path.is_file():
            if rel in WEIGHT_PATHS and not require_weights:
                skipped.append(rel)
            else:
                failures.append(f"MISSING {rel}")
            continue
        actual = sha256_file(path)
        if actual != entries[rel]:
            failures.append(
                f"MISMATCH {rel}: manifest {entries[rel]} actual {actual}"
            )
        else:
            ok.append(rel)
    return ok, skipped, failures


def write_manifest(root=ROOT, manifest_rel=MANIFEST_REL,
                   preserve_missing_weights=False):
    """Regenerate the manifest from EXPECTED_PATHS. Returns the dict
    written. Refuses to drop or invent weight hashes: absent weights
    abort unless preserve_missing_weights carries the existing
    manifest's models/ lines over verbatim."""
    root = Path(root)
    entries = {}
    existing = {}
    if preserve_missing_weights:
        try:
            existing = load_manifest(root, manifest_rel)
        except FileNotFoundError:
            existing = {}
    for rel in EXPECTED_PATHS:
        path = root / rel
        if path.is_file():
            entries[rel] = sha256_file(path)
        elif rel in WEIGHT_PATHS and preserve_missing_weights and rel in existing:
            entries[rel] = existing[rel]
        else:
            raise FileNotFoundError(
                f"cannot write manifest, missing {rel}"
                + (" (use --preserve-missing-weights to carry the existing "
                   "models/ lines over, or restore the weights first)"
                   if rel in WEIGHT_PATHS else "")
            )
    text = "".join(f"{entries[rel]}  {rel}\n" for rel in sorted(entries))
    dest = root / manifest_rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dest)
    return entries


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(ROOT),
                    help="repository root (default: parent of scripts/)")
    ap.add_argument("--manifest", default=MANIFEST_REL,
                    help=f"manifest path relative to root (default {MANIFEST_REL})")
    ap.add_argument("--require-weights", action="store_true",
                    help="fail if the git-ignored frozen weights are absent "
                         "(default: report them as SKIP)")
    ap.add_argument("--write", action="store_true",
                    help="regenerate the manifest instead of verifying")
    ap.add_argument("--preserve-missing-weights", action="store_true",
                    help="with --write: carry existing models/ lines over "
                         "verbatim when the weights are absent locally")
    args = ap.parse_args(argv)
    root = Path(args.root)

    try:
        if args.write:
            entries = write_manifest(
                root, args.manifest,
                preserve_missing_weights=args.preserve_missing_weights)
            print(f"wrote {args.manifest}: {len(entries)} entries")
            return 0
        ok, skipped, failures = verify(
            root, args.manifest, require_weights=args.require_weights)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    for rel in skipped:
        print(f"SKIP (absent, git-ignored weights) {rel}")
    for failure in failures:
        print(failure, file=sys.stderr)
    print(f"checksums: {len(ok)} ok, {len(skipped)} skipped, "
          f"{len(failures)} failed")
    if skipped and not failures:
        print("note: frozen weights were not verified on this machine; "
              "use --require-weights where they must be present")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
