"""Preregistration-package builder tests.

The builder must be deterministic (byte-identical tarball on rebuild),
include exactly the declared contents, hash every included file in
MANIFEST.json / SHA256SUMS, inventory every bracketed placeholder in
docs/PREREGISTRATION.md with an owner (and nothing that is merely a
markdown link, a channel list, or a confidence interval), refuse a
frozen config the repo manifest disowns, refuse unignored in-repo
output, and refuse strict builds while placeholders remain. The
package must never claim to be registered.

No dataset and no GPU needed; no network is touched.
"""
import hashlib
import importlib.util
import json
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def _load_module(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pkg = _load_module("package_preregistration")

EXPECTED_CONTENTS = {
    "ANALYSIS_PLAN_CHECKLIST.md",
    "MANIFEST.json",
    "OSF_SUBMISSION_INSTRUCTIONS.md",
    "PLACEHOLDER_INVENTORY.json",
    "PLACEHOLDER_INVENTORY.md",
    "README_PACKAGE.md",
    "SHA256SUMS",
    "docs/DATASET_CARD.md",
    "docs/HONESTY.md",
    "docs/MODEL_CARD.md",
    "docs/PREREGISTRATION.md",
    "results/SHA256SUMS",
    "results/frozen_config.json",
}

SYNTHETIC_PREREG = """\
# Preregistration: synthetic

**Status: DRAFT v1.0, written for tests.** Channels [2, 3, 6],
participants [5, 14, 15], CI [+0.09, +0.46], see
[`HONESTY.md`](HONESTY.md).

## 5. Participants

Recruit from [population/source --
fill in], aiming for balance.

## 11. Ethics

- Approval from [institutional ethics committee -- name/approval
  number to fill in] before recruitment.
- Compensation [amount/terms -- fill in], not contingent on session 2.
- Storage location, retention period, and applicable law [fill in].
- Funding, conflicts of interest, and author contributions:
  [fill in before registration].
"""


def _make_repo(tmp_path, prereg=SYNTHETIC_PREREG):
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    (root / "results").mkdir()
    (root / "docs" / "PREREGISTRATION.md").write_text(prereg)
    for name in ("HONESTY.md", "MODEL_CARD.md", "DATASET_CARD.md"):
        (root / "docs" / name).write_text(f"# {name}\n")
    config = b'{"alpha": 100.0}\n'
    (root / "results" / "frozen_config.json").write_bytes(config)
    digest = hashlib.sha256(config).hexdigest()
    (root / "results" / "SHA256SUMS").write_text(
        f"{digest}  results/frozen_config.json\n")
    return root


def _extract(asset_path):
    with tarfile.open(asset_path, "r:gz") as tar:
        members = tar.getmembers()
        blobs = {}
        for member in members:
            assert member.isfile(), member.name
            assert member.mtime == 0 and member.uid == 0 and member.gid == 0
            assert member.name.startswith(pkg.TOP_DIR + "/")
            blobs[member.name[len(pkg.TOP_DIR) + 1:]] = \
                tar.extractfile(member).read()
    return blobs


# --- placeholder extraction ----------------------------------------------

def test_extract_placeholders_ignores_links_lists_and_cis():
    found = pkg.extract_placeholders(SYNTHETIC_PREREG)
    # 5 real placeholders; [2, 3, 6], [5, 14, 15], [+0.09, +0.46] and
    # the HONESTY.md markdown link must not be counted.
    assert len(found) == 5
    assert [p["index"] for p in found] == [1, 2, 3, 4, 5]
    # Multi-line placeholders are joined and span both lines.
    assert found[0]["text"] == "population/source -- fill in"
    assert found[0]["line_end"] == found[0]["line_start"] + 1
    assert found[0]["section"] == "5. Participants"
    assert "ethics committee" in found[1]["who_fills"]
    assert "funder" in found[2]["who_fills"]
    # Bare "[fill in]" items take their owner from preceding prose.
    assert "data-protection" in found[3]["who_fills"]
    assert "co-authors/funder" in found[4]["who_fills"]
    assert all(p["who_fills"] for p in found)


def test_extract_placeholders_none_when_filled():
    assert pkg.extract_placeholders(
        "# Done\n\nChannels [2, 3, 6]; see [x](y.md).\n") == []


def test_real_preregistration_placeholders_all_owned():
    text = (ROOT / "docs" / "PREREGISTRATION.md").read_text()
    found = pkg.extract_placeholders(text)
    # Count is whatever the draft currently carries; every entry must
    # be a genuine fill-in with a section, context and an owner.
    for p in found:
        assert "fill in" in p["text"].lower()
        assert p["section"] and p["context_before"] and p["who_fills"]
        assert 1 <= p["line_start"] <= p["line_end"]


# --- bundle contents, manifest, determinism -------------------------------

def test_build_synthetic_bundle_contents_and_hashes(tmp_path):
    root = _make_repo(tmp_path)
    result = pkg.build(root=root, out_dir=tmp_path / "out")
    assert result["placeholder_count"] == 5
    assert result["registration_ready"] is False
    assert set(result["contents"]) == EXPECTED_CONTENTS

    asset = Path(result["asset"])
    assert asset.name == pkg.ASSET_NAME
    assert hashlib.sha256(asset.read_bytes()).hexdigest() == result["sha256"]
    assert result["bytes"] == asset.stat().st_size
    sidecar = Path(result["sidecar"]).read_text()
    assert sidecar == f"{result['sha256']}  {pkg.ASSET_NAME}\n"

    blobs = _extract(asset)
    assert set(blobs) == EXPECTED_CONTENTS
    # Source files are verbatim copies.
    for rel in pkg.SOURCE_RELS:
        assert blobs[rel] == (root / rel).read_bytes(), rel

    manifest = json.loads(blobs["MANIFEST.json"])
    assert manifest["registered"] is False
    assert manifest["registration_ready"] is False
    assert manifest["placeholder_count"] == 5
    assert "git_commit" in manifest
    # MANIFEST.json hashes every other file; SHA256SUMS also covers
    # MANIFEST.json, so every file is hashed somewhere.
    assert set(manifest["files"]) == EXPECTED_CONTENTS - {
        "MANIFEST.json", "SHA256SUMS"}
    for rel, entry in manifest["files"].items():
        assert entry["sha256"] == hashlib.sha256(blobs[rel]).hexdigest()
        assert entry["bytes"] == len(blobs[rel])
    sums = dict(
        line.split("  ", 1)[::-1]
        for line in blobs["SHA256SUMS"].decode().splitlines())
    assert set(sums) == EXPECTED_CONTENTS - {"SHA256SUMS"}
    for rel, digest in sums.items():
        assert digest == hashlib.sha256(blobs[rel]).hexdigest()

    inventory = json.loads(blobs["PLACEHOLDER_INVENTORY.json"])
    assert inventory["placeholder_count"] == 5
    assert len(inventory["placeholders"]) == 5
    readme = blobs["README_PACKAGE.md"].decode()
    assert "NOT REGISTERED" in readme
    assert "not a preregistration" in readme
    osf = blobs["OSF_SUBMISSION_INSTRUCTIONS.md"].decode()
    assert "not registration" in osf and "DOI" in osf
    checklist = " ".join(blobs["ANALYSIS_PLAN_CHECKLIST.md"].decode().split())
    assert "H1" in checklist and "the protocol governs" in checklist


def test_build_is_deterministic(tmp_path):
    root = _make_repo(tmp_path)
    first = pkg.build(root=root, out_dir=tmp_path / "out1")
    second = pkg.build(root=root, out_dir=tmp_path / "out2")
    assert first["sha256"] == second["sha256"]
    assert Path(first["asset"]).read_bytes() == \
        Path(second["asset"]).read_bytes()


def test_build_real_repo_deterministic_and_consistent(tmp_path):
    first = pkg.build(root=ROOT, out_dir=tmp_path / "out1")
    second = pkg.build(root=ROOT, out_dir=tmp_path / "out2")
    assert first["sha256"] == second["sha256"]
    assert set(first["contents"]) == EXPECTED_CONTENTS
    text = (ROOT / "docs" / "PREREGISTRATION.md").read_text()
    assert first["placeholder_count"] == len(pkg.extract_placeholders(text))
    assert first["registration_ready"] is (first["placeholder_count"] == 0)
    blobs = _extract(Path(first["asset"]))
    manifest = json.loads(blobs["MANIFEST.json"])
    assert manifest["git_commit"] == first["git_commit"]
    assert manifest["registered"] is False


# --- refusals --------------------------------------------------------------

def test_strict_refuses_while_placeholders_remain(tmp_path):
    root = _make_repo(tmp_path)
    with pytest.raises(SystemExit, match="strict mode"):
        pkg.build(root=root, out_dir=tmp_path / "out", strict=True)
    assert not (tmp_path / "out" / pkg.ASSET_NAME).exists()


def test_strict_builds_once_placeholders_filled(tmp_path):
    filled = SYNTHETIC_PREREG.replace(
        "[population/source --\nfill in]", "the university")
    for bracket in ("[institutional ethics committee -- name/approval\n"
                    "  number to fill in]",
                    "[amount/terms -- fill in]", "[fill in]",
                    "[fill in before registration]"):
        filled = filled.replace(bracket, "recorded")
    root = _make_repo(tmp_path, prereg=filled)
    result = pkg.build(root=root, out_dir=tmp_path / "out", strict=True)
    assert result["placeholder_count"] == 0
    assert result["registration_ready"] is True
    blobs = _extract(Path(result["asset"]))
    assert b"No bracketed placeholders remain" in \
        blobs["PLACEHOLDER_INVENTORY.md"]


def test_refuses_config_disowned_by_repo_manifest(tmp_path):
    root = _make_repo(tmp_path)
    (root / "results" / "frozen_config.json").write_bytes(b'{"alpha": 1}\n')
    with pytest.raises(SystemExit, match="checksum mismatch"):
        pkg.build(root=root, out_dir=tmp_path / "out")
    assert not (tmp_path / "out" / pkg.ASSET_NAME).exists()


def test_refuses_missing_required_file(tmp_path):
    root = _make_repo(tmp_path)
    (root / "docs" / "MODEL_CARD.md").unlink()
    with pytest.raises(SystemExit, match="missing required file"):
        pkg.build(root=root, out_dir=tmp_path / "out")


def test_refuses_unignored_in_repo_output(tmp_path):
    root = _make_repo(tmp_path)
    with pytest.raises(SystemExit, match="unignored"):
        pkg.build(root=root, out_dir=root / "package-out")
    # dist/ is the known-ignored in-repo location.
    result = pkg.build(root=root, out_dir=root / "dist" / "preregistration")
    assert Path(result["asset"]).is_file()


def test_main_reports_not_registered(tmp_path, capsys):
    root = _make_repo(tmp_path)
    rc = pkg.main(["--root", str(root), "--out", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "NOT REGISTERED" in out
    assert "WARNING: placeholders remain" in out
    assert "placeholders: 5" in out
