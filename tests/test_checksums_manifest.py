"""Checksums-manifest and release-asset tests.

results/SHA256SUMS must cover the frozen config, all pipeline code,
every tracked results JSON and the git-ignored frozen weights; the
preregistration hash table must agree with it; tracked files must
match their hashes (weights too, when present -- CI has no models/,
so absence there is a skip, never a silent pass of a wrong hash).
The release-asset builder must be deterministic, include exactly the
declared contents, record the median pose as absent when it is, and
refuse unverified weights or unignored in-repo output.

No dataset and no GPU needed.
"""
import hashlib
import importlib.util
import io
import json
import re
import subprocess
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


verify_mod = _load_module("verify_checksums")
package_mod = _load_module("package_release_assets")

OLD_TRAIN_V2_HASH = (
    "7caed730ddecb5de219868b49ddaab028bceeff52d69d6be027558916722ca3b")
NEW_TRAIN_V2_HASH = (
    "2e475eb759bd083bdf6e5c8492618a2dd10b4143dea316477590f062ac0c79c1")


def _manifest():
    return verify_mod.load_manifest(ROOT)


# --- manifest coverage and consistency -----------------------------------

def test_manifest_covers_expected_and_all_code_and_results():
    entries = _manifest()
    assert sorted(entries) == sorted(verify_mod.EXPECTED_PATHS)
    assert len(entries) == 60
    # Every code file and tracked results JSON on disk is covered, so
    # adding one without updating the manifest fails here.
    on_disk = (
        {f"src/{p.name}" for p in (ROOT / "src").glob("*.py")}
        | {f"scripts/{p.name}" for p in (ROOT / "scripts").glob("*.py")}
        | {f"results/{p.name}" for p in (ROOT / "results").glob("*.json")}
    )
    assert on_disk <= set(entries), sorted(on_disk - set(entries))
    for rel in ("results/frozen_config.json", "requirements.txt",
                "models/frozen_ridge7.npz", "models/frozen_ridge3.npz"):
        assert rel in entries
    # Sorted, GNU-format lines (sha256sum -c compatible).
    lines = (ROOT / "results" / "SHA256SUMS").read_text().splitlines()
    assert lines == sorted(lines, key=lambda ln: ln.split("  ", 1)[1])
    for line in lines:
        assert re.fullmatch(r"[0-9a-f]{64}  \S+", line), line


def test_tracked_files_match_manifest_weights_match_if_present():
    ok, skipped, failures = verify_mod.verify(ROOT)
    assert failures == []
    # Only the git-ignored weights may be skipped, and only if absent.
    assert set(skipped) <= set(verify_mod.WEIGHT_PATHS)
    for rel in verify_mod.WEIGHT_PATHS:
        if (ROOT / rel).is_file():
            assert rel in ok and rel not in skipped
        else:
            assert rel in skipped
    assert len(ok) + len(skipped) == 60


def test_verify_cli_default_and_strict_modes():
    base = [sys.executable, str(ROOT / "scripts" / "verify_checksums.py")]
    proc = subprocess.run(base, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    strict = subprocess.run(base + ["--require-weights"],
                            capture_output=True, text=True)
    weights_present = all((ROOT / rel).is_file()
                          for rel in verify_mod.WEIGHT_PATHS)
    assert strict.returncode == (0 if weights_present else 1)


def test_preregistration_hash_table_matches_manifest():
    text = (ROOT / "docs" / "PREREGISTRATION.md").read_text(encoding="utf-8")
    table = dict(re.findall(r"\| `([^`]+)`(?: \(prior evidence\))? \| "
                            r"`([0-9a-f]{64})` \|", text))
    assert len(table) == 24
    entries = _manifest()
    for rel, digest in table.items():
        assert entries[rel] == digest, rel
    # The corrected hash is in the table; the stale one survives only
    # in the amendment log explaining the correction.
    assert table["scripts/train_v2_loso.py"] == NEW_TRAIN_V2_HASH
    assert text.count(OLD_TRAIN_V2_HASH) == 1
    assert text.index(OLD_TRAIN_V2_HASH) > text.index("### Amendment log")
    assert "2026-12-22" in text[text.index("### Amendment log"):]
    assert "f28f9f622cfab8488415b14ed5f64227c0dfed92" in text


def test_parse_manifest_rejects_malformed_duplicate_and_unsafe():
    good = "a" * 64 + "  results/frozen_config.json\n"
    assert verify_mod.parse_manifest(good)
    for bad in ("not a hash line\n",
                good + good,
                "a" * 64 + "  /etc/passwd\n",
                "a" * 64 + "  ../outside.txt\n",
                ""):
        with pytest.raises(ValueError):
            verify_mod.parse_manifest(bad)


def test_verify_skip_vs_strict_and_tamper(tmp_path):
    # Minimal fake repo: all EXPECTED files present except weights.
    for rel in verify_mod.EXPECTED_PATHS:
        if rel in verify_mod.WEIGHT_PATHS:
            continue
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"content of {rel}\n")
    # Seed weight hashes via preserve mode from a hand-written manifest.
    seed = {rel: "b" * 64 for rel in verify_mod.WEIGHT_PATHS}
    (tmp_path / "results").mkdir(exist_ok=True)
    (tmp_path / "results" / "SHA256SUMS").write_text(
        "".join(f"{h}  {rel}\n" for rel, h in seed.items()))
    verify_mod.write_manifest(tmp_path, preserve_missing_weights=True)

    ok, skipped, failures = verify_mod.verify(tmp_path)
    assert failures == [] and sorted(skipped) == verify_mod.WEIGHT_PATHS
    _, _, failures = verify_mod.verify(tmp_path, require_weights=True)
    assert len(failures) == len(verify_mod.WEIGHT_PATHS) and all("MISSING" in f for f in failures)

    (tmp_path / "src" / "config.py").write_text("tampered\n")
    _, _, failures = verify_mod.verify(tmp_path)
    assert any("MISMATCH src/config.py" in f for f in failures)

    # --write without weights and without preserve must refuse.
    with pytest.raises(FileNotFoundError):
        verify_mod.write_manifest(tmp_path)


# --- release-asset packaging ----------------------------------------------

def _fake_repo(tmp_path, median=False):
    root = tmp_path / "repo"
    files = {
        "LICENSE": b"license text\n",
        "models/frozen_ridge7.npz": b"fake ridge7 weights",
        "models/frozen_ridge3.npz": b"fake ridge3 weights",
        "results/frozen_config.json": b'{"alpha": 100}\n',
    }
    if median:
        files["models/median_pose.json"] = b"[0.0, 1.0]\n"
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    entries = {rel: hashlib.sha256(data).hexdigest()
               for rel, data in files.items()
               if rel != "LICENSE" and "median" not in rel}
    (root / "results" / "SHA256SUMS").write_text(
        "".join(f"{h}  {rel}\n" for rel, h in sorted(entries.items())))
    return root


def _tar_contents(asset_path):
    with tarfile.open(asset_path, "r:gz") as tar:
        return {m.name: tar.extractfile(m).read()
                for m in tar.getmembers() if m.isfile()}


def test_package_deterministic_exact_contents_median_absent(tmp_path):
    root = _fake_repo(tmp_path)
    out1, out2 = tmp_path / "out1", tmp_path / "out2"
    r1 = package_mod.build(root=root, out_dir=out1)
    r2 = package_mod.build(root=root, out_dir=out2)
    assert Path(r1["asset"]).read_bytes() == Path(r2["asset"]).read_bytes()
    assert r1["sha256"] == r2["sha256"]
    assert Path(r1["asset"]).name == "myogenesis-frozen-ridge-v1.tar.gz"
    sidecar = Path(r1["sidecar"]).read_text()
    assert sidecar == f"{r1['sha256']}  myogenesis-frozen-ridge-v1.tar.gz\n"

    contents = _tar_contents(r1["asset"])
    top = "myogenesis-frozen-ridge-v1/"
    assert sorted(contents) == sorted(top + rel for rel in [
        "LICENSE", "MANIFEST.json", "SHA256SUMS",
        "models/frozen_ridge3.npz", "models/frozen_ridge7.npz",
        "results/SHA256SUMS", "results/frozen_config.json"])
    manifest = json.loads(contents[top + "MANIFEST.json"])
    assert manifest["median_pose"]["status"] == "absent"
    assert "y_mu" in manifest["median_pose"]["note"]
    # Internal SHA256SUMS verifies every other file in the tarball.
    sums = verify_mod.parse_manifest(contents[top + "SHA256SUMS"].decode())
    assert set(sums) == {name[len(top):] for name in contents} - {"SHA256SUMS"}
    for rel, digest in sums.items():
        assert hashlib.sha256(contents[top + rel]).hexdigest() == digest


def test_package_includes_median_pose_when_present(tmp_path):
    root = _fake_repo(tmp_path, median=True)
    result = package_mod.build(root=root, out_dir=tmp_path / "out")
    assert result["median_pose"]["status"] == "included"
    contents = _tar_contents(result["asset"])
    assert ("myogenesis-frozen-ridge-v1/models/median_pose.json"
            in contents)


def test_package_refuses_tampered_weights_and_unignored_out(tmp_path):
    root = _fake_repo(tmp_path)
    (root / "models" / "frozen_ridge7.npz").write_bytes(b"tampered")
    with pytest.raises(SystemExit, match="checksum mismatch"):
        package_mod.build(root=root, out_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()

    root = _fake_repo(tmp_path / "second")
    with pytest.raises(SystemExit, match="unignored"):
        package_mod.build(root=root, out_dir=root / "release-assets")
    # dist/ is the known git-ignored in-repo location.
    result = package_mod.build(root=root, out_dir=root / "dist" / "release")
    assert Path(result["asset"]).is_file()


def test_real_weights_package_if_present(tmp_path):
    if not all((ROOT / rel).is_file() for rel in verify_mod.WEIGHT_PATHS):
        pytest.skip("frozen weights absent on this machine (git-ignored)")
    # allow_dirty: this test checks bundle contents, not provenance
    # (tests/test_package_release_provenance.py covers refusal), and
    # must also pass from a dirty development tree.
    result = package_mod.build(root=ROOT, out_dir=tmp_path / "out",
                               allow_dirty=True)
    contents = _tar_contents(result["asset"])
    entries = _manifest()
    for rel in verify_mod.WEIGHT_PATHS + ["results/frozen_config.json"]:
        data = contents[f"myogenesis-frozen-ridge-v1/{rel}"]
        assert hashlib.sha256(data).hexdigest() == entries[rel]
    # No median artefact exists yet; the asset must say so, not invent one.
    if not any((ROOT / rel).is_file()
               for rel in package_mod.MEDIAN_CANDIDATES):
        assert result["median_pose"]["status"] == "absent"
        assert not any("median_pose" in name for name in contents)
