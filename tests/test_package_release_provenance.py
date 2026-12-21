"""Release-bundle provenance tests (round 9).

Regression: the shipped bundle's MANIFEST.json claimed
git_commit=8ada05f with dirty=true while HEAD had moved to 89799e9 --
it was built before committing, so the manifest named a commit that
did not contain the packaged inputs. The builder must now refuse a
dirty *tracked* tree (anywhere in the repo, not just payload paths),
allow and record untracked files, and mark the --allow-dirty escape
clearly in the manifest. Outside a git checkout, provenance is
recorded as unknown, never as clean.

No dataset, no GPU; builds use fake weights in a temp git repo.
"""
import hashlib
import importlib.util
import json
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


package_mod = _load_module("package_release_assets")


def _git(root, *args):
    proc = subprocess.run(["git", "-C", str(root), *args],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def _fake_repo(tmp_path, commit=True):
    """Minimal packageable repo; weights git-ignored, rest tracked."""
    root = tmp_path / "repo"
    files = {
        ".gitignore": b"models/\ndist/\n",
        "LICENSE": b"license text\n",
        "notes.txt": b"tracked, not packaged\n",
        "models/frozen_ridge7.npz": b"fake ridge7 weights",
        "models/frozen_ridge3.npz": b"fake ridge3 weights",
        "results/frozen_config.json": b'{"alpha": 100}\n',
    }
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    entries = {rel: hashlib.sha256(files[rel]).hexdigest() for rel in (
        "models/frozen_ridge7.npz", "models/frozen_ridge3.npz",
        "results/frozen_config.json")}
    (root / "results" / "SHA256SUMS").write_text(
        "".join(f"{h}  {rel}\n" for rel, h in sorted(entries.items())))
    if commit:
        _git(root, "init", "-q")
        _git(root, "config", "user.email", "test@example.invalid")
        _git(root, "config", "user.name", "Provenance Test")
        _git(root, "add", "-A")
        _git(root, "commit", "-qm", "fake repo")
    return root


def _manifest_of(asset_path):
    with tarfile.open(asset_path, "r:gz") as tar:
        member = tar.getmember(
            "myogenesis-frozen-ridge-v1/MANIFEST.json")
        return json.loads(tar.extractfile(member).read())


def test_clean_tree_with_untracked_builds_and_records(tmp_path):
    root = _fake_repo(tmp_path)
    (root / "scratch.txt").write_text("untracked\n")
    (root / "scratch-dir").mkdir()
    (root / "scratch-dir" / "a.txt").write_text("untracked nested\n")

    r1 = package_mod.build(root=root, out_dir=tmp_path / "out1")
    r2 = package_mod.build(root=root, out_dir=tmp_path / "out2")
    # Deterministic for same HEAD + same untracked set.
    assert Path(r1["asset"]).read_bytes() == Path(r2["asset"]).read_bytes()

    manifest = _manifest_of(r1["asset"])
    assert manifest["git_commit"] == _git(root, "rev-parse", "HEAD")
    assert manifest["git_tracked_dirty"] is False
    assert manifest["git_tracked_dirty_files"] == []
    # Nested untracked files are listed individually, sorted;
    # git-ignored weights/dist never appear.
    assert manifest["git_untracked_files"] == [
        "scratch-dir/a.txt", "scratch.txt"]
    assert manifest["git_allow_dirty"] is False
    assert manifest["git_provenance"] == "clean"
    assert "git_payload_dirty" not in manifest
    assert r1["git_tracked_dirty"] is False
    assert r1["git_untracked_files"] == manifest["git_untracked_files"]


@pytest.mark.parametrize("mutate", ["unstaged", "staged", "deleted",
                                    "renamed", "new-tracked"])
def test_dirty_tracked_tree_refused_and_writes_nothing(tmp_path, mutate):
    root = _fake_repo(tmp_path)
    if mutate == "unstaged":
        (root / "notes.txt").write_text("edited after commit\n")
        dirty = ["notes.txt"]
    elif mutate == "staged":
        (root / "notes.txt").write_text("edited and staged\n")
        _git(root, "add", "notes.txt")
        dirty = ["notes.txt"]
    elif mutate == "deleted":
        (root / "notes.txt").unlink()
        dirty = ["notes.txt"]
    elif mutate == "renamed":
        _git(root, "mv", "notes.txt", "renamed.txt")
        dirty = ["renamed.txt"]
    else:  # new file staged for its first commit is tracked-dirty
        (root / "added.txt").write_text("staged new file\n")
        _git(root, "add", "added.txt")
        dirty = ["added.txt"]

    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="dirty tracked git tree"):
        package_mod.build(root=root, out_dir=out)
    assert not out.exists()

    prov = package_mod._git_provenance(root)
    assert prov["git_tracked_dirty"] is True
    assert prov["git_tracked_dirty_files"] == dirty
    assert prov["git_untracked_files"] == []


def test_allow_dirty_escape_is_clearly_marked(tmp_path):
    root = _fake_repo(tmp_path)
    (root / "notes.txt").write_text("edited after commit\n")
    (root / "scratch.txt").write_text("untracked\n")

    result = package_mod.build(root=root, out_dir=tmp_path / "out",
                               allow_dirty=True)
    manifest = _manifest_of(result["asset"])
    assert manifest["git_commit"] == _git(root, "rev-parse", "HEAD")
    assert manifest["git_tracked_dirty"] is True
    assert manifest["git_tracked_dirty_files"] == ["notes.txt"]
    assert manifest["git_untracked_files"] == ["scratch.txt"]
    assert manifest["git_allow_dirty"] is True
    assert manifest["git_provenance"] == "dirty-allowed-by---allow-dirty"
    assert result["git_provenance"] == manifest["git_provenance"]


def test_allow_dirty_on_clean_tree_still_records_clean(tmp_path):
    root = _fake_repo(tmp_path)
    result = package_mod.build(root=root, out_dir=tmp_path / "out",
                               allow_dirty=True)
    manifest = _manifest_of(result["asset"])
    assert manifest["git_tracked_dirty"] is False
    assert manifest["git_allow_dirty"] is True
    assert manifest["git_provenance"] == "clean"


def test_non_git_tree_provenance_unknown_never_clean(tmp_path):
    root = _fake_repo(tmp_path, commit=False)
    result = package_mod.build(root=root, out_dir=tmp_path / "out")
    manifest = _manifest_of(result["asset"])
    assert manifest["git_commit"] is None
    assert manifest["git_tracked_dirty"] is None
    assert manifest["git_tracked_dirty_files"] is None
    assert manifest["git_untracked_files"] is None
    assert manifest["git_provenance"].startswith("unknown")


def test_cli_refuses_dirty_then_allow_dirty_warns(tmp_path):
    root = _fake_repo(tmp_path)
    (root / "notes.txt").write_text("edited after commit\n")
    base = [sys.executable,
            str(ROOT / "scripts" / "package_release_assets.py"),
            "--root", str(root), "--out", str(tmp_path / "out")]

    proc = subprocess.run(base, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "dirty tracked git tree" in proc.stderr + proc.stdout
    assert "notes.txt" in proc.stderr + proc.stdout
    assert not (tmp_path / "out").exists()

    proc = subprocess.run(base + ["--allow-dirty"],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "WARNING" in proc.stdout and "DIRTY" in proc.stdout
    assert "dirty-allowed-by---allow-dirty" in proc.stdout
    manifest = _manifest_of(
        tmp_path / "out" / "myogenesis-frozen-ridge-v1.tar.gz")
    assert manifest["git_tracked_dirty"] is True
    assert manifest["git_allow_dirty"] is True
