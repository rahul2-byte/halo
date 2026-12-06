"""push_code.sh ships the snapshot of a git commit: never the working tree, and refuses shipped files that differ from it
unless SB_ALLOW_DIRTY=1. Runs the real script in a fixture repo; a stub uvx records the upload and copies the staged tree."""

import os
import pathlib
import re
import shutil
import subprocess

import pytest

HF_JOBS = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "hf_jobs"
PUSH_CODE = HF_JOBS / "push_code.sh"

UVX_STUB = """#!/usr/bin/env python3
import os, shutil, sys
rec = os.environ["PUSH_REC"]
args = sys.argv[1:]
with open(os.path.join(rec, "calls"), "a") as f:
    f.write(" ".join(args) + "\\n")
if "upload" in args:
    shutil.copytree(args[args.index("upload") + 2], os.path.join(rec, "uploaded"), dirs_exist_ok=True)
"""

GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}


def _overlay_files():
    text = PUSH_CODE.read_text()
    block = re.search(r"HALO_OVERLAY=\(\n(.*?)\n\)", text, re.S).group(1)
    return block.split()


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True,
                          env={**os.environ, **GIT_ENV}).stdout.strip()


def _write(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(HF_JOBS, root / "sensorbench" / "scripts" / "hf_jobs", ignore=shutil.ignore_patterns("__pycache__"))
    _write(root, ".env", "")
    files = {
        "sensorbench/a.py": "print('v1')\n",
        "examples/grpo/environmental/sensorbench/cfg.yaml": "x: 1\n",
        "examples/sft/sensorbench/s.py": "pass\n",
        "halo/kernels/gated_delta_backward.py": "k = 1\n",
        "tests/t.py": "def test_t():\n    pass\n",
        "docker/vllm/Dockerfile": "FROM x\n",
        "docker/engine_source_patch.py": "p = 1\n",
        "docker/nccl_pin.py": "n = 1\n",
        "uv.lock": "version = 1\n",
    }
    files.update({name: "o = 1\n" for name in _overlay_files()})
    for rel, text in files.items():
        _write(root, rel, text)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "first")
    first = _git(root, "rev-parse", "HEAD")
    bin_dir, rec = tmp_path / "bin", tmp_path / "rec"
    bin_dir.mkdir()
    rec.mkdir()
    (bin_dir / "uvx").write_text(UVX_STUB)
    (bin_dir / "uvx").chmod(0o755)
    return {"root": root, "bin": bin_dir, "rec": rec, "first": first}


def _push(repo, **extra):
    env = {**os.environ, "PATH": f"{repo['bin']}:{os.environ['PATH']}", "PUSH_REC": str(repo["rec"]),
           "HOME": str(repo["rec"]), **extra}
    return subprocess.run(["bash", str(repo["root"] / "sensorbench/scripts/hf_jobs/push_code.sh")], cwd=repo["root"],
                          env=env, capture_output=True, text=True, timeout=120)


def _uploaded(repo, rel):
    return (repo["rec"] / "uploaded" / rel).read_text()


def _head(repo):
    return _git(repo["root"], "rev-parse", "HEAD")


def test_a_clean_tree_ships_head_and_records_its_commit(repo):
    r = _push(repo)
    assert r.returncode == 0, r.stderr
    assert (repo["rec"] / "uploaded" / "snapshot.commit").read_text().strip() == _head(repo)
    assert f"commit={_head(repo)}" in r.stdout
    assert len(_uploaded(repo, "halo_overlay.tsv").splitlines()) == len(_overlay_files())


def test_an_edited_shipped_file_refuses_the_push(repo):
    _write(repo["root"], "sensorbench/a.py", "print('edited')\n")
    r = _push(repo)
    assert r.returncode != 0
    assert "sensorbench/a.py" in r.stderr and "SB_ALLOW_DIRTY" in r.stderr
    assert not (repo["rec"] / "uploaded").exists()


def test_an_untracked_shipped_file_refuses_the_push(repo):
    _write(repo["root"], "sensorbench/new_module.py", "x = 1\n")
    r = _push(repo)
    assert r.returncode != 0 and "sensorbench/new_module.py" in r.stderr
    assert not (repo["rec"] / "uploaded").exists()


def test_sb_allow_dirty_ships_the_commit_not_the_working_edit(repo):
    _write(repo["root"], "sensorbench/a.py", "print('edited')\n")
    r = _push(repo, SB_ALLOW_DIRTY="1")
    assert r.returncode == 0, r.stderr
    assert "WARNING: SB_ALLOW_DIRTY=1" in r.stderr and "sensorbench/a.py" in r.stderr
    assert _uploaded(repo, "sensorbench/a.py") == "print('v1')\n"
    assert (repo["rec"] / "uploaded" / "snapshot.commit").read_text().strip() == _head(repo)


def test_sb_rev_builds_from_that_commit_not_head(repo):
    _write(repo["root"], "sensorbench/a.py", "print('v2')\n")
    _git(repo["root"], "commit", "-q", "-am", "second")
    r = _push(repo, SB_REV=repo["first"])
    assert r.returncode == 0, r.stderr
    assert _uploaded(repo, "sensorbench/a.py") == "print('v1')\n"
    assert (repo["rec"] / "uploaded" / "snapshot.commit").read_text().strip() == repo["first"]
