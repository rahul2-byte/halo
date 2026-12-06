"""compile_cache.sh with a stub hf: a private store directory stands in for the dataset repo.

A miss, a failed upload, or an unpinned image must never fail the job (exit 0). The vLLM role must never export
TRITON_CACHE_DIR (community reports say it breaks the vLLM AOT cubin restore).
"""

import io
import os
import subprocess
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]  # halo-private
SCRIPT = ROOT / "sensorbench/scripts/hf_jobs/compile_cache.sh"
DIGEST = "a" * 64
IMAGE = f"public.ecr.aws/whitecircle/halo@sha256:{DIGEST}"

STUB = """#!/usr/bin/env bash
# Stub hf: 'upload REPO LOCAL REMOTE' copies into $STUB_STORE/REMOTE; 'download REPO REMOTE --local-dir D' copies back.
echo "$*" >> "$STUB_LOG"
[ -n "${STUB_FAIL:-}" ] && [ "$1" = "$STUB_FAIL" ] && exit 1
case "$1" in
  upload) mkdir -p "$(dirname "$STUB_STORE/$4")"; cp "$3" "$STUB_STORE/$4" ;;
  download)
    src="$STUB_STORE/$3"
    [ -f "$src" ] || exit 1
    dest="$(echo "$*" | sed -n 's/.*--local-dir \\([^ ]*\\).*/\\1/p')"
    mkdir -p "$dest/$(dirname "$3")"; cp "$src" "$dest/$3" ;;
  *) exit 2 ;;
esac
"""


@pytest.fixture
def env(tmp_path):
    stub = tmp_path / "hf"
    stub.write_text(STUB)
    stub.chmod(0o755)
    store = tmp_path / "store"
    store.mkdir()
    base = tmp_path / "cache"
    e = dict(os.environ)
    e.update(
        HF_BIN=str(stub), STUB_STORE=str(store), STUB_LOG=str(tmp_path / "calls.log"),
        CACHE_REPO="owner/sb-compile-cache", COMPILE_CACHE_BASE=str(base), IMAGE=IMAGE,
        GPU_FLAVOR="rtx-pro-6000", MODEL_ARCH="qwen3_5", COMPILE_ROLE="trainer",
    )
    e.pop("STUB_FAIL", None)
    return e, base, store, tmp_path


def _run(e, *args):
    return subprocess.run(["bash", str(SCRIPT), *args], env=e, capture_output=True, text=True, timeout=120)


def _calls(tmp_path):
    log = tmp_path / "calls.log"
    return log.read_text().splitlines() if log.exists() else []


def test_restore_miss_is_a_no_op(env):
    e, base, _, tmp_path = env
    r = _run(e, "restore")
    assert r.returncode == 0
    assert "miss" in r.stdout
    assert not base.exists()


def test_save_then_restore_round_trip(env):
    e, base, _, tmp_path = env
    (base / "triton").mkdir(parents=True)
    (base / "triton" / "kernel.cubin").write_bytes(b"cubin-bytes")
    (base / "inductor").mkdir()
    (base / "inductor" / "fx.bin").write_bytes(b"fx")
    assert _run(e, "save").returncode == 0
    for f in (base / "triton" / "kernel.cubin", base / "inductor" / "fx.bin"):
        f.unlink()
    r = _run(e, "restore")
    assert r.returncode == 0 and "restored" in r.stdout
    assert (base / "triton" / "kernel.cubin").read_bytes() == b"cubin-bytes"
    assert (base / "inductor" / "fx.bin").read_bytes() == b"fx"


def test_key_separates_role_flavor_arch_and_digest(env):
    e, base, store, tmp_path = env
    (base / "triton").mkdir(parents=True)
    (base / "triton" / "k").write_bytes(b"x")
    assert _run(e, "save").returncode == 0
    other = dict(e, GPU_FLAVOR="h200")
    r = _run(other, "restore")
    assert "miss" in r.stdout  # same digest and arch, other flavor: no hit
    other = dict(e, IMAGE=f"public.ecr.aws/whitecircle/halo@sha256:{'b' * 64}")
    assert "miss" in _run(other, "restore").stdout


def test_unpinned_image_is_refused_but_exits_0(env):
    e, base, store, tmp_path = env
    (base / "triton").mkdir(parents=True)
    (base / "triton" / "k").write_bytes(b"x")
    bad = dict(e, IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    for cmd in ("restore", "save"):
        r = _run(bad, cmd)
        assert r.returncode == 0 and "not digest-pinned" in r.stderr
    assert not any(c.startswith("upload") for c in _calls(tmp_path))


def test_failed_upload_warns_and_exits_0(env):
    e, base, store, tmp_path = env
    (base / "triton").mkdir(parents=True)
    (base / "triton" / "k").write_bytes(b"x")
    r = _run(dict(e, STUB_FAIL="upload"), "save")
    assert r.returncode == 0 and "upload failed" in r.stderr


def test_oversize_cache_is_not_saved(env):
    e, base, store, tmp_path = env
    (base / "triton").mkdir(parents=True)
    (base / "triton" / "k").write_bytes(b"x" * 1024)
    r = _run(dict(e, CACHE_MAX_MB="0"), "save")
    assert r.returncode == 0 and "not saved" in r.stderr
    assert not any(c.startswith("upload") for c in _calls(tmp_path))


def test_archive_with_parent_path_is_refused(env):
    e, base, store, tmp_path = env
    key = f"trainer__rtx-pro-6000__qwen3_5__{DIGEST}"
    evil = tmp_path / "evil.tar.gz"
    with tarfile.open(evil, "w:gz") as tf:
        data = b"pwned"
        info = tarfile.TarInfo("../escape.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    (store / "caches").mkdir()
    (store / "caches" / f"{key}.tar.gz").write_bytes(evil.read_bytes())
    r = _run(e, "restore")
    assert r.returncode == 0 and "refused unsafe member" in r.stderr
    assert not (tmp_path / "escape.txt").exists()
    assert not (base / "escape.txt").exists()


def test_vllm_role_never_exports_triton_cache_dir(env):
    e, base, _, _ = env
    vllm = dict(e, COMPILE_ROLE="vllm")
    out = _run(vllm, "env").stdout
    assert "TRITON_CACHE_DIR" not in out
    assert "VLLM_CACHE_ROOT=" in out and "TORCHINDUCTOR_CACHE_DIR=" in out
    trainer_out = _run(e, "env").stdout
    assert "TRITON_CACHE_DIR=" in trainer_out and "VLLM_CACHE_ROOT" not in trainer_out


def test_bad_role_or_arch_is_refused_safely(env):
    e, _, _, tmp_path = env
    r = _run(dict(e, MODEL_ARCH="../x"), "restore")
    assert r.returncode == 0 and "bad key part" in r.stderr
    assert not any(c.startswith("download") for c in _calls(tmp_path))


def test_vllm_role_restores_flashinfer_and_creates_the_store_repo_on_save(env):
    e, base, store, tmp_path = env
    vllm = dict(e, COMPILE_ROLE="vllm")
    assert "FLASHINFER_WORKSPACE_BASE=" + str(base / "flashinfer") in _run(vllm, "env").stdout
    (base / "flashinfer" / ".cache").mkdir(parents=True)
    (base / "flashinfer" / ".cache" / "jit.bin").write_bytes(b"jit")
    assert _run(vllm, "save").returncode == 0
    calls = _calls(tmp_path)
    assert any(c.startswith("repos create owner/sb-compile-cache") and "--private" in c for c in calls), calls
    assert any(c.startswith("upload owner/sb-compile-cache") for c in calls), calls
