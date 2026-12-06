"""vllm_serve_job.sh (the vLLM job's command) with a stub `vllm` and a stub hf: the caches are restored before the server
starts, the server gets exactly the arguments it was given, the save runs after /health and never fails the job."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

HF_JOBS = Path(__file__).resolve().parents[1] / "scripts" / "hf_jobs"
WRAPPER = HF_JOBS / "vllm_serve_job.sh"
TRAINER = HF_JOBS / "env_grpo_ng_trainer.sh"
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"

HF_STUB = """#!/usr/bin/env bash
echo "hf $*" >> "$STUB_LOG"
case "$1" in
  download) [ -z "${STUB_DOWNLOAD_FAIL:-}" ] || exit 1; exit 1 ;;   # a miss on restore
  upload|repos) exit 0 ;;
  *) exit 2 ;;
esac
"""
VLLM_STUB = """#!/usr/bin/env bash
echo "vllm-start $*" >> "$STUB_LOG"
env | grep -E '^(VLLM_CACHE_ROOT|TORCHINDUCTOR_CACHE_DIR|FLASHINFER_WORKSPACE_BASE|TRITON_CACHE_DIR)=' > "$STUB_ENV"
exit "${STUB_VLLM_EXIT:-0}"
"""
SERVE_ARGS = ["Qwen/Qwen3.5-4B", "--port", "8000", "--dtype", "auto", "--moe-backend", "triton"]


@pytest.fixture
def wrap(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, text in (("hf", HF_STUB), ("vllm", VLLM_STUB)):
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    log, envf = tmp_path / "calls.log", tmp_path / "vllm.env"
    base = tmp_path / "cache"
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", HF_BIN=str(bin_dir / "hf"), STUB_LOG=str(log),
               STUB_ENV=str(envf), CACHE_REPO="owner/sb-compile-cache", COMPILE_CACHE_BASE=str(base), IMAGE=IMAGE,
               GPU_FLAVOR="rtx-pro-6000", MODEL_ARCH="qwen3_5_4b", HEALTH_CMD="true",
               COMPILE_SAVE_LOG=str(tmp_path / "save.log"))
    env.pop("STUB_DOWNLOAD_FAIL", None)
    env.pop("STUB_VLLM_EXIT", None)
    return env, log, envf, base, tmp_path


def _run(env, *args):
    return subprocess.run(["bash", str(WRAPPER), *args], env=env, capture_output=True, text=True, timeout=120)


def _wait_for(path, needle, seconds=20):
    end = time.time() + seconds
    while time.time() < end:
        if path.exists() and needle in path.read_text():
            return True
        time.sleep(0.1)
    return False


def test_server_gets_exactly_the_serve_arguments_after_the_restore(wrap):
    env, log, envf, base, tmp = wrap
    r = _run(env, *SERVE_ARGS)
    assert r.returncode == 0, r.stderr
    lines = log.read_text().splitlines()
    start = [l for l in lines if l.startswith("vllm-start")][0]
    assert start == "vllm-start serve " + " ".join(SERVE_ARGS), start
    restore = [i for i, l in enumerate(lines) if l.startswith("hf download")]
    assert restore and restore[0] < lines.index(start), "the caches must be restored before vllm serve"


def test_vllm_sees_its_cache_dirs_and_never_a_triton_dir(wrap):
    env, log, envf, base, tmp = wrap
    assert _run(env, *SERVE_ARGS).returncode == 0
    seen = dict(l.split("=", 1) for l in envf.read_text().splitlines())
    assert seen["VLLM_CACHE_ROOT"] == str(base / "vllm")
    assert seen["TORCHINDUCTOR_CACHE_DIR"] == str(base / "inductor")
    assert seen["FLASHINFER_WORKSPACE_BASE"] == str(base / "flashinfer")
    assert "TRITON_CACHE_DIR" not in seen, "a Triton dir beside vLLM's AOT cache broke its restore"


def test_save_runs_after_health_and_is_in_the_background(wrap):
    env, log, envf, base, tmp = wrap
    (base / "vllm").mkdir(parents=True)
    (base / "vllm" / "aot.bin").write_bytes(b"aot")
    assert _run(env, *SERVE_ARGS).returncode == 0
    assert _wait_for(log, "hf upload owner/sb-compile-cache"), log.read_text()


def test_a_failed_restore_still_serves_and_the_exit_code_is_the_servers(wrap):
    env, log, envf, base, tmp = wrap
    env["STUB_DOWNLOAD_FAIL"] = "1"
    env["STUB_VLLM_EXIT"] = "3"
    r = _run(env, *SERVE_ARGS)
    assert r.returncode == 3, (r.returncode, r.stderr)
    assert "vllm-start serve" in log.read_text()


def test_trainer_restores_before_training_and_tees_the_log_for_the_step2_save():
    text = TRAINER.read_text()
    restore = text.index("compile_cache.sh restore")
    assert restore < text.index("torchrun --nproc_per_node=1"), "restore must come before the first compile"
    assert "| tee /workspace/train.log" in text
    assert "grep -q 'PHASE step=2 ' /workspace/train.log" in text
    assert "TRITON_CACHE_DIR" not in WRAPPER.read_text(), "the vLLM wrapper must never set a Triton cache"
