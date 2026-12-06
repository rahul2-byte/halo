"""Review 4 (W1, W2, W5): every hf call is bounded, cancels are sent together and verified, the in-job dead-man switches
end their jobs, and the fast-path fault markers stop the watch. Each test runs the shipped bash with a stub uvx on PATH."""

import os
import re
import subprocess
import sys
import time
from pathlib import Path

HF_JOBS = Path(__file__).resolve().parents[1] / "scripts" / "hf_jobs"
UVX_HANG = "#!/bin/sh\nsleep 30\n"
ID_A = "0000000000000000000000aa"
ID_B = "0000000000000000000000bb"


def _stub(tmp_path, body):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "uvx").write_text(body)
    (bin_dir / "uvx").chmod(0o755)
    return bin_dir


def _bash(script, env, timeout=60):
    return subprocess.run(["/bin/bash", "-c", script], env=env, capture_output=True, text=True, timeout=timeout)


def _env(bin_dir, **extra):
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(bin_dir.parent)}
    env.update({k: str(v) for k, v in extra.items()})
    return env


# ---- W1: every hf call is bounded -----------------------------------------------------------------------------------

def test_a_hung_inspect_returns_err_within_the_timeout(tmp_path):
    bin_dir = _stub(tmp_path, UVX_HANG)
    start = time.time()
    r = _bash(f'. "{HF_JOBS}/common.sh"; job_stage {ID_A}', _env(bin_dir, HF_TIMEOUT="1"))
    assert r.stdout.strip() == "ERR", r.stdout + r.stderr
    assert time.time() - start < 20, "a hung hf call must be cut at its timeout, not wait for the stub"


def test_a_hung_cancel_is_unverified_within_bounded_time(tmp_path):
    bin_dir = _stub(tmp_path, UVX_HANG)
    start = time.time()
    r = _bash(f'. "{HF_JOBS}/job_watch.sh" 2>/dev/null; . "{HF_JOBS}/common.sh"; cancel_jobs_verified {ID_A}; echo rc=$?',
              _env(bin_dir, HF_TIMEOUT="1", CANCEL_TIMEOUT="1", CANCEL_POLLS="1", CANCEL_WAIT_S="0"))
    assert "UNVERIFIED CANCEL" in r.stderr and "rc=1" in r.stdout, r.stdout + r.stderr
    assert time.time() - start < 40


def test_the_hf_wrapper_defaults_to_60_seconds_and_cancels_to_30(tmp_path):
    # The shipped defaults, not a stub: the bound is in the command line the wrapper runs.
    text = (HF_JOBS / "common.sh").read_text()
    assert 'timeout -k 5 "${HF_TIMEOUT:-60}" uvx' in text  # a hung hf ignores TERM: KILL 5 s later
    assert 'HF_TIMEOUT="${CANCEL_TIMEOUT:-30}" hf jobs cancel' in (HF_JOBS / "job_watch.sh").read_text()


# ---- W2a: cancels are all sent before any job is polled ---------------------------------------------------------------

STUB_LOGGING = '''#!/usr/bin/env bash
echo "$*" >> "$STUB_LOG"
case "$*" in
  *"jobs cancel"*) exit 0 ;;
  *"jobs inspect"*) echo '{"status": {"stage": "CANCELED"}}' ;;
  *) exit 0 ;;
esac
'''


def test_both_cancels_are_sent_before_either_job_is_polled(tmp_path):
    bin_dir = _stub(tmp_path, STUB_LOGGING)
    log = tmp_path / "calls.log"
    r = _bash(f'. "{HF_JOBS}/job_watch.sh" 2>/dev/null; . "{HF_JOBS}/common.sh"; cancel_jobs_verified {ID_A} {ID_B}',
              _env(bin_dir, STUB_LOG=log))
    assert r.returncode == 0, r.stdout + r.stderr
    calls = log.read_text().splitlines()
    assert calls[0].endswith(f"jobs cancel {ID_A}") and calls[1].endswith(f"jobs cancel {ID_B}"), calls
    assert "cancel verified" in r.stdout and r.stdout.count("cancel verified") == 2


# ---- W5: the fast-path fault markers --------------------------------------------------------------------------------

def _fatal(tmp_path, text):
    f = tmp_path / "log.txt"
    f.write_text(text)
    r = _bash(f'. "{HF_JOBS}/job_watch.sh" 2>/dev/null; trainer_fatal_line "{f}"', dict(os.environ))
    return r.stdout.strip()


def test_child_failed_and_watchdog_markers_are_fatal(tmp_path):
    assert _fatal(tmp_path, "torch.distributed.elastic.multiprocessing.errors.ChildFailedError: exitcode -9\n").startswith("torch")
    assert _fatal(tmp_path, "[rank0]:[E ProcessGroupNCCL] Watchdog caught collective operation timeout\n") != ""
    assert _fatal(tmp_path, "Watchdog caught collective operation timeout\n") != ""


def test_actor_lines_with_the_markers_are_not_fatal(tmp_path):
    actor = ("\x1b[36m(EnvironmentActor pid=2207)\x1b[0m sensorbench.env.PythonRunFailed: "
             "ChildFailedError: model code\n"
             "(EnvironmentActor pid=2217) Watchdog caught a slow tool call\n")
    assert _fatal(tmp_path, actor) == ""


# ---- W2c: the dead-man switches -----------------------------------------------------------------------------------

def test_the_trainer_exit_trap_cancels_the_vllm_job_it_was_given(tmp_path):
    text = (HF_JOBS / "env_grpo_ng_trainer.sh").read_text()
    assert "trap cancel_vllm_on_exit EXIT" in text
    fn = re.search(r"cancel_vllm_on_exit\(\) \{.*?\n\}", text, re.S).group(0)
    hf_log = tmp_path / "hf.log"
    hf = tmp_path / "bin" / "hf"
    hf.parent.mkdir()
    hf.write_text('#!/bin/sh\necho "$*" >> "$HF_LOG"\n')
    hf.chmod(0o755)
    script = f'{fn}\ntrap cancel_vllm_on_exit EXIT\nexit 0\n'
    r = _bash(script, _env(hf.parent, HF_LOG=hf_log, VLLM_JOB_ID=ID_A))
    assert r.returncode == 0, r.stderr
    assert hf_log.read_text().strip() == f"jobs cancel {ID_A}", hf_log.read_text()
    # Without a known vLLM id the trap does nothing (the vLLM job's own watchdog covers that order).
    hf_log.write_text("")
    _bash(script, _env(hf.parent, HF_LOG=hf_log))
    assert hf_log.read_text() == ""


def _watchdog(tmp_path, vllm_body, **env_over):
    """Runs vllm_serve_job.sh with a stub server (vllm_body runs after its echo). Returns (result, watch log, seconds)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "hf").write_text("#!/bin/sh\nexit 0\n")
    (bin_dir / "hf").chmod(0o755)
    (bin_dir / "vllm").write_text("#!/bin/sh\necho serving \"$@\"\n" + vllm_body)
    (bin_dir / "vllm").chmod(0o755)
    log = tmp_path / "wrapper.log"
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", HF_BIN=str(bin_dir / "hf"),
               CACHE_REPO="o/r", COMPILE_CACHE_BASE=str(tmp_path / "cache"), IMAGE="x", GPU_FLAVOR="rtx-pro-6000",
               MODEL_ARCH="m", HEALTH_CMD="true", HF_NETWORK_GROUP_PREFIX="job-", DEADMAN_PERIOD_S="0.1",
               DEADMAN_DOWN_S="1", COMPILE_SAVE_LOG=str(tmp_path / "save.log"), DEADMAN_LOG=str(log))
    env.update(env_over)
    start = time.time()
    r = subprocess.run(["bash", str(HF_JOBS / "vllm_serve_job.sh"), "m", "--port", "8000"], env=env,
                       capture_output=True, text=True, timeout=60)
    return r, log.read_text(), time.time() - start


def _alias_probe(tmp_path, trainer_probe):
    """ALIAS_CMD stand-in: resolves this job's own alias (vllm) and runs trainer_probe for the trainer alias."""
    script = tmp_path / "alias.sh"
    script.write_text('#!/bin/sh\n[ "$1" = vllm ] && exit 0\n' + trainer_probe)
    script.chmod(0o755)
    return str(script)


def test_a_failed_self_test_disables_the_watchdog_and_never_kills(tmp_path):
    # The self-test probes this job's own alias; a probe that fails disables the watchdog (loud line), never a kill.
    r, log, _ = _watchdog(tmp_path, "sleep 2\nexit 0\n", ALIAS_CMD="false")
    assert r.returncode == 0, r.stderr
    assert "DISABLED" in log and "SIGTERM" not in log, log


def test_no_network_prefix_disables_the_watchdog(tmp_path):
    r, log, _ = _watchdog(tmp_path, "sleep 2\nexit 0\n", HF_NETWORK_GROUP_PREFIX="")
    assert r.returncode == 0, r.stderr
    assert "DISABLED" in log and "SIGTERM" not in log, log


def test_the_server_ends_once_the_trainer_alias_was_seen_and_stays_gone(tmp_path):
    count = tmp_path / "count"
    probe = _alias_probe(tmp_path, f'n=$(cat "{count}" 2>/dev/null || echo 0); echo $((n+1)) > "{count}"\n[ "$n" -lt 2 ]\n')
    r, log, elapsed = _watchdog(tmp_path, "exec sleep 60\n", ALIAS_CMD=probe)  # exec: the server is this process
    assert elapsed < 30, "the server must end once the alias has been gone for DEADMAN_DOWN_S, not wait for the sleep"
    assert r.returncode != 0, "the server was ended, so the job exits non-zero"
    assert "SIGTERM" in log, log


def test_a_trainer_that_was_never_seen_is_left_to_the_job_timeouts(tmp_path):
    probe = _alias_probe(tmp_path, "exit 1\n")
    r, log, _ = _watchdog(tmp_path, "sleep 2\nexit 0\n", ALIAS_CMD=probe)
    assert r.returncode == 0, r.stderr
    assert "SIGTERM" not in log and "DISABLED" not in log, log


def test_the_launcher_header_documents_the_systemd_run_line_with_a_stop_budget():
    head = "\n".join((HF_JOBS / "env_grpo_ng.sh").read_text().splitlines()[:25])
    assert "systemd-run --user --collect --property=TimeoutStopSec=300" in head
