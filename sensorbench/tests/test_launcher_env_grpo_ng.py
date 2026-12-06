"""env_grpo_ng.sh driven with a stub `hf` (through a stub `uvx`, which common.sh's hf() calls) and a no-op `sleep`.

No network and no paid job: every `hf jobs run|inspect|cancel|logs` lands in a stub that records the call and keeps the
job state in files. The launcher's own control flow (watch loop, traps, guards) runs unchanged.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]  # halo-private
LAUNCHER = ROOT / "sensorbench/scripts/hf_jobs/env_grpo_ng.sh"
# The smoke config with the stability gate's fields made compliant (see the fixture's header); the gate refuses the raw smoke.
SMOKE = "sensorbench/tests/fixtures/grpo_gate_compliant_smoke.yaml"

UVX_STUB = '''#!{python}
import json, os, sys, pathlib
d = pathlib.Path(os.environ["STUB_DIR"])
argv = sys.argv[1:]
if argv[:1] == ["--from"]:
    argv = argv[2:]
assert argv[:1] == ["hf"], argv
argv = argv[1:]
if argv[:1] == ["download"]:  # the snapshot hash read by the preflight gate; not a job call, so not recorded
    target = pathlib.Path(argv[argv.index("--local-dir") + 1])
    target.mkdir(parents=True, exist_ok=True)
    (target / "snapshot.sha256").write_text(os.environ.get("STUB_SNAPSHOT_SHA", ""))
    (target / "snapshot.commit").write_text(os.environ.get("STUB_SNAPSHOT_COMMIT", ""))
    sys.exit(0)
with open(d / "calls.jsonl", "a") as f:
    f.write(json.dumps(argv) + "\\n")
if argv[:2] == ["jobs", "run"]:
    name = argv[argv.index("--name") + 1]
    role = "trainer" if name.endswith("-trainer") else "vllm"
    if role == "trainer" and os.environ.get("STUB_RUN_NOID") == "1":
        print("Job started")  # no id= line: the launcher must find the job by its name (W4)
        sys.exit(0)
    if role == "vllm" and os.environ.get("STUB_PIN_VLLM") == "1":
        print("Error: flavor not available where network group is located")
        sys.exit(1)
    jid = f"{{len(list((d / 'roles').iterdir())) + 1:024x}}"
    (d / "roles" / jid).write_text(role)
    print(f"Job started\\nid={{jid}}")
elif argv[:2] == ["jobs", "inspect"]:
    jid = argv[2]
    role = (d / "roles" / jid).read_text()
    fail_first = int(os.environ.get("STUB_" + role.upper() + "_FAIL_FIRST", "0"))
    ic_path = d / "counts" / (jid + ".insp")
    ic = int(ic_path.read_text()) if ic_path.exists() else 0
    ic_path.write_text(str(ic + 1))
    if ic < fail_first:
        sys.exit(1)  # a transient inspect failure: no output at all
    if (d / "cancelled" / jid).exists():
        stage = "CANCELED"
    else:
        seq = os.environ.get("STUB_" + role.upper() + "_STAGES", "RUNNING").split(",")
        counter = d / "counts" / jid
        k = int(counter.read_text()) if counter.exists() else 0
        counter.write_text(str(k + 1))
        stage = seq[min(k, len(seq) - 1)]
    print(json.dumps({{"status": {{"stage": stage}}}}))
elif argv[:2] == ["jobs", "cancel"]:
    cc_path = d / "counts" / (argv[2] + ".cancel")
    cc = int(cc_path.read_text()) if cc_path.exists() else 0
    cc_path.write_text(str(cc + 1))
    if cc >= int(os.environ.get("STUB_CANCEL_IGNORE", "0")):  # the first N cancels are silently ignored
        (d / "cancelled" / argv[2]).write_text("1")
    print("cancel requested")
elif argv[:2] == ["jobs", "logs"]:
    role = (d / "roles" / argv[2]).read_text()
    lc_path = d / "counts" / (argv[2] + ".logs")
    lc = int(lc_path.read_text()) if lc_path.exists() else 0
    lc_path.write_text(str(lc + 1))
    fail_after = os.environ.get("STUB_LOGS_FAIL_AFTER")
    if fail_after is not None and lc >= int(fail_after):
        sys.exit(1)  # a failed fetch (W3)
    logdir = os.environ.get("STUB_" + role.upper() + "_LOGDIR")
    if not logdir:
        print("log text for " + argv[2])
    else:  # like hf jobs logs: the whole log so far. Fetch k returns files 1..k+1 (the last file repeats)
        files = sorted(pathlib.Path(logdir).glob("*.txt"), key=lambda p: int(p.stem))
        sys.stdout.write("".join(f.read_text() for f in files[:min(lc + 1, len(files))]))
elif argv[:2] == ["jobs", "ps"]:  # the launcher's search for an id-less run (W4)
    print(os.environ.get("STUB_PS_OUT", ""))
else:
    sys.exit(2)
'''

SLEEP_STUB = "#!/bin/sh\nexit 0\n"
SNAPSHOT = "a" * 64  # the code snapshot CODE_REPO holds in these tests
COMMIT = "b" * 40   # the git commit that snapshot was built from


@pytest.fixture
def env_dir(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uvx").write_text(UVX_STUB.format(python=sys.executable))
    (bin_dir / "uvx").chmod(0o755)
    (bin_dir / "sleep").write_text(SLEEP_STUB)
    (bin_dir / "sleep").chmod(0o755)
    state = tmp_path / "state"
    for sub in ("roles", "cancelled", "counts"):
        (state / sub).mkdir(parents=True)
    runs = tmp_path / "runs"
    runs.mkdir()
    write_pass(runs, SNAPSHOT, SMOKE)
    return {"bin": bin_dir, "state": state, "runs": runs, "tmp": tmp_path}


JOBS_SHA = subprocess.run([sys.executable, str(ROOT / "sensorbench/scripts/hf_jobs/snapshot_hash.py"), "--jobs-only",
                           str(ROOT / "sensorbench/scripts/hf_jobs")], capture_output=True, text=True, check=True).stdout.strip()


def write_pass(runs, sha, config, commit=COMMIT):
    (runs / "preflight_pass.json").write_text(json.dumps(
        {"passed": True, "snapshot_sha": sha, "commit": commit, "jobs_sha": JOBS_SHA, "config": config,
         "job_id": "0" * 24, "image": "x"}))


def base_env(d, **extra):
    env = {
        "PATH": f"{d['bin']}:/usr/bin:/bin",
        "HOME": str(d["tmp"]),
        "STUB_DIR": str(d["state"]),
        "RUNS": str(d["runs"]),
        "LAUNCH_LOG": str(d["runs"] / "launch.log"),
        "SPEND_GUARD_SPEND": str(d["tmp"] / "spend.json"),
        "SPEND_GUARD_LEDGER": str(d["tmp"] / "ledger.jsonl"),
        "SPEND_GUARD_JOBS": str(d["runs"] / "jobs.json"),
        "SPEND_GUARD_SERVICES": str(d["tmp"] / "no_services.json"),
        "SPEND_GUARD_OFFLINE": "1",
        "STUB_SNAPSHOT_SHA": SNAPSHOT,
        "STUB_SNAPSHOT_COMMIT": COMMIT,
        "CAP_USD": "10",      # the worst case for the smoke run is about $8: the cap never refuses these tests
        "STEP_S_EST": "750",  # required, no default (X2)
    }
    env.update({k: str(v) for k, v in extra.items()})
    return env


def run_launcher(d, args=(), timeout=120, **extra):
    return subprocess.run(["/bin/bash", str(LAUNCHER), *args], env=base_env(d, **extra),
                          capture_output=True, text=True, timeout=timeout)


def calls(d):
    p = d["state"] / "calls.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def launched(d, suffix):
    return [c for c in calls(d) if c[:2] == ["jobs", "run"] and c[c.index("--name") + 1].endswith(suffix)]


def cancelled_ids(d):
    return sorted(p.name for p in (d["state"] / "cancelled").iterdir())


def write_variant(d, name, old, new):
    text = (ROOT / SMOKE).read_text()
    assert old in text, f"fixture edit target missing: {old!r}"
    p = d["tmp"] / name
    p.write_text(text.replace(old, new, 1))
    return str(p)


def test_scripts_pass_bash_syntax():
    for rel in ("env_grpo_ng.sh", "env_grpo_ng_trainer.sh", "config_check.sh", "common.sh", "job_watch.sh", "pre_gpu.sh", "preflight_cpu.sh", "preflight_cpu_inner.sh", "push_code.sh"):
        r = subprocess.run(["/bin/bash", "-n", str(ROOT / "sensorbench/scripts/hf_jobs" / rel)],
                           capture_output=True, text=True)
        assert r.returncode == 0, f"{rel}: {r.stderr}"


def test_dry_run_accepts_smoke_config_with_no_fallback_and_warns_on_trainer_time(env_dir):
    r = run_launcher(env_dir, [SMOKE], DRY_RUN="1")
    assert r.returncode == 0, r.stderr
    assert "DRY RUN, nothing launched" in r.stdout
    assert "vLLM fallbacks if refused (trainer-first only): none" in r.stdout
    # X2: ceil(5 x 750 s / 60) = 63 min + 12 min start-up + 10 min margin = 85 min; vLLM gets 5 more.
    assert "TIMEOUT: trainer 85 min" in r.stderr and "TIMEOUT: vLLM 90 min" in r.stderr, r.stderr
    assert calls(env_dir) == []


@pytest.mark.parametrize("name, old, new, why", [
    ("r32.yaml", "lora_r: 64", "lora_r: 32", "lora_r must be 64"),
    ("no_in_proj_b.yaml", "- in_proj_b\n", "", "in_proj_b is a required GDN module"),
    ("peft_off.yaml", "use_peft: true", "use_peft: false", "use_peft must be true"),
    ("alpha64.yaml", "lora_alpha: 128", "lora_alpha: 64", "lora_alpha must be 128"),
])
def test_rule19_refuses_bad_lora_config_before_any_job(env_dir, name, old, new, why):
    cfg = write_variant(env_dir, name, old, new)
    r = run_launcher(env_dir, [cfg], timeout=60)
    assert r.returncode == 1, (r.stdout, r.stderr)
    assert "REFUSED" in r.stderr and "Rule 19" in r.stderr, r.stderr
    assert calls(env_dir) == [], f"a job call happened despite the refusal ({why})"


def test_rule19_refuses_lora_override_on_command_line(env_dir):
    r = run_launcher(env_dir, [SMOKE, "--lora_r=32"], timeout=60)
    assert r.returncode == 1
    assert "overrides rule 19" in r.stderr
    assert calls(env_dir) == []


def test_no_vllm_fallback_by_default(env_dir):
    # Trainer-first, vLLM refused by the group location: the launcher tries the one flavor and stops.
    r = run_launcher(env_dir, [SMOKE], LAUNCH_ORDER="trainer-first", STUB_PIN_VLLM="1", timeout=60)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "no vLLM flavor fits" in r.stdout
    assert len(launched(env_dir, "-vllm")) == 1
    assert len(launched(env_dir, "-trainer")) == 1
    assert len(cancelled_ids(env_dir)) == 1  # the trainer, cancelled because no vLLM fits


def test_fallback_flavor_is_tried_only_when_named(env_dir):
    r = run_launcher(env_dir, [SMOKE], LAUNCH_ORDER="trainer-first", STUB_PIN_VLLM="1",
                     VLLM_FALLBACK_FLAVORS="h200", CAP_USD="20", timeout=60)  # worst case with h200 is ~$11.4
    assert r.returncode == 1
    assert len(launched(env_dir, "-vllm")) == 2


def test_scheduling_guard_runs_with_start_time_set(env_dir):
    # Before the fix T0 was never assigned, so this path died with "unbound variable" and left both jobs unwatched.
    r = run_launcher(env_dir, [SMOKE], SCHED_MAX_MIN="0", STUB_TRAINER_STAGES="SCHEDULING",
                     STUB_VLLM_STAGES="SCHEDULING", timeout=60)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "SCHEDULING GUARD" in r.stdout
    assert "unbound" not in r.stderr
    assert len(cancelled_ids(env_dir)) == 2


def test_exit_trap_cancels_running_jobs_on_termination(env_dir):
    proc = subprocess.Popen(["/bin/bash", str(LAUNCHER), SMOKE], env=base_env(env_dir),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.time() + 60
        while len(calls(env_dir)) < 4 and time.time() < deadline:  # two launches, then the watch loop inspects
            time.sleep(0.05)
        assert len(calls(env_dir)) >= 4, "launcher never reached the watch loop"
        proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 130, err
    assert out.count("cancel verified") == 2, out
    assert len(cancelled_ids(env_dir)) == 2


def test_clean_finish_writes_logs_and_leaves_nothing_to_cancel_on_exit(env_dir):
    r = run_launcher(env_dir, [SMOKE], STUB_TRAINER_STAGES="RUNNING,COMPLETED", STUB_VLLM_STAGES="RUNNING", timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "cancel sent on exit" not in r.stdout  # the normal path's cancel_all already ended the vLLM job
    assert (env_dir["runs"] / "g1_env_grpo_smoke_vllm.log").exists()
    assert (env_dir["runs"] / "g1_env_grpo_smoke_trainer.log").exists()
    assert "logs:" in r.stdout
    jobs = json.loads((env_dir["runs"] / "jobs.json").read_text())
    assert len(jobs) == 2


def test_no_cpu_preflight_pass_refuses_the_gpu_pair(env_dir):
    (env_dir["runs"] / "preflight_pass.json").unlink()
    r = run_launcher(env_dir, [SMOKE], DRY_RUN="1")
    assert r.returncode == 1 and "REFUSED: nothing launched" in r.stderr
    assert calls(env_dir) == []


def test_a_preflight_pass_for_an_older_snapshot_refuses(env_dir):
    write_pass(env_dir["runs"], "b" * 64, SMOKE)
    r = run_launcher(env_dir, [SMOKE], DRY_RUN="1")
    assert r.returncode == 1 and "stale" in r.stderr and "REFUSED" in r.stderr
    assert calls(env_dir) == []


def test_a_pass_for_another_config_refuses(env_dir):
    write_pass(env_dir["runs"], SNAPSHOT, "examples/other.yaml")
    r = run_launcher(env_dir, [SMOKE], DRY_RUN="1")
    assert r.returncode == 1 and "config" in r.stderr


def test_an_unreadable_snapshot_hash_refuses(env_dir):
    r = run_launcher(env_dir, [SMOKE], DRY_RUN="1", STUB_SNAPSHOT_SHA="")
    assert r.returncode == 1 and "could not be read" in r.stderr


def test_the_documented_override_launches_with_a_warning(env_dir):
    (env_dir["runs"] / "preflight_pass.json").unlink()
    r = run_launcher(env_dir, [SMOKE], DRY_RUN="1", SB_SKIP_PREFLIGHT="1")
    assert r.returncode == 0 and "WARNING: SB_SKIP_PREFLIGHT=1" in r.stderr
    assert "DRY RUN, nothing launched" in r.stdout


# ---- built-in watch: trainer faults, stalls, transient inspects, verified cancels -------------------------------

PHASE_LINE = "12/06/2026 10:38:{s:02d} - INFO - halo.diagnostics.phase_events - PHASE step=1 name=loss_forward seconds=15.390\n"
SANDBOX = ("\x1b[36m(EnvironmentActor pid=2207)\x1b[0m Traceback (most recent call last):\n"
           "  File \"model.py\", line 2, in <module>\n"
           "\x1b[36m(EnvironmentActor pid=2207)\x1b[0m sensorbench.env.PythonRunFailed: Traceback (most recent call last):\n"
           "ZeroDivisionError: division by zero\n")
RANK0_FAULT = ("[rank0]: Traceback (most recent call last):\n"
               "[rank0]:   File \"train_env_grpo.py\", line 9, in <module>\n"
               "[rank0]: torch.OutOfMemoryError: CUDA out of memory\n")


def role_id(d, role):
    return next(p.name for p in (d["state"] / "roles").iterdir() if p.read_text() == role)


def watch_env(d, logs, **extra):
    ld = d["tmp"] / "trainer_logs"
    ld.mkdir(exist_ok=True)
    for i, text in enumerate(logs, 1):
        (ld / f"{i}.txt").write_text(text)
    return dict(STUB_TRAINER_LOGDIR=str(ld), **extra)


def test_fault_filter_keeps_sandbox_and_ignores_actor_lines_directly(tmp_path):
    hf_dir = ROOT / "sensorbench/scripts/hf_jobs"
    sb = tmp_path / "sandbox.log"
    sb.write_text(SANDBOX)
    rk = tmp_path / "rank.log"
    rk.write_text(SANDBOX + RANK0_FAULT)
    cmd = '. "$1/job_watch.sh"; trainer_fatal_line "$2"'
    empty = subprocess.run(["/bin/bash", "-c", cmd, "x", str(hf_dir), str(sb)], capture_output=True, text=True)
    hit = subprocess.run(["/bin/bash", "-c", cmd, "x", str(hf_dir), str(rk)], capture_output=True, text=True)
    assert empty.stdout == "", empty.stdout
    assert hit.stdout.startswith("[rank0]: Traceback"), hit.stdout


def test_sandbox_tracebacks_do_not_stop_the_watch(env_dir):
    logs = [PHASE_LINE.format(s=1) + SANDBOX, PHASE_LINE.format(s=2) + SANDBOX,
            SANDBOX * 2 + PHASE_LINE.format(s=3), PHASE_LINE.format(s=4) + SANDBOX]
    r = run_launcher(env_dir, [SMOKE], timeout=60,
                     **watch_env(env_dir, logs, STUB_TRAINER_STAGES="RUNNING,RUNNING,RUNNING,COMPLETED"))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "WATCH STOP" not in r.stdout, r.stdout


def test_rank0_traceback_cancels_both_jobs_with_the_reason(env_dir):
    logs = [PHASE_LINE.format(s=1), PHASE_LINE.format(s=1) + RANK0_FAULT]
    r = run_launcher(env_dir, [SMOKE], timeout=60, **watch_env(env_dir, logs))
    assert r.returncode == 1, r.stdout + r.stderr
    assert "WATCH STOP: trainer fault line: [rank0]: Traceback" in r.stdout, r.stdout
    assert len(cancelled_ids(env_dir)) == 2
    assert r.stdout.count("cancel verified") == 2


def test_phase_stall_after_first_phase_cancels_both(env_dir):
    logs = [PHASE_LINE.format(s=1)] + [f"booting shard {i}\n" for i in range(6)]
    r = run_launcher(env_dir, [SMOKE], timeout=60, STALL_MIN="1", **watch_env(env_dir, logs))
    assert r.returncode == 1, r.stdout + r.stderr
    assert "WATCH STOP: no new PHASE line for 1 min" in r.stdout, r.stdout
    assert len(cancelled_ids(env_dir)) == 2


def test_silent_log_before_first_phase_cancels_after_noline_min(env_dir):
    logs = ["loading weights\n"] * 6
    r = run_launcher(env_dir, [SMOKE], timeout=60, NOLINE_MIN="1", **watch_env(env_dir, logs))
    assert r.returncode == 1, r.stdout + r.stderr
    assert "WATCH STOP: no new log line for 1 min before the first PHASE" in r.stdout, r.stdout


def test_trainer_error_stage_stops_the_watch(env_dir):
    logs = [PHASE_LINE.format(s=1), PHASE_LINE.format(s=2)]
    r = run_launcher(env_dir, [SMOKE], timeout=60,
                     **watch_env(env_dir, logs, STUB_TRAINER_STAGES="RUNNING,ERROR"))
    assert r.returncode == 1, r.stdout + r.stderr
    assert "WATCH STOP: trainer stage ERROR" in r.stdout, r.stdout
    # The trainer ended in ERROR, so it is recorded as ended and not cancelled; the vLLM job is still live.
    tid = role_id(env_dir, "trainer")
    assert f"not cancelled: {tid} already ERROR" in r.stdout, r.stdout
    assert cancelled_ids(env_dir) == [role_id(env_dir, "vllm")]


def test_transient_inspect_failures_do_not_end_the_watch(env_dir):
    logs = [PHASE_LINE.format(s=i) for i in range(1, 6)]
    r = run_launcher(env_dir, [SMOKE], timeout=60,
                     **watch_env(env_dir, logs, STUB_TRAINER_STAGES="RUNNING,COMPLETED",
                                 STUB_TRAINER_FAIL_FIRST="3"))
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("trainer=ERR") == 3, r.stdout
    assert "cannot inspect" not in r.stdout and "WATCH STOP" not in r.stdout


def test_sustained_inspect_failure_for_5_min_cancels_and_reports_unverified(env_dir):
    # Inspect never works again, so no cancel can be verified: the watch says so loudly and exits 4.
    logs = [PHASE_LINE.format(s=1)] * 12
    r = run_launcher(env_dir, [SMOKE], timeout=60,
                     **watch_env(env_dir, logs, STUB_TRAINER_FAIL_FIRST="999"))
    assert r.returncode == 4, r.stdout + r.stderr
    assert "WATCH STOP: cannot inspect jobs for 5 min" in r.stdout, r.stdout
    assert "UNVERIFIED CANCEL" in r.stderr


def test_cancel_that_does_not_take_is_retried_until_verified(env_dir):
    logs = [PHASE_LINE.format(s=1), PHASE_LINE.format(s=1) + RANK0_FAULT]
    r = run_launcher(env_dir, [SMOKE], timeout=60,
                     **watch_env(env_dir, logs, STUB_CANCEL_IGNORE="1"))
    assert r.returncode == 1, r.stdout + r.stderr
    tid = role_id(env_dir, "trainer")
    assert sum(1 for c in calls(env_dir) if c[:2] == ["jobs", "cancel"] and c[2] == tid) == 2
    assert f"cancel verified: {tid} stage=CANCELED (round 2)" in r.stdout, r.stdout


def test_cancel_never_verified_exits_nonzero_and_says_unverified(env_dir):
    logs = [PHASE_LINE.format(s=1), PHASE_LINE.format(s=1) + RANK0_FAULT]
    r = run_launcher(env_dir, [SMOKE], timeout=60,
                     **watch_env(env_dir, logs, STUB_CANCEL_IGNORE="99"))
    tid = role_id(env_dir, "trainer")
    assert r.returncode == 4, r.stdout + r.stderr
    assert sum(1 for c in calls(env_dir) if c[:2] == ["jobs", "cancel"] and c[2] == tid) == 3
    assert f"UNVERIFIED CANCEL: job {tid}" in r.stderr, r.stderr


def test_dry_run_binds_the_trainer_to_the_preflighted_snapshot(env_dir):
    r = run_launcher(env_dir, [SMOKE], DRY_RUN="1")
    assert r.returncode == 0, r.stderr
    assert f"EXPECT_SNAPSHOT_SHA={SNAPSHOT}" in r.stdout, r.stdout


def test_a_jobs_file_edited_after_the_preflight_refuses_the_launch(env_dir):
    # The pass record names the jobs hash of the preflight; a laptop edit to a mounted file makes it stale.
    write_pass(env_dir["runs"], SNAPSHOT, SMOKE)
    rec = json.loads((env_dir["runs"] / "preflight_pass.json").read_text())
    rec["jobs_sha"] = "e" * 64
    (env_dir["runs"] / "preflight_pass.json").write_text(json.dumps(rec))
    r = run_launcher(env_dir, [SMOKE], timeout=60)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "/jobs files changed since the preflight" in r.stderr
    assert calls(env_dir) == []


def _vllm_line(stdout):
    lines = stdout.splitlines()
    i = next(n for n, line in enumerate(lines) if line.startswith("# 2. vLLM:") or line.startswith("# 1. vLLM:"))
    return lines[i + 1]


def test_a_tag_vllm_image_override_is_refused_before_any_job(env_dir):
    r = run_launcher(env_dir, [SMOKE], DRY_RUN="1",
                     VLLM_IMAGE="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "REFUSED image" in r.stderr and "images.lock" in r.stderr
    assert calls(env_dir) == []


def test_a_tag_trainer_image_override_is_refused_before_any_job(env_dir):
    r = run_launcher(env_dir, [SMOKE], DRY_RUN="1", IMAGE="public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "REFUSED image" in r.stderr
    assert calls(env_dir) == []


def test_vllm_job_runs_the_locked_image_and_keeps_every_serve_flag(env_dir):
    import shlex
    r = run_launcher(env_dir, [SMOKE], DRY_RUN="1")
    assert r.returncode == 0, r.stderr
    line = _vllm_line(r.stdout)
    tokens = shlex.split(line)
    assert any(t.endswith("@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db") for t in tokens)
    wrapper = next(n for n, t in enumerate(tokens) if t.endswith("/vllm_serve_job.sh"))
    after = tokens[wrapper + 2:]   # the wrapper, then the model; every flag after them is the serve command's
    assert after == ["--port", "8000", "--dtype", "auto",
                     "--weight-transfer-config", '{"backend":"nccl"}', "--moe-backend", "triton",
                     "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
                     "--enable-prefix-caching", "--enable-auto-tool-choice",
                     "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
                     "--language-model-only", "--max-model-len", "32768", "--gpu-memory-utilization", "0.85"], after
    assert "TRITON_CACHE_DIR" not in line, "the vLLM job never sets a Triton cache dir"
    for needle in ("COMPILE_ROLE=vllm", "GPU_FLAVOR=rtx-pro-6000", "MODEL_ARCH=qwen3_5_4b", "CACHE_REPO=rahulsingh22/sb-compile-cache"):
        assert needle in line, needle


def test_trainer_job_carries_its_compile_cache_key_parts(env_dir):
    r = run_launcher(env_dir, [SMOKE], DRY_RUN="1")
    trainer = next(l for l in r.stdout.splitlines() if "--name" in l and "trainer" in l)
    assert "halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c" in trainer
    for needle in ("COMPILE_ROLE=trainer", "GPU_FLAVOR=rtx-pro-6000", "MODEL_ARCH=qwen3_5_4b", "COMPILE_CACHE_BASE=/workspace/cache"):
        assert needle in trainer, needle


# ---- hardening (review 4): W2b systemd warning, W3 failed fetch, W4 id-less run ----------------------------------------

def test_launcher_warns_when_not_under_systemd(env_dir):
    r = run_launcher(env_dir, [SMOKE], DRY_RUN="1")
    assert "WARNING: not under systemd-run" in r.stderr, r.stderr
    r2 = run_launcher(env_dir, [SMOKE], DRY_RUN="1", INVOCATION_ID="abc123")
    assert "not under systemd-run" not in r2.stderr, r2.stderr


def test_a_failed_log_fetch_is_not_a_stalled_log(env_dir):
    # Two good fetches, then every fetch fails for the rest of a healthy 40-poll run. Failed fetches are unknown, so no
    # PHASE stall may be reported; the run completes.
    logs = [PHASE_LINE.format(s=1)]
    stages = ",".join(["RUNNING"] * 40 + ["COMPLETED"])
    r = run_launcher(env_dir, [SMOKE], timeout=60, STUB_LOGS_FAIL_AFTER="2", STUB_TRAINER_STAGES=stages,
                     **watch_env(env_dir, logs))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "WATCH STOP" not in r.stdout, r.stdout


def test_an_id_less_run_is_found_by_name_and_cancelled_before_anything_else(env_dir):
    orphan = "0000000000000000000000ff"
    r = run_launcher(env_dir, [SMOKE], timeout=60, STUB_RUN_NOID="1",
                     STUB_PS_OUT=f"{orphan}  rtx-pro-6000  Running  g1_env_grpo_smoke-trainer  a few minutes ago")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "no job id in the output" in r.stderr, r.stderr
    assert f"POSSIBLE ORPHAN: cancelling {orphan}" in r.stderr, r.stderr
    assert orphan in cancelled_ids(env_dir)
    assert len(cancelled_ids(env_dir)) == 2  # the orphan and the vLLM job the launcher already started


def test_launch_refused_when_the_pass_names_another_commit(env_dir):
    # The pass binds the GPU run to the git commit the snapshot was built from, not only to the snapshot hash.
    rec = json.loads((env_dir["runs"] / "preflight_pass.json").read_text())
    rec["commit"] = "c" * 40
    (env_dir["runs"] / "preflight_pass.json").write_text(json.dumps(rec))
    r = run_launcher(env_dir, [SMOKE], DRY_RUN="1")
    assert r.returncode != 0, r.stdout
    assert "commit" in (r.stdout + r.stderr) and "REFUSED" in (r.stdout + r.stderr), r.stdout + r.stderr


def test_a_gpu_launch_is_refused_without_cap_usd(env_dir):
    r = run_launcher(env_dir, [SMOKE], DRY_RUN="1", CAP_USD="")
    assert r.returncode != 0 and "CAP_USD is required" in r.stderr, r.stderr
    assert calls(env_dir) == []


def test_a_gpu_launch_is_refused_without_step_s_est(env_dir):
    r = run_launcher(env_dir, [SMOKE], DRY_RUN="1", STEP_S_EST="")
    assert r.returncode != 0 and "STEP_S_EST" in r.stderr and "no default" in r.stderr, r.stderr


def test_a_worst_case_above_cap_usd_is_refused(env_dir):
    r = run_launcher(env_dir, [SMOKE], DRY_RUN="1", CAP_USD="1")
    assert r.returncode != 0 and "above CAP_USD" in r.stderr, r.stderr
    assert calls(env_dir) == []


def test_a_completed_trainer_is_not_cancelled_but_a_live_vllm_job_is(env_dir):
    r = run_launcher(env_dir, [SMOKE], timeout=60, STUB_TRAINER_STAGES="RUNNING,COMPLETED", STUB_VLLM_STAGES="RUNNING")
    assert r.returncode == 0, r.stdout + r.stderr
    tid, vid = role_id(env_dir, "trainer"), role_id(env_dir, "vllm")
    assert not any(c[:2] == ["jobs", "cancel"] and c[2] == tid for c in calls(env_dir)), "a COMPLETED trainer got a cancel"
    assert cancelled_ids(env_dir) == [vid]
    assert f"not cancelled: {tid} already COMPLETED" in r.stdout, r.stdout
    assert "final stages: trainer=COMPLETED vllm=CANCELED" in r.stdout, r.stdout


def test_a_trainer_that_completes_before_the_cancel_is_not_cancelled(env_dir):
    # The watch stops on a fault while the trainer still reads RUNNING; it completes before cancel_all reads it again.
    logs = [PHASE_LINE.format(s=1) + RANK0_FAULT]
    r = run_launcher(env_dir, [SMOKE], timeout=60,
                     **watch_env(env_dir, logs, STUB_TRAINER_STAGES="RUNNING,COMPLETED", STUB_VLLM_STAGES="RUNNING"))
    assert r.returncode == 1, r.stdout + r.stderr
    tid, vid = role_id(env_dir, "trainer"), role_id(env_dir, "vllm")
    assert f"not cancelled: {tid} already COMPLETED" in r.stdout, r.stdout
    assert cancelled_ids(env_dir) == [vid]
