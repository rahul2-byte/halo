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
SMOKE = "examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-smoke.yaml"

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
    sys.exit(0)
with open(d / "calls.jsonl", "a") as f:
    f.write(json.dumps(argv) + "\\n")
if argv[:2] == ["jobs", "run"]:
    name = argv[argv.index("--name") + 1]
    role = "trainer" if name.endswith("-trainer") else "vllm"
    if role == "vllm" and os.environ.get("STUB_PIN_VLLM") == "1":
        print("Error: flavor not available where network group is located")
        sys.exit(1)
    jid = f"{{len(list((d / 'roles').iterdir())) + 1:024x}}"
    (d / "roles" / jid).write_text(role)
    print(f"Job started\\nid={{jid}}")
elif argv[:2] == ["jobs", "inspect"]:
    jid = argv[2]
    role = (d / "roles" / jid).read_text()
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
    (d / "cancelled" / argv[2]).write_text("1")
    print("cancelled")
elif argv[:2] == ["jobs", "logs"]:
    print("log text for " + argv[2])
else:
    sys.exit(2)
'''

SLEEP_STUB = "#!/bin/sh\nexit 0\n"
SNAPSHOT = "a" * 64  # the code snapshot CODE_REPO holds in these tests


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


def write_pass(runs, sha, config):
    (runs / "preflight_pass.json").write_text(json.dumps(
        {"passed": True, "snapshot_sha": sha, "config": config, "job_id": "0" * 24, "image": "x"}))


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
    for rel in ("env_grpo_ng.sh", "env_grpo_ng_trainer.sh", "config_check.sh", "common.sh"):
        r = subprocess.run(["/bin/bash", "-n", str(ROOT / "sensorbench/scripts/hf_jobs" / rel)],
                           capture_output=True, text=True)
        assert r.returncode == 0, f"{rel}: {r.stderr}"


def test_dry_run_accepts_smoke_config_with_no_fallback_and_warns_on_trainer_time(env_dir):
    r = run_launcher(env_dir, [SMOKE], DRY_RUN="1")
    assert r.returncode == 0, r.stderr
    assert "DRY RUN, nothing launched" in r.stdout
    assert "vLLM fallbacks if refused (trainer-first only): none" in r.stdout
    assert "WARN: max_steps=5" in r.stderr  # 5 x 750 s + 20 min > TRAINER_MIN 60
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
                     VLLM_FALLBACK_FLAVORS="h200", timeout=60)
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
    assert out.count("cancel sent on exit") == 2, out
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
