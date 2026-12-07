"""Static checks on the Qwen3.5 env-GRPO smoke config and the launcher files (stdlib only, no Halo import)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # halo-private
HF_JOBS = ROOT / "sensorbench/scripts/hf_jobs"
SMOKE = ROOT / "examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-smoke.yaml"


def top_level(text):
    out = {}
    for raw in text.splitlines():
        line = re.sub(r"\s+#.*$", "", raw).rstrip()
        m = re.match(r"^([A-Za-z_]\w*):\s*(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def test_smoke_timeouts_and_logging_match_the_speed_plan():
    cfg = top_level(SMOKE.read_text())
    assert cfg["request_timeout"] == "150"
    assert cfg["episode_timeout"] == "420"
    assert cfg["log_phase_times"] == "true"
    assert cfg["log_completions"] == "false"


def test_episode_timeout_stays_under_the_trainer_nccl_watchdog():
    # The trainer sets DIST_NCCL_TIMEOUT_MINUTES; grpo_environmental.py refuses episode_timeout above the watchdog and
    # warns at 80% of it.
    trainer = (HF_JOBS / "env_grpo_ng_trainer.sh").read_text()
    minutes = int(re.search(r"DIST_NCCL_TIMEOUT_MINUTES=(\d+)", trainer).group(1))
    episode = float(top_level(SMOKE.read_text())["episode_timeout"])
    assert episode < 0.8 * minutes * 60


def test_stale_turn_counts_are_gone_from_the_smoke_config():
    text = SMOKE.read_text()
    assert "16 tool turns" not in text
    assert "17 turns" not in text


def test_trainer_checks_the_config_before_locking_data_and_training():
    pre = (HF_JOBS / "pre_gpu.sh").read_text()  # the pre-GPU path both the trainer and the CPU preflight source
    check = pre.index("/jobs/config_check.py")
    lock = pre.index("chown -R root:root")
    assert check < lock
    trainer = (HF_JOBS / "env_grpo_ng_trainer.sh").read_text()
    assert trainer.index("pre_gpu.sh") < trainer.index("torchrun --nproc_per_node=1")


def test_launcher_has_no_fallback_default_and_no_home_path():
    launcher = (HF_JOBS / "env_grpo_ng.sh").read_text()
    assert 'VLLM_FALLBACK_FLAVORS="${VLLM_FALLBACK_FLAVORS:-}"' in launcher
    assert "/home/zeek" not in launcher
    assert "T0=$SECONDS" in launcher
    assert "trap cancel_unfinished EXIT" in launcher


def test_launcher_runs_the_rule19_guard_before_any_hf_call():
    launcher = (HF_JOBS / "env_grpo_ng.sh").read_text()
    assert launcher.index("lora_guard \"$CFG_PATH\"") < launcher.index("hf jobs run")


def test_scheduling_guard_limit_has_a_default_before_its_first_use():
    # set -u: an undefined SCHED_MAX_MIN in the watch loop killed a live launch (cancelled both jobs, 2026-12-08).
    launcher = (HF_JOBS / "env_grpo_ng.sh").read_text()
    default = re.search(r'^SCHED_MAX_MIN="\$\{SCHED_MAX_MIN:-\d+\}"', launcher, re.M)
    first_use = re.search(r"\$\{?SCHED_MAX_MIN\b", launcher)
    assert default and first_use and default.start() < first_use.start()
