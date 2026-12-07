"""Stability rules: config refusals, window checks, the watch on the real RL logs, and the launcher's stop path.

The replays read runs/q35_rl_c1_trainer.log (stable, 60 steps) and runs/q35_rl_c2_trainer.log (collapsed) in the outer
white/ folder. The launcher stop path runs env_grpo_ng.sh on a temp repo tree with the stub `hf` of
test_launcher_env_grpo_ng.py: no network, no paid job.
"""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parents[0].parent  # halo-private
SCRIPTS = ROOT / "sensorbench/scripts"
HF_JOBS = SCRIPTS / "hf_jobs"
WHITE_RUNS = ROOT.parent / "runs"
C1_LOG = WHITE_RUNS / "q35_rl_c1_trainer.log"
C2_LOG = WHITE_RUNS / "q35_rl_c2_trainer.log"
C3_PILOT_LOG = WHITE_RUNS / "q35_rl_c3_pilot_trainer.peek.log"
C2_YAML = ROOT / "examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-rl-c2.yaml"
C2B_YAML = ROOT / "examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-rl-c2b.yaml"
PPO_LINE = "seam[PPO_OLD_LOGPS_KEY] = torch.where(corrected, sampling_logps, logps)"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TESTS))

import stability_rules as sr  # noqa: E402
import test_launcher_env_grpo_ng as L  # noqa: E402

MODULES = list(sr.REQUIRED_MODULES)


def good_cfg(**over):
    cfg = {"use_peft": True, "beta": 0.01, "loss_forward_importance_weights": False, "learning_rate": 5e-6,
           "save_steps": 3, "lora_r": 64, "lora_alpha": 128, "lora_target_modules": MODULES,
           "isr_geo_band_min": 0.5}
    cfg.update(over)
    return cfg


def steps_of(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    return sr.parse_metric_dicts(text), text


def windows(steps):
    by = dict(steps)
    base = sr.baseline_from_steps([by[1], by[2], by[3]])
    for c in range(sr.CHECK_EVERY, max(by) + 1, sr.CHECK_EVERY):
        if all(s in by for s in (c - 2, c - 1, c)):
            yield c, sr.check_window([by[c - 2], by[c - 1], by[c]], base)


def test_parse_numbers_steps_from_phase_lines_and_ignores_progress_escapes():
    text = ("\x1b[A  1/3 [00:01<00:02]\n"
            "PHASE step=1 name=sync\n"
            "PHASE step=2 name=sync\n\x1b[A{'loss': '0.1', 'entropy': '0.2'}\n"
            "PHASE step=3 name=sync\n{'loss': '0.3', 'entropy': '0.4'}\n")
    got = sr.parse_metric_dicts(text)
    assert [s for s, _ in got] == [1, 2]
    assert got[1][1]["entropy"] == "0.4"


def test_replay_c1_stable_run_never_stops_at_any_checkpoint():
    assert C1_LOG.exists(), f"missing replay log {C1_LOG}"
    steps, _ = steps_of(C1_LOG)
    assert [s for s, _ in steps] == list(range(1, 61)), "c1 must parse as steps 1-60"
    hits = [(c, r) for c, r in windows(steps) if r]
    assert hits == [], f"false stop on the stable c1 run: {hits}"


def test_replay_c2_collapse_stops_by_step_15_before_step_20():
    assert C2_LOG.exists(), f"missing replay log {C2_LOG}"
    steps, _ = steps_of(C2_LOG)
    assert [s for s, _ in steps] == list(range(1, 21))
    first = next(c for c, r in windows(steps) if r)
    assert first <= 15, f"c2 must trigger by step 15, first trigger {first}"
    assert first < 20
    reasons = dict(windows(steps))[15]
    assert any(r.startswith("entropy mean") for r in reasons), reasons


def test_watch_cli_writes_stop_record_with_step_reasons_and_checkpoint(tmp_path):
    state, out = tmp_path / "s.json", tmp_path / "stab.json"
    r = subprocess.run([sys.executable, str(SCRIPTS / "stability_rules.py"), "watch", "--log", str(C2_LOG),
                        "--state", str(state), "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "STABILITY STOP at step" in r.stdout
    rec = json.loads(out.read_text())
    assert rec["step"] <= 15 and rec["reasons"]
    assert rec["last_checkpoint_saved_step"] == 20
    assert rec["hub_push_verified"] is False  # no push line in the log: the record never claims a verified push


def test_watch_on_stable_run_is_quiet_and_exit_zero(tmp_path):
    r = subprocess.run([sys.executable, str(SCRIPTS / "stability_rules.py"), "watch", "--log", str(C1_LOG),
                        "--state", str(tmp_path / "s.json"), "--out", str(tmp_path / "o.json")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
    assert not (tmp_path / "o.json").exists()


def test_resumed_run_uses_stored_baseline_and_global_steps(tmp_path):
    # A resumed log starts at global step 7; the first run's baseline (steps 1-3) and checked_through live in the state.
    text = C2_LOG.read_text(encoding="utf-8", errors="replace")
    matches = list(re.finditer(r"\{'loss': [^}]*\}", text))
    tail = text[matches[5].end():]
    full, _ = steps_of(C2_LOG)
    base = sr.baseline_from_steps([dict(full)[1], dict(full)[2], dict(full)[3]])
    log = tmp_path / "resumed.log"
    log.write_text(tail)
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"baseline": base, "checked_through": 6}))
    rc, lines = sr.watch(log, state, tmp_path / "out.json")
    assert rc == 3, lines
    # 0.12 objective and the relative logratio rule put the first stop at 15 (the replay test pins the same step).
    assert json.loads((tmp_path / "out.json").read_text())["step"] == 15


def test_window_flags_non_finite_loss_and_zero_progress():
    base = sr.C1_BASELINE
    ok = {"entropy": "0.15", "episode/truncation_rate": "0", "sampling/is_ratio_max": "1.5",
          "sampling/logratio_mean": "-0.02", "episode/empty_turns": "0", "episode/generation_tokens": "1500",
          "reward/objective": "0.9", "loss": "0.1", "grad_norm": "0.2"}
    assert sr.check_window([ok, ok, ok], base) == []
    bad = dict(ok, loss="nan")
    assert any("non-finite loss" in r for r in sr.check_window([ok, ok, bad], base))
    idle = dict(ok, grad_norm="0")
    assert any("zero progress" in r for r in sr.check_window([idle, idle, idle], base))


def test_is_ratio_must_sit_at_cap_on_all_three_steps():
    base = sr.C1_BASELINE
    ok = {"sampling/is_ratio_max": "3.0"}
    assert any("at the 3 cap" in r for r in sr.check_window([ok, ok, ok], base))
    assert not any("cap" in r for r in sr.check_window([ok, ok, {"sampling/is_ratio_max": "2.0"}], base))


def test_check_config_accepts_a_compliant_config():
    assert sr.check_config(good_cfg()) == []


def test_check_config_refuses_each_collapse_setting():
    assert any("loss_forward_importance_weights" in r for r in
               sr.check_config(good_cfg(beta=0.0, loss_forward_importance_weights=True)))
    assert any("lower importance-weight clamp" in r for r in sr.check_config(good_cfg(beta=0.0, isr_geo_band_min=None)))
    assert sr.check_config(good_cfg(beta=0.0)) == []
    assert any("learning_rate" in r for r in sr.check_config(good_cfg(learning_rate=5e-5)))
    assert sr.check_config(good_cfg(learning_rate=5e-5, allow_high_lr=True)) == []
    assert any("save_steps 10" in r for r in sr.check_config(good_cfg(save_steps=10)))
    assert any("save_steps is missing" in r for r in sr.check_config(good_cfg(save_steps=None)))
    assert any("lora_r" in r for r in sr.check_config(good_cfg(lora_r=16)))
    assert any("lacks" in r for r in sr.check_config(good_cfg(lora_target_modules=MODULES[:-1])))
    assert any("zero_gradient_round_limit" in r for r in sr.check_config(good_cfg(zero_gradient_round_limit=None)))


def test_c2_yaml_is_refused_with_the_real_reasons():
    reasons = sr.check_config(sr.parse_flat_yaml(C2_YAML))
    assert any("no trust region" in r for r in reasons)
    assert any("learning_rate 5e-05" in r for r in reasons)
    assert any("save_steps 10" in r for r in reasons)


def test_c2b_yaml_passes_the_gate_through_the_ppo_clip():
    assert sr.check_config(sr.parse_flat_yaml(C2B_YAML)) == []


def test_ppo_clip_is_a_trust_region_only_with_both_knobs_and_the_source_fix(tmp_path):
    real = (ROOT / "halo/trainers/grpo/environmental/loss/loss_forward_weights.py").read_text(encoding="utf-8")
    assert PPO_LINE in real, "the shipped source no longer takes the sampler logps as the clip denominator"
    unfixed = tmp_path / "loss_forward_weights.py"
    unfixed.write_text(real.replace(PPO_LINE, "seam[PPO_OLD_LOGPS_KEY] = logps"), encoding="utf-8")
    ppo = dict(beta=0.0, loss_forward_importance_weights=True, epsilon_high=0.28, delta=3.0, isr_geo_band_min=None)
    assert sr.check_config(good_cfg(**ppo)) == []
    assert any("no trust region" in r for r in sr.check_config(good_cfg(**ppo), source=unfixed))
    assert any("no trust region" in r for r in sr.check_config(good_cfg(**{**ppo, "delta": None})))
    assert any("no trust region" in r for r in sr.check_config(good_cfg(**{**ppo, "epsilon_high": None})))
    assert any("no trust region" in r for r in
               sr.check_config(good_cfg(**{**ppo, "loss_forward_importance_weights": False})))
    assert sr.check_config(good_cfg(beta=0.01, loss_forward_importance_weights=True)) == []


def make_repo(tmp_path, cfg_text):
    """A repo tree the launcher can run from: its hf_jobs and the stability checker are copies, the rest of sensorbench
    is symlinked, and the config is a file under the tree (the launcher needs its config under REPO_ROOT)."""
    repo = tmp_path / "repo"
    sb, scripts = repo / "sensorbench", repo / "sensorbench/scripts"
    scripts.mkdir(parents=True)
    for entry in (ROOT / "sensorbench").iterdir():
        if entry.name != "scripts":
            (sb / entry.name).symlink_to(entry)
    for entry in SCRIPTS.iterdir():
        if entry.name not in ("hf_jobs",):
            (scripts / entry.name).symlink_to(entry)
    shutil.copytree(HF_JOBS, scripts / "hf_jobs", ignore=shutil.ignore_patterns("__pycache__"))
    (repo / ".env").write_text("")  # common.sh sources it; the test needs no keys
    (repo / "cfg").mkdir()
    (repo / "cfg/run.yaml").write_text(cfg_text)
    return repo


def compliant_yaml():
    mods = "\n".join(f"- {m}" for m in MODULES)
    return ("model_name_or_path: rahulsingh22/sensorbench-q35-rl-c1-merged\nuse_peft: true\nbeta: 0.01\n"
            "loss_forward_importance_weights: false\nisr_geo_band_min: 0.5\nlora_r: 64\nlora_alpha: 128\n"
            f"lora_target_modules:\n{mods}\nlearning_rate: 5.0e-06\nsave_steps: 3\nmax_steps: 60\n")


def launch_env(d, repo, stage_logs):
    env = L.base_env(d)
    jobs_sha = subprocess.run([sys.executable, str(repo / "sensorbench/scripts/hf_jobs/snapshot_hash.py"),
                               "--jobs-only", str(repo / "sensorbench/scripts/hf_jobs")],
                              capture_output=True, text=True, check=True).stdout.strip()
    (d["runs"] / "preflight_pass.json").write_text(json.dumps(
        {"passed": True, "snapshot_sha": L.SNAPSHOT, "commit": L.COMMIT, "jobs_sha": jobs_sha, "config": "cfg/run.yaml",
         "job_id": "0" * 24, "image": "x"}))
    ld = d["tmp"] / "trainer_logs"
    ld.mkdir(exist_ok=True)
    for i, chunk in enumerate(stage_logs, 1):
        (ld / f"{i}.txt").write_text(chunk)
    env.update(STUB_TRAINER_LOGDIR=str(ld), STEP_S_EST="60", MAX_STEPS="60", TRAINER_MIN="60", VLLM_MIN="65",
               POLL_S="1", STALL_MIN="30", NOLINE_MIN="30")
    return env


def run_launch(d, repo, env):
    return subprocess.run(["/bin/bash", str(repo / "sensorbench/scripts/hf_jobs/env_grpo_ng.sh"), "cfg/run.yaml"],
                          env=env, capture_output=True, text=True, timeout=120, cwd=str(repo))


@pytest.fixture
def env_dir(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uvx").write_text(L.UVX_STUB.format(python=sys.executable))
    (bin_dir / "uvx").chmod(0o755)
    (bin_dir / "sleep").write_text(L.SLEEP_STUB)
    (bin_dir / "sleep").chmod(0o755)
    state = tmp_path / "state"
    for sub in ("roles", "cancelled", "counts"):
        (state / sub).mkdir(parents=True)
    runs = tmp_path / "runs"
    runs.mkdir()
    return {"bin": bin_dir, "state": state, "runs": runs, "tmp": tmp_path}


def c2_increments():
    """The c2 log cut into one chunk per completed step, each chunk ending at its metrics line (what the watch fetches)."""
    text = C2_LOG.read_text(encoding="utf-8", errors="replace")
    chunks, prev = [], 0
    for m in re.finditer(r"\{'loss': [^}]*\}", text):
        chunks.append(text[prev:m.end()])
        prev = m.end()
    return chunks


def test_launcher_refuses_the_c2_config_before_any_hf_call(tmp_path, env_dir):
    repo = make_repo(tmp_path, C2_YAML.read_text())
    r = run_launch(env_dir, repo, launch_env(env_dir, repo, ["x"]))
    assert r.returncode == 1, r.stdout + r.stderr
    assert "stability_rules.py refused" in r.stderr, r.stderr
    assert not [c for c in L.calls(env_dir) if c[:2] == ["jobs", "run"]], "a job was launched"


def test_launcher_stops_and_cancels_both_jobs_on_the_c2_collapse(tmp_path, env_dir):
    repo = make_repo(tmp_path, compliant_yaml())
    env = launch_env(env_dir, repo, c2_increments())
    env.update(TAG="sbtest")
    r = run_launch(env_dir, repo, env)
    assert r.returncode == 5, r.stdout + r.stderr
    assert "STABILITY STOP at step 15" in r.stdout, r.stdout
    assert "WATCH STOP: stability check failed" in r.stdout, r.stdout
    assert len(L.cancelled_ids(env_dir)) == 2, r.stdout
    rec = json.loads((env_dir["runs"] / "sbtest.stability.json").read_text())
    assert rec["step"] == 15 and rec["reasons"]


def test_launcher_stable_c1_run_is_not_stopped_by_the_watch(tmp_path, env_dir):
    repo = make_repo(tmp_path, compliant_yaml())
    c1 = C1_LOG.read_text(encoding="utf-8", errors="replace")
    chunks, prev = [], 0
    for m in re.finditer(r"\{'loss': [^}]*\}", c1):
        chunks.append(c1[prev:m.end()])
        prev = m.end()
    env = launch_env(env_dir, repo, chunks)
    env.update(STUB_TRAINER_STAGES="RUNNING,COMPLETED")
    r = run_launch(env_dir, repo, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "STABILITY STOP" not in r.stdout and "WATCH STOP" not in r.stdout, r.stdout


def _window(**vals):
    d = {"entropy": "0.19", "episode/truncation_rate": "0", "sampling/is_ratio_max": "1.5", "episode/empty_turns": "0",
         "episode/generation_tokens": "1500", "reward/objective": "0.82", "loss": "0.1", "grad_norm": "0.2",
         "sampling/logratio_mean": "-0.01"}
    d.update({k: str(v) for k, v in vals.items()})
    return [d, d, d]


def test_objective_drop_threshold_is_0_12_against_the_runs_own_baseline():
    base = {"entropy": 0.19, "objective": 0.82, "gen_tokens": 1500.0}
    assert sr.check_window(_window(**{"reward/objective": 0.82 - 0.11}), base) == []
    assert any("objective" in r for r in sr.check_window(_window(**{"reward/objective": 0.82 - 0.13}), base))


def test_no_objective_or_relative_rule_without_the_runs_own_baseline():
    reasons = sr.check_window(_window(**{"reward/objective": 0.10, "sampling/logratio_mean": -0.03}), None)
    assert not any("objective" in r or "logratio" in r for r in reasons)


def test_logratio_is_relative_to_the_runs_baseline_with_an_absolute_floor():
    base = {"logratio": -0.005}   # limit max(-0.06, -0.025) = -0.025
    assert not any("logratio" in r for r in sr.check_window(_window(**{"sampling/logratio_mean": -0.02}), base))
    assert any("logratio" in r for r in sr.check_window(_window(**{"sampling/logratio_mean": -0.03}), base))
    # a very negative baseline cannot loosen the rule below the absolute floor
    assert any("logratio" in r for r in
               sr.check_window(_window(**{"sampling/logratio_mean": -0.07}), {"logratio": -0.2}))


def test_baseline_carries_logratio_only_when_logged():
    steps = [{"entropy": "0.2", "reward/objective": "0.8", "episode/generation_tokens": "1500",
              "sampling/logratio_mean": "-0.01"}] * 3
    assert sr.baseline_from_steps(steps)["logratio"] == pytest.approx(-0.01)
    no_lr = [{k: v for k, v in s.items() if k != "sampling/logratio_mean"} for s in steps]
    assert "logratio" not in sr.baseline_from_steps(no_lr)


def test_watch_blind_stops_after_two_failed_checks_in_a_row(tmp_path):
    state, out = tmp_path / "s.json", tmp_path / "o.json"
    state.write_text(json.dumps({"seen": True}))
    rc1, _ = sr.blind(json.loads(state.read_text()), state, out, "log fetch failed")
    assert rc1 == 0 and not out.exists()
    rc2, _ = sr.blind(json.loads(state.read_text()), state, out, "log fetch failed")
    assert rc2 == 3
    assert "watch blind" in json.loads(out.read_text())["reasons"][0]


def test_watch_on_a_log_that_vanishes_after_steps_is_blind(tmp_path):
    state, out = tmp_path / "s.json", tmp_path / "o.json"
    state.write_text(json.dumps({"seen": True}))
    assert sr.watch(tmp_path / "gone.log", state, out)[0] == 0
    assert sr.watch(tmp_path / "gone.log", state, out)[0] == 3
    assert "watch blind" in json.loads(out.read_text())["reasons"][0]


def test_blind_check_before_any_step_is_not_counted(tmp_path):
    r = subprocess.run([sys.executable, str(SCRIPTS / "stability_rules.py"), "blind", "--state",
                        str(tmp_path / "s.json"), "--out", str(tmp_path / "o.json"), "--why", "log fetch failed"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and not (tmp_path / "s.json").exists()


# ---- a batch trained twice (the c2/c2b cold-start bug): the trainer logs each round's first 3 prompt ids ----
def _ids_log(*steps):
    return "".join(f"TRAINED_PROMPT_IDS step={s} ids={ids}\n" for s, ids in steps)


def test_repeated_batches_flags_a_step_on_the_previous_steps_ids():
    text = _ids_log((1, "a1,b2,c3"), (2, "a1,b2,c3"), (3, "d4,e5,f6"))
    reasons = sr.repeated_batches(text, 0, 3)
    assert len(reasons) == 1 and "steps 1 and 2" in reasons[0]


def test_repeated_batches_is_quiet_on_distinct_batches_and_on_logs_without_ids():
    assert sr.repeated_batches(_ids_log((1, "a1"), (2, "b2"), (3, "c3")), 0, 3) == []
    assert sr.repeated_batches("PHASE step=1\n{'loss': 1}\n", 0, 3) == []
    # a step with no line (no generation that step) is skipped, not read as a repeat
    assert sr.repeated_batches(_ids_log((1, "a1"), (3, "a1")), 0, 3) == []


def test_repeated_batches_reads_only_the_unchecked_steps():
    text = _ids_log((1, "a1"), (2, "a1"), (3, "b2"), (4, "b2"))
    assert len(sr.repeated_batches(text, 0, 4)) == 2
    assert [r for r in sr.repeated_batches(text, 3, 4)] == [sr.repeated_batches(text, 0, 4)[1]]


def test_the_watch_stops_a_run_whose_step_2_retrains_step_1(tmp_path):
    steps = "".join(f"PHASE step={s}\n{{'loss': '0.1', 'entropy': '0.2', 'reward/objective': '0.8', "
                    f"'episode/generation_tokens': '1500'}}\n" for s in range(2, 6))
    ids = _ids_log((1, "a1,b2,c3"), (2, "a1,b2,c3"), (3, "d4,e5,f6"))
    log, state, out = tmp_path / "t.log", tmp_path / "s.json", tmp_path / "o.json"
    log.write_text(ids + steps)
    rc, lines = sr.watch(log, state, out)
    assert rc == 3, lines
    assert "batch trained twice" in json.loads(out.read_text())["reasons"][-1]


def test_the_watch_passes_a_run_of_distinct_batches(tmp_path):
    steps = "".join(f"PHASE step={s}\n{{'loss': '0.1', 'entropy': '0.2', 'reward/objective': '0.8', "
                    f"'episode/generation_tokens': '1500'}}\n" for s in range(2, 6))
    ids = _ids_log((1, "a1"), (2, "b2"), (3, "c3"), (4, "d4"))
    log = tmp_path / "t.log"
    log.write_text(ids + steps)
    rc, _ = sr.watch(log, tmp_path / "s.json", tmp_path / "o.json")
    assert rc == 0


def test_the_trainer_logs_the_ids_line_the_rule_parses():
    """The rule's regex and the trainer's log line are one contract; this fails if either side is renamed."""
    source = (ROOT / "halo/trainers/grpo/environmental/async_rollouts.py").read_text()
    assert "TRAINED_PROMPT_IDS step={self.state.global_step + 1} ids={','.join(prompt_ids(prompts))}" in source
    assert sr.PROMPT_IDS_RE.search("TRAINED_PROMPT_IDS step=7 ids=0a1b2c3d,4e5f6a7b").groups() == (
        "7", "0a1b2c3d,4e5f6a7b")
    trainer = (ROOT / "halo/trainers/grpo/environmental/trainer.py").read_text()
    assert "self._log_trained_prompt_ids(expanded_prompts)" in trainer


def _step(entropy, grad_norm="0.5", objective="0.85", gen_tokens="1500"):
    return {"entropy": entropy, "grad_norm": grad_norm, "reward/objective": objective,
            "episode/generation_tokens": gen_tokens}


def _watch_replay(log, tmp_path):
    return sr.watch(log, tmp_path / "state.json", tmp_path / "out.json")


def test_zero_grad_step_is_skipped_in_the_baseline():
    by = {1: _step("0.24"), 2: _step("0.0", grad_norm="0"), 3: _step("0.24")}
    chosen = sr.select_baseline_steps(by)
    assert chosen == [by[1], by[3]]
    assert sr.baseline_from_steps(chosen)["entropy"] == pytest.approx(0.24)


def test_baseline_extends_to_later_valid_steps_when_only_one_of_steps_1_to_3_is_valid():
    by = {1: _step("0.20"), 2: _step("0", grad_norm="0"), 3: _step("0", grad_norm="0"), 4: _step("0.22"),
          5: _step("0.24")}
    assert sr.select_baseline_steps(by) == [by[1], by[4], by[5]]
    assert sr.select_baseline_steps({s: by[s] for s in (1, 2, 3, 4)}) is None


def test_zero_entropy_step_is_skipped_in_a_window():
    base = {"entropy": 0.24}   # limit 0.36
    window = [_step("0.40"), _step("0", grad_norm="0.4"), _step("0.40")]
    assert any(r.startswith("entropy mean 0.400") for r in sr.check_window(window, base))
    assert sr.check_window([_step("0.30"), _step("0", grad_norm="0.4"), _step("0.30")], base) == []
    assert any(r.startswith("entropy mean") for r in sr.check_window([_step("0.40")] * 3, base))


def test_window_of_only_degenerate_steps_skips_relative_rules_and_keeps_zero_progress():
    window = [_step("0", grad_norm="0")] * 3
    assert sr.check_window(window, {"entropy": 0.1, "objective": 0.9}) == ["zero progress: grad_norm 0 on all 3 steps"]


def test_watch_starts_no_window_before_a_baseline_exists(tmp_path):
    log = tmp_path / "t.log"
    log.write_text("\n".join(f"PHASE step={n + 1} name=sync\n{{'loss': '0', 'grad_norm': '0', 'entropy': '0'}}"
                             for n in range(1, 8)))
    rc, lines = sr.watch(log, tmp_path / "s.json", tmp_path / "o.json")
    assert rc == 0 and any("no baseline yet" in ln for ln in lines)
    assert json.loads((tmp_path / "s.json").read_text()).get("checked_through", 0) == 0


def test_replay_c3_pilot_with_a_degenerate_step_2_never_stops(tmp_path):
    """Regression case: step 2 of the c3 pilot is a fully degenerate batch (grad_norm 0, entropy 0). Counting it set the
    baseline to 0.160 and the limit to the 0.25 floor, so the unfixed watch stopped at step 6 with "entropy mean 0.253 >
    0.250". Without that step the baseline is 0.240 and the limit 0.359."""
    assert C3_PILOT_LOG.exists(), f"missing replay log {C3_PILOT_LOG}"
    steps, _ = steps_of(C3_PILOT_LOG)
    assert not sr.is_valid_step(dict(steps)[2])
    rc, lines = _watch_replay(C3_PILOT_LOG, tmp_path)
    assert rc == 0, lines
    assert not (tmp_path / "out.json").exists()
    assert json.loads((tmp_path / "state.json").read_text())["baseline"]["entropy"] == pytest.approx(0.240, abs=0.002)


def test_replay_c2_collapse_still_stops_at_step_15_through_the_watch(tmp_path):
    assert C2_LOG.exists(), f"missing replay log {C2_LOG}"
    rc, lines = _watch_replay(C2_LOG, tmp_path)
    assert rc == 3, lines
    assert json.loads((tmp_path / "out.json").read_text())["step"] == 15


def test_replay_c1_stable_run_never_stops_through_the_watch(tmp_path):
    assert C1_LOG.exists(), f"missing replay log {C1_LOG}"
    rc, lines = _watch_replay(C1_LOG, tmp_path)
    assert rc == 0, lines
    assert not (tmp_path / "out.json").exists()
