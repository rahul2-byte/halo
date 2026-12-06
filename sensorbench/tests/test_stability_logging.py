"""Stability logging, checked without torch: each truncated episode gets one exclusive cause, the environment emits the
cause indicators, the c2b config carries the agreed values, and the halo files changed for the run ship in the overlay.
"""

import __future__

import ast
import importlib.util
import logging
import math
import re
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
HALO = ROOT / "halo"
CAUSES = HALO / "environments/episodes/truncation_causes.py"
ENV_BASE = HALO / "environments/environment_base.py"
C2B = ROOT / "examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-rl-c2b.yaml"
PUSH_CODE = ROOT / "sensorbench/scripts/hf_jobs/push_code.sh"


def _load_causes():
    spec = importlib.util.spec_from_file_location("truncation_causes", CAUSES)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cause(**overrides):
    case = {"truncated": True, "num_turns": 3, "max_turns": 10, "budget_exhausted": False, "cut_turns": 0}
    case.update(overrides)
    return _load_causes().truncation_cause(**case)


def test_turn_cap_is_its_own_cause():
    assert _cause(num_turns=10) == "trunc_turn_cap"


def test_budget_exhaustion_takes_precedence_over_turn_cap():
    assert _cause(num_turns=10, budget_exhausted=True) == "trunc_token_budget"


def test_unrecovered_cut_turn_is_a_turn_length_cause():
    assert _cause(cut_turns=2) == "trunc_turn_length"


def test_truncation_without_a_known_cause_is_other():
    assert _cause() == "trunc_other"


def test_untruncated_episode_has_no_cause_even_with_cut_turns():
    assert _cause(truncated=False, cut_turns=2, num_turns=10, budget_exhausted=True) is None


def test_indicators_are_exclusive_and_cover_every_cause():
    mod = _load_causes()
    assert mod.TRUNCATION_CAUSES == ("trunc_turn_cap", "trunc_token_budget", "trunc_turn_length", "trunc_other")
    for cause in mod.TRUNCATION_CAUSES:
        indicators = mod.cause_indicators(cause)
        assert indicators == {name: float(name == cause) for name in mod.TRUNCATION_CAUSES}
    assert set(mod.cause_indicators(None).values()) == {0.0}


def test_environment_emits_the_cause_indicators_per_episode():
    source = ENV_BASE.read_text()
    assert "truncation_cause(" in source
    assert 'metrics.update({f"episode/{name}": value for name, value in cause_indicators(cause).items()})' in source


def test_c2b_config_carries_the_agreed_values():
    text = C2B.read_text()

    def value(key):
        match = re.search(rf"^{key}:\s*(\S+)", text, re.MULTILINE)
        assert match, f"{key} missing from c2b config"
        return match.group(1)

    assert value("rollout_top_p") == "1.0"
    assert value("max_steps") == "57"
    assert value("lora_r") == "64"
    assert value("lora_alpha") == "128"
    assert value("save_steps") == "3"
    assert value("learning_rate") == "1.0e-05"
    assert value("rollout_temperature") == "0.7"


def _halo_overlay() -> set[str]:
    text = PUSH_CODE.read_text()
    block = re.search(r"HALO_OVERLAY=\((.*?)\n\)", text, re.DOTALL)
    assert block, "HALO_OVERLAY array not found in push_code.sh"
    return {line.strip() for line in block.group(1).splitlines() if line.strip()}


def test_halo_files_changed_for_the_run_ship_in_the_overlay():
    overlay = _halo_overlay()
    # 11677934 changed these halo files; this change adds the two environment files.
    expected = {
        "halo/trainers/grpo/environmental/step_batch.py",
        "halo/trainers/grpo/environmental/loss/loss_forward_weights.py",
        "halo/environments/environment_base.py",
        "halo/environments/episodes/truncation_causes.py",
    }
    missing = expected - overlay
    assert not missing, f"not in HALO_OVERLAY: {sorted(missing)}"


def _binds(node: ast.stmt, names: set[str]) -> bool:
    """Whether a top-level statement defines one of ``names``."""
    if isinstance(node, ast.FunctionDef):
        return node.name in names
    targets = (
        node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
    )
    return any(isinstance(t, ast.Name) and t.id in names for t in targets)


def _load_defs(path: Path, names: set[str], seeds: dict | None = None) -> dict:
    """Executes the top-level definitions in ``names`` from ``path`` without importing the module, which imports torch.
    ``seeds`` supplies the names those definitions reach outside themselves."""
    body = [node for node in ast.parse(path.read_text()).body if _binds(node, names)]
    namespace = dict(seeds or {})
    flags = __future__.annotations.compiler_flag if "from __future__ import annotations" in path.read_text() else 0
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec", flags=flags), namespace)
    return namespace


ROLLOUT_METRICS = HALO / "trainers/grpo/environmental/rollout_metrics.py"
PUSH_PARITY = HALO / "trainers/grpo/rollout/push_parity.py"
RAY_ACTORS = HALO / "environments/rollouts/ray_actors.py"
ONLINE = HALO / "trainers/grpo/online.py"
ASYNC_ROLLOUTS = HALO / "trainers/grpo/environmental/async_rollouts.py"


def _timeout_defs():
    return _load_defs(
        ROLLOUT_METRICS,
        {"TIMEOUT_ERROR_PREFIXES", "CANCELLED_EPISODE_ERROR", "is_timeout_or_cancel_error"},
    )


@pytest.mark.parametrize(
    "error",
    [
        "TimeoutError",
        "TimeoutError: timed out",
        "DeadlineExpired: episode exceeded its 1200s deadline (0s of engine pause excluded)",
        "Unknown error",
    ],
)
def test_deadline_and_cancelled_episodes_count_as_trunc_timeout(error):
    assert _timeout_defs()["is_timeout_or_cancel_error"](error) is True


@pytest.mark.parametrize("error", [None, "", "ValueError: bad row", "RolloutHTTPError: vLLM error (status 500)"])
def test_other_errors_and_clean_episodes_are_not_trunc_timeout(error):
    assert _timeout_defs()["is_timeout_or_cancel_error"](error) is False


def test_trunc_timeout_metric_is_recorded_per_episode_in_the_round():
    source = ROLLOUT_METRICS.read_text()
    assert 'metrics.mean("episode/trunc_timeout", float(is_timeout_or_cancel_error(result.error)))' in source


def test_error_strings_the_classifier_reads_are_still_produced():
    # The classifier matches these literals; if the producers change, the metric silently reads zero.
    source = RAY_ACTORS.read_text()
    assert "class DeadlineExpired(TimeoutError):" in source
    assert 'describe_exception(error) if error is not None else "Unknown error"' in source


def test_parity_probe_runs_at_step_zero_and_every_third_step():
    defs = _load_defs(PUSH_PARITY, {"PARITY_PROBE_INTERVAL_STEPS", "is_parity_probe_step"})
    due = [step for step in range(16) if defs["is_parity_probe_step"](step)]
    assert due == [0, 3, 6, 9, 12, 15]


class _State:
    def __init__(self, global_step):
        self.global_step = global_step


class _Client:
    def __init__(self, engine_logps):
        self.engine_logps = engine_logps

    def served_max_model_len(self):
        return 4096

    def score_completion_logprobs(self, prompt, completion):
        return list(self.engine_logps)


class _Trainer:
    def __init__(self, global_step, trainer_logps=(-1.0, -2.0, -3.0)):
        self.state = _State(global_step)
        self._metrics = {"train": defaultdict(list)}
        self.last_parity_probe_step = None
        self.parallelism_config = SimpleNamespace(is_cp_mode=False)
        self.processing_class = None
        self._rollout_weight_precision = "bf16"
        self._trainer_logps_value = list(trainer_logps)


def _parity_verify(mode, engine_logps=(-3.0, -4.0, -5.0)):
    """Runs the real ``verify_first_push_parity`` with the torch-bound helpers replaced by stubs."""
    names = {
        "PARITY_PROBE_INTERVAL_STEPS",
        "PARITY_GAP_KEY",
        "is_parity_probe_step",
        "PARITY_MAX_MEAN_GAP_NATS",
        "_FP8_BLOCK_GAP_GROWTH",
        "_scoring_client",
        "_run_on_rank0_or_warn",
        "_compare_on_rank0",
        "verify_first_push_parity",
    }
    seeds = {
        "RolloutWeightPrecision": str,
        "math": math,
        "resolve_parity_probe_mode": lambda: mode,
        "broadcast_from_rank0": lambda value: value,
        "counting_probe_token_ids": lambda tokenizer: [1, 2, 3, 4],
        "_trainer_logps": lambda trainer, token_ids: list(trainer._trainer_logps_value),
        "run_on_rank0_raising_everywhere": lambda step, *_: step(),
        "refusal_text": str,
        "is_global_main_process": lambda: False,
        "logger": logging.getLogger("parity-test"),
        "WeightSyncPool": type("WeightSyncPool", (), {}),
    }
    ns = _load_defs(PUSH_PARITY, names, seeds)
    return ns


def _run_verify(mode, step, engine_logps=(-3.0, -4.0, -5.0), trainer=None):
    ns = _parity_verify(mode)
    trainer = trainer or _Trainer(step)
    ns["verify_first_push_parity"](trainer, _Client(engine_logps))
    return trainer


def test_parity_gap_is_logged_on_a_probed_step_without_raising():
    # Mean gap is 2.0 nats against the 1.0 bound: logged and warned, never raised, past step 0.
    trainer = _run_verify("raise", step=3)
    assert trainer._metrics["train"]["weight_sync/parity_gap_nats"] == [pytest.approx(2.0)]


def test_parity_probe_at_step_zero_still_raises_past_the_bound():
    with pytest.raises(ValueError, match="nats per position"):
        _run_verify("raise", step=0)


def test_parity_probe_skips_steps_off_the_schedule():
    trainer = _run_verify("raise", step=10)
    assert trainer.last_parity_probe_step is None
    assert "weight_sync/parity_gap_nats" not in trainer._metrics["train"]


def test_parity_probe_runs_once_per_step_when_several_pushes_land():
    trainer = _Trainer(3)
    _run_verify("warn", step=3, trainer=trainer)
    _run_verify("warn", step=3, trainer=trainer)
    assert len(trainer._metrics["train"]["weight_sync/parity_gap_nats"]) == 1


def test_parity_probe_is_off_when_disabled():
    trainer = _run_verify("off", step=3)
    assert "weight_sync/parity_gap_nats" not in trainer._metrics["train"]


def test_both_trainers_track_the_probed_step_not_a_first_push_flag():
    for path in (ONLINE, ASYNC_ROLLOUTS):
        source = path.read_text()
        assert "last_parity_probe_step: int | None = None" in source
        assert "first_push_verified" not in source


def test_parity_and_timeout_files_ship_in_the_overlay():
    overlay = _halo_overlay()
    expected = {
        "halo/trainers/grpo/rollout/push_parity.py",
        "halo/trainers/grpo/environmental/rollout_metrics.py",
    }
    assert not expected - overlay, f"not in HALO_OVERLAY: {sorted(expected - overlay)}"
