"""Stability logging, checked without torch: each truncated episode gets one exclusive cause, the environment emits the
cause indicators, the c2b config carries the agreed values, and the halo files changed for the run ship in the overlay.
"""

import importlib.util
import re
from pathlib import Path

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
