"""Stability fixes in the torch-only trainer code, checked without torch (the CPU runner has none): the source must name
the PPO clip's denominator and the degenerate filter's reward. Each check fails on the pre-fix source."""

import ast
import re
from pathlib import Path

HALO = Path(__file__).resolve().parents[2] / "halo"
SEAM = HALO / "trainers/grpo/environmental/loss/loss_forward_weights.py"
STEP_BATCH = HALO / "trainers/grpo/environmental/step_batch.py"
C2B = Path(__file__).resolve().parents[2] / "examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-rl-c2b.yaml"


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found")


def _subscript_assigns(func: ast.FunctionDef) -> dict[str, ast.expr]:
    """Map the constant/name key of each ``obj[key] = value`` in ``func`` to its value expression."""
    out = {}
    for node in ast.walk(func):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Subscript):
            key = node.targets[0].slice
            if isinstance(key, ast.Name):
                out[key.id] = node.value
    return out


def test_ppo_clip_denominator_is_the_sampler_logps():
    """The clip's old logps must be the sampler's, not the round-start logps (identically 1 at one step)."""
    func = _function(ast.parse(SEAM.read_text()), "_weigh_from_loss_forward")
    value = _subscript_assigns(func).get("PPO_OLD_LOGPS_KEY")
    assert value is not None, "_weigh_from_loss_forward must write seam[PPO_OLD_LOGPS_KEY]"
    names = {n.id for n in ast.walk(value) if isinstance(n, ast.Name)}
    assert "sampling_logps" in names and "corrected" in names


def test_ratio_multiplier_is_not_the_clipped_ratio_again():
    """TRL multiplies the loss by the IMPORTANCE_RATIO_KEY value; the ratio is already inside the clipped coefficient."""
    func = _function(ast.parse(SEAM.read_text()), "_weigh_from_loss_forward")
    value = _subscript_assigns(func).get("IMPORTANCE_RATIO_KEY")
    assert isinstance(value, ast.Name) and value.id == "multiplier"


def test_degenerate_filter_reads_the_objective():
    source = STEP_BATCH.read_text()
    assert "degenerate_group_mask(objectives" in source
    assert "[r.total_reward for r in rows.rollout_results]" not in source


def _yaml_scalars(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text().splitlines():
        code = line.split("#", 1)[0].rstrip()
        match = re.match(r"^([a-z_]+): (.+)$", code)
        if match:
            values[match.group(1)] = match.group(2).strip()
    return values


def test_c2b_config_carries_the_fixes_and_lora_r64():
    values = _yaml_scalars(C2B)
    assert float(values["learning_rate"]) == 1e-5
    assert float(values["epsilon"]) == 0.2
    assert float(values["epsilon_high"]) == 0.28
    assert float(values["delta"]) == 3.0
    assert float(values["scale_rewards_std_floor"]) == 0.1
    assert float(values["beta"]) == 0.0
    assert int(values["warmup_steps"]) == 3
    assert int(values["save_steps"]) == 3
    assert int(values["save_total_limit"]) == 10
    assert int(values["max_steps"]) == 48
    assert values["hub_model_id"] == "rahulsingh22/sensorbench-q35-rl-c2b"
    assert int(values["lora_r"]) == 64 and int(values["lora_alpha"]) == 128
    assert values["model_name_or_path"] == "rahulsingh22/sensorbench-q35-rl-c1-merged-r10"
    assert "efficiency_overlong_penalty: 0.2" in C2B.read_text()
    modules = re.findall(r"^- (\w+_proj|in_proj_\w+|out_proj)$", C2B.read_text(), re.M)
    assert len(modules) == 12
