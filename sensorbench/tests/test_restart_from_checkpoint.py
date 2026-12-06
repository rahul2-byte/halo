"""Merge-path restart: id exclusion, max_steps rounding, adapter refusal, yaml rewrite. Pure functions, no network."""
import copy
import sys
from collections import Counter
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import restart_from_checkpoint as rfc  # noqa: E402
from stability_rules import REQUIRED_MODULES, check_config, parse_flat_yaml  # noqa: E402

C2_STEP10 = "2624fe171e540a7d9e16efd55ae59fcdc6ac4a65"
YAML_C2B = Path(__file__).resolve().parents[2] / "examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-rl-c2b.yaml"


def good_adapter_config(**over):
    cfg = {"r": 64, "lora_alpha": 128, "use_rslora": False, "use_dora": False, "peft_type": "LORA",
           "target_modules": list(REQUIRED_MODULES)}
    cfg.update(over)
    return cfg


def synthetic_pool(n=465):
    return [(f"id{i:04d}", f"prompt {i}") for i in range(n)]


def completions_for(pool, trained_by_step):
    """{step: 32 prompt strings}: 8 distinct prompts x 4 generations, as the hub completions carry them."""
    out = {}
    for step, idx in trained_by_step.items():
        prompts = [pool[i][1] for i in idx]
        out[step] = [p for p in prompts for _ in range(4)]
    return out


# ---------------------------------------------------------------- adapter refusal
def test_compliant_adapter_config_is_accepted():
    assert rfc.check_adapter_config(good_adapter_config()) is True


@pytest.mark.parametrize("over", [
    {"r": 32}, {"lora_alpha": 64}, {"use_rslora": True}, {"use_dora": True}, {"peft_type": "IA3"},
    {"target_modules": list(REQUIRED_MODULES)[:-1]},
    {"target_modules": list(REQUIRED_MODULES) + ["lm_head"]},
    {"target_modules": "all-linear"},
])
def test_non_r64_or_non_12_module_adapter_is_refused(over):
    with pytest.raises(rfc.RestartRefused):
        rfc.check_adapter_config(good_adapter_config(**over))


def test_adapter_refusal_names_the_problem():
    with pytest.raises(rfc.RestartRefused, match="r=16"):
        rfc.check_adapter_config(good_adapter_config(r=16))


def test_adapter_ref_must_pin_a_full_commit():
    assert rfc.parse_adapter_ref(f"rahulsingh22/sensorbench-q35-rl-c2@{C2_STEP10}") == (
        "rahulsingh22/sensorbench-q35-rl-c2", C2_STEP10)
    for bad in ["rahulsingh22/x", f"rahulsingh22/x@{C2_STEP10[:12]}", f"@{C2_STEP10}", "x@" + "G" * 40]:
        with pytest.raises(rfc.RestartRefused):
            rfc.parse_adapter_ref(bad)


def test_step_is_read_from_the_checkpoint_commit():
    cps = [(20, "a62f4ee71a440b84005d17697302f74bb746f865"), (10, C2_STEP10)]
    assert rfc.step_for_commit(cps, C2_STEP10) == 10
    with pytest.raises(rfc.RestartRefused):
        rfc.step_for_commit(cps, "0" * 40)


# ---------------------------------------------------------------- id exclusion
def test_trained_ids_are_the_prompts_of_steps_1_to_n_counted_once():
    pool = synthetic_pool()
    # ten steps of 8 items; items 0-7 come back at step 2 as they did in the c2 run
    plan = {k: list(range(8 * (k - 1), 8 * k)) for k in range(1, 11)}
    plan[2] = list(range(0, 8))
    index = rfc.build_prompt_index(pool)
    trained, per_step = rfc.trained_ids(completions_for(pool, plan), index, step=10)
    assert len(trained) == 72
    assert trained == sorted({f"id{i:04d}" for i in list(range(0, 8)) + list(range(16, 80))})
    assert per_step[2] == sorted(f"id{i:04d}" for i in range(0, 8))


def test_steps_after_the_restart_point_are_not_excluded():
    pool = synthetic_pool()
    plan = {k: list(range(8 * (k - 1), 8 * k)) for k in range(1, 13)}
    index = rfc.build_prompt_index(pool)
    trained, _ = rfc.trained_ids(completions_for(pool, plan), index, step=10)
    assert len(trained) == 80 and "id0080" not in trained


def test_remaining_ids_keep_pool_order_and_exclude_exactly_the_trained():
    pool_ids = [p[0] for p in synthetic_pool(20)]
    kept, n_excl = rfc.remaining_ids(pool_ids, {"id0003", "id0017"})
    assert n_excl == 2 and len(kept) == 18
    assert "id0003" not in kept and "id0017" not in kept
    assert kept == [i for i in pool_ids if i not in {"id0003", "id0017"}]


def test_excluded_id_outside_the_pool_is_refused():
    with pytest.raises(rfc.RestartRefused, match="not in the pool"):
        rfc.remaining_ids(["a", "b"], {"zzz"})


def test_duplicate_pool_prompt_is_refused_so_matching_cannot_be_ambiguous():
    with pytest.raises(rfc.RestartRefused, match="repeats"):
        rfc.build_prompt_index([("a", "same"), ("b", "same")])


def test_step_with_a_wrong_row_shape_is_refused():
    pool = synthetic_pool()
    index = rfc.build_prompt_index(pool)
    short = completions_for(pool, {1: list(range(8))})
    short[1] = short[1][:-1]  # 31 rows
    with pytest.raises(rfc.RestartRefused, match="rows"):
        rfc.trained_ids(short, index, step=1)
    seven = completions_for(pool, {1: list(range(7))})
    seven[1] = seven[1] + seven[1][:4]  # 7 prompts, one of them 8 times, total 32 rows
    with pytest.raises(rfc.RestartRefused):
        rfc.trained_ids(seven, index, step=1)


def test_missing_step_and_unknown_prompt_are_refused():
    pool = synthetic_pool()
    index = rfc.build_prompt_index(pool)
    plan = {1: list(range(8)), 2: list(range(8, 16))}
    comp = completions_for(pool, plan)
    with pytest.raises(rfc.RestartRefused, match="step 3"):
        rfc.trained_ids(comp, index, step=3)
    comp[2] = [f"unknown {j}" for j in range(8) for _ in range(4)]
    with pytest.raises(rfc.RestartRefused):
        rfc.trained_ids(comp, index, step=2)


# ---------------------------------------------------------------- max_steps
@pytest.mark.parametrize("rows, expect", [
    (393, 48),   # 465 - 72 trained: 49 batches -> 48 (multiple of 3)
    (385, 48),   # 48 full batches
    (400, 48),   # 50 -> 48
    (71, 6),     # 8 -> 6
    (24, 3),     # exactly 3 batches
])
def test_max_steps_is_floor_rows_over_8_rounded_down_to_a_multiple_of_3(rows, expect):
    assert rfc.max_steps_for(rows) == expect
    assert rfc.max_steps_for(rows) % 3 == 0


def test_max_steps_refuses_too_few_rows():
    with pytest.raises(rfc.RestartRefused):
        rfc.max_steps_for(23)  # 2 batches


# ---------------------------------------------------------------- yaml
YAML_IN = """# header
model_name_or_path: rahulsingh22/sensorbench-q35-rl-c1-merged
use_peft: true
max_steps: 57  # old note
learning_rate: 1.0e-05
output_dir: /workspace/out/x
resume_from_checkpoint: /workspace/resume/step-10
allow_optimizer_warm_restart: true
"""


def test_rewrite_replaces_model_and_steps_drops_resume_and_keeps_the_rest():
    out = rfc.rewrite_yaml(YAML_IN, model="rahulsingh22/m-r10", max_steps=48,
                           data_repo="rahulsingh22/pool-rem-r10", note="n")
    lines = out.splitlines()
    assert "model_name_or_path: rahulsingh22/m-r10" in lines
    assert "max_steps: 48" in lines
    assert not any(l.startswith(("resume_from_checkpoint", "allow_optimizer_warm_restart")) for l in lines)
    assert "# RESTART: n; launch with DATA_REPO=rahulsingh22/pool-rem-r10" in lines
    kept_in = [l for l in YAML_IN.splitlines() if not l.startswith(("model_name_or_path", "max_steps", "resume_from",
                                                                    "allow_optimizer"))]
    kept_out = [l for l in lines if not l.startswith(("# RESTART", "model_name_or_path", "max_steps"))]
    assert kept_out == kept_in


def test_rewrite_is_idempotent():
    once = rfc.rewrite_yaml(YAML_IN, model="m", max_steps=3, data_repo="d", note="n")
    twice = rfc.rewrite_yaml(once, model="m", max_steps=3, data_repo="d", note="n")
    assert once == twice


def test_rewrite_refuses_a_yaml_without_model_or_steps():
    with pytest.raises(rfc.RestartRefused):
        rfc.rewrite_yaml("use_peft: true\n", model="m", max_steps=3, data_repo="d", note="n")


def test_generated_c2b_yaml_passes_the_stability_gate(tmp_path):
    text = rfc.rewrite_yaml(YAML_C2B.read_text(encoding="utf-8"), model="rahulsingh22/sensorbench-q35-rl-c1-merged-r10",
                            max_steps=48, data_repo="rahulsingh22/sensorbench-q35-rl-c2-rem-r10", note="test")
    p = tmp_path / "c2b.yaml"
    p.write_text(text, encoding="utf-8")
    assert check_config(parse_flat_yaml(p)) == []
    cfg = parse_flat_yaml(p)
    assert cfg["max_steps"] == 48 and cfg["model_name_or_path"].endswith("-r10")
    assert "resume_from_checkpoint" not in cfg
