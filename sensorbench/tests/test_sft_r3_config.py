"""SFT r3 yaml: LoRA r64/alpha128 on all 12 modules (CLAUDE.md rule 19), and the only keys that differ from the q35 SFT recipe."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R3 = ROOT / "examples" / "sft" / "sensorbench" / "qwen3.5-4b-sensorbench-sft-r3.yaml"
Q35 = ROOT / "examples" / "sft" / "sensorbench" / "qwen3.5-4b-sensorbench-sft.yaml"
ALL_12 = {"q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
          "gate_proj", "up_proj", "down_proj"}


def _scalars(path: Path) -> dict:
    values, targets, in_list = {}, [], False
    for line in path.read_text().splitlines():
        code = line.split("#", 1)[0].rstrip()
        if re.match(r"^lora_target_modules:\s*$", code):
            in_list = True
            continue
        if in_list and re.match(r"^- \S+$", code):
            targets.append(code[2:])
            continue
        in_list = False
        match = re.match(r"^([a-z_]+): (.+)$", code)
        if match:
            values[match.group(1)] = match.group(2).strip()
    values["lora_target_modules"] = targets
    return values


def test_r3_carries_the_lora_r64_recipe_on_all_12_modules():
    v = _scalars(R3)
    assert int(v["lora_r"]) == 64 and int(v["lora_alpha"]) == 128 and v["use_peft"] == "true"
    assert len(v["lora_target_modules"]) == 12 and set(v["lora_target_modules"]) == ALL_12


def test_r3_starts_from_the_rl_cycle1_model_and_pushes_privately():
    v = _scalars(R3)
    assert v["model_name_or_path"] == "rahulsingh22/sensorbench-q35-rl-c1-merged-r10"
    assert v["hub_model_id"] == "rahulsingh22/sensorbench-q35-sft-r3" and v["hub_private_repo"] == "true"
    assert v["push_to_hub"] == "true" and v["save_strategy"] != "no"


def test_r3_differs_from_the_q35_recipe_only_in_model_output_and_repo():
    r3, q35 = _scalars(R3), _scalars(Q35)
    changed = {k for k in set(r3) | set(q35) if r3.get(k) != q35.get(k)}
    assert changed == {"model_name_or_path", "hub_model_id", "output_dir", "learning_rate", "num_train_epochs"}, changed


def test_r3_keeps_the_recipe_values_it_was_justified_on():
    v = _scalars(R3)
    assert float(v["learning_rate"]) == 1e-4 and float(v["num_train_epochs"]) == 2.0
    assert int(v["max_length"]) == 32768 and v["packing"] == "true"
    assert v["train_on_completions_only"] == "true" and v["assistant_message_template"] == '"<|im_start|>assistant\\n"'
