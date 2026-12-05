import json
import sys
from pathlib import Path

import jinja2
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sensorbench.scripts import build_sft_mix as b
from sensorbench.tests.test_build_sft_mix_final import build, out_rows, trace

QWEN35_TEMPLATE = ROOT / "jinja-templates/qwen3/qwen3.5-native.jinja"


def render(messages, add_generation_prompt=False):
    """Render with the bundled Qwen3.5 template, under the same Jinja settings transformers uses. Tool-call
    arguments are parsed from their JSON text first, as Halo's renderer does before the template sees them."""
    messages = [
        {**m, "tool_calls": [{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])}}
                             for c in m["tool_calls"]]} if m.get("tool_calls") else m
        for m in messages
    ]
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.filters["items"] = lambda d: d.items()

    def raise_exception(msg):
        raise jinja2.TemplateError(msg)

    env.globals["raise_exception"] = raise_exception
    tmpl = env.from_string(QWEN35_TEMPLATE.read_text())
    return tmpl.render(messages=messages, tools=None, add_generation_prompt=add_generation_prompt)


def conversation():
    """System, user, a tool-calling assistant turn with reasoning, its tool reply, then a final turn without reasoning."""
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "how many?"},
        {"role": "assistant", "content": "", "reasoning": "plan A",
         "tool_calls": [{"id": "c0", "type": "function",
                         "function": {"name": "run_python", "arguments": json.dumps({"code": "print(1)"})}}]},
        {"role": "tool", "tool_call_id": "c0", "name": "run_python", "content": "1"},
        {"role": "assistant", "content": "FINAL_ANSWER: 1"},
    ]


def test_student_none_keeps_rows_unchanged():
    row = {"prompt": conversation(), "tools": None, "id": "x"}
    assert b.to_student(row, None) is row


def test_qwen35_renames_reasoning_on_assistant_turns_only():
    row = {"prompt": conversation(), "tools": None, "id": "x"}
    before = json.dumps(row, sort_keys=True)
    out = b.to_student(row, "qwen3.5")
    assert json.dumps(row, sort_keys=True) == before, "input row must not be mutated"
    msgs = out["prompt"]
    assert msgs[2]["reasoning_content"] == "plan A" and "reasoning" not in msgs[2]
    assert msgs[2]["tool_calls"] == row["prompt"][2]["tool_calls"]
    assert "reasoning_content" not in msgs[4] and "reasoning" not in msgs[4], "turn with no reasoning gets no key"
    assert msgs[0] == row["prompt"][0] and msgs[1] == row["prompt"][1] and msgs[3] == row["prompt"][3]


def test_unknown_student_is_refused():
    with pytest.raises(ValueError, match="unknown student"):
        b.to_student({"prompt": conversation()}, "qwen3.6")


def test_qwen35_render_puts_reasoning_in_think_block():
    out = b.to_student({"prompt": conversation()}, "qwen3.5")
    text = render(out["prompt"])
    assert (
        "<|im_start|>assistant\n<think>\nplan A\n</think>\n\n<tool_call>\n<function=run_python>\n"
        "<parameter=code>\nprint(1)\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
    ) in text
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\nFINAL_ANSWER: 1<|im_end|>\n" in text


def test_reasoning_inside_assistant_span_and_generation_prompt_matches():
    text = render(b.to_student({"prompt": conversation()}, "qwen3.5")["prompt"])
    start = text.index("plan A")
    assert text.rindex("<|im_start|>assistant\n", 0, start) > text.rindex("<|im_start|>user", 0, start)
    assert text.index("<|im_end|>", start) > start
    gen = render(conversation()[:2], add_generation_prompt=True)
    assert gen.endswith("<|im_start|>assistant\n<think>\n"), "serving starts the think block the training rows write"


def test_without_rename_reasoning_is_lost_from_the_render():
    text = render(b.to_student({"prompt": conversation()}, None)["prompt"])
    assert "plan A" not in text, "the template only reads reasoning_content, so the rename is what keeps reasoning in training"


def test_final_writes_reasoning_content_for_qwen35(tmp_path):
    rows = []
    for i in range(3):
        r = trace(f"o{i}-x-{i:06d}")
        r["prompt"][2]["reasoning"] = f"think {i}"
        rows.append(r)
    build(tmp_path / "q35", {"teacher_old": rows}, student="qwen3.5")
    out = out_rows(tmp_path / "q35")
    assert out, "no rows written"
    for r in out:
        for m in r["prompt"]:
            assert "reasoning" not in m
        assert any("reasoning_content" in m for m in r["prompt"] if m["role"] == "assistant")
    manifest = json.loads((tmp_path / "q35" / "out" / "manifest_t16.json").read_text())
    assert manifest["student"] == "qwen3.5"


def test_final_default_student_keeps_reasoning_key(tmp_path):
    rows = [trace(f"o{i}-x-{i:06d}") for i in range(3)]
    for r in rows:
        r["prompt"][2]["reasoning"] = "think"
    build(tmp_path / "plain", {"teacher_old": rows})
    out = out_rows(tmp_path / "plain")
    assert any("reasoning" in m for r in out for m in r["prompt"] if m["role"] == "assistant")
    assert not any("reasoning_content" in m for r in out for m in r["prompt"])
