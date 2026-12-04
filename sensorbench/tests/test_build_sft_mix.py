import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sensorbench import prompts
from sensorbench.env import tool_schema
from sensorbench.eval import run_eval
from sensorbench.scripts import build_sft_mix as b


def tc(i):
    return {"id": f"c{i}", "type": "function", "function": {"name": "run_python", "arguments": "{}"}}


def old_row(i, n=2, template="t.ok"):
    msgs = [{"role": "system", "content": prompts.SYSTEM_PROMPT}, {"role": "user", "content": "q"}]
    for k in range(n):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [tc(k)]})
        msgs.append({"role": "tool", "tool_call_id": f"c{k}", "name": "run_python", "content": f"out{k}"})
    msgs.append({"role": "assistant", "content": 'FINAL_ANSWER: {"value": 1, "unit": null}'})
    return {"prompt": msgs, "tools": tool_schema(False), "id": i, "template": template, "family": "f", "tier": "easy",
            "generated_with": "m"}


def new_row(i, n=2, template="t.ok"):
    r = b.convert(old_row(i, n, template))
    return r


def test_convert_matches_run_eval_reminders():
    r = old_row("a", 3)
    c = b.convert(r)
    assert c["prompt"][0]["content"] == prompts.PROMPT_VARIANTS["efficient"]
    assert c["tools"] == tool_schema(True)
    ref = run_eval.add_turn_reminders(r["prompt"], 12, True)
    assert [m["content"] for m in c["prompt"][1:]] == [m["content"] for m in ref[1:]]
    tools = [m["content"] for m in c["prompt"] if m["role"] == "tool"]
    assert tools[0].endswith("[tool calls left: 11]") and tools[2].endswith("[tool calls left: 9]")
    assert c["prompt"][-1] == r["prompt"][-1] and list(c) == b.ROW_KEYS
    assert r["prompt"][0]["content"] == prompts.SYSTEM_PROMPT  # input untouched
    assert b.check_t12all(c) == [] and b.check_t12all(r) != []


def test_convert_drops_long():
    assert b.convert(old_row("a", 13)) is None
    assert b.convert(old_row("a", 12)) is not None


def write(p, rows):
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_mix(tmp_path):
    held = sorted(run_eval.forbidden_train_templates())[0]
    write(tmp_path / "old.jsonl", [old_row("1"), old_row("2"), old_row("3", template=held), old_row("4", 13), old_row("5")])
    write(tmp_path / "new.jsonl", [new_row("2"), new_row("6")])
    write(tmp_path / "sd.jsonl", [new_row("2"), new_row("7"), new_row("8", template=held), new_row("9")])
    write(tmp_path / "ev.jsonl", [{"id": "5", "split": "eval"}, {"id": "1", "split": "train"}, {"id": "9", "split": "unseen"}])
    out = tmp_path / "out"
    m = b.mix(tmp_path / "old.jsonl", tmp_path / "new.jsonl", tmp_path / "missing.jsonl", out, [tmp_path / "ev.jsonl"])
    assert set(m) == {"T1"} and not (out / "T2.jsonl").exists()
    ids = lambda n: [json.loads(l)["id"] for l in (out / f"{n}.jsonl").read_text().splitlines()]
    assert sorted(ids("T1")) == ["1", "2", "6"]  # held-out, eval id 5, >12 calls refused; id 2 once
    m = b.mix(tmp_path / "old.jsonl", tmp_path / "new.jsonl", tmp_path / "sd.jsonl", out, [tmp_path / "ev.jsonl"])
    assert sorted(ids("T2")) == ["1", "2", "7"]
    assert sorted(ids("T3")) == ["1", "2", "6", "7"]
    assert m["T3"]["by_source"]["new_teacher"] == 2 and m["T3"]["selfdistill_dropped_id_collision"] == 1
    assert json.loads((out / "T1_manifest.json").read_text())["rows"] == 3


def test_bad_row_refused(tmp_path):
    write(tmp_path / "old.jsonl", [old_row("1")])
    bad = new_row("2")
    bad["prompt"][0]["content"] = "other"
    write(tmp_path / "new.jsonl", [bad])
    with pytest.raises(SystemExit):
        b.mix(tmp_path / "old.jsonl", tmp_path / "new.jsonl", None, tmp_path / "o")
