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


def test_tools_written_as_json_string_and_replay_mix(tmp_path):
    write(tmp_path / "old.jsonl", [old_row(str(i)) for i in range(17)])
    rp = [{"prompt": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "a"}],
           "tools": (json.dumps([{"type": "function", "function": {"name": "f"}}]) if i % 2 else None),
           "id": f"replay-{i}", "category": "chat", "source": "s", "license": "x"} for i in range(40)]
    write(tmp_path / "replay.jsonl", rp)
    out1, out2 = tmp_path / "o1", tmp_path / "o2"
    for o in (out1, out2):
        m = b.mix(tmp_path / "old.jsonl", None, None, o, replay=tmp_path / "replay.jsonl", replay_frac=0.15)
    rows = [json.loads(l) for l in (out1 / "T1.jsonl").read_text().splitlines()]
    assert (out1 / "T1.jsonl").read_bytes() == (out2 / "T1.jsonl").read_bytes()   # deterministic
    assert len(rows) == 20 and m["T1"]["by_source"]["replay"] == 3                # 17 / 0.85 = 20
    sb = [r for r in rows if r["id"].isdigit()]
    assert all(isinstance(r["tools"], str) and json.loads(r["tools"]) == tool_schema(True) for r in sb)
    assert all(r["tools"] is None or isinstance(r["tools"], str) for r in rows)
    # JSON-string tools in an input row are decoded and validated, then re-encoded
    s = old_row("z"); s = b.convert(s); s["tools"] = json.dumps(s["tools"])
    write(tmp_path / "new.jsonl", [s])
    b.mix(tmp_path / "old.jsonl", tmp_path / "new.jsonl", None, tmp_path / "o3")
    assert any(json.loads(l)["id"] == "z" for l in (tmp_path / "o3" / "T1.jsonl").read_text().splitlines())
    bad = b.convert(old_row("y")); bad["tools"] = json.dumps([{"x": 1}])
    write(tmp_path / "new2.jsonl", [bad])
    with pytest.raises(SystemExit):
        b.mix(tmp_path / "old.jsonl", tmp_path / "new2.jsonl", None, tmp_path / "o4")


def test_forbidden_includes_real_heldout():
    f = run_eval.forbidden_train_templates()
    assert {"opsd.capacity_factor", "opsd.local_peak_hour"} <= f
