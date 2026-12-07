"""SFT r3 mix: habit filter for the replay rows, replay share, held-out exclusion. Synthetic rows only."""
import json

import pytest

from sensorbench.eval import run_eval
from sensorbench.scripts import check_train_dataset as G
from sensorbench.scripts import sft_r3_mix as M


def episode(codes, errors=(), reasoning=True, tool="run_python"):
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
    for i, code in enumerate(codes):
        cid = f"c{i}"
        turn = {"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": tool, "arguments": json.dumps({"code": code})}}]}
        if reasoning:
            turn["reasoning_content"] = "plan"
        msgs.append(turn)
        msgs.append({"role": "tool", "tool_call_id": cid, "name": tool, "content": "Error: boom" if i in errors else "ok"})
    msgs.append({"role": "assistant", "content": 'FINAL_ANSWER: {"value": 1, "unit": null}',
                 "reasoning_content": "done" if reasoning else ""})
    return msgs


def row(rid, template, prompt, generated="zai-org/GLM-5.3-Flash"):
    return {"id": rid, "family": "f", "generated_with": generated, "template": template, "tier": "medium",
            "tools": "[]", "prompt": prompt}


def test_clean_run_python_episode_passes_the_habit_filter():
    assert M.habit_reason(episode(["x = 1\nprint(x)"])) is None


def test_one_code_error_is_allowed_two_are_not():
    assert M.habit_reason(episode(["a = 1", "b = 2"], errors=(0,))) is None
    assert M.habit_reason(episode(["a = 1", "b = 2", "c = 3"], errors=(0, 2))) == "errors_gt1"


def test_inspect_only_first_call_is_refused():
    assert M.habit_reason(episode(["df.head()\nprint(df.columns)", "x = 1"])) == "inspect_first"


def test_a_turn_without_reasoning_is_refused():
    assert M.habit_reason(episode(["x = 1"], reasoning=False)) == "no_reasoning"


def test_a_non_run_python_or_toolless_episode_is_refused():
    assert M.habit_reason(episode(["x = 1"], tool="ean13")) == "not_run_python_episode"
    no_tools = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello", "reasoning_content": "r"}]
    assert M.habit_reason(no_tools) == "not_run_python_episode"


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_build_adds_replay_at_the_share_and_excludes_heldout(tmp_path):
    held = sorted(run_eval.forbidden_train_templates())[0]
    new = [row(f"n{i}", "real.week_over_week", episode(["x = 1"]), "Qwen/Qwen3.8-27B") for i in range(7)]
    source = [row(f"s{i}", "resample.bucket_mean", episode(["y = 2"])) for i in range(20)]
    source.append(row("s-held", held, episode(["z = 3"])))  # a good episode on a held-out template: excluded
    source.append(row("s-bad", "resample.bucket_mean", episode(["df.head()"])))  # inspect-only first call
    source.append({"id": "s-chat", "family": "replay", "generated_with": "smoltalk", "tier": "chat",
                   "prompt": [{"role": "user", "content": "hi"}]})  # no template, not a tool episode
    new_p, src_p = tmp_path / "new.jsonl", tmp_path / "src.jsonl"
    out, rep = tmp_path / "out" / "mix.jsonl", tmp_path / "rep.json"
    _write(new_p, new)
    _write(src_p, source)

    stats = M.build(new_path=new_p, src_path=src_p, out=out, report=rep)

    assert stats["rows_new"] == 7 and stats["rows_replay"] == 3  # round(7 x 0.3 / 0.7)
    assert stats["rows_total"] == 10 and stats["replay_share"] == 0.3
    ids = [json.loads(line)["id"] for line in out.read_text().splitlines()]
    assert "s-held" not in ids and "s-bad" not in ids and "s-chat" not in ids
    assert G.check_file(out) == 10
    assert json.loads(rep.read_text())["sha256"] == stats["sha256"]


def test_build_is_deterministic(tmp_path):
    new = [row(f"n{i}", "real.week_over_week", episode(["x = 1"]), "Qwen/Qwen3.8-27B") for i in range(7)]
    source = [row(f"s{i}", "resample.bucket_mean", episode(["y = 2"])) for i in range(20)]
    new_p, src_p = tmp_path / "new.jsonl", tmp_path / "src.jsonl"
    _write(new_p, new)
    _write(src_p, source)
    a = M.build(new_path=new_p, src_path=src_p, out=tmp_path / "a.jsonl", report=tmp_path / "a.json")
    b = M.build(new_path=new_p, src_path=src_p, out=tmp_path / "b.jsonl", report=tmp_path / "b.json")
    assert a["sha256"] == b["sha256"]


def test_build_refuses_new_traces_that_hold_a_heldout_template(tmp_path):
    held = sorted(run_eval.forbidden_train_templates())[0]
    new_p, src_p = tmp_path / "new.jsonl", tmp_path / "src.jsonl"
    _write(new_p, [row("n0", held, episode(["x = 1"]), "Qwen/Qwen3.8-27B")])
    _write(src_p, [])
    with pytest.raises(SystemExit, match="HELDOUT TEMPLATE IN TRAINING DATA"):
        M.build(new_path=new_p, src_path=src_p, out=tmp_path / "o.jsonl", report=tmp_path / "r.json")


def test_build_refuses_when_the_replay_pool_is_too_small(tmp_path):
    new_p, src_p = tmp_path / "new.jsonl", tmp_path / "src.jsonl"
    _write(new_p, [row(f"n{i}", "real.week_over_week", episode(["x = 1"]), "Qwen/Qwen3.8-27B") for i in range(7)])
    _write(src_p, [row("s0", "resample.bucket_mean", episode(["y = 2"]))])
    with pytest.raises(SystemExit, match="replay pool has 1 rows"):
        M.build(new_path=new_p, src_path=src_p, out=tmp_path / "o.jsonl", report=tmp_path / "r.json")
