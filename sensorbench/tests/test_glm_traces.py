"""glm_traces tests: item-set building (guard + stratified sampling) and trace selection. No network, no paid calls."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from sensorbench import prompts
from sensorbench.env import run_episode, tool_schema
from sensorbench.eval.run_eval import forbidden_train_templates
from sensorbench.scripts import glm_traces as gt
from sensorbench.scripts import teacher_traces as tt
from sensorbench.scripts.build_sft_mix import ROW_KEYS
from sensorbench.sandbox import BwrapBackend, SandboxInfraError, SubprocessBackend

FIX = Path(__file__).parent / "fixtures" / "env"
ITEMS = [json.loads(l) for l in (FIX / "items.jsonl").read_text().splitlines()]
INT_ITEM = ITEMS[0]


def call(code, i=0):
    return {"id": f"c{i}", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": code})}}


def msgs(final="3", tool_out="3", code="print(1)", reasoning=None):
    a1 = {"role": "assistant", "content": "", "tool_calls": [call(code)]}
    if reasoning:
        a1["reasoning"] = reasoning
    return [{"role": "system", "content": prompts.SYSTEM_PROMPT},
            {"role": "user", "content": "q"},
            a1,
            {"role": "tool", "tool_call_id": "c0", "name": "run_python", "content": tool_out},
            {"role": "assistant", "content": f'FINAL_ANSWER: {{"value": {final}, "unit": null}}'}]


def item(i, template="t.ok", seed=1):
    return {"id": i, "template": template, "family": "f", "tier": "easy", "seed": seed,
            "files": {"readings.csv": "train/x/readings.csv"}, "prompt": f"q {i}",
            "answer": '{"tol": 0, "type": "int", "unit": null, "value": 3}'}


def attempt(i, model="m", **kw):
    rec = {"id": i, "model": model, "template": "t.ok", "status": "accepted", "objective": 1.0, "completed": True,
           "n_tool_calls": 1, "prompt_tokens": 100, "completion_tokens": 10, "reasoning_tokens": 5,
           "messages": msgs()}
    rec.update(kw)
    return rec


# -------------------------------------------------------------------------------------------------- items
def test_teacher_item_ids_skips_general_skills(tmp_path):
    p = tmp_path / "mix.jsonl"
    rows = [{"id": "a", "generated_with": "deepseek-ai/DeepSeek-V4.1-Flash-1017"},
            {"id": "b", "generated_with": "C"},
            {"id": "c", "generated_with": "argilla/apigen-function-calling"},
            {"id": "d", "generated_with": "smoltalk/smol-magpie-ultra"},
            {"id": "e", "generated_with": "openai/gsm8k"},
            {"id": "f", "generated_with": "meta-math/MetaMathQA"}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert sorted(gt.teacher_item_ids(p)) == ["a", "b"]


def _origin(tmp_path):
    """Tiny fake TRACE_ORIGIN: one trace file per group, one train.jsonl per group."""
    origin = {}
    for g in ("v1", "v2", "v3", "real"):
        d = tmp_path / g
        d.mkdir()
        (d / "traces.jsonl").write_text("".join(json.dumps({"id": f"{g}-easy-{i:06d}"}) + "\n" for i in range(10)))
        (d / "train.jsonl").write_text("".join(json.dumps(item(f"{g}-easy-{i:06d}", seed=i)) + "\n" for i in range(10)))
        origin[g] = (str(d / "traces.jsonl"), str(d / "train.jsonl"), str(d))
    return origin


def test_build_items_stratified_and_grouped(tmp_path):
    origin = _origin(tmp_path)
    mix = tmp_path / "mix.jsonl"
    rows = [{"id": f"{g}-easy-{i:06d}", "generated_with": "C", "template": "t.ok"} for g in origin for i in range(10)]
    mix.write_text("".join(json.dumps(r) + "\n" for r in rows))
    st2 = tmp_path / "st2.jsonl"
    st2.write_text("".join(json.dumps(item(f"st-easy-{i:06d}", "t.st", seed=100 + i)) + "\n" for i in range(6)))
    out = tmp_path / "out"
    man = gt.build_items(out, mix, st2, max_total=16, seed=0, trace_origin=origin)
    assert man["a_total"] == 40 and man["b_total"] == 6 and man["a_sampled"] == 10
    files = {p.stem: len(gt.read_jsonl(p)) for p in (out / "items").glob("*.jsonl")}
    assert sum(v for k, v in files.items() if k != "selfteach2") == 10 and files["selfteach2"] == 6
    # every written item is one of the origin ids and keeps its group file
    for g in ("v1", "v2", "v3", "real"):
        for r in gt.read_jsonl(out / "items" / f"{g}.jsonl"):
            assert r["id"].startswith(g)


def test_guard_items_refuses_leaks():
    heldout = sorted(forbidden_train_templates())[0]
    with pytest.raises(SystemExit):
        gt.guard_items([item("x-easy-000001", template=heldout)], "t")
    with pytest.raises(SystemExit):  # eval seed range (floor 1e6)
        gt.guard_items([item("x-easy-2000000")], "t")
    with pytest.raises(SystemExit):  # opsd
        gt.guard_items([item("op-easy-000001", template="opsd.x")], "t")
    gt.guard_items([item("x-easy-000001")], "t")  # train seed: ok


def test_prepare_selfteach2(tmp_path):
    import io
    import tarfile
    shards = tmp_path / "shards"
    shards.mkdir()
    items = tmp_path / "items.jsonl"
    it = item("st-easy-000001", "t.st")
    it["files"] = {"readings.csv": "train/st-easy-000001/readings.csv"}
    items.write_text(json.dumps(it) + "\n")
    with tarfile.open(shards / "shard0.tar", "w") as t:
        data = b"ts,temp\n1,2\n"
        ti = tarfile.TarInfo("files/train/st-easy-000001/readings.csv")
        ti.size = len(data)
        t.addfile(ti, io.BytesIO(data))
    res = gt.prepare_selfteach2(tmp_path / "root", shards, items)
    assert res["missing"] == 0 and res["items"] == 1
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({**it, "files": {"x.csv": "train/nope/x.csv"}}) + "\n")
    with pytest.raises(SystemExit):
        gt.prepare_selfteach2(tmp_path / "root2", shards, bad)


# -------------------------------------------------------------------------------------------------- select
def test_select_rules(tmp_path):
    items = [item("a-easy-000001", "t.ok"), item("b-easy-000002", "t.ok")]
    write_items = tmp_path / "items.jsonl"
    write_items.write_text("".join(json.dumps(r) + "\n" for r in items))
    CODE_A = "import pandas as pd\nprint(pd.read_csv('readings.csv').groupby('a').size())"  # fp {groupby}
    CODE_B = "import pandas as pd\nprint(pd.read_csv('readings.csv').temp.mean())"            # fp {mean}
    att = [
        attempt("a-easy-000001", model="glm", n_tool_calls=2, prompt_tokens=200, completion_tokens=20,
                messages=msgs(code=CODE_B, tool_out="3.0")),
        attempt("a-easy-000001", model="glm", n_tool_calls=1, prompt_tokens=90, completion_tokens=9,
                messages=msgs(code=CODE_A, tool_out="3", reasoning="hmm")),          # kept first (fewest calls, then tokens)
        attempt("a-easy-000001", model="glm", n_tool_calls=1, prompt_tokens=100, completion_tokens=10,
                messages=msgs(code=CODE_A, tool_out="3")),                            # duplicate path -> not kept
        attempt("a-easy-000001", model="glm", objective=0.0, status="wrong", completed=True,
                messages=msgs(final="9", tool_out="3")),                               # wrong -> dropped
        attempt("a-easy-000001", model="glm", messages=msgs(final="999", tool_out="3")),  # ungrounded -> dropped
        attempt("b-easy-000002", model="dsv4", completed=False, objective=0.0, status="incomplete",
                messages=msgs()),                                                      # unsolved item
    ]
    ap = tmp_path / "attempts.jsonl"
    ap.write_text("".join(json.dumps(r) + "\n" for r in att))
    out = tmp_path / "sft_traces.jsonl"
    rep = gt.select([ap], [write_items], out, tmp_path / "report.json", max_paths=2)
    rows = gt.read_jsonl(out)
    assert len(rows) == 2 and all(r["id"] == "a-easy-000001" for r in rows)
    assert [r["path_index"] for r in rows] == [1, 2]
    assert list(rows[0].keys()) == ROW_KEYS + ["path_index"]
    assert rows[0]["generated_with"] == "glm" and rows[0]["tools"] == tool_schema(True, True)
    assert sum(len(m.get("tool_calls") or []) for m in rows[0]["prompt"] if m["role"] == "assistant") == 1
    assert rows[0]["prompt"][2].get("reasoning") == "hmm"  # reasoning survives into the kept trace
    assert rep["items_attempted"] == 2 and rep["items_solved"] == 1
    assert rep["unsolved_items"] == ["b-easy-000002"]
    assert rep["per_template"]["t.ok"]["pass_rate"] == 0.5
    assert rep["drops"]["wrong_or_incomplete"] == 2 and rep["drops"]["ungrounded_final_answer"] == 1
    assert rep["kept_stats"]["mean_tool_calls"] == 1.5 and rep["assistant_turns_with_reasoning"] == 1


def test_select_forced_final_dropped(tmp_path):
    items = [item("a-easy-000001")]
    ip = tmp_path / "items.jsonl"
    ip.write_text(json.dumps(items[0]) + "\n")
    m = msgs()
    m.insert(-1, {"role": "user", "content": prompts.FORCE_FINAL_MESSAGE})
    ap = tmp_path / "att.jsonl"
    ap.write_text(json.dumps(attempt("a-easy-000001", forced_final=True, messages=m)) + "\n")
    rep = gt.select([ap], [ip], tmp_path / "out.jsonl", tmp_path / "rep.json")
    assert rep["kept_rows"] == 0 and rep["drops"]["forced_final"] == 1
    assert rep["items_solved"] == 1 and rep["unsolved_items"] == []  # forced-final is still a correct solve


# -------------------------------------------------------------------------------------------------- reasoning plumbing
def test_msg_to_dict_keeps_reasoning_separate():
    m = NS(content="visible", tool_calls=None, reasoning_content="hidden thoughts")
    out = tt.msg_to_dict(m)
    assert out == {"content": "visible", "tool_calls": None, "reasoning": "hidden thoughts"}
    assert tt.msg_to_dict(NS(content="x", tool_calls=None)) == {"content": "x", "tool_calls": None}
    assert tt.reasoning_tokens_of(NS(completion_tokens_details=NS(reasoning_tokens=7))) == 7
    assert tt.reasoning_tokens_of(NS()) == 0


def test_run_episode_preserves_reasoning_on_assistant_turns():
    try:
        sandbox = BwrapBackend()
    except SandboxInfraError:
        sandbox = SubprocessBackend()
    code = "import pandas as pd\nprint(int((pd.read_csv('readings.csv').temp_c > 20).sum()))"
    replies = [{"content": "counting", "tool_calls": [call(code)], "reasoning": "let me count"},
               {"content": 'FINAL_ANSWER: {"value": 3, "unit": null}', "reasoning": "answer is 3"}]
    r = run_episode(lambda m, t: replies.pop(0), INT_ITEM, sandbox, FIX)
    assert r.objective == 1.0
    assistants = [m for m in r.messages if m["role"] == "assistant"]
    assert [m.get("reasoning") for m in assistants] == ["let me count", "answer is 3"]
    assert [m.get("content") for m in assistants] == ["counting", 'FINAL_ANSWER: {"value": 3, "unit": null}']
    sandbox.close()


# -------------------------------------------------------------------------------------------------- stats / diff report
def test_first_call_inspects_only():
    inspect = msgs(code="import pandas as pd\ndf = pd.read_csv('r.csv')\nprint(df.head(), df.dtypes, df.shape)")
    compute = msgs(code="import pandas as pd\nprint(pd.read_csv('r.csv').temp.mean())")
    both = msgs(code="import pandas as pd\ndf = pd.read_csv('r.csv')\nprint(df.head())\nprint(df.temp.mean())")
    assert gt.first_call_inspects_only(inspect) is True
    assert gt.first_call_inspects_only(compute) is False
    assert gt.first_call_inspects_only(both) is False
    assert gt.first_call_inspects_only([]) is False


def test_select_prefers_fewer_errors_then_tokens(tmp_path):
    items = [item("a-easy-000001")]
    ip = tmp_path / "items.jsonl"
    ip.write_text(json.dumps(items[0]) + "\n")
    CODE_A = "import pandas as pd\nprint(pd.read_csv('r.csv').groupby('a').size())"
    m_err = msgs(code=CODE_A, tool_out="Error: KeyError")
    m_ok = msgs(code=CODE_A, tool_out="3")
    att = [attempt("a-easy-000001", n_tool_calls=1, prompt_tokens=100, completion_tokens=10, messages=m_err),
           attempt("a-easy-000001", n_tool_calls=1, prompt_tokens=50, completion_tokens=5, messages=m_ok)]
    ap = tmp_path / "att.jsonl"
    ap.write_text("".join(json.dumps(r) + "\n" for r in att))
    rep = gt.select([ap], [ip], tmp_path / "out.jsonl", tmp_path / "rep.json", max_paths=1)
    rows = gt.read_jsonl(tmp_path / "out.jsonl")
    assert len(rows) == 1 and rows[0]["prompt"][3]["content"].startswith("3")  # the error-free, cheaper trace won
    assert rep["kept_stats"]["mean_errors"] == 0.0


def test_diff_report(tmp_path):
    old = tmp_path / "mix.jsonl"
    old_rows = []
    for i, gw in enumerate(["deepseek-ai/DeepSeek-V4.1-Flash-1017", "C", "argilla/x"]):
        r = {"prompt": msgs(code="print(pd.read_csv('r.csv').head())" if i < 2 else "x"), "tools": tool_schema(True),
             "id": f"a-easy-{i:06d}", "template": "t.ok", "family": "f", "tier": "easy", "generated_with": gw}
        old_rows.append(r)
    old.write_text("".join(json.dumps(r) + "\n" for r in old_rows))
    old_att = tmp_path / "old_att.jsonl"
    old_att.write_text(json.dumps(attempt("a-easy-000000", model="old", template="t.ok")) + "\n" +
                       json.dumps(attempt("a-easy-000001", model="old", template="t.ok", objective=0.0, status="wrong", completed=True)) + "\n")
    new_att = tmp_path / "new_att.jsonl"
    new_att.write_text("".join(json.dumps(r) + "\n" for r in [
        attempt("a-easy-000000", model="zai-org/GLM-5.3-Flash", template="t.ok", reasoning_tokens=40),
        attempt("a-easy-000000", model="deepseek-ai/DeepSeek-V4-Pro-0813", template="t.ok", reasoning_tokens=90),
        attempt("a-easy-000002", model="zai-org/GLM-5.3-Flash", template="t.ok", objective=0.0, status="wrong", completed=True)]))
    kept = tmp_path / "kept.jsonl"
    kr = {"prompt": msgs(), "tools": tool_schema(True, True), "id": "a-easy-000000", "template": "t.ok",
          "family": "f", "tier": "easy", "generated_with": "zai-org/GLM-5.3-Flash", "path_index": 1}
    kept.write_text(json.dumps(kr) + "\n")
    kept_att = tmp_path / "kept_att.jsonl"
    kept_att.write_text(json.dumps(attempt("a-easy-000000", model="zai-org/GLM-5.3-Flash", template="t.ok", reasoning_tokens=40)) + "\n")
    out = tmp_path / "data_diff.md"
    res = gt.diff_report(old, [old_att], [new_att], kept, kept_att, out, max_turns=16, n_examples=1)
    text = out.read_text()
    assert "Per-source trace stats" in text and "GLM-5.3-Flash (new, all samples)" in text
    assert "DeepSeek-V4-Pro-0813 (new, all samples)" in text and "kept set (gold standard)" in text
    assert "old C (self-distill)" in text and "argilla" not in text.split("Per-source trace stats")[1].split("\n")[2]
    assert "Per-template pass rate" in text and "side-by-side examples" in text
    assert res["shared_items"] == 1 and res["flags"] == []
    s = res["sources"]["GLM-5.3-Flash (new, all samples)"]
    assert s["reasoning_present"] and s["mean_reasoning_tokens_per_turn"] > 0 and s["n_traces"] == 2
    assert res["sources"]["old C (self-distill)"]["reasoning_present"] is False


def test_subsample_keeps_every_template_and_the_fraction():
    rows = [{"id": f"t{t}-{i}", "template": f"tpl.{t}"} for t in range(5) for i in range(40)]
    rows += [{"id": "lone", "template": "tpl.rare"}]
    sub = gt.subsample_items(rows, 0.25, seed=3)
    kept = [r["id"] for r in sub]
    assert {r["template"] for r in sub} == {r["template"] for r in rows}
    assert sum(1 for r in sub if r["template"] == "tpl.0") == 10
    assert "lone" in kept
    assert kept == [r["id"] for r in rows if r["id"] in set(kept)]  # input order kept
    assert gt.subsample_items(rows, 0.25, seed=3) == sub
    assert gt.subsample_items(rows, 0.25, seed=4) != sub


def test_select_gold_order_is_tokens_then_calls_and_reasoning_caps(tmp_path):
    ip = tmp_path / "items.jsonl"
    ip.write_text(json.dumps(item("a-easy-000001")) + "\n")
    CODE_A = "import pandas as pd\nprint(pd.read_csv('readings.csv').groupby('a').size())"
    CODE_B = "import pandas as pd\nprint(pd.read_csv('readings.csv').temp.mean())"
    att = [
        # fewest completion tokens wins although it uses 2 calls (tokens come before tool calls)
        attempt("a-easy-000001", model="glm", n_tool_calls=2, completion_tokens=100, reasoning_tokens=100,
                messages=msgs(code=CODE_B, tool_out="3.0")),
        attempt("a-easy-000001", model="glm", n_tool_calls=1, completion_tokens=300, reasoning_tokens=100,
                messages=msgs(code=CODE_A, tool_out="3")),
        # total reasoning above 6000 -> dropped
        attempt("a-easy-000001", model="glm", n_tool_calls=1, completion_tokens=50, reasoning_tokens=7000,
                messages=msgs(code=CODE_A, tool_out="3", reasoning="x" * 40)),
        # one turn with 4000 reasoning tokens (total fine) -> dropped by the per-turn cap
        attempt("a-easy-000001", model="glm", n_tool_calls=1, completion_tokens=60, reasoning_tokens=4000,
                messages=msgs(code=CODE_B, tool_out="3", reasoning="y" * 40)),
    ]
    ap = tmp_path / "attempts.jsonl"
    ap.write_text("".join(json.dumps(r) + "\n" for r in att))
    rep = gt.select([ap], [ip], tmp_path / "out.jsonl", tmp_path / "rep.json", max_paths=2)
    rows = gt.read_jsonl(tmp_path / "out.jsonl")
    assert [r["path_index"] for r in rows] == [1, 2]
    assert rows[0]["prompt"][2]["tool_calls"] is not None
    assert len(rows) == 2 and rep["drops"]["reasoning_total"] == 1 and rep["drops"]["reasoning_turn"] == 1
    assert rep["kept_stats"]["mean_tool_calls"] == 1.5  # kept: the 2-call trace (fewest tokens) and the 1-call trace
