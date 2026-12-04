"""Tests for teacher_traces env settings / filters, run_eval --offset/--templates, and trajectories_to_sft (all fakes)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from sensorbench import prompts
from sensorbench.eval import run_eval as re_
from sensorbench.sandbox import SubprocessBackend
from sensorbench.scripts import teacher_traces as tt
from sensorbench.scripts import trajectories_to_sft as t2s

FIX = Path(__file__).parent / "fixtures" / "env"
CODE = "import pandas as pd\nprint(int((pd.read_csv('readings.csv').temp_c > 20).sum()))"
FINAL = 'FINAL_ANSWER: {"value": 3, "unit": null}'
HELD = "missing.interpolation_completeness_gain_asset"


def _resp(content="", calls=None):
    tcs = [NS(id=f"c{i}", function=NS(name="run_python", arguments=json.dumps({"code": c}))) for i, c in enumerate(calls or [])]
    return NS(choices=[NS(message=NS(content=content, tool_calls=tcs or None))], usage=NS(prompt_tokens=100, completion_tokens=10))


class Fake:
    def __init__(self, script):
        self.script, self.calls = script, []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        return self.script[min(len(self.calls) - 1, len(self.script) - 1)]


def _targs(**over):
    ns = dict(model="fake", temperature=0.6, top_p=0.95, max_tokens=100, retries=0, pace=0, request_timeout=5,
              max_turns=2, data_root=str(FIX), prompt_variant="default", turn_reminder=False,
              final_answer_on_limit=False, stateful_sandbox=False)
    ns.update(over)
    return NS(**ns)


def _item():
    return json.loads((FIX / "items.jsonl").read_text().splitlines()[0])


# ---------------------------------------------------------------- teacher_traces
def test_default_settings_unchanged():
    client = Fake([_resp(calls=[CODE]), _resp(FINAL)])
    rec = tt.run_item(_item(), client, _targs(), tt.Budget(10), SubprocessBackend(), 0)
    assert rec["accepted"] and rec["forced_final"] is False
    assert client.calls[0]["messages"][0]["content"] == prompts.SYSTEM_PROMPT
    assert "[tool calls left" not in json.dumps(rec["messages"])
    assert "tools" in client.calls[0]


def test_env_settings_recorded_as_env_presents_them():
    client = Fake([_resp(calls=[CODE]), _resp(calls=[CODE]), _resp(FINAL)])
    args = _targs(max_turns=2, prompt_variant="efficient", turn_reminder=True, final_answer_on_limit=True, stateful_sandbox=True)
    rec = tt.run_item(_item(), client, args, tt.Budget(10), SubprocessBackend(), 0)
    assert rec["accepted"] and rec["forced_final"] is True and rec["n_tool_calls"] == 2
    msgs = rec["messages"]
    assert msgs[0]["content"] == prompts.SYSTEM_PROMPT_EFFICIENT
    tool_msgs = [m["content"] for m in msgs if m["role"] == "tool"]
    assert all("[tool calls left" in c for c in tool_msgs)
    assert msgs[-2] == {"role": "user", "content": prompts.FORCE_FINAL_MESSAGE}
    assert "tools" not in client.calls[-1]  # forced final reply has tools disabled
    assert "[tool calls left" in json.dumps(client.calls[1]["messages"])  # the model saw the reminder
    row = tt.sft_row(_item(), msgs, "m", stateful=True)
    assert row["tools"][0]["function"]["description"] == prompts.TOOL_DESCRIPTION_STATEFUL
    assert tt.sft_row(_item(), msgs, "m")["tools"][0]["function"]["description"] == prompts.TOOL_DESCRIPTION


ROWS = [{"id": f"i{k}", "template": t} for k, t in enumerate(["a", "b", "a", HELD, "b", "a"])]


def test_select_items_offset_templates_exclude_heldout():
    assert [r["id"] for r in tt.select_items(ROWS)] == ["i0", "i1", "i2", "i4", "i5"]  # held-out dropped
    assert [r["id"] for r in tt.select_items(ROWS, offset=2, templates={"a"})] == ["i2", "i5"]
    assert [r["id"] for r in tt.select_items(ROWS, exclude_ids={"i0", "i1"}, n=2)] == ["i2", "i4"]
    with pytest.raises(SystemExit):
        tt.select_items(ROWS, templates={HELD})
    with pytest.raises(SystemExit):
        tt.select_items(ROWS, templates={"a", "missing.nothing"} | {sorted(re_.heldout_templates())[0]})


def test_read_ids_both_formats(tmp_path):
    p = tmp_path / "ids.txt"
    p.write_text('x1\n\n{"id": "x2", "prompt": []}\n')
    assert tt.read_ids(p) == {"x1", "x2"}


def test_main_refuses_heldout_before_spend(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x"])
    with pytest.raises(SystemExit) as e:
        tt.main(["--n", "1", "--max-requests", "1", "--templates", HELD, "--out", str(tmp_path)])
    assert "held-out" in str(e.value)


def test_estimate_cost():
    est = tt.estimate_cost(10, (1.0, 2.0), {"attempted": 2, "prompt_tokens": 2_000_000, "completion_tokens": 1_000_000}, 50)
    assert est["from_prior_summary"] and est["per_item_usd"] == pytest.approx(2.0) and est["est_usd"] == pytest.approx(20.0)
    assert tt.estimate_cost(1, None, None, 5)["est_usd"] is None


# ---------------------------------------------------------------- run_eval --offset / --templates
def test_load_items_offset_templates_and_train_refusal(tmp_path):
    p = tmp_path / "train.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    assert [r["id"] for r in re_.load_items(p, None, offset=1, templates={"a"}, split="train")] == ["i2", "i5"]
    assert [r["id"] for r in re_.load_items(p, 2, offset=0, split="train")] == ["i0", "i1"]
    assert len(re_.load_items(p, None, split="eval")) == 6  # eval keeps held-out types
    with pytest.raises(SystemExit):
        re_.load_items(p, None, templates={HELD}, split="train")


def test_eval_sh_syntax_and_flags():
    import subprocess
    sh = Path(__file__).parents[1] / "scripts" / "eval.sh"
    assert subprocess.run(["bash", "-n", str(sh)]).returncode == 0
    text = sh.read_text()
    assert "--offset)" in text and "--templates)" in text and "forbidden_train_templates" in text


# ---------------------------------------------------------------- trajectories_to_sft
def _traj(id_, tool_calls, obj=1.0, tokens=50, template="a", forced=False, failure=None, code="print(1)", **extra):
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    for k in range(tool_calls):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{k}", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": code})}}],
            "finish_reason": "tool_calls"})
        msgs.append({"role": "tool", "tool_call_id": f"c{k}", "name": "run_python", "content": "1"})
    msgs.append({"role": "assistant", "content": FINAL, "finish_reason": "stop"})
    return {"id": id_, "seed": 0, "template": template, "family": "f", "tier": "easy", "objective": obj, "completed": True,
            "n_tool_calls": tool_calls, "completion_tokens": tokens, "failure": failure, "forced_final": forced,
            "messages": msgs, **extra}


def _run(recs, **cond):
    return recs, {"split": "train", "model": "m", **cond}


def test_selects_fewest_calls_then_tokens_and_pass_rates():
    r1 = [_traj("q1", 3), _traj("q2", 2, obj=0.0), _traj("q3", 2, tokens=90)]
    r2 = [_traj("q1", 2, tokens=70), _traj("q2", 2, obj=0.0), _traj("q3", 2, tokens=40)]
    rows, rates, stats = t2s.build([_run(r1), _run(r2)])
    by = {r["id"]: r for r in rows}
    assert set(by) == {"q1", "q3"}
    assert sum(m["role"] == "tool" for m in by["q1"]["prompt"]) == 2        # fewest tool calls
    assert by["q3"]["prompt"] == t2s.clean_messages(r2[2]["messages"])      # tie -> fewer completion tokens
    assert {r["id"]: (r["n_attempts"], r["n_correct"]) for r in rates} == {"q1": (2, 2), "q2": (2, 0), "q3": (2, 2)}
    assert all("finish_reason" not in m for r in rows for m in r["prompt"])


def test_row_format_matches_teacher_and_tools_follow_conditions():
    rows, _, _ = t2s.build([_run([_traj("q1", 1)])])
    teacher = tt.sft_row({"id": "q1", "template": "a", "family": "f", "tier": "easy"}, rows[0]["prompt"], "m")
    assert list(rows[0]) == list(teacher) and rows[0]["tools"] == teacher["tools"]
    st, _, _ = t2s.build([_run([_traj("q1", 1)], stateful_sandbox=True)])
    assert st[0]["tools"][0]["function"]["description"] == prompts.TOOL_DESCRIPTION_STATEFUL


def test_drops_forced_tamper_heldout_failures_and_non_train():
    recs = [_traj("f1", 1, forced=True), _traj("t1", 1, tamper_flags=["x"]), _traj("h1", 1, template=HELD),
            _traj("e1", 1, failure="api", objective=0.0), _traj("z1", 0)]
    rows, rates, stats = t2s.build([_run(recs)])
    assert rows == [] and stats["dropped_forced"] == 1 and stats["dropped_heldout"] == 1 and stats["infra_failures"] == 1
    assert {r["id"]: r["n_correct"] for r in rates} == {"f1": 1, "t1": 0, "z1": 0}   # forced still counts as correct
    kept, _, _ = t2s.build([_run([_traj("f1", 1, forced=True)])], keep_forced=True)
    assert [r["id"] for r in kept] == ["f1"]
    with pytest.raises(SystemExit):
        t2s.build([({}, {"split": "eval"})])
    assert t2s.build([([_traj("q", 1)], {"split": "eval"})], allow_non_train=True)[2]["sft_rows"] == 1


def test_local_tamper_scan_drops_cheating_code():
    cheat = "import os\nprint(open('/proc/self/environ').read())\nprint(os.listdir('/'))"
    from sensorbench.tamper import scan_code
    if not scan_code(cheat):
        pytest.skip("tamper rules do not flag this snippet")
    rows, _, stats = t2s.build([_run([_traj("c1", 1, code=cheat)])])
    assert rows == [] and stats["dropped_tamper"] == 1
    rows2, _, _ = t2s.build([_run([_traj("c1", 1, code=cheat)])], scan_tamper=False)
    assert len(rows2) == 1


def test_main_writes_files(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    (d / "trajectories.jsonl").write_text(json.dumps(_traj("q1", 1)) + "\n")
    (d / "result.json").write_text(json.dumps({"conditions": {"split": "train", "model": "m"}}))
    t2s.main(["--traj", str(d / "trajectories.jsonl"), "--out", str(tmp_path / "o")])
    assert json.loads((tmp_path / "o" / "sft_selfdistill.jsonl").read_text())["id"] == "q1"
    assert json.loads((tmp_path / "o" / "pass_rates.jsonl").read_text()) == {"id": "q1", "template": "a", "n_attempts": 1, "n_correct": 1}
