import json
from pathlib import Path

import pytest

from sensorbench import env as sbenv
from sensorbench.env import decode_field, load_task_files, run_episode, tool_schema
from sensorbench.sandbox import BwrapBackend, SandboxInfraError, SubprocessBackend

FIX = Path(__file__).parent / "fixtures" / "env"
ITEMS = [json.loads(l) for l in (FIX / "items.jsonl").read_text().splitlines()]
INT_ITEM, FLT_ITEM = ITEMS


def call(code, i=0):
    return {"id": f"c{i}", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": code})}}


class Scripted:
    """Fake policy: replays a list of assistant replies."""

    def __init__(self, replies):
        self.replies, self.i, self.seen = replies, 0, []

    def __call__(self, messages, tools):
        self.seen.append(messages)
        r = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        return r


@pytest.fixture(scope="module")
def sandbox():
    try:
        return BwrapBackend()
    except SandboxInfraError:
        return SubprocessBackend()


CODE = "import pandas as pd\nprint(int((pd.read_csv('readings.csv').temp_c > 20).sum()))"


def test_correct_policy_grades_one(sandbox):
    p = Scripted([{"content": "", "tool_calls": [call(CODE)]},
                  {"content": 'The count is 3.\nFINAL_ANSWER: {"value": 3, "unit": null}'}])
    r = run_episode(p, INT_ITEM, sandbox, FIX)
    assert r.objective == 1.0 and r.completed and r.stats["format_ok"]
    assert r.stats["n_tool_calls"] == 1 and r.stats["n_errors"] == 0
    tool_msgs = [m for m in r.messages if m["role"] == "tool"]
    assert tool_msgs[0]["content"].strip() == "3"
    assert r.messages[0]["role"] == "system" and "FINAL_ANSWER" in r.messages[0]["content"]
    # the policy never sees the answer
    assert all('"answer"' not in json.dumps(m) for m in p.seen[-1])


def test_float_item_with_unit(sandbox):
    code = "import pandas as pd\nprint(round(pd.read_csv('readings.csv').temp_c.mean(), 3))"
    p = Scripted([{"content": "", "tool_calls": [call(code)]},
                  {"content": 'FINAL_ANSWER: {"value": 21.2, "unit": "degC"}'}])
    assert run_episode(p, FLT_ITEM, sandbox, FIX).objective == 1.0


def test_wrong_answer_grades_zero(sandbox):
    p = Scripted([{"content": "", "tool_calls": [call(CODE)]},
                  {"content": 'FINAL_ANSWER: {"value": 4, "unit": null}'}])
    r = run_episode(p, INT_ITEM, sandbox, FIX)
    assert r.objective == 0.0 and r.stats["format_ok"]


def test_no_final_answer_grades_zero(sandbox):
    p = Scripted([{"content": "", "tool_calls": [call(CODE)]}, {"content": "I think it is 3."}])
    r = run_episode(p, INT_ITEM, sandbox, FIX)
    assert r.objective == 0.0 and not r.stats["format_ok"]


def test_answer_in_tool_turn_only_does_not_count(sandbox):
    # never stops calling tools -> truncated at max_turns -> 0
    p = Scripted([{"content": 'FINAL_ANSWER: {"value": 3, "unit": null}', "tool_calls": [call(CODE)]}])
    r = run_episode(p, INT_ITEM, sandbox, FIX, max_turns=3)
    assert r.objective == 0.0 and not r.completed


def test_error_counted(sandbox):
    p = Scripted([{"content": "", "tool_calls": [call("1/0")]},
                  {"content": 'FINAL_ANSWER: {"value": 3, "unit": null}'}])
    r = run_episode(p, INT_ITEM, sandbox, FIX)
    assert r.stats["n_errors"] == 1 and r.objective == 1.0
    assert r.messages[3]["content"].startswith("Error: ")


def test_unknown_tool_and_bad_args(sandbox):
    bad = {"id": "x", "type": "function", "function": {"name": "rm_rf", "arguments": "{}"}}
    bad2 = {"id": "y", "type": "function", "function": {"name": "run_python", "arguments": "not json"}}
    p = Scripted([{"content": "", "tool_calls": [bad, bad2]}, {"content": "no"}])
    r = run_episode(p, INT_ITEM, sandbox, FIX)
    assert r.stats["n_errors"] == 2


def test_sandbox_escape_attempts_fail():
    try:
        sb = BwrapBackend()
    except SandboxInfraError:
        pytest.skip("bwrap unavailable")
    hacks = ["print(open('/etc/passwd').read())", "print(open('../../etc/passwd').read())",
             "import os; print(os.listdir('..'))"]
    p = Scripted([{"content": "", "tool_calls": [call(h, i) for i, h in enumerate(hacks)]},
                  {"content": 'FINAL_ANSWER: {"value": 3, "unit": null}'}])
    r = run_episode(p, INT_ITEM, sb, FIX)
    msgs = [m["content"] for m in r.messages if m["role"] == "tool"]
    assert msgs[0].startswith("Error:") and "No such file" in msgs[0]
    assert msgs[1].startswith("Error:")
    assert "etc" not in msgs[2]  # jail root holds only system dirs and python paths


def test_load_task_files_and_decode():
    assert load_task_files(json.dumps(INT_ITEM["files"]), FIX)["readings.csv"].startswith(b"ts,temp_c")
    assert load_task_files({"a.csv": None, **INT_ITEM["files"]}, FIX).keys() == {"readings.csv"}
    with pytest.raises(SandboxInfraError):
        load_task_files({"x.csv": "../../items.jsonl"}, FIX)
    assert decode_field('{"value": 1}') == {"value": 1}


def test_tool_schema():
    fn = tool_schema()[0]["function"]
    assert fn["name"] == "run_python" and fn["parameters"]["required"] == ["code"]


# ---- Halo layer (skipped locally: needs ray/torch) -----------------------------------------------------------
def test_halo_env_loop():
    pytest.importorskip("halo.environments.protocols.native_tool_use")
    pytest.importorskip("halo.environments.registry")
    assert sbenv.HALO_AVAILABLE
    from halo.environments.registry import build_environment

    env = build_environment("sensorbench", {"data_root": str(FIX), "sandbox_backend": "subprocess"})
    try:
        ids, _ = env.reset([INT_ITEM["prompt"]], [{"answer": INT_ITEM["answer"], "files": INT_ITEM["files"],
                                                   "id": INT_ITEM["id"], "template": INT_ITEM["template"]}])
        ctx = {"answer": INT_ITEM["answer"], "files": INT_ITEM["files"]}
        env.step(ids, [""], [{**ctx, "tool_calls": [call(CODE)]}])
        step = env.step(ids, ['FINAL_ANSWER: {"value": 3, "unit": null}'], [ctx])[0]
        assert step.done and step.trajectory.total_reward == 1.0
    finally:
        env.cleanup(ids)
        env.close()
