"""t12all settings in the training env: reminder text, forced final turn, defaults. Mirrors eval/run_eval.py."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from sensorbench import env as sbenv, prompts
from sensorbench.eval import run_eval
from sensorbench.env import run_episode
from sensorbench.sandbox import BwrapBackend, SandboxInfraError, SubprocessBackend

HERE = Path(__file__).parent
FIX = HERE / "fixtures" / "env"
ITEM = json.loads((FIX / "items.jsonl").read_text().splitlines()[0])
CODE = "print(1)"


def call(i=0):
    return {"id": f"c{i}", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": CODE})}}


class Scripted:
    def __init__(self, replies):
        self.replies, self.i, self.seen = replies, 0, []

    def __call__(self, messages, tools):
        self.seen.append((messages, tools))
        r = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        return r


@pytest.fixture(scope="module")
def sandbox():
    try:
        return BwrapBackend()
    except SandboxInfraError:
        return SubprocessBackend()


def test_reminder_text_matches_run_eval():
    for n in range(-1, 15):
        assert sbenv.reminder_line(n) == run_eval.reminder_line(n)
    for forced in (False, True):
        for k in range(1, 14):
            msgs = [{"role": "assistant"}] * k + [{"role": "tool"}]
            assert sbenv.calls_left(k, 12, forced) == run_eval.tool_calls_left(msgs, 12, forced, len(msgs) - 1)


def test_forced_message_is_prompts_constant():
    assert prompts.FORCE_FINAL_MESSAGE == "Tool budget used up. Reply now with your FINAL_ANSWER line only."


def test_defaults_unchanged(sandbox):
    p = Scripted([{"content": "", "tool_calls": [call()]}, {"content": "done"}])
    r = run_episode(p, ITEM, sandbox, FIX)
    assert [m["role"] for m in r.messages] == ["system", "user", "assistant", "tool", "assistant"]
    assert r.messages[3]["content"].strip() == "1"  # no reminder line
    assert all(t is not None for _, t in p.seen)


def test_limit_without_forced_final_stays_ungraded(sandbox):
    p = Scripted([{"content": "", "tool_calls": [call()]}])
    r = run_episode(p, ITEM, sandbox, FIX, max_turns=2)
    assert not r.completed and r.objective == 0.0


def test_forced_final_turn_is_graded(sandbox):
    answer = 'FINAL_ANSWER: {"value": 3, "unit": null}'
    p = Scripted([{"content": "", "tool_calls": [call(0)]}, {"content": "", "tool_calls": [call(1)]}, {"content": answer}])
    r = run_episode(p, ITEM, sandbox, FIX, max_turns=2, turn_reminder=True, final_answer_on_limit=True)
    assert r.completed and r.objective == 1.0
    roles = [m["role"] for m in r.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "user", "assistant"]
    assert r.messages[6]["content"] == prompts.FORCE_FINAL_MESSAGE
    assert r.messages[3]["content"].endswith("\n" + run_eval.reminder_line(1))
    assert r.messages[5]["content"].endswith("\n" + run_eval.reminder_line(0))
    messages, tools = p.seen[-1]
    assert tools is None  # forced turn: tools disabled
    assert all(t is not None for _, t in p.seen[:-1])


def test_forced_final_wrong_answer_grades_zero(sandbox):
    p = Scripted([{"content": "", "tool_calls": [call()]}, {"content": "no idea"}])
    r = run_episode(p, ITEM, sandbox, FIX, max_turns=1, final_answer_on_limit=True)
    assert r.completed and r.objective == 0.0 and not r.stats["format_ok"]


def test_halo_layer():
    """SensorBenchEnv turn logic via a subprocess (stubs missing torch/ray; real modules are used where present)."""
    res = subprocess.run([sys.executable, str(HERE / "halo_layer_check.py")], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-2000:]
    out = json.loads(res.stdout.strip().splitlines()[-1])
    if out.get("unavailable"):
        pytest.skip("Halo not importable here (needs torch/ray)")
    d = out["default"]
    assert d["max_turns"] == 8 and d["tool_turns"] == 8 and d["system_is_default"]
    t = out["t"]
    assert t["max_turns"] == 4 and t["system_is_efficient"]  # 3 tool turns + 1 forced reply
    assert t["tool_texts"] == ["42\n" + sbenv.reminder_line(2), "42\n" + sbenv.reminder_line(1), "42\n" + sbenv.reminder_line(0)]
    assert t["last"][2][:2] == [False, "user"] and t["last"][2][2] == prompts.FORCE_FINAL_MESSAGE
    assert t["done"] and t["completed"] and t["components"]["reward/objective"] == 1.0 and not t["invalid"]
    assert out["forced_with_call"] == {"n_tool_msgs": 1, "last_has_calls": False}
