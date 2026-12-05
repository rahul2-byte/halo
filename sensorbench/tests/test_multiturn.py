"""Multi-turn sessions in run_episode, and the single-turn path it must keep unchanged (scripted fake models)."""

import json
from pathlib import Path

from sensorbench.env import run_episode
from sensorbench.eval.run_eval import add_turn_reminders
from sensorbench.sandbox import RunResult

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "env" / "single_turn_golden.json").read_text())


class FakeSession:
    def __init__(self, sandbox):
        self.sandbox = sandbox

    def run(self, code, timeout=10.0):
        self.sandbox.runs.append(code)
        return RunResult(stdout="3\n", returncode=0)

    def close(self):
        self.sandbox.closed += 1


class FakeSandbox:
    def __init__(self):
        self.opened, self.closed, self.runs = 0, 0, []

    def open_session(self, files, stateful=False):
        self.opened += 1
        return FakeSession(self)


class Scripted:
    """Replays assistant replies in order and records every message list it was shown."""

    def __init__(self, replies):
        self.replies, self.i, self.seen = replies, 0, []

    def __call__(self, messages, tools):
        self.seen.append(json.loads(json.dumps(messages)))
        r = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        return r


def call(code, i=0):
    return {"id": f"c{i}", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": code})}}


def final(value, unit=None):
    return {"content": f'FINAL_ANSWER: {json.dumps({"value": value, "unit": unit})}'}


def ans(value):  # the grader's answer object (the same shape as an item's top-level gold)
    return {"value": value, "unit": None, "type": "int"}


FINAL3 = 'FINAL_ANSWER: {"value": 3, "unit": null}'
FINAL5 = 'FINAL_ANSWER: {"value": 5, "unit": null}'
FINAL7 = 'FINAL_ANSWER: {"value": 7, "unit": null}'
SESSION = {
    "id": "s1", "prompt": "How many rows?", "answer": ans(3), "files": None,
    "turns": [
        {"question": "How many rows?", "gold": ans(3)},
        {"question": "How many rows have temp above 20?", "gold": ans(5)},
        {"question": "How many rows are in March?", "gold": ans(7)},
    ],
}


def test_single_turn_matches_pre_change_golden():
    """Same messages, policy inputs, score and stats as before multi-turn support (golden recorded from HEAD)."""
    text = "The count is 3.\n" + FINAL3
    scenarios = {
        "plain": (dict(max_turns=4), [{"content": "", "tool_calls": [call("print(1)")]}, {"content": text}]),
        "forced_final": (dict(max_turns=2, final_answer_on_limit=True),
                         [{"content": "", "tool_calls": [call("print(1)")]}, {"content": "", "tool_calls": [call("print(2)", 1)]},
                          {"content": text}]),
        "reminder_keep_reasoning": (dict(max_turns=3, turn_reminder=True, keep_reasoning=True),
                                    [{"content": "", "tool_calls": [call("print(1)")], "reasoning_content": "r1"},
                                     {"content": "", "tool_calls": [call("print(2)", 1)], "reasoning_content": "r2"},
                                     {"content": text, "reasoning_content": "r3"}]),
    }
    item = {"id": "t1", "prompt": "How many rows?", "answer": ans(3), "files": None}
    for name, (kw, replies) in scenarios.items():
        pol = Scripted(replies)
        res = run_episode(pol, item, FakeSandbox(), "/nonexistent", **kw)
        gold = GOLDEN[name]
        assert res.messages == gold["messages"], name
        assert pol.seen == gold["policy_inputs"], name
        assert res.objective == gold["objective"] == 1.0, name
        assert res.completed is gold["completed"] is True, name
        assert res.stats == gold["stats"], name
        assert [t["objective"] for t in res.turns] == [1.0], name


def test_three_turn_session_one_sandbox_and_per_turn_scores():
    sb = FakeSandbox()
    pol = Scripted([
        {"content": "", "tool_calls": [call("print(1)")]}, {"content": FINAL3},          # turn 1: one tool call, right
        {"content": "", "tool_calls": [call("print(2)", 1)]}, {"content": "", "tool_calls": [call("print(3)", 2)]},
        {"content": FINAL3},                                                            # turn 2: wrong (3, gold 5)
        {"content": FINAL7},                                                            # turn 3: right, no tools
    ])
    res = run_episode(pol, SESSION, sb, "/nonexistent", max_turns=4)
    assert [t["objective"] for t in res.turns] == [1.0, 0.0, 1.0]
    assert res.objective == 2 / 3
    assert res.completed is True and res.turns[0]["n_tool_calls"] == 1
    assert [t["n_tool_calls"] for t in res.turns] == [1, 2, 0]
    assert sb.opened == 1 and sb.closed == 1 and len(sb.runs) == 3  # one stateful sandbox for the whole session
    users = [m["content"] for m in res.messages if m["role"] == "user"]
    assert users == [t["question"] for t in SESSION["turns"]]
    # turn 2 was shown the full history: turn 1's answer and tool output are still there
    shown = pol.seen[len(pol.seen) - 1]
    assert shown[1]["content"] == "How many rows?" and any(m.get("content") == FINAL3 for m in shown)


def test_session_correct_needs_every_turn_right():
    pol = Scripted([{"content": FINAL3}, {"content": FINAL3}, {"content": FINAL7}])  # turn 2 wrong
    res = run_episode(pol, SESSION, FakeSandbox(), "/nonexistent", max_turns=2)
    assert [t["objective"] for t in res.turns] == [1.0, 0.0, 1.0]
    assert not all(t["objective"] >= 1.0 for t in res.turns)


def test_forced_final_on_limit_in_turn_two_only():
    sb = FakeSandbox()
    pol = Scripted([
        {"content": FINAL3},                                              # turn 1 answers at once
        {"content": "", "tool_calls": [call("print(1)")]},                # turn 2: the 1-call budget is spent
        {"content": FINAL5},                                              # forced reply, tools disabled
        {"content": FINAL7},                                              # turn 3 answers
    ])
    res = run_episode(pol, SESSION, sb, "/nonexistent", max_turns=1, final_answer_on_limit=True)
    assert [t["forced_final"] for t in res.turns] == [False, True, False]
    assert [t["objective"] for t in res.turns] == [1.0, 1.0, 1.0]
    assert all(t["completed"] for t in res.turns)
    assert pol.seen[2][-1]["content"] == "Tool budget used up. Reply now with your FINAL_ANSWER line only."
    assert len(sb.runs) == 1


def test_reasoning_kept_across_turns_only_when_enabled():
    replies = [{"content": "", "tool_calls": [call("print(1)")], "reasoning_content": "turn1-thought"},
               {"content": FINAL3, "reasoning_content": "turn1-answer-thought"},
               {"content": FINAL5, "reasoning_content": "turn2-thought"},
               {"content": FINAL7, "reasoning_content": "turn3-thought"}]
    kept = Scripted(replies)
    run_episode(kept, SESSION, FakeSandbox(), "/nonexistent", max_turns=3, keep_reasoning=True)
    turn2_input = kept.seen[2]  # first call of turn 2 (calls 0-1 are turn 1)
    assert [m.get("reasoning_content") for m in turn2_input if m["role"] == "assistant"] == [
        "turn1-thought", "turn1-answer-thought"]
    dropped = Scripted(replies)
    run_episode(dropped, SESSION, FakeSandbox(), "/nonexistent", max_turns=3, keep_reasoning=False)
    assert all("reasoning_content" not in m for m in dropped.seen[2] if m["role"] == "assistant")


def test_turn_reminder_counts_tool_calls_per_turn():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "", "tool_calls": [call("a")]}, {"role": "tool", "content": "out"},
            {"role": "assistant", "content": "FINAL_ANSWER"}, {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "", "tool_calls": [call("b")]}, {"role": "tool", "content": "out2"}]
    out = add_turn_reminders(msgs, max_turns=3)
    assert "[tool calls left: 1]" in out[3]["content"]  # turn 1: one reply so far, the budget is 3
    assert "[tool calls left: 1]" in out[7]["content"]  # turn 2 counts only its own replies (counting all gives 0)
