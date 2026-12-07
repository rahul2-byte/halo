"""Unit tests for sensorbench/scripts/sft_r3b_mix.py: the loop-like test, the recovery rule, the template cap, the
error share, and (when the build output is present) the integrity of data/sft_r3b/.

Synthetic episodes only, except the last test, which reads the built mix and skips when it is absent.
"""
from __future__ import annotations

import json
from collections import Counter

import pytest

from sensorbench.scripts import sft_r3_traces as T
from sensorbench.scripts import sft_r3b_mix as m
from sensorbench.scripts.check_train_dataset import check_file

HELDOUT = {"joins.region_median"}


def episode(steps, *, reasonings=None, objective=1.0, completed=True, failure=None, template="real.week_over_week"):
    """steps: list of (code, is_error). reasonings: one reasoning string per assistant turn."""
    reasonings = reasonings or ["plan the next step"] * len(steps)
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
    for i, ((code, err), text) in enumerate(zip(steps, reasonings)):
        cid = f"c{i}"
        msgs.append({"role": "assistant", "content": "", "reasoning": text, "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": code})}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "name": "run_python",
                     "content": "Error: boom" if err else "ok"})
    msgs.append({"role": "assistant", "content": "ANSWER: 1", "reasoning": "done"})
    return {"id": "t1", "template": template, "messages": msgs, "objective": objective, "completed": completed,
            "failure": failure, "n_tool_calls": len(steps), "completion_tokens": 100, "forced_final": False}


def view_of(rec: dict) -> dict:
    return T.episode_view(rec["messages"])


# --- the loop-like test ------------------------------------------------------------------------------------------

def test_unique_line_ratio_flags_repeated_lines_and_passes_distinct_ones():
    assert m.unique_line_ratio("a\na\na\na\nb") == pytest.approx(2 / 5)
    assert m.unique_line_ratio("one\ntwo\nthree") == 1.0
    assert m.unique_line_ratio("") == 1.0


def test_loop_reason_flags_a_repeated_line_block():
    view = {"reasoning": ["wait\nwait\nwait\nwait\nwait\nok"], "calls": []}
    assert m.loop_reason(view) == "line_repeat"


def test_loop_reason_flags_a_paragraph_repeated_after_normalization_across_turns():
    first = "Check the column  names first.\n\nThen compute the mean over the window."
    again = "CHECK the column names first.\n\nthen compute the mean over the window with a new idea."
    view = {"reasoning": [first, again], "calls": []}
    assert m.loop_reason(view) == "paragraph_repeat"


def test_loop_reason_flags_a_code_cell_identical_to_an_earlier_one():
    view = {"reasoning": ["a", "b"], "calls": [{"code": "x = 1", "error": False},
                                               {"code": "x  =  1", "error": True}]}
    assert m.loop_reason(view) == "code_repeat"


def test_loop_reason_passes_distinct_reasoning_and_code():
    view = {"reasoning": ["Load the file and count rows.", "Compare the mean with the reference value."],
            "calls": [{"code": "import pandas as pd", "error": False}, {"code": "print(total / 2)", "error": True}]}
    assert m.loop_reason(view) is None


# --- the recovery rule -------------------------------------------------------------------------------------------

def test_recovery_accepts_a_correct_episode_with_two_errors_and_no_loop():
    steps = [("print(a)", True), ("print(b)", True), ("print(c)", False)]
    distinct = ["Load the table and count the rows.", "Retry with the other column name.", "Check the total matches."]
    reason, _ = m.recovery_candidate(episode(steps, reasonings=distinct))
    assert reason is None


def test_recovery_refuses_more_than_four_tool_errors():
    steps = [(f"print({i})", True) for i in range(5)] + [("print(9)", False)]
    reason, _ = m.recovery_candidate(episode(steps))
    assert reason == "errors_gt4"


def test_recovery_refuses_an_incorrect_episode():
    steps = [("print(a)", True), ("print(b)", True), ("print(c)", False)]
    reason, _ = m.recovery_candidate(episode(steps, objective=0.0))
    assert reason == "not_recoverable:incorrect"


def test_recovery_refuses_a_clean_kept_episode():
    reason, _ = m.recovery_candidate(episode([("print(a)", False)]))
    assert reason == "not_recoverable:kept"


def test_recovery_drops_the_whole_episode_on_a_loop_turn():
    steps = [("print(a)", True), ("print(b)", True), ("print(c)", False)]
    looping = ["same thought\nsame thought\nsame thought\nsame thought"] * 3
    reason, _ = m.recovery_candidate(episode(steps, reasonings=looping))
    assert reason == "loop:line_repeat"


# --- the template cap, the error share, the percentiles ----------------------------------------------------------

def test_cap_select_skips_candidates_past_a_template_cap():
    cands = [{"template": "a"}, {"template": "a"}, {"template": "b"}, {"template": "a"}]
    kept = m.cap_select(cands, Counter(), cap=2)
    assert [r["template"] for r in kept] == ["a", "a", "b"]


def test_cap_select_counts_rows_already_taken():
    cands = [{"template": "a"}, {"template": "b"}]
    assert m.cap_select(cands, Counter({"a": 2}), cap=2) == [{"template": "b"}]


def test_error_share_uses_the_eval_counts():
    rows = [{"prompt": episode([("print(a)", True), ("print(b)", False)])["messages"]}]
    assert m.error_share(rows) == {"tool_calls": 2, "tool_errors": 1, "error_share": 0.5}


def test_percentiles_pick_nearest_rank():
    p = m.percentiles(list(range(1, 101)))
    assert (p["median"], p["p90"], p["p99"], p["max"]) == (50.5, 90, 99, 100)


def test_reasoning_chars_read_either_reasoning_key():
    msgs = [{"role": "assistant", "reasoning": "abc"}, {"role": "assistant", "reasoning_content": "de"},
            {"role": "user", "content": "x"}]
    assert m.reasoning_chars(msgs) == [3, 2]


# --- the built mix ----------------------------------------------------------------------------------------------

def test_built_mix_is_consistent_with_its_report():
    if not m.OUT.exists():
        pytest.skip("data/sft_r3b is not built yet")
    rows = [json.loads(line) for line in m.OUT.read_text().splitlines() if line.strip()]
    report = json.loads(m.REPORT.read_text())
    counts = report["counts"]
    assert len(rows) == counts["rows_total"] == counts["r3_rows"] + counts["recovered_rows_used"] + counts["replay_rows"]
    assert counts["replay_rows"] / len(rows) == pytest.approx(m.REPLAY_SHARE, abs=0.001)
    base_ids = {json.loads(line)["id"] for line in (m.ROOT / "data/sft_r3/traces_qwen38.jsonl").read_text().splitlines()
                if line.strip()}
    assert base_ids <= {r["id"] for r in rows}
    templates = Counter(r["template"] for r in rows)
    assert max(templates.values()) <= report["caps"]["template_cap_rows"]
    assert check_file(m.OUT) == len(rows)
