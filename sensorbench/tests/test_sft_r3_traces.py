"""Unit tests for sensorbench/scripts/sft_r3_traces.py: the episode filter, the cap logic and the config/argv it builds.

Synthetic episodes only. The smoke test points the module at a tmp_path and never reaches compare_models.main.
"""
from __future__ import annotations

import json

import pytest

from sensorbench.scripts import sft_r3_traces as m

HELDOUT = {"joins.region_median"}


def ep(steps, *, eid="t1", template="real.week_over_week", objective=1.0, reasoning=True, forced=False,
       completed=True, failure=None, completion_tokens=100, final="ANSWER: 1"):
    """steps: list of (code, is_error). Builds an eval-style message list with `reasoning` on assistant turns."""
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
    for i, (code, err) in enumerate(steps):
        cid = f"c{i}"
        a = {"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": code})}}]}
        if reasoning:
            a["reasoning"] = "plan"
        msgs.append(a)
        msgs.append({"role": "tool", "tool_call_id": cid, "name": "run_python",
                     "content": "Error: boom" if err else "ok"})
    fin = {"role": "assistant", "content": final}
    if reasoning:
        fin["reasoning"] = "answer"
    msgs.append(fin)
    return {"id": eid, "template": template, "family": "f", "tier": "easy", "objective": objective,
            "completed": completed, "forced_final": forced, "failure": failure, "seed": 0,
            "n_tool_calls": len(steps), "completion_tokens": completion_tokens, "messages": msgs}


ITEMS = {i: {"id": i, "template": "real.week_over_week", "family": "f", "tier": "easy", "prompt": "p"}
         for i in ("t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9", "t10", "t11")}
CHECK = [("s = df['x'].mean()", False), ("assert abs(s - 1.0) < 1e-6", False)]


def verdict(rec):
    return m.episode_verdict(rec)[0]


def test_direct_single_computation_is_kept():
    assert verdict(ep([("print(df['x'].mean())", False)])) is None


def test_assert_check_cell_is_kept():
    assert verdict(ep(CHECK)) is None


def test_incorrect_objective_dropped():
    assert verdict(ep(CHECK, objective=0.0)) == "incorrect"


def test_failure_or_not_completed_dropped():
    assert verdict(ep(CHECK, failure="api")) == "incorrect"
    assert verdict(ep(CHECK, completed=False)) == "incorrect"


def test_forced_final_dropped():
    assert verdict(ep(CHECK, forced=True)) == "forced_final"


def test_no_reasoning_dropped():
    assert verdict(ep(CHECK, reasoning=False)) == "no_reasoning"


def test_resent_failing_code_dropped():
    steps = [("x = df.groupby('a').sum()", True), ("y = 1", False), ("x  =  df.groupby('a').sum()", False)]
    assert verdict(ep(steps)) == "resent_failing_code"


def test_two_errors_dropped():
    steps = [("a = df.sum()", True), ("b = df.mean()", True), ("c = df.max()", False), ("assert c", False)]
    assert verdict(ep(steps)) == "errors_gt1"


def test_one_error_without_approach_change_dropped():
    steps = [("a = df.sum()", True), ("a = df.sum() + 0", False), ("assert a > 0", False)]
    assert verdict(ep(steps)) == "no_approach_change"


def test_one_error_as_last_call_dropped():
    steps = [("a = df.sum()", False), ("assert a > 0", False), ("b = df.mean()", True)]
    assert verdict(ep(steps)) == "no_approach_change"


def test_one_error_with_approach_change_and_check_is_kept():
    steps = [("a = df.groupby('k').sum()", True), ("s = df['x'].mean()", False), ("assert s > 0", False)]
    assert verdict(ep(steps)) is None


def test_no_verification_dropped():
    steps = [("a = df['x'].mean()", False), ("print(df.head())", False), ("print(df.shape)", False)]
    assert verdict(ep(steps)) == "no_verification"


def test_check_cell_must_follow_a_computation():
    # inspection-only first call: the later computation is not a check of itself
    steps = [("print(df.head())", False), ("s = df['x'].mean()", False), ("print(df.shape)", False)]
    assert m.check_cell_index(m.episode_view(ep(steps)["messages"])["calls"]) is None


def test_heldout_episode_raises():
    rec = ep(CHECK, template="joins.region_median")
    with pytest.raises(SystemExit):
        m.filter_episodes([rec], ITEMS, HELDOUT)


def test_heldout_train_item_raises():
    items = {**ITEMS, "t1": {**ITEMS["t1"], "template": "opsd.anything"}}
    with pytest.raises(SystemExit):
        m.filter_episodes([ep(CHECK)], items, HELDOUT)


def test_selection_fewest_calls_then_errors_then_tokens():
    two_calls = [("s = df['x'].mean()", False), ("assert s > 0", False)]
    three_calls = [("s = df['x'].mean()", False), ("t = s + 0", False), ("assert t > 0", False)]
    rows, report = m.filter_episodes([ep(three_calls, eid="t2", final="ANSWER: 3"),
                                      ep(two_calls, eid="t2", completion_tokens=900, final="ANSWER: 900"),
                                      ep(two_calls, eid="t2", completion_tokens=200, final="ANSWER: 200")],
                                     {"t2": ITEMS["t2"]}, HELDOUT)
    assert len(rows) == 1 and report["kept_episodes"] == 3
    prompt = rows[0]["prompt"]
    assert sum(len(x.get("tool_calls") or []) for x in prompt if x["role"] == "assistant") == 2  # fewest calls
    assert prompt[-1]["content"] == "ANSWER: 200"  # same calls and errors: fewer completion tokens wins


def test_row_shape_keeps_reasoning_and_trace_fields():
    rows, report = m.filter_episodes([ep(CHECK, eid="t3")], {"t3": {**ITEMS["t1"], "id": "t3"}}, HELDOUT)
    row = rows[0]
    assert list(row) == ["prompt", "tools", "id", "template", "family", "tier", "generated_with"]
    assert row["generated_with"] == m.TEACHER
    assert any(x.get("reasoning") == "plan" for x in row["prompt"] if x["role"] == "assistant")
    assert row["prompt"][2]["content"] == "" and "tool_calls" in row["prompt"][2]
    assert report["rows"] == 1 and report["items_without_trace"] == 0


def test_report_counts_drops_by_reason():
    eps = [ep(CHECK, eid="t1"), ep(CHECK, eid="t2", objective=0.0), ep(CHECK, eid="t3", reasoning=False)]
    _, report = m.filter_episodes(eps, {k: ITEMS[k] for k in ("t1", "t2", "t3")}, HELDOUT)
    assert report["drops"]["incorrect"] == 1 and report["drops"]["no_reasoning"] == 1
    assert report["kept_episodes"] == 1 and report["items_without_trace"] == 2


def test_cap_fits_boundary():
    assert m.cap_fits(7.0, 5.0, 12.0)
    assert not m.cap_fits(7.0, 5.01, 12.0)


def test_full_run_projection_subtracts_smoke_spend():
    assert m.full_run_projection({"projected_usd": 11.0, "usd_spent": 0.5}) == pytest.approx(10.5)


def test_weighted_pass_headroom_rounds_down_and_never_negative():
    assert m.weighted_pass_headroom(7.3456) == pytest.approx(11.5 - 7.3456)
    assert m.weighted_pass_headroom(m.CAP_USD) == 0.0
    assert m.weighted_pass_headroom(13.0) == 0.0


def test_pass_complete_needs_all_items_and_no_budget_hit():
    recs = [{"id": f"i{k}", "seed": 0} for k in range(3)]
    assert m.is_pass_complete(recs, 3, budget_hit=False)
    assert not m.is_pass_complete(recs, 3, budget_hit=True)
    assert not m.is_pass_complete(recs[:2], 3, budget_hit=False)
    assert not m.is_pass_complete([{**recs[0], "failure": "api"}] + recs[1:], 3, budget_hit=False)


def test_weighted_template_set_accepts_list_or_weight_map():
    assert m.weighted_template_set(["a", "b"]) == {"a", "b"}
    assert m.weighted_template_set({"a": 2.0, "b": 0.0}) == {"a"}
    with pytest.raises(SystemExit):
        m.weighted_template_set("a")


EVAL_CFG = {"run": {"items": "old", "data_root": "old", "ids_file": "old", "out_root": "old", "ledger": "old",
                    "seeds": "0", "max_tokens": 8192, "temperature": 0.7, "top_p": 0.8, "concurrency": 6,
                    "rate_frac": 0.75, "smoke_items": 20, "api_global_cap_usd": 7.5},
            "models": {"qwen38_27b": {"provider": "nebius", "model": "Qwen/Qwen3.8-27B", "price": [0.45, 3.0, 0.1],
                                      "max_usd": 3.5, "thinking": "on",
                                      "thinking_body": {"chat_template_kwargs": {"enable_thinking": True}},
                                      "rpm_limit": 600, "tpm_limit": 400000, "rate_window_s": 60},
                       "other": {"provider": "nebius", "model": "x", "price": [1, 1, 0], "max_usd": 1.5,
                                 "thinking": "on", "rpm_limit": 1, "tpm_limit": 1, "rate_window_s": 60}}}


def test_build_config_one_model_at_the_cap_on_a_new_ledger(tmp_path):
    cfg = m.build_config(EVAL_CFG, seeds="0", ids_file=tmp_path / "ids.txt", out_root=tmp_path / "api")
    assert list(cfg["models"]) == ["qwen38_27b"]
    assert cfg["models"]["qwen38_27b"]["max_usd"] == m.CAP_USD == 11.5
    assert cfg["run"]["api_global_cap_usd"] == 11.5
    assert cfg["run"]["keep_reasoning"] is True
    assert cfg["run"]["ledger"] == str(m.LEDGER)
    assert "eval_hard_v1" not in cfg["run"]["ledger"] and "eval_hard_v1" not in cfg["run"]["out_root"]
    assert cfg["models"]["qwen38_27b"]["thinking_body"] == {"chat_template_kwargs": {"enable_thinking": True}}


def test_compare_argv_has_keep_reasoning_caps_and_new_ledger(tmp_path):
    cfg = m.build_config(EVAL_CFG, seeds="0", ids_file=tmp_path / "ids.txt", out_root=tmp_path / "api")
    args = m.compare_argv(cfg, smoke=True)
    assert "--keep-reasoning" in args
    assert args[args.index("--max-usd") + 1] == "11.5"
    assert args[args.index("--global-cap-usd") + 1] == "11.5"
    assert args[args.index("--ledger") + 1] == str(m.LEDGER)
    assert args[args.index("--smoke") + 1] == "20"
    assert args[args.index("--seeds") + 1] == "0"


def test_run_refuses_without_smoke(tmp_path, monkeypatch):
    _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(m, "load_eval_config", lambda: EVAL_CFG)
    with pytest.raises(SystemExit, match="no .*smoke.json"):
        m.cmd_run()


def test_run_refuses_when_projection_exceeds_cap(tmp_path, monkeypatch):
    _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(m, "load_eval_config", lambda: EVAL_CFG)
    (tmp_path / "api" / m.MODEL).mkdir(parents=True)
    (tmp_path / "api" / m.MODEL / "smoke.json").write_text(json.dumps({"projected_usd": 12.5, "usd_spent": 1.0}))
    (tmp_path / "ledger.jsonl").write_text(json.dumps({"out": "x", "usd": 11.0}) + "\n")
    with pytest.raises(SystemExit, match="RUN REFUSED"):
        m.cmd_run()


def test_smoke_print_only_prints_argv_and_never_runs(tmp_path, monkeypatch, capsys):
    _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(m, "load_eval_config", lambda: EVAL_CFG)
    monkeypatch.setattr(m.compare_models, "main", lambda argv: pytest.fail("smoke --print-only must not run"))
    assert m.cmd_smoke(print_only=True) == 0
    out = capsys.readouterr().out
    assert out.startswith("compare_models ")
    assert "--keep-reasoning" in out and "--max-usd 11.5" in out and "--global-cap-usd 11.5" in out
    assert f"--ledger {tmp_path / 'ledger.jsonl'}" in out
    assert (tmp_path / "api_config.json").exists()


def test_missing_items_fail_loudly(tmp_path, monkeypatch):
    _patch_paths(monkeypatch, tmp_path)
    m.TRAIN.unlink()
    with pytest.raises(SystemExit, match="items missing"):
        m.require_items()


def test_clean_messages_keeps_reasoning_and_empty_content():
    msgs = [{"role": "assistant", "content": "", "tool_calls": [{"id": "c"}], "reasoning": "r", "finish_reason": "stop"},
            {"role": "assistant", "content": "done", "reasoning": ""}]
    out = m.clean_messages(msgs)
    assert out[0] == {"role": "assistant", "content": "", "tool_calls": [{"id": "c"}], "reasoning": "r"}
    assert out[1] == {"role": "assistant", "content": "done"}


def test_inspect_first_call():
    assert m.is_inspect_call("print(df.head())\nprint(df.dtypes)")
    assert not m.is_inspect_call("print(df.groupby('a').sum())")
    assert not m.is_inspect_call("x = 1")


def _patch_paths(monkeypatch, tmp_path):
    train = tmp_path / "items" / "train.jsonl"
    train.parent.mkdir(parents=True)
    (train.parent / "files" / "train").mkdir(parents=True)
    train.write_text("".join(json.dumps(ITEMS[k]) + "\n" for k in ("t1", "t2")))
    monkeypatch.setattr(m, "TRAIN", train)
    monkeypatch.setattr(m, "ITEMS", train.parent)
    monkeypatch.setattr(m, "ALL_IDS", tmp_path / "all_ids.txt")
    monkeypatch.setattr(m, "API_CONFIG", tmp_path / "api_config.json")
    monkeypatch.setattr(m, "OUT_ROOT", tmp_path / "api")
    monkeypatch.setattr(m, "LEDGER", tmp_path / "ledger.jsonl")


def test_within_budget_interleaves_templates_and_stops_at_budget():
    items = [{"id": f"{t}-{j}", "template": t} for t in ("a", "b") for j in range(3)] + [{"id": "h-0", "template": "h"}]
    ids = m.within_budget(items, {"a", "b"}, usd_per_episode=1.0, budget_usd=4.5)
    assert ids == ["a-0", "b-0", "a-1", "b-1"]  # 4 episodes fit; the held-out-style template h is never picked
    assert m.within_budget(items, {"a", "b"}, usd_per_episode=1.0, budget_usd=0.0) == []
    assert m.within_budget(items, {"a", "b"}, usd_per_episode=0.0, budget_usd=9.0) == []
