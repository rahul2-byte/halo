"""Capped-reply gate in compare_hard: a reply that hit max_tokens with empty content and no tool call counts; a model
whose capped-reply rate is above 1% is REJECTED (exactly 1% passes)."""
import json

import pytest

from sensorbench.eval import compare_hard as ch


def capped(**over):
    m = {"role": "assistant", "content": "", "finish_reason": "length", "tool_calls": None, "reasoning_tokens": 8192}
    m.update(over)
    return m


def episode(*replies):
    return {"id": "x", "seed": 0, "messages": [{"role": "user", "content": "q"}, *replies]}


def gate_of(n_capped, n_total):
    eps = [episode(capped()) for _ in range(n_capped)] + [episode({"role": "assistant", "content": "42",
                                                                    "finish_reason": "stop"})
                                                           for _ in range(n_total - n_capped)]
    return ch.capped_gate(eps)


def test_half_percent_passes():
    g = gate_of(1, 200)
    assert (g["capped_replies"], g["reply_rate_pct"], g["verdict"]) == (1, 0.5, "PASS")


def test_exactly_one_percent_passes():
    g = gate_of(2, 200)
    assert (g["reply_rate_pct"], g["verdict"]) == (1.0, "PASS")
    assert gate_of(1, 100)["verdict"] == "PASS"


def test_one_and_a_half_percent_rejected():
    g = gate_of(3, 200)
    assert (g["reply_rate_pct"], g["verdict"]) == (1.5, "REJECTED")


def test_just_above_one_percent_rejected():
    assert gate_of(3, 299)["verdict"] == "REJECTED"  # 3/299 = 1.003%
    assert gate_of(3, 301)["verdict"] == "PASS"  # 3/301 = 0.997%


def test_length_reply_with_tool_call_does_not_count():
    eps = [episode(capped(tool_calls=[{"id": "t", "type": "function", "function": {"name": "run_python"}}]))]
    assert ch.capped_gate(eps)["capped_replies"] == 0


def test_length_reply_with_content_does_not_count():
    eps = [episode(capped(content="partial answer"))]
    assert ch.capped_gate(eps)["capped_replies"] == 0


def test_stop_reply_empty_does_not_count():
    eps = [episode({"role": "assistant", "content": "", "finish_reason": "stop", "tool_calls": None})]
    assert ch.capped_gate(eps)["capped_replies"] == 0


def test_episode_share_counts_episodes_not_replies():
    eps = [episode(capped(), capped(), capped()), episode(capped()), episode()]
    g = ch.capped_gate(eps)
    assert (g["capped_replies"], g["capped_episodes"], g["episodes"]) == (4, 2, 3)
    assert g["episode_share_pct"] == pytest.approx(66.67)
    assert g["reply_rate_pct"] == pytest.approx(133.33)


def test_gate_cell_text():
    assert ch.gate_cell(gate_of(3, 200)).startswith("REJECTED: 3/200 replies (1.5%)")


def test_gate_column_in_headline_for_every_scored_model(tmp_path):
    items = [{"id": f"i{k}", "template": "t", "stratum": "s"} for k in range(2)]
    items_path = tmp_path / "items.jsonl"
    items_path.write_text("\n".join(json.dumps(r) for r in items) + "\n")

    def row(i, capped_here):
        msgs = [{"role": "user", "content": "q"}]
        if capped_here:
            msgs.append(capped())
        else:
            msgs.append({"role": "assistant", "content": "42", "finish_reason": "stop", "tool_calls": None})
        return {"id": i, "seed": 0, "template": "t", "objective": 1.0 if not capped_here else 0.0, "format_ok": not capped_here,
                "n_tool_calls": 0, "n_errors": 0, "completion_tokens": 1, "reasoning_tokens": 0, "messages": msgs,
                "stratum": "s"}

    run = tmp_path / "run.jsonl"
    run.write_text("\n".join(json.dumps(row(i, i == "i0")) for i in ("i0", "i1")) + "\n")
    rep = ch.report(items_path, {"m": run}, None)
    assert rep["models"]["m"]["capped_gate"]["verdict"] == "REJECTED"  # 1 of 2 episodes
    md = ch.to_markdown(rep)
    headline = [l for l in md.splitlines() if l.startswith("| m | ") and "replies" in l]
    assert len(headline) == 1 and "REJECTED: 1/2 replies (50.0%)" in headline[0]
    assert "capped-reply gate" in md
