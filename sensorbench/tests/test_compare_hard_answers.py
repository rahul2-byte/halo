"""Answer metrics in compare_hard: accuracy = recall = correct/all, precision = correct/answered, coverage =
answered/all, cut-off = episodes with a reply cut at max_tokens / all; and the paired pooled-ratio bootstrap."""
import json
import random

import pytest

from sensorbench.eval import compare_hard as ch


def ep(i, correct, answered, cut=False, seed=0):
    last = {"role": "assistant", "content": "", "finish_reason": "length" if cut else "stop"}
    return {"id": i, "seed": seed, "objective": 1.0 if correct else 0.0, "format_ok": answered,
            "messages": [{"role": "user", "content": "q"}, last]}


def test_definitions_on_a_known_mix():
    # 10 episodes: 6 correct, 2 wrong answers, 2 unanswered (one of them cut at max_tokens)
    eps = ([ep(f"c{k}", True, True) for k in range(6)] + [ep(f"w{k}", False, True) for k in range(2)]
           + [ep("u0", False, False, cut=True), ep("u1", False, False)])
    m = ch.answer_metrics(eps)
    assert (m["correct"], m["answered"], m["cut_off"]) == (6, 8, 1)
    assert m["accuracy"] == m["recall"] == 60.0
    assert m["precision"] == 75.0
    assert m["coverage"] == 80.0
    assert m["cutoff_pct"] == 10.0


def test_precision_is_none_when_nothing_answered():
    assert ch.answer_metrics([ep("a", False, False)])["precision"] is None


def test_abstaining_raises_precision_not_recall():
    """A model that answers only what it gets right has precision 100 but the same recall: the two must differ."""
    guess = [ep("a", True, True), ep("b", False, True)]
    abstain = [ep("a", True, True), ep("b", False, False)]
    g, s = ch.answer_metrics(guess), ch.answer_metrics(abstain)
    assert g["recall"] == s["recall"] == 50.0
    assert (g["precision"], s["precision"]) == (50.0, 100.0)
    assert (g["coverage"], s["coverage"]) == (100.0, 50.0)


def test_cut_off_counts_any_length_reply():
    e = ep("a", True, True)
    e["messages"].insert(1, {"role": "assistant", "content": "x", "finish_reason": "length", "tool_calls": [{}]})
    assert ch.cut_off(e) and not ch.cut_off(ep("b", True, True))


def test_ratio_diff_point_and_ci():
    ids = [f"i{k}" for k in range(40)]
    a = ch.item_counts([ep(i, k < 30, k < 36) for k, i in enumerate(ids)])   # precision 30/36
    b = ch.item_counts([ep(i, k < 30, True) for k, i in enumerate(ids)])      # precision 30/40
    r = ch.ratio_diff(a, b, ids, "correct", "answered", random.Random(0), n_boot=2000)
    assert (r["a"], r["b"]) == (pytest.approx(83.33, abs=0.01), 75.0)
    assert r["diff_pts"] == pytest.approx(8.33, abs=0.01)
    lo, hi = r["ci95_pts"]
    assert 0 <= lo <= r["diff_pts"] <= hi   # B never beats A on any item, so no draw goes negative
    same = ch.ratio_diff(a, a, ids, "correct", "answered", random.Random(0), n_boot=200)
    assert same["diff_pts"] == 0.0 and same["ci95_pts"] == [0.0, 0.0]


def test_report_adds_ratios_and_keeps_accuracy_ci(tmp_path):
    items = tmp_path / "items.jsonl"
    rows = [{"id": f"i{k}", "template": "t", "stratum": "s" if k % 2 else "r"} for k in range(20)]
    items.write_text("\n".join(json.dumps(r) for r in rows))
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("\n".join(json.dumps(ep(r["id"], k < 15, k < 18, cut=k == 19)) for k, r in enumerate(rows)))
    b.write_text("\n".join(json.dumps(ep(r["id"], k < 12, True)) for k, r in enumerate(rows)))
    rep = ch.report(items, {"a": a, "b": b}, "b")
    assert rep["models"]["a"]["overall"]["answers"]["precision"] == pytest.approx(100 * 15 / 18, abs=0.01)
    assert rep["models"]["a"]["per_stratum"]["s"]["answers"]["n"] == 10
    pa = rep["paired_vs_b"]["a"]["all"]
    assert pa["diff_pts"] == 15.0
    assert set(pa["ratios"]) == {"precision", "coverage", "cutoff"}
    assert pa["ratios"]["coverage"]["diff_pts"] == -10.0 and pa["ratios"]["cutoff"]["diff_pts"] == 5.0
    md = ch.to_markdown(rep)
    assert "## Answer metrics" in md and "all: precision" in md
