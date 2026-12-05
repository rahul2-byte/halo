"""selfteach_collect: pass rates, grounded shortest-correct SFT rows, RL pilot set. Fake shard sets + the real
round-1 selfdistill trajectories (pass rates must reproduce data/sensorbench_v2/selfdistill/pass_rates.jsonl)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sensorbench import prompts  # noqa: E402
from sensorbench.env import calls_left, reminder_line, tool_schema  # noqa: E402
from sensorbench.scripts import selfteach_collect as sc  # noqa: E402
from sensorbench.scripts.build_sft_mix import check_t12all  # noqa: E402

SYS = prompts.PROMPT_VARIANTS["efficient_libs"]
T16_COND = {"model": "final075", "split": "train", "max_turns": 16, "stateful_sandbox": True, "sci_libs": True,
            "prompt_variant": "efficient_libs", "turn_reminder": True, "final_answer_on_limit": True}
ROOT = Path(__file__).resolve().parents[2]
OLD_RAW = ROOT / "data/sensorbench_v2/selfdistill/raw/eval"
OLD_RATES = ROOT / "data/sensorbench_v2/selfdistill/pass_rates.jsonl"
OLD_ITEMS = ROOT / "data/sensorbench_v2/selfdistill_set.jsonl"


def tc(i):
    return {"id": f"c{i}", "type": "function", "function": {"name": "run_python", "arguments": "{}"}}


def episode(id, seed, value, tool_out, *, objective=1.0, forced=False, n_calls=1, tokens=100):
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": f"q {id}"}]
    for i in range(n_calls):
        msgs.append({"role": "assistant", "content": f"step{i}", "tool_calls": [tc(i)]})
        n_left = calls_left(i + 1, 16, True)
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "name": "run_python",
                     "content": f"{tool_out}\n{reminder_line(n_left)}"})
    msgs.append({"role": "assistant", "content": "FINAL_ANSWER: " + json.dumps({"value": value, "unit": None})})
    return {"id": id, "seed": seed, "template": "t.ok", "family": "f", "tier": "easy", "schema_id": "s",
            "objective": objective, "completed": True, "format_ok": True, "n_tool_calls": n_calls,
            "n_errors": 0, "completion_tokens": tokens, "failure": None, "forced_final": forced, "messages": msgs}


def write_run(d, recs, cond):
    d.mkdir(parents=True, exist_ok=True)
    (d / "trajectories.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), newline="\n")
    (d / "result.json").write_text(json.dumps({"conditions": cond, "status": {"ok": True}}), newline="\n")


def item(id):
    return {"id": id, "template": "t.ok", "family": "f", "tier": "easy", "prompt": f"q {id}",
            "answer": {"type": "float", "value": 42.0, "tol": 0.01, "unit": None}, "files": {}}


def fake_round(tmp_path):
    """2 shards x 2 seeds per item: a=4/4 (one forced, one ungrounded, shortest kept), b=2/4, c=0/4, d=all infra."""
    s0, s1 = tmp_path / "shard0" / "final075__t16libs", tmp_path / "shard1" / "final075__t16libs"
    write_run(s0, [
        episode("a", 0, 42.0, "mean = 42.0 (seed0)", n_calls=2, tokens=300),   # kept: fewest calls
        episode("a", 1, 42.0, "mean = 42.0 (seed1)", n_calls=3, tokens=100),
        episode("b", 0, 42.0, "mean = 42.0 (seed0)", n_calls=1, tokens=200),
        episode("b", 1, 42.0, "mean = 42.0 (seed1)", n_calls=1, tokens=50),    # kept: tie, fewer tokens
        episode("c", 0, 1.0, "x = 1.0", objective=0.0),
        episode("c", 1, 1.0, "x = 1.0", objective=0.0),
        {**episode("d", 0, 42.0, "mean = 42.0"), "failure": "api_error"},
    ], T16_COND)
    write_run(s1, [
        episode("a", 2, 42.0, "mean = 42.0 (seed2)", forced=True),
        episode("a", 3, 999.0, "mean = 42.0 (seed3)"),                          # correct but ungrounded
        episode("b", 2, 7.0, "x = 7.0", objective=0.0),
        episode("b", 3, 7.0, "x = 7.0", objective=0.0),
        episode("c", 2, 1.0, "x = 1.0", objective=0.0),
        episode("c", 3, 1.0, "x = 1.0", objective=0.0),
        {**episode("d", 1, 42.0, "mean = 42.0"), "failure": "api_error"},
    ], T16_COND)
    items = [item(i) for i in "abcd"]
    (tmp_path / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items), newline="\n")
    return [tmp_path / "shard0", tmp_path / "shard1"], tmp_path / "items.jsonl", tmp_path / "out"


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def test_collect_fake_round(tmp_path):
    trajs, items_path, out = fake_round(tmp_path)
    stats = sc.main(["--traj", *[str(t) for t in trajs], "--items", str(items_path), "--out", str(out)])
    rates = {r["id"]: r for r in read_jsonl(out / "pass_rates.jsonl")}
    assert (rates["a"]["n_attempts"], rates["a"]["n_correct"]) == (4, 4)
    assert (rates["b"]["n_attempts"], rates["b"]["n_correct"]) == (4, 2)
    assert (rates["c"]["n_attempts"], rates["c"]["n_correct"]) == (4, 0)
    assert "d" not in rates and stats["infra_failures"] == 2
    assert stats["dropped_forced"] == 1 and stats["dropped_ungrounded"] == 1
    rows = {r["id"]: r for r in read_jsonl(out / "sft_selfteach2.jsonl")}
    assert set(rows) == {"a", "b"} and stats["sft_rows"] == 2
    # shortest (then fewest tokens) grounded non-forced trace kept
    a_prompt = json.dumps(rows["a"]["prompt"])
    assert "seed0" in a_prompt and rows["a"]["prompt"][2]["tool_calls"]
    assert sum(len(m.get("tool_calls") or []) for m in rows["a"]["prompt"]) == 2
    assert "seed1" in json.dumps(rows["b"]["prompt"])
    # same format as sft_selfdistill.jsonl, already in t16libs form
    for r in rows.values():
        assert list(r.keys()) == ["prompt", "tools", "id", "template", "family", "tier", "generated_with"]
        assert r["tools"] == tool_schema(True, True) and r["generated_with"] == "final075"
        assert check_t12all(r, max_turns=16, variant="efficient_libs", sci_libs=True) == []
    # RL pilot set: pass rate 1..3 of 4 only
    rl = read_jsonl(out / "rl_items.jsonl")
    assert [r["id"] for r in rl] == ["b"] and rl[0]["n_attempts"] == 4 and rl[0]["n_correct"] == 2
    assert rl[0]["prompt"] == "q b"  # full item row plus the pass fields
    assert stats["rl_items"] == 1 and stats["pass_full"] == 1 and stats["pass0"] == 1


def test_conditions_refused_unless_smoke_flags(tmp_path):
    s = tmp_path / "s"
    write_run(s, [episode("a", 0, 42.0, "mean = 42.0")], {**T16_COND, "max_turns": 12})
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(item("a")) + "\n")
    with pytest.raises(SystemExit):
        sc.collect(sc.find_runs(s), read_jsonl(items))
    rows, rates, rl, stats = sc.collect(sc.find_runs(s), read_jsonl(items), allow_non_t16libs=True)
    assert stats["sft_rows"] == 1
    write_run(s, [episode("a", 0, 42.0, "mean = 42.0")], {**T16_COND, "split": "eval"})
    with pytest.raises(SystemExit):
        sc.collect(sc.find_runs(s), read_jsonl(items), allow_non_t16libs=True)
    sc.collect(sc.find_runs(s), read_jsonl(items), allow_non_t16libs=True, allow_non_train=True)


@pytest.mark.skipif(not (OLD_RAW.exists() and OLD_RATES.exists() and OLD_ITEMS.exists()),
                    reason="round-1 selfdistill raw trajectories not present")
def test_pass_rates_reproduce_round1(tmp_path):
    runs = sc.find_runs(OLD_RAW)
    assert runs, "no round-1 runs found"
    rows, rates, rl, stats = sc.collect(runs, read_jsonl(OLD_ITEMS), allow_non_t16libs=True)
    old = {r["id"]: (r["n_attempts"], r["n_correct"]) for r in read_jsonl(OLD_RATES)}
    new = {r["id"]: (r["n_attempts"], r["n_correct"]) for r in rates}
    assert new == old  # 1500 items x 2 seeds, identical pass rates
    assert stats["items"] == 1500 and stats.get("infra_failures", 0) == 0
