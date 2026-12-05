"""SensorBench-Hard pipeline with a fake model client: gold = executed code, checker agreement, margin and lint drops,
item format, budget caps. No network, no paid calls."""
import json

import pytest

from sensorbench.generator.real import sources as S

pytestmark = pytest.mark.skipif(not (S.RAW / "bdg2_electricity.csv").exists(),
                                reason="run sensorbench.scripts.fetch_real first")

from sensorbench.generator.hard import assemble as A  # noqa: E402
from sensorbench.generator.hard import bundles as B  # noqa: E402
from sensorbench.generator.hard import execute as X  # noqa: E402
from sensorbench.generator.hard import llm_pipeline as P  # noqa: E402
from sensorbench.generator.hard.kinds import KINDS  # noqa: E402
from sensorbench.generator.llm_variants import common as C  # noqa: E402

BACKEND = "subprocess"   # unconfined dev backend keeps the tests fast; the builder uses "auto"

COUNT_SOL = '''
import pandas as pd
def solve(prev):
    df = pd.read_csv("air_quality.csv", keep_default_na=False, na_values=[])
    v = pd.to_numeric(df["PM2.5"], errors="coerce")
    v = v[v != -999].dropna()
    return {"value": int(len(v)), "candidates": None}
'''

STATION_SOL = '''
import pandas as pd
def solve(prev):
    df = pd.read_csv("air_quality.csv", keep_default_na=False, na_values=[])
    df["v"] = pd.to_numeric(df["PM2.5"], errors="coerce")
    m = df.dropna(subset=["v"]).groupby("station")["v"].mean().sort_values(ascending=False)
    top, second = str(m.index[0]), str(m.index[1])
    return {"value": top, "candidates": [[top, 2.0], [second, 1.0]]}
'''

FOLLOW_SOL = '''
import pandas as pd
def solve(prev):
    df = pd.read_csv("air_quality.csv", keep_default_na=False, na_values=[])
    df = df[df["station"] == prev[0]]
    v = pd.to_numeric(df["PM2.5"], errors="coerce").dropna()
    return {"value": round(float(v.mean()), 3), "candidates": None}
'''


class FakeCaller:
    def __init__(self, text, calls=None):
        self.text, self.calls = text, calls if calls is not None else []

    def chat(self, messages, max_tokens):
        self.calls.append(messages)
        return self.text, None


def _session_json(turns):
    return json.dumps({"title": "t", "turns": turns})


def _turn(q, sol, atype="int", unit=None, rules="Missing values are excluded. Round to 3 decimals."):
    return {"question": q, "edge_rules": rules, "answer_type": atype, "unit": unit, "solution": sol}


def _bundle():
    b = B.build_bundle(5_000_002, "beijing", "eval", 2)
    assert b is not None
    return b


def _kind():
    return KINDS["HK-04"]


def _two_turn(gen_station=STATION_SOL, gen_follow=FOLLOW_SOL):
    return [_turn("Which station has the highest mean PM2.5 over its non-missing rows?", gen_station, "str"),
            _turn("For that station, what is its mean PM2.5 over its non-missing rows, rounded to 3 decimals?",
                  gen_follow, "float", "ug/m3", "Missing values are excluded. Round to 3 decimals.")]


def test_gold_is_executed_and_chained_through_prev():
    b = _bundle()
    turns = P.validate_session({"turns": _two_turn()}, 2, 3)
    golds = P.execute_gold(b, turns, BACKEND)
    assert golds[0].type == "str" and golds[0].margin == pytest.approx(0.5)
    assert golds[1].type == "float" and golds[1].value == round(golds[1].value, 3)
    # turn 2 really used turn 1's answer: recompute the chained mean with pandas
    import io
    import pandas as pd
    df = pd.read_csv(io.StringIO(b.files["air_quality.csv"]), keep_default_na=False, na_values=[])
    df["v"] = pd.to_numeric(df["PM2.5"], errors="coerce")
    mine = df[df["station"] == golds[0].value]["v"].dropna()
    assert golds[1].value == round(float(mine.mean()), 3)


def test_kept_session_when_checker_agrees_everywhere():
    b = _bundle()
    gen = FakeCaller(_session_json(_two_turn()))
    chk = FakeCaller("```python\n# TURN 1\n" + STATION_SOL.strip() + "\n```\n```python\n# TURN 2\n"
                     + FOLLOW_SOL.strip() + "\n```")
    rec = P.process_session(b, _kind(), 2, gen, chk, BACKEND)
    assert rec["status"] == "kept", rec
    assert rec["turn_agreement"] == [True, True]
    assert [t["gold"]["type"] for t in rec["session_turns"]] == ["str", "float"]


def test_disagreeing_checker_drops_session_and_counts_turn():
    b = _bundle()
    gen = FakeCaller(_session_json(_two_turn()))
    wrong_station = STATION_SOL.replace("top, second = str(m.index[0]), str(m.index[1])",
                                        "top, second = str(m.index[1]), str(m.index[0])")
    chk = FakeCaller("```python\n# TURN 1\n" + wrong_station.strip() + "\n```\n```python\n# TURN 2\n"
                     + FOLLOW_SOL.strip() + "\n```")
    rec = P.process_session(b, _kind(), 2, gen, chk, BACKEND)
    assert rec["status"] == "dropped"
    assert rec["reason"] == "disagree_t1"
    assert rec["turn_agreement"] == [False, True]


def test_margin_rule_drops_near_tie():
    cands = [["a", 1.000], ["b", 0.995]]
    assert X.top2_margin(cands) == pytest.approx(0.005)
    with pytest.raises(X.ExecError):
        X.top2_margin([["a", "x"]])
    raw = {"value": "a", "candidates": cands}
    g = X.normalize(raw, "str", None)
    assert g.margin < X.MARGIN_MIN


def test_gradable_types_only():
    with pytest.raises(X.ExecError):
        X.normalize({"value": 2.5}, "int", None)
    with pytest.raises(X.ExecError):
        X.normalize({"value": []}, "list[str]", None)
    with pytest.raises(X.ExecError):
        X.normalize({"value": float("nan")}, "float", None)
    assert X.normalize({"value": 1.23456}, "float", "kWh").value == 1.235


def test_hedge_and_rounding_lint_drop():
    with pytest.raises(P.DropSession) as e:
        P.validate_session({"turns": [_turn("Roughly how many readings?", COUNT_SOL), _turn("x", COUNT_SOL)]}, 2, 3)
    assert e.value.reason == "lint_hedge"
    with pytest.raises(P.DropSession) as e:
        P.validate_session({"turns": [_turn("Mean PM2.5?", FOLLOW_SOL, "float", None, "Missing values excluded."),
                                      _turn("y", COUNT_SOL)]}, 2, 3)
    assert e.value.reason == "lint_rounding"


def test_check_blocks_parse_by_turn_label():
    text = "```python\n# TURN 2\nx=2\n```\n```python\n# TURN 1\nx=1\n```"
    blocks = P.parse_check_blocks(text, 2)
    assert "x=1" in blocks[0] and "x=2" in blocks[1]
    with pytest.raises(P.DropSession):
        P.parse_check_blocks("```python\n# TURN 1\n```", 2)


def test_item_format_is_json_and_mirrors_turn_one():
    b = _bundle()
    rec = {"session_turns": [
        {"question": "How many readings?", "solution": COUNT_SOL, "gold": {"value": 5, "type": "int", "unit": None,
                                                                          "tol": 0}, "margin": None},
        {"question": "For that station?", "solution": FOLLOW_SOL, "gold": {"value": 1.5, "type": "float",
                                                                          "unit": None, "tol": 1e-3}, "margin": 0.2},
    ], "kind": "HK-04", "difficulty": 2, "seed": 5_000_002, "bundle_id": b.bundle_id, "turn_agreement": [True, True],
        "solutions_check": [COUNT_SOL, FOLLOW_SOL], "gen_model": "g", "check_model": "c"}
    item, side = A.make_item(rec, b, "eval")
    json.dumps(item)
    assert item["prompt"] == item["turns"][0]["question"]
    assert item["answer"] == item["turns"][0]["gold"]
    assert item["turns"][0]["question"].startswith(A.DATASET_FILE_NOTE)
    assert item["kind"] == "HK-04" and item["tier"] == "medium" and item["source_dataset"] == "beijing"
    assert set(item["answer"]) == {"value", "type", "unit", "tol"}
    assert set(item["files"]) == set(b.files)
    assert "solutions_gen" in side and len(side["solutions_gen"]) == 2


def test_budget_refuses_past_cap_and_prices_with_llm_models():
    budget = P.HardBudget("baseten", max_usd=0.0001)

    class U:
        prompt_tokens, completion_tokens = 10_000, 10_000
        prompt_tokens_details = None
        completion_tokens_details = None

    usd = budget.add_usage("deepseek-ai/DeepSeek-V4-Pro-0813", U())
    assert usd == pytest.approx((10_000 * 1.32 + 10_000 * 3.96) / 1e6)
    with pytest.raises(C.BudgetExhausted):
        budget.take()
        budget.take()
