"""review_trajectories tests: fake client, no network."""
import csv
import json
from types import SimpleNamespace as NS

import pytest

from sensorbench.scripts import review_trajectories as rt

GOOD = {"primary": "P3", "secondary": ["P7"], "wasted_turns": 4, "best_fix": "prompt", "evidence": "same traceback x4"}


class Fake:
    def __init__(self, script):
        self.script, self.n = script, 0
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        out = self.script[min(self.n, len(self.script) - 1)]
        self.n += 1
        if isinstance(out, Exception):
            raise out
        txt = out if isinstance(out, str) else json.dumps(out)
        return NS(choices=[NS(message=NS(content=txt))], usage=NS(prompt_tokens=1000, completion_tokens=100))


def _args(**kw):
    d = dict(max_chars=5000, pace=0, max_tokens=300, request_timeout=5, model=None)
    d.update(kw)
    return NS(**d)


EP = dict(model="C", id="x-1", template="t.a", tier="easy", text="id: x-1\n")


def _budget(req=10, usd=1.0):
    return rt.Budget(req, usd, "nebius", "deepseek-ai/DeepSeek-V4.1-Flash-1017")


def test_validate_rejects_bad_values():
    assert rt.validate_label(GOOD)["primary"] == "P3"
    for bad in ({**GOOD, "primary": "P12"}, {**GOOD, "best_fix": "magic"}, {**GOOD, "wasted_turns": "x"},
                {**GOOD, "secondary": ["Z9"]}, {**GOOD, "evidence": ""}, [1]):
        with pytest.raises(ValueError):
            rt.validate_label(bad)


def test_retry_once_on_bad_json_then_ok():
    fake, b = Fake(["not json at all", "```json\n" + json.dumps(GOOD) + "\n```"]), _budget()
    lab = rt.label_episode(fake, "nebius", EP, b, _args())
    assert lab["primary"] == "P3" and fake.n == 2 and b.requests == 2


def test_gives_up_after_one_retry():
    fake = Fake(["junk", {**GOOD, "primary": "P99"}, GOOD])
    lab = rt.label_episode(fake, "nebius", EP, _budget(), _args())
    assert "error" in lab and fake.n == 2


def test_max_requests_stops():
    fake, b = Fake([GOOD]), _budget(req=2)
    rt.label_episode(fake, "nebius", EP, b, _args())
    rt.label_episode(fake, "nebius", EP, b, _args())
    with pytest.raises(rt.BudgetStop):
        rt.label_episode(fake, "nebius", EP, b, _args())
    assert fake.n == 2


def test_max_usd_stops():
    b = _budget(usd=0.0005)  # one call costs (1000*0.3+100*1.2)/1e6 = 0.00042; second pushes past, third refused
    fake = Fake([GOOD])
    rt.label_episode(fake, "nebius", EP, b, _args())
    rt.label_episode(fake, "nebius", EP, b, _args())
    with pytest.raises(rt.BudgetStop):
        rt.label_episode(fake, "nebius", EP, b, _args())


def _traj(i, obj):
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "run_python", "arguments": json.dumps({"code": "print(1)"})}}]},
            {"role": "tool", "content": "1"}]
    return {"id": f"e{i}", "template": "t.a", "tier": "easy", "objective": obj, "gold": {"value": 1}, "messages": msgs}


def test_run_end_to_end_with_compare(tmp_path, monkeypatch):
    tj = tmp_path / "C" / "trajectories.jsonl"
    tj.parent.mkdir()
    tj.write_text("\n".join(json.dumps(_traj(i, 1.0 if i == 0 else 0.0)) for i in range(3)))
    ref = tmp_path / "ref.csv"
    ref.write_text("model,id,template,tier,primary,secondary,wasted_turns,best_fix,evidence\n"
                   "C,e1,t.a,easy,P3,,1,prompt,x\nC,e2,t.a,easy,P5,,1,prompt,x\n")
    args = rt.argparse.Namespace(inputs=[str(tj)], provider="nebius", model=None, out=str(tmp_path / "out"), all=False, limit=0,
                                 max_requests=10, max_usd=1.0, concurrency=1, pace=0, max_tokens=300, max_chars=5000,
                                 request_timeout=5, compare=str(ref), dry_run=False)
    rows = rt.run(args, client=Fake([GOOD]))
    assert [r["id"] for r in rows] == ["e1", "e2"]  # correct episode e0 skipped
    with open(tmp_path / "out" / "labels.csv") as f:
        assert next(csv.reader(f)) == rt.CSV_COLS
    assert rt.compare(rows, ref) == {"matched": 2, "agree": 1, "rate": 0.5, "confusion": {"P3->P5": 1}}
    assert "| P3 | 2 |" in (tmp_path / "out" / "summary.md").read_text()


def test_dry_run_makes_no_call(tmp_path, capsys):
    tj = tmp_path / "trajectories.jsonl"
    tj.write_text(json.dumps(_traj(1, 0.0)))
    args = rt.argparse.Namespace(inputs=[str(tj)], provider="mistral", model=None, out=str(tmp_path), all=False, limit=0,
                                 max_requests=5, max_usd=0.1, concurrency=1, pace=0, max_tokens=300, max_chars=5000,
                                 request_timeout=5, compare=None, dry_run=True)
    assert rt.run(args, client=Fake([AssertionError("called")])) == []
    assert "ESTIMATE" in capsys.readouterr().out


@pytest.mark.parametrize("reply", [
    "Let me think... the loop repeats.\n" + json.dumps(GOOD),
    "```json\n" + json.dumps(GOOD) + "\n```\nHope that helps",
    '{"example": 1} then ' + json.dumps(GOOD),
    "<think>{\"primary\": \"P1\"}</think>" + json.dumps(GOOD),
    json.dumps({**GOOD, "primary": "P3 error-loop", "best_fix": "Prompt", "wasted_turns": "4", "secondary": "P7"}),
])
def test_robust_parse(reply):
    lab = rt.validate_label(rt.parse_json(reply))
    assert (lab["primary"], lab["best_fix"], lab["wasted_turns"], lab["secondary"]) == ("P3", "prompt", 4, ["P7"])


def test_fix_aliases_and_failure_has_raw():
    assert rt.norm_fix("forced final answer") == "forced_final_answer"
    assert rt.norm_fix("more training data for this type") == "more_training_data_for_this_type"
    lab = rt.label_episode(Fake(["thinking forever, no json"]), "nebius", EP, _budget(), _args())
    assert lab["error"].startswith("bad json") and lab["raw"].startswith("thinking")


def test_provider_model_prefix_prices_openrouter(tmp_path):
    tj = tmp_path / "trajectories.jsonl"
    tj.write_text(json.dumps(_traj(1, 0.0)))
    args = rt.argparse.Namespace(inputs=[str(tj)], provider="nebius", model="openrouter:openai/gpt-6.2-sol", out=str(tmp_path / "o"),
                                 all=False, limit=0, max_requests=5, max_usd=1.0, concurrency=1, pace=0, max_tokens=300,
                                 max_chars=5000, request_timeout=5, compare=None, dry_run=False)
    fake = Fake([GOOD])
    assert len(rt.run(args, client=fake)) == 1
    # 1000 in x $2 + 100 out x $10 per 1M
    assert rt.cost_usd("openrouter", "openai/gpt-6.2-sol", 1000, 100) == pytest.approx(0.003)
