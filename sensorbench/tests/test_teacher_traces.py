"""teacher_traces tests: scripted fake client, no network."""
import json
from types import SimpleNamespace as NS

import pytest

from sensorbench.scripts import teacher_traces as tt
from sensorbench.sandbox import SubprocessBackend
from pathlib import Path

FIX = Path(__file__).parent / "fixtures" / "env"
CODE = "import pandas as pd\nprint(int((pd.read_csv('readings.csv').temp_c > 20).sum()))"


def _resp(content="", calls=None):
    tcs = [NS(id=f"c{i}", function=NS(name="run_python", arguments=json.dumps({"code": c}))) for i, c in enumerate(calls or [])]
    return NS(choices=[NS(message=NS(content=content, tool_calls=tcs or None))],
              usage=NS(prompt_tokens=100, completion_tokens=10))


class Fake:
    def __init__(self, script):
        self.script, self.n = script, 0
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        out = self.script[min(self.n, len(self.script) - 1)]
        self.n += 1
        if isinstance(out, Exception):
            raise out
        return out


def _args(**over):
    ns = dict(model="fake", temperature=0.6, top_p=0.95, max_tokens=100, retries=1, pace=0, request_timeout=5,
              max_turns=4, data_root=str(FIX))
    ns.update(over)
    return NS(**ns)


def _items():
    rows = [json.loads(l) for l in (FIX / "items.jsonl").read_text().splitlines()] if (FIX / "items.jsonl").exists() else []
    return rows


def test_budget_hard_cap():
    b = tt.Budget(2)
    b.take(); b.take()
    with pytest.raises(tt.BudgetExhausted):
        b.take()


def test_policy_retries_count_and_budget():
    b = tt.Budget(2)
    client = Fake([RuntimeError("boom"), RuntimeError("boom")])
    pol = tt.make_policy(client, _args(retries=5), b, 0, {"prompt": 0, "completion": 0})
    import time
    orig, time.sleep = time.sleep, lambda s: None
    try:
        with pytest.raises(tt.BudgetExhausted):
            pol([], [])
    finally:
        time.sleep = orig
    assert client.n == 2


def test_policy_usage_and_dict():
    b = tt.Budget(5)
    u = {"prompt": 0, "completion": 0}
    out = tt.make_policy(Fake([_resp("hi", [CODE])]), _args(), b, 0, u)([], [])
    assert out["tool_calls"][0]["function"]["name"] == "run_python"
    assert (u["prompt"], u["completion"], b.requests) == (100, 10, 1)


def test_summarize_and_cost():
    att = [{"template": "a", "accepted": True, "prompt_tokens": 1_000_000, "completion_tokens": 0, "status": "accepted"},
           {"template": "a", "accepted": False, "prompt_tokens": 0, "completion_tokens": 1_000_000, "status": "wrong"},
           {"template": "b", "accepted": False, "prompt_tokens": 0, "completion_tokens": 0, "status": "wrong"}]
    s = tt.summarize(att, "m", (0.3, 1.2))
    assert s["accepted"] == 1 and s["attempted"] == 3
    assert s["per_template"]["a"]["accept_rate"] == 0.5
    assert s["est_cost_usd"] == pytest.approx(1.5)


def test_sft_row_format():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    row = tt.sft_row({"id": "x", "template": "t", "family": "f", "tier": "easy"}, msgs, "m")
    assert row["prompt"] == msgs and row["tools"][0]["function"]["name"] == "run_python"
    assert row["generated_with"] == "m"
