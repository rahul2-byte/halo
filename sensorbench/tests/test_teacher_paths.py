"""Multi-path teacher traces: hint stays out of the saved transcript, distinctness rule, failover, USD cap, v3 selection."""
import json
from types import SimpleNamespace as NS

import pytest

from sensorbench.sandbox import SubprocessBackend
from sensorbench.scripts import select_items as si
from sensorbench.scripts import teacher_traces as tt
from sensorbench.tests.test_data_tools import CODE, FINAL, Fake, _item, _resp, _targs


def test_hint_only_in_teacher_call_not_in_saved_trace():
    client = Fake([_resp(calls=[CODE]), _resp(FINAL)])
    item = _item()
    rec = tt.run_item(item, client, _targs(), tt.Budget(10), SubprocessBackend(), 0, hint="\n\nUSE A DIFFERENT APPROACH", path_index=2)
    assert rec["accepted"] and rec["path_index"] == 2
    assert "USE A DIFFERENT APPROACH" in client.calls[0]["messages"][1]["content"]
    assert rec["messages"][1]["content"] == item["prompt"]
    assert "DIFFERENT APPROACH" not in json.dumps(rec["messages"])


def test_fingerprint_rule():
    a = tt.code_fingerprint("import pandas as pd\ndf=pd.read_csv('x')\nprint(df.groupby('a').resample('1h').mean())")
    b = tt.code_fingerprint("import numpy as np\nx=np.interp(t, xs, ys)\nprint(np.trapz(y, x))")
    c = tt.code_fingerprint("df.groupby('a').resample('1h').mean().round(2)")
    assert "read_csv" not in a and "print" not in a
    assert tt.fingerprints_differ(a, b)
    assert not tt.fingerprints_differ(a, c)  # same main API calls, cosmetic difference only
    assert not tt.fingerprints_differ(a, a)


def test_router_failover_after_repeated_5xx():
    class E(Exception):
        status_code = 503
    class Boom:
        def __init__(self):
            self.chat = NS(completions=NS(create=self.create))

        def create(self, **kw):
            raise E("x")
    prim, fb = Boom(), Fake([_resp("ok")])
    router = tt.Router((prim, "nebius", "m1"), (fb, "baseten", "m2"), switch_after=2)
    args = _targs(retries=4)
    import time
    orig, time.sleep = time.sleep, lambda s: None
    try:
        out = tt.make_policy(prim, args, tt.Budget(10), 0, {"prompt": 0, "completion": 0}, router)([], None)
    finally:
        time.sleep = orig
    assert out["content"] == "ok" and router.active()[1] == "baseten"
    assert fb.calls[0]["model"] == "m2"


def test_max_usd_hard_stop():
    b = tt.Budget(100, max_usd=0.00001)
    pol = tt.make_policy(Fake([_resp("hi")]), _targs(provider="nebius", model="deepseek-ai/DeepSeek-V4.1-Flash-1017"), b, 0,
                         {"prompt": 0, "completion": 0})
    pol([], None)
    assert b.usd > 0
    with pytest.raises(tt.BudgetExhausted):
        pol([], None)


def test_select_v3_quotas():
    rows = [{"id": f"{t}-{i}", "template": t} for t in ("new1", "old_weak", "old_ok", "held") for i in range(100)]
    per = {"old_weak": {"accuracy": 0.5, "n": 4}, "old_ok": {"accuracy": 0.9, "n": 4}}
    out = si.select_v3(rows, {"new1-0"}, per, {"old_weak", "old_ok"}, {"new1", "old_weak", "old_ok"}, {"held"})
    from collections import Counter
    c = Counter(r["template"] for r in out)
    assert c == {"new1": 50, "old_weak": 25} and all(r["id"] != "new1-0" for r in out)
