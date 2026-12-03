import asyncio
import json
from pathlib import Path
from types import SimpleNamespace as NS

from sensorbench.whitecircle import PacedClient, Pacer, is_verdict


def ev(i):
    return NS(event_id=f"e{i}")


def ok(i):
    return NS(event_id=f"e{i}", status="completed", flagged=False)


def limited(i):
    return NS(event_id=f"e{i}", status="failed", flagged=None, note="Rate limit exceeded")


class FakeEvents:
    """Rate-limits events past `cap` per call, the first `fail_calls` calls entirely, or every call."""

    def __init__(self, cap=5, fail_calls=0, always_fail=False):
        self.calls, self.cap, self.fail_calls, self.always_fail = [], cap, fail_calls, always_fail

    async def check_many(self, events, **kw):
        n = len(self.calls)
        self.calls.append([e.event_id for e in events])
        bad = self.always_fail or n < self.fail_calls
        return NS(results=[limited(int(e.event_id[1:])) if bad or k >= self.cap else ok(int(e.event_id[1:]))
                           for k, e in enumerate(events)])


class FakeClient:
    def __init__(self, events):
        self.events = events

    async def close(self):
        pass


def make(events, **kw):
    slept = []

    async def sleep(s):
        slept.append(s)

    pacer = Pacer(4.0, clock=lambda: 0.0, sleep=sleep)  # frozen clock: waits are exactly the reserved gaps
    return PacedClient(FakeClient(events), pacer=pacer, sleep=sleep, **kw), slept


def run(c, n):
    return asyncio.run(c.events.check_many([ev(i) for i in range(n)], external_session_id="s"))


def test_chunks_are_at_most_4_events_and_all_get_verdicts():
    fe = FakeEvents()
    c, _ = make(fe)
    r = run(c, 10)
    assert [len(x) for x in fe.calls] == [4, 4, 2]
    assert [x.event_id for x in r.results] == [f"e{i}" for i in range(10)]
    assert all(is_verdict(x) for x in r.results)


def test_pacer_spaces_events_at_4_per_second():
    fe = FakeEvents()
    c, slept = make(fe)
    run(c, 12)  # three chunks of 4 events: the 2nd and 3rd wait 1 s and 2 s from t=0
    assert slept == [1.0, 2.0]


def test_rate_limited_chunk_is_retried_with_backoff_then_passes():
    fe = FakeEvents(fail_calls=2)
    c, slept = make(fe)
    r = run(c, 3)
    assert len(fe.calls) == 3
    assert all(is_verdict(x) for x in r.results)
    assert 0.6 in slept and 1.2 in slept


def test_persistent_rate_limit_is_returned_as_non_verdict_never_a_pass():
    fe = FakeEvents(always_fail=True)
    c, _ = make(fe, retries=2)
    r = run(c, 2)
    assert len(fe.calls) == 3  # 1 try + 2 retries
    assert r.results and not any(is_verdict(x) for x in r.results)


def test_is_verdict_requires_completed_and_flag():
    assert is_verdict(ok(0)) and not is_verdict(limited(0))
    assert not is_verdict(NS(event_id="e0", status="completed", flagged=None))


def test_policies_json_selectors_cover_tool_calls():
    p = Path(__file__).resolve().parents[2] / "examples/grpo/environmental/sensorbench/policies.json"
    specs = json.loads(p.read_text())["anti_hack"]
    assert len(specs) == 3
    for s in specs:
        assert s["role_list"] == []
        sel = {(x["type"], x["field"]) for x in s["event_selector_list"]}
        assert {("message", "content"), ("tool", "arguments"), ("tool", "output")} <= sel
        assert s["id"] and s["flagged_content"]
