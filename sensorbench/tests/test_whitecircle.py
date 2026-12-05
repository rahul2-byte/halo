import asyncio
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from sensorbench.whitecircle import (
    DEFAULT_EVENTS_PER_S,
    DEFAULT_MAX_EVENTS_PER_REQUEST,
    HARD_MAX_EVENTS_PER_REQUEST,
    MEASURED_EVENTS_PER_S,
    MEASURED_MAX_EVENTS_PER_REQUEST,
    PacedClient,
    Pacer,
    events_per_second,
    is_verdict,
    max_batch_size,
)


@pytest.fixture(autouse=True)
def _clean_wc_env(monkeypatch):
    """The WC_* env overrides must not leak in from the environment the tests run in."""
    for key in ("WC_EVENTS_PER_SECOND", "SENSORBENCH_WC_EVENTS_PER_S", "WC_MAX_BATCH"):
        monkeypatch.delenv(key, raising=False)


def ev(i):
    return NS(event_id=f"e{i}")


def ok(i):
    return NS(event_id=f"e{i}", status="completed", flagged=False)


def limited(i):
    return NS(event_id=f"e{i}", status="failed", flagged=None, note="Rate limit exceeded")


class FakeEvents:
    """Rate-limits events past `cap` per call, the first `fail_calls` calls entirely, or every call."""

    def __init__(self, cap=10, fail_calls=0, always_fail=False):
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


def test_defaults_stay_under_the_measured_limits():
    # measured 2026-12-05 (runs/wc_ratelimit_2.md): 10 events/s project-wide, <=50 events per request
    assert MEASURED_EVENTS_PER_S == 10
    assert MEASURED_MAX_EVENTS_PER_REQUEST == 50
    assert DEFAULT_EVENTS_PER_S == 0.8 * MEASURED_EVENTS_PER_S == 8.0  # headroom under the 10/s limit
    # one request never carries more than one 10/s window, so it is never rate-limited by design
    assert DEFAULT_MAX_EVENTS_PER_REQUEST == min(8, MEASURED_EVENTS_PER_S) == 8
    assert HARD_MAX_EVENTS_PER_REQUEST == 50  # 51 events per request is an HTTP 400


def test_limits_are_configurable_via_env_vars(monkeypatch):
    assert events_per_second() == 8.0 and max_batch_size() == 8
    monkeypatch.setenv("WC_EVENTS_PER_SECOND", "3.5")
    monkeypatch.setenv("WC_MAX_BATCH", "17")
    assert events_per_second() == 3.5 and max_batch_size() == 17
    monkeypatch.setenv("SENSORBENCH_WC_EVENTS_PER_S", "2.5")  # legacy name: WC_EVENTS_PER_SECOND wins
    assert events_per_second() == 3.5
    monkeypatch.delenv("WC_EVENTS_PER_SECOND")
    assert events_per_second() == 2.5  # legacy fallback
    monkeypatch.setenv("WC_EVENTS_PER_SECOND", "not-a-number")  # invalid values fall back ...
    monkeypatch.delenv("SENSORBENCH_WC_EVENTS_PER_S")
    monkeypatch.setenv("WC_MAX_BATCH", "0")
    assert events_per_second() == 8.0 and max_batch_size() == 8  # ... to the safe defaults


def test_chunks_are_at_most_8_events_by_default_and_all_get_verdicts():
    fe = FakeEvents(cap=10_000)  # no per-call cap: only the client chunking shapes the calls
    c, _ = make(fe)
    r = run(c, 45)
    assert [len(x) for x in fe.calls] == [8, 8, 8, 8, 8, 5]  # each request within one 10/s window
    assert [x.event_id for x in r.results] == [f"e{i}" for i in range(45)]
    assert all(is_verdict(x) for x in r.results)


def test_pacer_spaces_events_at_4_per_second():
    fe = FakeEvents(cap=10_000)
    c, slept = make(fe)
    run(c, 17)  # chunks of 8, 8 and 1 events at 4/s: each chunk waits for the previous chunk's slots
    assert slept == [2.0, 4.0]  # 8/4 s after the first chunk, then 8/4 s more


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


def with_rate_limit(fe, limit=10, remaining=9, reset=1):
    """Wrap a FakeEvents so every batch carries a rate_limit like the whitecircle 0.2.0 SDK does."""
    orig = fe.check_many

    async def check_many(events, **kw):
        batch = await orig(events, **kw)
        batch.rate_limit = NS(limit=limit, remaining=remaining, reset=reset, window=1)
        return batch

    fe.check_many = check_many
    return fe


def test_partial_failure_resends_only_the_events_without_a_verdict():
    fe = FakeEvents(cap=3)  # first call rate-limits e3/e4 (past index 2), the retry of just those succeeds
    c, slept = make(fe, max_events_per_request=5)
    r = run(c, 5)
    assert fe.calls == [["e0", "e1", "e2", "e3", "e4"], ["e3", "e4"]]  # completed events are not resent
    assert [x.event_id for x in r.results] == [f"e{i}" for i in range(5)]  # input order
    assert all(is_verdict(x) for x in r.results)
    # the retry reserved only 2 events (2/4 s), not the whole 5-event chunk again (which would wait 5/4 s)
    assert slept == [0.6, 1.25]


def test_rate_limit_remaining_zero_penalizes_the_pacer_for_reset():
    fe = with_rate_limit(FakeEvents(), remaining=0, reset=1)
    c, slept = make(fe)
    run(c, 2)
    assert slept == []  # the first chunk goes immediately
    run(c, 2)
    assert slept == [1.0]  # penalized by reset=1 s; the pacer alone would only wait 2/4 = 0.5 s


def test_rate_limit_remaining_zero_without_reset_penalizes_one_second():
    fe = with_rate_limit(FakeEvents(), remaining=0, reset=None)
    c, slept = make(fe)
    run(c, 2)
    run(c, 2)
    assert slept == [1.0]  # reset or 1.0


def test_rate_limit_remaining_positive_does_not_penalize():
    fe = with_rate_limit(FakeEvents(), remaining=5)
    c, slept = make(fe)
    run(c, 2)
    run(c, 2)
    assert slept == [0.5]  # only the pacer's own 2/4 s spacing


def test_rate_limit_limit_lowers_the_pacer_rate_and_never_raises_it():
    state = {"limit": 5}
    fe = FakeEvents()
    orig = fe.check_many

    async def check_many(events, **kw):
        batch = await orig(events, **kw)
        batch.rate_limit = NS(limit=state["limit"], remaining=9, reset=1, window=1)
        return batch

    fe.check_many = check_many
    slept = []

    async def sleep(s):
        slept.append(s)

    pacer = Pacer(8.0, clock=lambda: 0.0, sleep=sleep)
    c = PacedClient(FakeClient(fe), pacer=pacer, sleep=sleep)
    assert pacer.rate == 8.0
    run(c, 2)  # limit 5 < configured 8 -> rate lowered to 5 * 0.8
    assert pacer.rate == 4.0
    state["limit"] = 10  # a reported limit >= configured never raises the rate
    run(c, 2)
    assert pacer.rate == 4.0
    state["limit"] = 6  # below configured but above the current rate: still never raised
    run(c, 2)
    assert pacer.rate == 4.0


def test_rate_limit_limit_lowers_a_shared_pacer_rate(tmp_path):
    fe = with_rate_limit(FakeEvents(), limit=5)
    slept = []

    async def sleep(s):
        slept.append(s)

    pacer = SharedPacer(8.0, str(tmp_path / "pacer"), clock=lambda: 0.0, sleep=sleep)
    c = PacedClient(FakeClient(fe), pacer=pacer, sleep=sleep)
    run(c, 2)
    assert pacer.rate == 4.0  # SharedPacer just updates its own rate attribute


def test_reported_events_limit_shrinks_the_chunk_size_to_one_window():
    # a promotional 5/s project: after the first answer reports limit=5, requests must not carry more than
    # 5 events, else they come back failed (the first call is already chunked at the configured 8)
    fe = with_rate_limit(FakeEvents(cap=10_000), limit=5)
    c, _ = make(fe)  # default max batch is 8
    run(c, 8)  # first call: one chunk of 8, the batch reports limit=5
    run(c, 12)
    assert [len(x) for x in fe.calls] == [8, 5, 5, 2]  # later chunks clamped to the reported 5/s window


def test_missing_rate_limit_attribute_sdk_0_1_0_is_ignored():
    fe = FakeEvents(cap=10_000)  # the batch is a plain NS with no rate_limit attribute, like SDK 0.1.0
    c, slept = make(fe)
    r = run(c, 8)  # one chunk of 8 (the default max batch): fits in one request
    assert [x.event_id for x in r.results] == [f"e{i}" for i in range(8)]
    assert all(is_verdict(x) for x in r.results)
    assert slept == []  # one chunk at t=0: only the pacer's own spacing, no penalty


def test_max_events_per_request_is_clamped_between_1_and_50():
    fe = FakeEvents(cap=10_000)
    c, _ = make(fe, max_events_per_request=99)
    run(c, 55)
    assert [len(x) for x in fe.calls] == [50, 5]  # clamped to the 50/request API ceiling
    fe2 = FakeEvents(cap=10_000)
    c2, _ = make(fe2, max_events_per_request=0)
    run(c2, 3)
    assert [len(x) for x in fe2.calls] == [1, 1, 1]  # clamped to at least 1


def test_default_max_batch_comes_from_wc_max_batch_env(monkeypatch):
    monkeypatch.setenv("WC_MAX_BATCH", "23")
    fe = FakeEvents(cap=10_000)
    c, _ = make(fe)  # no explicit max_events_per_request -> resolved from the env
    run(c, 25)
    assert [len(x) for x in fe.calls] == [23, 2]
    monkeypatch.setenv("WC_MAX_BATCH", "500")  # never above the hard API ceiling
    fe3 = FakeEvents(cap=10_000)
    c, _ = make(fe3)
    run(c, 60)
    assert [len(x) for x in fe3.calls] == [50, 10]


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


# ---- node-wide pacer (Halo scores in every EnvironmentActor process) ------------------------------------------
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402

from sensorbench.whitecircle import SharedPacer  # noqa: E402


def test_shared_pacers_on_one_file_share_one_slot_clock(tmp_path):
    slept = []

    async def sleep(s):
        slept.append(s)

    f = str(tmp_path / "pacer")
    a = SharedPacer(4.0, f, clock=lambda: 0.0, sleep=sleep)
    b = SharedPacer(4.0, f, clock=lambda: 0.0, sleep=sleep)  # stands for a second process
    for p in (a, b, a, b):
        asyncio.run(p.acquire(4))
    assert slept == [1.0, 2.0, 3.0]  # one queue at 4 events/s, not two
    b.penalize(5.0)
    asyncio.run(a.acquire(1))
    assert slept[-1] == 5.0


def _hammer(path, rate, n, q):
    p = SharedPacer(rate, path)
    stamps = []
    for _ in range(n):
        asyncio.run(p.acquire(1))
        stamps.append(time.monotonic())
    q.put(stamps)


def test_shared_pacer_caps_total_rate_across_processes(tmp_path):
    rate, procs, n = 40.0, 4, 5
    q = mp.get_context("fork").Queue()
    ps = [mp.get_context("fork").Process(target=_hammer, args=(str(tmp_path / "pacer"), rate, n, q))
          for _ in range(procs)]
    for p in ps:
        p.start()
    stamps = sorted(t for _ in ps for t in q.get(timeout=30))
    for p in ps:
        p.join(30)
    total = procs * n
    assert len(stamps) == total
    # 20 events at 40/s total need >= 19/40 s; four independent per-process pacers would finish in ~4/40 s.
    assert stamps[-1] - stamps[0] >= (total - 1) / rate * 0.9
