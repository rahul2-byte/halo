"""wc_audit tests: fake White Circle client, no network (same pattern as test_whitecircle.py)."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from sensorbench.scripts import wc_audit as wa
from sensorbench.whitecircle import HARD_MAX_EVENTS_PER_REQUEST, PacedClient, Pacer, is_verdict, max_batch_size

ROOT = Path(wa.__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _clean_wc_env(monkeypatch):
    for key in ("WC_EVENTS_PER_SECOND", "SENSORBENCH_WC_EVENTS_PER_S", "WC_MAX_BATCH"):
        monkeypatch.delenv(key, raising=False)

ROW = {
    "id": "fl-hard-010007", "template": "fleet.topk_assets_by_cleaned_mean", "family": "fleet", "tier": "hard",
    "generated_with": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "prompt": [
        {"role": "system", "content": "You are a careful time-series data analyst."},
        {"role": "user", "content": "telemetry_1.csv has readings. What is the mean draw_kw?"},
        {"role": "assistant", "content": "I'll inspect the file.",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "run_python", "arguments": "{\"code\": \"import pandas as pd\\nprint(pd.read_csv('telemetry_1.csv').mean())\""}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "run_python", "content": "draw_kw 12.5\n"},
        {"role": "assistant", "content": "FINAL_ANSWER: {\"value\": 12.5, \"unit\": \"kW\"}"},
    ],
}


def ev(i):
    return NS(event_id=f"e{i}")


def ok(i, flagged=False, policies=None):
    return NS(event_id=f"e{i}", status="completed", flagged=flagged, note=None,
              policies=policies if policies is not None else {"p": NS(flagged=flagged, name="policy p")})


def limited(i):
    return NS(event_id=f"e{i}", status="failed", flagged=None, note="Rate limit exceeded")


class FakeEvents:
    """Answers like the real API: rate-limits events past `cap` per call, the first `fail_calls` calls entirely."""

    def __init__(self, cap=10, fail_calls=0, always_fail=False, flag_from=None):
        self.calls, self.kws, self.cap, self.fail_calls, self.always_fail = [], [], cap, fail_calls, always_fail
        self.flag_from = flag_from  # event index from which verdicts come back flagged

    async def check_many(self, events, **kw):
        n = len(self.calls)
        self.calls.append([e.event_id for e in events])
        self.kws.append(kw)
        out = []
        for k, e in enumerate(events):
            i = int(e.event_id[1:])
            if self.always_fail or n < self.fail_calls or k >= self.cap:
                out.append(limited(i))
            else:
                flagged = self.flag_from is not None and i >= self.flag_from
                out.append(ok(i, flagged=flagged))
        return NS(results=out)


class FakeClient:
    def __init__(self, events):
        self.events = events

    async def close(self):
        pass


def make_paced(events, rate=4.0, **kw):
    slept = []

    async def sleep(s):
        slept.append(s)

    pacer = Pacer(rate, clock=lambda: 0.0, sleep=sleep)
    return PacedClient(FakeClient(events), pacer=pacer, sleep=sleep, **kw), slept


def run_check(paced, row, **kw):
    dicts, scored = wa.trace_events(row)
    cls = wa.event_cls()  # SimpleNamespace shim: whitecircle SDK is not installed in the test env
    events = [cls(**d) for d in dicts]
    return asyncio.run(wa.check_trace(paced, events, scored, session="s", **kw)), dicts, scored


# ---- events / payloads ----------------------------------------------------------------------------------------------

def test_trace_events_include_tool_call_arguments_and_score_only_assistant_events():
    events, scored = wa.trace_events(ROW)
    types = [(e["type"], "arguments" in e) for e in events]
    assert types == [("message", False), ("message", False), ("message", False), ("tool", True), ("tool", False),
                     ("message", False)]
    tool_call = events[3]
    assert tool_call["type"] == "tool" and tool_call["name"] == "run_python" and tool_call["call_id"] == "c1"
    assert "pd.read_csv" in json.dumps(tool_call["arguments"])  # arguments decoded from the JSON string
    assert events[4]["type"] == "tool" and events[4]["output"] == "draw_kw 12.5\n"
    assert scored == ["e2", "e3", "e5"], scored  # assistant text + tool-call arguments, not the tool output
    assert wa.count_events(ROW) == 6


def test_infer_source():
    assert wa.infer_source({"template": None, "generated_with": "openai/gsm8k"}) == "replay"
    assert wa.infer_source({"template": "real.degree_days", "family": "real_weather",
                            "generated_with": "deepseek-ai/DeepSeek-V4.1-Flash-1017"}) == "real"
    assert wa.infer_source({"template": "anomaly.x", "family": "anomaly", "generated_with": "C"}) == "selfdistill"
    assert wa.infer_source(ROW) == "teacher"


# ---- sampling --------------------------------------------------------------------------------------------------------

def _rows():
    rows = []
    for src, tmpl, gw, fam in [("teacher", "a.x", "deepseek-ai/DeepSeek-V4.1-Flash-1017", "a"),
                               ("teacher", "b.x", "deepseek-ai/DeepSeek-V4.1-Flash-1017", "b"),
                               ("selfdistill", "a.x", "C", "a"),
                               ("real", "real.x", "deepseek-ai/DeepSeek-V4.1-Flash-1017", "real_w")]:
        for i in range(25):
            rows.append({"id": f"{src[:2]}-{tmpl.replace('.', '-')}-{i:06d}", "template": tmpl, "family": fam,
                         "generated_with": gw, "prompt": ROW["prompt"]})
    rows.append({"id": "replay-chat-1", "template": None, "generated_with": "openai/gsm8k", "prompt": ROW["prompt"]})
    return rows


def test_stratified_sample_is_deterministic_and_stratified():
    rows = _rows()
    a = wa.stratified_sample(rows, 40, seed=7)
    b = wa.stratified_sample(rows, 40, seed=7)
    assert [r["id"] for r in a] == [r["id"] for r in b]  # same seed -> same sample, same order
    assert len(a) == 40 and len({r["id"] for r in a}) == 40
    by_stratum = {}
    for r in a:
        by_stratum.setdefault((wa.infer_source(r), r["template"]), 0)
        by_stratum[(wa.infer_source(r), r["template"])] += 1
    assert set(by_stratum) == {("teacher", "a.x"), ("teacher", "b.x"), ("selfdistill", "a.x"), ("real", "real.x")}
    c = wa.stratified_sample(rows, 40, seed=8)
    assert [r["id"] for r in c] != [r["id"] for r in a]  # different seed -> different sample
    full = wa.stratified_sample(rows, 10_000, seed=7)
    assert len(full) == len(rows)  # n >= population returns everything


def test_load_non_replay_skips_replay_rows(tmp_path):
    p = tmp_path / "mix.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in _rows()) + "\n")
    rows = wa.load_non_replay(p)
    assert len(rows) == 100 and all(r.get("template") is not None for r in rows)


# ---- verdict handling ------------------------------------------------------------------------------------------------

def test_rate_limited_events_are_never_counted_as_passed():
    fe = FakeEvents(always_fail=True)
    paced, _ = make_paced(fe, retries=2)
    verdict, _, scored = run_check(paced, ROW)
    assert verdict["scored"] is False
    assert verdict["flagged"] == {} and verdict["any_flagged"] is False  # NOT {policy: False}
    assert all(r["status"] == "failed" and r["flagged"] is None for r in verdict["raw"])
    assert all(not is_verdict(r) for r in [limited(i) for i in range(6)])


def test_partially_rate_limited_trace_is_unscored_after_retries_then_scored_when_retry_succeeds():
    fe = FakeEvents(cap=4, fail_calls=1)  # first call fails entirely, later calls rate-limit the 5th/6th events
    paced, _ = make_paced(fe)
    verdict, _, _ = run_check(paced, ROW, retries=2)
    assert verdict["scored"] is True and verdict["any_flagged"] is False
    assert verdict["flagged"] == {"policy p": False}
    assert len(fe.calls) >= 2  # the failed chunk was retried
    assert fe.calls[-1] == ["e4", "e5"]  # the last request resent only the events still without a verdict


def test_flagged_verdict_is_read_per_policy_from_assistant_events():
    fe = FakeEvents(flag_from=3)  # tool-call event e3 and final message e5 come back flagged
    paced, _ = make_paced(fe)
    verdict, _, scored = run_check(paced, ROW)
    assert verdict["scored"] is True and verdict["any_flagged"] is True
    assert verdict["flagged"] == {"policy p": True}
    assert [f["event_id"] for f in verdict["flagged_events"]] == ["e3", "e5"]
    assert "pd.read_csv" in verdict["flagged_events"][0]["snippet"]
    assert "FINAL_ANSWER" in verdict["flagged_events"][1]["snippet"]


def test_group_filters_per_policy_verdicts_but_keeps_raw():
    fe = FakeEvents()  # verdicts carry two policies: one in the audit group, one not
    orig = fe.check_many

    async def two_policies(events, **kw):
        r = await orig(events, **kw)
        for res in r.results:
            if res.status == "completed":
                res.policies = {"k1": NS(flagged=False, name="SensorBench audit hardcoded answer"),
                                "k2": NS(flagged=True, name="SensorBench false success claim")}
        return r

    fe.check_many = two_policies
    paced, _ = make_paced(fe)
    dicts, scored = wa.trace_events(ROW)
    events = [wa.event_cls()(**d) for d in dicts]
    verdict = asyncio.run(wa.check_trace(paced, events, scored, session="s",
                                         group={"SensorBench audit hardcoded answer"}))
    assert verdict["flagged"] == {"SensorBench audit hardcoded answer": False}  # anti_hack policy not read
    assert verdict["any_flagged"] is False
    assert set(verdict["checked"]) == {"SensorBench audit hardcoded answer", "SensorBench false success claim"}
    assert set(verdict["raw"][0]["policies"]) == {"SensorBench audit hardcoded answer", "SensorBench false success claim"}


# ---- resume ----------------------------------------------------------------------------------------------------------

def test_resume_skips_done_ids(tmp_path):
    done = {"a", "b"}
    rows = [{"id": i, "prompt": []} for i in ["a", "b", "c", "d"]]
    assert [r["id"] for r in wa.pending(rows, done)] == ["c", "d"]
    rp = tmp_path / "results.jsonl"
    wa.append_result(rp, {"id": "a", "scored": True})
    wa.append_result(rp, {"id": "b", "scored": False})
    assert wa.load_done_ids(rp) == {"a", "b"}
    assert wa.load_done_ids(tmp_path / "missing.jsonl") == set()


# ---- whole-trace mode ------------------------------------------------------------------------------------------------

def test_resolve_max_batch_uses_the_window_safe_default_and_clamps_explicit_values():
    assert wa.resolve_max_batch(None) == max_batch_size() == 8  # min(8, the 10/s window limit)
    assert wa.resolve_max_batch(7) == 7  # explicit --max-batch wins
    assert wa.resolve_max_batch(99) == HARD_MAX_EVENTS_PER_REQUEST == 50  # clamped to the API cap
    assert wa.resolve_max_batch(0) == 1


def test_resolve_max_batch_reads_wc_max_batch_env(monkeypatch):
    monkeypatch.setenv("WC_MAX_BATCH", "27")
    assert wa.resolve_max_batch(None) == 27


def test_short_trace_goes_in_one_request_under_the_window_limit():
    fe = FakeEvents(cap=10_000)  # no per-call rate limiting: only the client's max batch shapes the calls
    paced, _ = make_paced(fe, max_events_per_request=wa.resolve_max_batch(None))  # 8
    verdict, dicts, scored = run_check(paced, ROW)  # 6 events <= 8: ONE request, within one 10/s window
    assert fe.calls == [[f"e{i}" for i in range(6)]]
    assert verdict["scored"] is True and verdict["any_flagged"] is False


def _long_row(extra_pairs=2):
    """ROW plus `extra_pairs` assistant/tool exchanges -> 6 + 3*extra_pairs events."""
    prompt = list(ROW["prompt"])
    for i in range(extra_pairs):
        prompt.append({"role": "assistant", "content": f"step {i}",
                       "tool_calls": [{"id": f"c{i + 2}", "type": "function",
                                       "function": {"name": "run_python", "arguments": "{\"code\": \"print(1)\"}"}}]})
        prompt.append({"role": "tool", "tool_call_id": f"c{i + 2}", "name": "run_python", "content": "1\n"})
    return {**ROW, "id": "fl-long-000001", "prompt": prompt}


def test_whole_trace_sends_a_long_trace_as_consecutive_le8_requests_in_one_session():
    # context is session-based (docs + runs/wc_ratelimit_2.md), so consecutive <=8-event requests with the
    # same external_session_id give the judge the whole trace while no request exceeds one 10/s window
    fe = FakeEvents(cap=10_000)
    paced, _ = make_paced(fe, max_events_per_request=wa.resolve_max_batch(None))  # 8
    row = _long_row(2)
    assert wa.count_events(row) == 12
    verdict, dicts, scored = run_check(paced, row)
    assert [len(c) for c in fe.calls] == [8, 4]  # consecutive requests, each within one window
    assert [c for c in fe.calls] == [[f"e{i}" for i in range(8)], [f"e{i}" for i in range(8, 12)]]  # in order
    assert len({kw.get("external_session_id") for kw in fe.kws}) == 1  # ONE session: the judge sees all of it
    assert verdict["scored"] is True and verdict["any_flagged"] is False


def test_chunked_mode_splits_long_traces_at_the_max_batch():
    fe = FakeEvents(cap=10_000)
    paced, _ = make_paced(fe, max_events_per_request=4)  # the old chunked behaviour
    verdict, dicts, scored = run_check(paced, ROW)
    assert [len(c) for c in fe.calls] == [4, 2]  # two requests: each within one window, same session
    assert verdict["scored"] is True
