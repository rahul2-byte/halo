"""Eval runner tests with a scripted fake OpenAI-compatible client (no network)."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from sensorbench.eval import run_eval as re_
from sensorbench.sandbox import SubprocessBackend

FIX = Path(__file__).parent / "fixtures" / "env"
CODE = "import pandas as pd\nprint(int((pd.read_csv('readings.csv').temp_c > 20).sum()))"


def _resp(content="", calls=None, tokens=10):
    tcs = [NS(id=f"c{i}", function=NS(name="run_python", arguments=json.dumps({"code": c}))) for i, c in enumerate(calls or [])]
    return NS(choices=[NS(message=NS(content=content, tool_calls=tcs or None))], usage=NS(completion_tokens=tokens))


class FakeClient:
    """client.chat.completions.create(...) -> scripted responses keyed by the question in the user message."""

    def __init__(self, script):
        self.script, self.requests = script, []
        self.chat = NS(completions=NS(create=self.create))

    async def create(self, **kw):
        self.requests.append(kw)
        msgs = kw["messages"]
        key = msgs[1]["content"]
        step = sum(1 for m in msgs if m["role"] == "assistant")
        out = self.script[key][step]
        if isinstance(out, Exception):
            raise out
        return out


def _args(tmp_path, **over):
    ns = dict(base_url="http://x/v1", model="fake", max_turns=8, temperature=0.7, top_p=0.8, max_tokens=2048, retries=0,
              request_timeout=5, data_root=str(tmp_path), concurrency=4, seeds_list=[0, 1])
    ns.update(over)
    return NS(**ns)


@pytest.fixture
def data(tmp_path):
    items = [json.loads(l) for l in (FIX / "items.jsonl").read_text().splitlines()]
    return items, tmp_path


def _stage(items, tmp_path):
    import shutil
    shutil.copytree(FIX / "files", tmp_path / "files")
    return items


def test_aggregate_math():
    def rec(seed, obj, fam="a", tpl="t1", fail=None, tok=10):
        return dict(id=f"i{seed}{fam}{tpl}{obj}", seed=seed, template=tpl, family=fam, tier="easy", objective=obj,
                    format_ok=obj == 1.0, n_tool_calls=2, n_errors=1, completion_tokens=tok, failure=fail)
    recs = [rec(0, 1.0), rec(0, 0.0, tpl="h"), rec(1, 1.0), rec(1, 1.0, tpl="h"), rec(1, 0.0, fail="api")]
    s = re_.aggregate(recs, {"h"})
    assert s["accuracy_per_seed"] == {0: 0.5, 1: pytest.approx(2 / 3)}
    assert s["accuracy_mean"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert s["accuracy_std"] == pytest.approx(abs(0.5 - 2 / 3) / 2)
    assert s["accuracy_excl_failures"] == pytest.approx(3 / 4)
    assert s["failures"] == {"total": 1, "api": 1}
    assert s["heldout_templates"] == {"accuracy": pytest.approx(0.5), "n": 2}
    assert s["seen_templates"]["n"] == 3
    assert s["avg_tool_calls"] == 2 and s["avg_completion_tokens"] == 10
    assert "accuracy" in re_.format_table(s)


def test_main_end_to_end(tmp_path, monkeypatch, capsys):
    import asyncio
    items = _stage([json.loads(l) for l in (FIX / "items.jsonl").read_text().splitlines()], tmp_path)
    q_int, q_flt = items[0]["prompt"], items[1]["prompt"]
    script = {
        q_int: [_resp(calls=[CODE]), _resp('The count is 3.\nFINAL_ANSWER: {"value": 3, "unit": null}')],   # correct
        q_flt: [_resp(calls=["print(1/0)"]), _resp('FINAL_ANSWER: {"value": 99.0, "unit": "C"}')],           # wrong, 1 tool error
    }
    client = FakeClient(script)
    args = _args(tmp_path)
    monkeypatch.setattr(re_, "make_sandbox", lambda *_a, **_k: SubprocessBackend())

    openai = pytest.importorskip("openai")
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **_k: client)
    records, trajs = asyncio.run(re_.run_all(args, items, SubprocessBackend()))
    by = {(r["id"], r["seed"]): r for r in records}
    assert len(records) == 4
    r = by[("t-int-1", 0)]
    assert r["objective"] == 1.0 and r["n_tool_calls"] == 1 and r["n_errors"] == 0 and r["format_ok"] and r["completion_tokens"] == 20
    w = by[("t-flt-1", 1)]
    assert w["objective"] == 0.0 and w["n_errors"] == 1 and w["failure"] is None
    # tool message made it back into the conversation, tools + sampling + per-request seed were sent
    traj = next(t for t in trajs if t["id"] == "t-int-1" and t["seed"] == 0)
    assert [m["role"] for m in traj["messages"]] == ["system", "user", "assistant", "tool", "assistant"]
    assert traj["messages"][3]["content"].strip() == "3"
    req = client.requests[0]
    assert req["tools"][0]["function"]["name"] == "run_python" and req["temperature"] == 0.7 and req["top_p"] == 0.8
    assert req["max_tokens"] == 2048
    seeds_sent = {(q["messages"][1]["content"], q["seed"]) for q in client.requests}
    assert len({s for _, s in seeds_sent}) >= 4  # distinct per (seed, item)
    s = re_.aggregate(records)
    assert s["accuracy_mean"] == 0.5 and s["failures"]["total"] == 0


def test_api_failure_counted_separately(tmp_path, monkeypatch):
    import asyncio
    openai = pytest.importorskip("openai")
    items = _stage([json.loads(l) for l in (FIX / "items.jsonl").read_text().splitlines()], tmp_path)[:1]
    client = FakeClient({items[0]["prompt"]: [RuntimeError("boom")]})
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **_k: client)
    records, trajs = asyncio.run(re_.run_all(_args(tmp_path, seeds_list=[0]), items, SubprocessBackend()))
    assert records[0]["failure"] == "api" and records[0]["objective"] == 0.0
    assert re_.aggregate(records)["failures"] == {"total": 1, "api": 1}


def test_context_overflow_is_wrong_answer(tmp_path, monkeypatch):
    import asyncio
    openai = pytest.importorskip("openai")

    class Ctx(Exception):
        status_code = 400
    items = _stage([json.loads(l) for l in (FIX / "items.jsonl").read_text().splitlines()], tmp_path)[:1]
    client = FakeClient({items[0]["prompt"]: [Ctx("This model's maximum context length is 16384 tokens")]})
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **_k: client)
    records, _ = asyncio.run(re_.run_all(_args(tmp_path, seeds_list=[0]), items, SubprocessBackend()))
    assert records[0]["failure"] is None and records[0]["objective"] == 0.0 and not records[0]["completed"]


def test_dead_server_aborts_early(tmp_path, monkeypatch):
    import asyncio
    openai = pytest.importorskip("openai")
    base = _stage([json.loads(l) for l in (FIX / "items.jsonl").read_text().splitlines()], tmp_path)
    items = [dict(base[0], id=f"d{i}") for i in range(30)]
    client = FakeClient({items[0]["prompt"]: [RuntimeError("conn refused")] * 3})
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **_k: client)
    records, _ = asyncio.run(re_.run_all(_args(tmp_path, seeds_list=[0], concurrency=1), items, SubprocessBackend()))
    st = re_.run_all.status
    assert st["server_dead"] and st["partial"] and len(records) < 30
    assert all(r["failure"] == "api" for r in records)


def test_deadline_writes_partial(tmp_path, monkeypatch):
    import asyncio
    openai = pytest.importorskip("openai")
    items = _stage([json.loads(l) for l in (FIX / "items.jsonl").read_text().splitlines()], tmp_path)[:1]
    client = FakeClient({items[0]["prompt"]: [_resp('FINAL_ANSWER: {"value": 3, "unit": null}')]})
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **_k: client)
    records, _ = asyncio.run(re_.run_all(_args(tmp_path, seeds_list=[0, 1], deadline_s=-1), items, SubprocessBackend()))
    assert records == [] and re_.run_all.status["deadline_hit"] and re_.run_all.status["partial"]


# ---- no-training eval variants -------------------------------------------------------------------------------
def test_default_prompt_unchanged_and_efficient_extends_it():
    from sensorbench import prompts
    assert prompts.PROMPT_VARIANTS["default"] is prompts.SYSTEM_PROMPT
    assert prompts.SYSTEM_PROMPT.startswith("You are a careful time-series data analyst.")
    assert prompts.SYSTEM_PROMPT.endswith("Write the FINAL_ANSWER line only once.")
    assert prompts.SYSTEM_PROMPT_EFFICIENT.startswith(prompts.SYSTEM_PROMPT)
    assert prompts.EFFICIENCY_PARAGRAPH in prompts.SYSTEM_PROMPT_EFFICIENT


def test_reminder_text_and_counts():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    for _ in range(3):
        msgs += [{"role": "assistant", "content": ""}, {"role": "tool", "content": "out"}]
    # max_turns=4, no forced final: 3 tool turns used -> 0 left (next reply is the answer)
    got = [m["content"] for m in re_.add_turn_reminders(msgs, 4) if m["role"] == "tool"]
    assert got[0] == "out\n[tool calls left: 2]"
    assert got[1] == "out\n[tool calls left: 1] This is the last tool call. Answer after it."
    assert got[2].startswith("out\n[tool calls left: 0]")
    assert msgs[3]["content"] == "out"  # input untouched
    # with a forced final reply the budget is one larger
    got = [m["content"] for m in re_.add_turn_reminders(msgs, 4, True) if m["role"] == "tool"]
    assert got[0] == "out\n[tool calls left: 3]" and "last tool call" in got[2]


def test_forced_final_answer(tmp_path, monkeypatch):
    import asyncio
    openai = pytest.importorskip("openai")
    items = _stage([json.loads(l) for l in (FIX / "items.jsonl").read_text().splitlines()], tmp_path)[:1]
    q = items[0]["prompt"]
    script = {q: [_resp(calls=[CODE]), _resp(calls=[CODE]), _resp('FINAL_ANSWER: {"value": 3, "unit": null}')]}
    client = FakeClient(script)
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **_k: client)
    for flag, expect in ((True, 1.0), (False, 0.0)):
        client.requests.clear()
        args = _args(tmp_path, seeds_list=[0], max_turns=2, final_answer_on_limit=flag, turn_reminder=True,
                     prompt_variant="efficient")
        records, trajs = asyncio.run(re_.run_all(args, items, SubprocessBackend()))
        r, t = records[0], trajs[0]
        assert r["objective"] == expect and r["forced_final"] is flag
        assert client.requests[0]["messages"][0]["content"].endswith(re_.prompts.EFFICIENCY_PARAGRAPH)
        if flag:
            assert len(client.requests) == 3
            last = client.requests[-1]
            assert "tools" not in last and last["messages"][-1] == {"role": "user", "content": re_.prompts.FORCE_FINAL_MESSAGE}
            assert t["messages"][-1]["role"] == "assistant" and t["forced_final"] is True
            assert r["format_ok"] and r["n_tool_calls"] == 2
        else:
            assert len(client.requests) == 2 and r["completed"] is False
        # reminder reached the model and the trajectory; max_turns=2 -> second call has "last tool call" (forced: 1 left)
        tool_msgs = [m["content"] for m in t["messages"] if m["role"] == "tool"]
        assert "[tool calls left:" in tool_msgs[0]


def test_finish_reason_recorded(tmp_path, monkeypatch):
    import asyncio
    openai = pytest.importorskip("openai")
    items = _stage([json.loads(l) for l in (FIX / "items.jsonl").read_text().splitlines()], tmp_path)[:1]
    resp = _resp('FINAL_ANSWER: {"value": 3, "unit": null}')
    resp.choices[0].finish_reason = "length"
    client = FakeClient({items[0]["prompt"]: [resp]})
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **_k: client)
    _, trajs = asyncio.run(re_.run_all(_args(tmp_path, seeds_list=[0]), items, SubprocessBackend()))
    assert trajs[0]["messages"][-1]["finish_reason"] == "length" and trajs[0]["forced_final"] is False
