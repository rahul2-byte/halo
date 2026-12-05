"""Reasoning (thinking-model) handling in the eval runner.

vLLM's ``--reasoning-parser`` (set via VLLM_REASONING_PARSER in eval.sh) splits a thinking model's reply into
``message.reasoning_content`` (hidden) and ``message.content`` / ``message.tool_calls`` (visible, hermes-parsed).
The eval must keep the reasoning hidden — never sent back in later turns' context, never graded — while still
accounting for its tokens per turn and per episode.
"""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from sensorbench.eval import run_eval as re_
from sensorbench.env import run_episode
from sensorbench.sandbox import SubprocessBackend

FIX = Path(__file__).parent / "fixtures" / "env"
CODE = "import pandas as pd\nprint(int((pd.read_csv('readings.csv').temp_c > 20).sum()))"


def _resp(content="", calls=None, tokens=10, reasoning_tokens=0, reasoning_content=None):
    tcs = [NS(id=f"c{i}", function=NS(name="run_python", arguments=json.dumps({"code": c}))) for i, c in enumerate(calls or [])]
    msg = NS(content=content, tool_calls=tcs or None)
    if reasoning_content is not None:
        msg.reasoning_content = reasoning_content
    usage = NS(completion_tokens=tokens, completion_tokens_details=NS(reasoning_tokens=reasoning_tokens))
    return NS(choices=[NS(message=msg)], usage=usage)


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
        return self.script[key][step]


def _args(tmp_path, **over):
    ns = dict(base_url="http://x/v1", model="fake", max_turns=8, temperature=0.7, top_p=0.8, max_tokens=8192, retries=0,
              request_timeout=5, data_root=str(tmp_path), concurrency=4, seeds_list=[0])
    ns.update(over)
    return NS(**ns)


def test_assistant_to_dict_drops_reasoning_content():
    msg = NS(content="visible", tool_calls=None, reasoning_content="hidden chain of thought")
    assert re_.assistant_to_dict(msg) == {"content": "visible", "tool_calls": None}


def test_reasoning_tokens_of():
    assert re_.reasoning_tokens_of(NS(usage=NS(completion_tokens=100, completion_tokens_details=NS(reasoning_tokens=60)))) == 60
    assert re_.reasoning_tokens_of(NS(usage=NS(completion_tokens=100))) == 0  # no parser active
    assert re_.reasoning_tokens_of(NS(usage=None)) == 0


def test_run_episode_hides_reasoning_from_context_and_grading(tmp_path):
    import shutil
    item = json.loads((FIX / "items.jsonl").read_text().splitlines()[0])
    shutil.copytree(FIX / "files", tmp_path / "files")

    def policy(messages, tools):
        n = sum(m["role"] == "assistant" for m in messages)
        if n == 0:
            return {"content": "", "reasoning_content": "thinking hard",
                    "tool_calls": [{"id": "c0", "function": {"name": "run_python", "arguments": json.dumps({"code": "print(3)"})}}]}
        return {"content": 'The count is 3.\nFINAL_ANSWER: {"value": 3, "unit": null}', "reasoning_content": "more thinking"}

    res = run_episode(policy, item, SubprocessBackend(), str(tmp_path), max_turns=4)
    assert all("reasoning_content" not in m for m in res.messages)
    assert res.objective == 1.0  # graded from the visible FINAL_ANSWER only
    assert res.completed


def test_end_to_end_reasoning_accounted_but_never_resent(tmp_path, monkeypatch):
    import shutil
    items = [json.loads(l) for l in (FIX / "items.jsonl").read_text().splitlines()][:1]
    shutil.copytree(FIX / "files", tmp_path / "files")
    q = items[0]["prompt"]
    script = {q: [
        _resp(calls=[CODE], tokens=100, reasoning_tokens=60, reasoning_content="let me think"),
        _resp('FINAL_ANSWER: {"value": 3, "unit": null}', tokens=40, reasoning_tokens=25, reasoning_content="and now answer"),
    ]}
    client = FakeClient(script)
    monkeypatch.setattr(re_, "make_sandbox", lambda *_a, **_k: SubprocessBackend())
    openai = pytest.importorskip("openai")
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **_k: client)
    records, trajs = asyncio.run(re_.run_all(_args(tmp_path), items, SubprocessBackend()))
    r, t = records[0], trajs[0]
    assert r["objective"] == 1.0 and r["completion_tokens"] == 140 and r["reasoning_tokens"] == 85
    assert r["n_tool_calls"] == 1
    # per-turn reasoning tokens recorded on the assistant messages of the trajectory
    turns = [m for m in t["messages"] if m["role"] == "assistant"]
    assert [m["reasoning_tokens"] for m in turns] == [60, 25]
    # the reasoning was never sent back: the second request's messages carry no reasoning_content
    assert len(client.requests) == 2
    assert all("reasoning_content" not in m for m in client.requests[1]["messages"])
    assert client.requests[1]["max_tokens"] == 8192
    s = re_.aggregate(records)
    assert s["avg_reasoning_tokens"] == 85 and s["avg_completion_tokens"] == 140


@pytest.mark.parametrize("flag, sent", [(None, None), ("on", True), ("off", False)])
def test_enable_thinking_switch_reaches_the_request(tmp_path, monkeypatch, flag, sent):
    import shutil
    items = [json.loads(l) for l in (FIX / "items.jsonl").read_text().splitlines()][:1]
    shutil.copytree(FIX / "files", tmp_path / "files")
    script = {items[0]["prompt"]: [_resp('FINAL_ANSWER: {"value": 3, "unit": null}')]}
    client = FakeClient(script)
    monkeypatch.setattr(re_, "make_sandbox", lambda *_a, **_k: SubprocessBackend())
    openai = pytest.importorskip("openai")
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **_k: client)
    asyncio.run(re_.run_all(_args(tmp_path, enable_thinking=flag), items, SubprocessBackend()))
    extra = client.requests[0].get("extra_body")
    if sent is None:
        assert extra is None  # unset: the chat template decides, the request is unchanged
    else:
        assert extra == {"chat_template_kwargs": {"enable_thinking": sent}}


@pytest.mark.parametrize("keep", [True, False])
def test_keep_reasoning_carries_turn_reasoning_into_next_request(tmp_path, monkeypatch, keep):
    import shutil
    items = [json.loads(l) for l in (FIX / "items.jsonl").read_text().splitlines()][:1]
    shutil.copytree(FIX / "files", tmp_path / "files")
    q = items[0]["prompt"]
    script = {q: [
        _resp(calls=[CODE], tokens=100, reasoning_tokens=60, reasoning_content="step one: run the code"),
        _resp('FINAL_ANSWER: {"value": 3, "unit": null}', tokens=40, reasoning_tokens=25, reasoning_content="answer now"),
    ]}
    client = FakeClient(script)
    monkeypatch.setattr(re_, "make_sandbox", lambda *_a, **_k: SubprocessBackend())
    openai = pytest.importorskip("openai")
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **_k: client)
    records, trajs = asyncio.run(re_.run_all(_args(tmp_path, keep_reasoning=keep), items, SubprocessBackend()))
    assert records[0]["objective"] == 1.0  # grading is the same either way
    second = client.requests[1]["messages"]
    turn1 = [m for m in second if m["role"] == "assistant"]
    assert len(turn1) == 1 and turn1[0].get("tool_calls")
    if keep:
        assert turn1[0]["reasoning_content"] == "step one: run the code"
    else:
        assert "reasoning_content" not in turn1[0]


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_keep_reasoning_reads_either_vllm_field_name(field):
    msg = NS(content="visible", tool_calls=None, **{field: "chain of thought"})
    kept = re_.assistant_to_dict(msg, keep_reasoning=True)
    assert kept["reasoning_content"] == "chain of thought"
    assert "reasoning" not in kept
    assert "reasoning_content" not in re_.assistant_to_dict(msg, keep_reasoning=False)
