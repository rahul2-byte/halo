"""Eval client retry policy and per-episode counts, driven through run_one with a scripted fake client.

No network and no openai install: the retry policy matches SDK error classes by name.
"""
import asyncio
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from sensorbench.eval import run_eval as re_
from sensorbench.sandbox import SubprocessBackend

FIX = Path(__file__).parent / "fixtures" / "env"
CODE = "import pandas as pd\nprint(int((pd.read_csv('readings.csv').temp_c > 20).sum()))"
FINAL = 'FINAL_ANSWER: {"value": 3, "unit": null}'  # the gold answer of the first fixture item
CTX_MSG = "This model's maximum context length is 16384 tokens"


class Status(Exception):
    def __init__(self, status_code, msg=""):
        super().__init__(msg or f"HTTP {status_code}")
        self.status_code = status_code


class APITimeoutError(Exception):  # named like the openai SDK class; the policy matches class names
    pass


class APIConnectionError(Exception):
    pass


def resp(content="", calls=None, tokens=10):
    tcs = [NS(id=f"c{i}", function=NS(name="run_python", arguments=json.dumps({"code": c}))) for i, c in enumerate(calls or [])]
    return NS(choices=[NS(message=NS(content=content, tool_calls=tcs or None), finish_reason="stop")],
              usage=NS(completion_tokens=tokens))


class Scripted:
    """Answers the k-th request with the k-th scripted outcome (an exception is raised)."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests = []
        self.chat = NS(completions=NS(create=self.create))

    async def create(self, **kw):
        self.requests.append(kw)
        out = self.outcomes.pop(0)
        if isinstance(out, BaseException):
            raise out
        return out


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(re_, "RETRY_BACKOFF_S", 0.0)


def _episode(tmp_path, outcomes, retries=2):
    shutil.copytree(FIX / "files", tmp_path / "files", dirs_exist_ok=True)
    item = json.loads((FIX / "items.jsonl").read_text().splitlines()[0])
    client = Scripted(outcomes)
    args = NS(model="fake", max_turns=8, temperature=0.7, top_p=0.8, max_tokens=2048, retries=retries,
              request_timeout=5, data_root=str(tmp_path))

    async def go():
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(1) as pool:
            return await re_.run_one(client, item, 0, 0, args, SubprocessBackend(), pool, loop)

    rec, _trajs = asyncio.run(go())
    return rec, client


@pytest.mark.parametrize("exc", [
    ConnectionError("reset"), TimeoutError("slow"), APITimeoutError("t"), APIConnectionError("c"),
    Status(500), Status(502), Status(503),
])
def test_transient_errors_are_retryable(exc):
    assert re_.is_retryable(exc)


@pytest.mark.parametrize("exc", [
    Status(400, "invalid json body"), Status(401), Status(404), Status(429, "rate limited"),
    RuntimeError("boom"), ValueError("bad"),
])
def test_other_errors_are_not_retryable(exc):
    assert not re_.is_retryable(exc)


def test_context_overflow_is_detected_and_is_not_retryable():
    exc = Status(400, CTX_MSG)
    assert re_.is_context_overflow(exc)
    assert not re_.is_retryable(exc)
    assert not re_.is_context_overflow(Status(500, CTX_MSG))  # only a 400 is an overflow


def test_context_overflow_is_never_retried(tmp_path):
    rec, client = _episode(tmp_path, [Status(400, CTX_MSG), resp(FINAL)], retries=2)
    assert len(client.requests) == 1  # the scripted success was never asked for
    assert rec["retries"] == 0 and rec["failure"] is None and rec["objective"] == 0.0
    assert rec["error"].startswith("context_overflow")


def test_context_overflow_keeps_the_tool_calls_made_before_it(tmp_path):
    # The first reply calls the tool; the second request overflows. Those calls happened and must be counted.
    rec, client = _episode(tmp_path, [resp(calls=[CODE]), Status(400, CTX_MSG)], retries=2)
    assert len(client.requests) == 2
    assert rec["n_tool_calls"] == 1 and rec["n_errors"] == 0
    assert rec["failure"] is None and rec["retries"] == 0


def test_transient_errors_are_retried_then_succeed(tmp_path):
    rec, client = _episode(tmp_path, [ConnectionError("reset"), Status(500), resp(FINAL)], retries=2)
    assert len(client.requests) == 3
    assert rec["retries"] == 2 and rec["failure"] is None and rec["objective"] == 1.0


def test_retry_budget_exhausted_is_an_api_failure(tmp_path):
    rec, client = _episode(tmp_path, [APITimeoutError("t")] * 3, retries=2)
    assert len(client.requests) == 3  # one attempt plus retries=2
    assert rec["failure"] == "api" and rec["objective"] == 0.0
    assert rec["retries"] == 2


@pytest.mark.parametrize("exc", [Status(400, "invalid json body"), Status(429, "rate limited")])
def test_non_transient_error_fails_at_once(tmp_path, exc):
    rec, client = _episode(tmp_path, [exc, resp(FINAL)], retries=2)
    assert len(client.requests) == 1
    assert rec["failure"] == "api" and rec["retries"] == 0


def test_retries_zero_means_a_single_attempt(tmp_path):
    rec, client = _episode(tmp_path, [ConnectionError("reset"), resp(FINAL)], retries=0)
    assert len(client.requests) == 1 and rec["failure"] == "api" and rec["retries"] == 0


def test_episode_timing_fields_recorded(tmp_path):
    rec, _ = _episode(tmp_path, [resp(calls=[CODE]), resp(FINAL)], retries=2)
    assert rec["replies"] == 2 and rec["n_tool_calls"] == 1
    assert rec["wall_s"] >= 0 and rec["api_s"] >= 0 and rec["api_s"] <= rec["wall_s"] + 1e-6
    assert rec["completion_tokens"] == 20
