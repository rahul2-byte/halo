"""Paced, retrying White Circle client for the SensorBench reward.

Halo's WhiteCircleScorer applies no request-rate limit of its own, and the White Circle promo project allows 5
policy checks per second where every event of a batch counts as one check. Measured on 2026-12-03 (runs/wc_test_2.9.md):
a 5-event batch passes, a 7-event batch returns `failed: Rate limit exceeded` for the events past the fifth.

``PacedClient`` wraps the SDK's ``events.check_many`` so that
  * a request carries at most ``max_events_per_request`` events (default 4),
  * a process-wide pacer keeps the sustained rate at or below ``events_per_second`` (default 4) counting every event,
  * an event answered ``failed`` (rate limit) makes its chunk wait with exponential backoff and be sent again,
  * whatever is still not a verdict after the retries is returned as it is, so Halo's scorer raises "no verdict" and
    the episode gets ``on_error`` (never a pass).

``install()`` swaps the scorer class Halo uses for the ``whitecircle`` reward term; ``sensorbench.env`` calls it.
The pacer is per process: with N scoring processes set ``SENSORBENCH_WC_EVENTS_PER_S`` to 4/N.
"""

from __future__ import annotations

import asyncio
import os
import time
from types import SimpleNamespace

DEFAULT_EVENTS_PER_S = 4.0
DEFAULT_MAX_EVENTS_PER_REQUEST = 4
DEFAULT_RETRIES = 6
BACKOFF_BASE_S = 0.6
BACKOFF_CAP_S = 8.0


def events_per_second() -> float:
    try:
        return float(os.environ.get("SENSORBENCH_WC_EVENTS_PER_S", DEFAULT_EVENTS_PER_S))
    except ValueError:
        return DEFAULT_EVENTS_PER_S


class Pacer:
    """Reserves send slots so that events are spaced ``1/rate`` apart on average, bursts of one request included."""

    def __init__(self, rate: float, clock=time.monotonic, sleep=asyncio.sleep):
        self.rate, self._clock, self._sleep, self._next = rate, clock, sleep, 0.0

    async def acquire(self, n_events: int) -> None:
        now = self._clock()
        start = max(now, self._next)
        # The slot is claimed before waiting, so concurrent callers queue behind each other.
        self._next = start + n_events / self.rate
        if start > now:
            await self._sleep(start - now)

    def penalize(self, seconds: float) -> None:
        """After a rate-limit answer nothing is sent for ``seconds``."""
        self._next = max(self._next, self._clock() + seconds)


_PACER: Pacer | None = None


def get_pacer() -> Pacer:
    global _PACER
    if _PACER is None:
        _PACER = Pacer(events_per_second())
    return _PACER


def is_verdict(result) -> bool:
    return getattr(result, "status", None) == "completed" and getattr(result, "flagged", None) is not None


class _Events:
    def __init__(self, events, pacer, max_events, retries, sleep):
        self._events, self._pacer, self._max, self._retries, self._sleep = events, pacer, max_events, retries, sleep
        self.requests_sent = 0

    async def check_many(self, events, **kwargs):
        results = []
        for start in range(0, len(events), self._max):
            results.extend(await self._send_chunk(list(events[start : start + self._max]), kwargs))
        return SimpleNamespace(results=results)

    async def _send_chunk(self, chunk, kwargs):
        ids = [e.event_id for e in chunk]
        results = []
        for attempt in range(self._retries + 1):
            await self._pacer.acquire(len(chunk))
            self.requests_sent += 1
            batch = await self._events.check_many(chunk, **kwargs)
            by_id = {r.event_id: r for r in batch.results}
            results = [by_id.get(i) for i in ids]
            if all(r is not None and is_verdict(r) for r in results):
                return results
            if attempt == self._retries:
                break
            delay = min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2**attempt)
            self._pacer.penalize(delay)
            await self._sleep(delay)
        # Not a verdict: handed back as is (or None, which Halo's scorer rejects), never converted to a pass.
        return [r for r in results if r is not None]


class PacedClient:
    def __init__(self, client, *, pacer=None, max_events_per_request=DEFAULT_MAX_EVENTS_PER_REQUEST,
                 retries=DEFAULT_RETRIES, sleep=asyncio.sleep):
        self._client = client
        self.events = _Events(client.events, pacer or get_pacer(), max_events_per_request, retries, sleep)

    async def close(self):
        await self._client.close()

    def __getattr__(self, item):
        return getattr(self._client, item)


def paced_scorer_class():
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer

    class PacedWhiteCircleScorer(WhiteCircleScorer):
        def _connect(self):
            if not isinstance(self._client, PacedClient):
                self._client = PacedClient(super()._connect())
            return self._client

    return PacedWhiteCircleScorer


def install() -> bool:
    """Make Halo's ``whitecircle`` term use the paced client. False when Halo or the SDK is not importable."""
    try:
        from halo.rewards import composer
        from halo.rewards.terms import WhiteCircleTerm

        composer.SCORERS[WhiteCircleTerm] = paced_scorer_class()
    except ImportError:
        return False
    return True
