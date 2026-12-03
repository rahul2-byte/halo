"""Paced, retrying White Circle client for the SensorBench reward.

Halo's WhiteCircleScorer applies no request-rate limit of its own, and the White Circle promo project allows 5
policy checks per second where every event of a batch counts as one check. Measured on 2026-12-03 (runs/wc_test_2.9.md):
a 5-event batch passes, a 7-event batch returns `failed: Rate limit exceeded` for the events past the fifth.

``PacedClient`` wraps the SDK's ``events.check_many`` so that
  * a request carries at most ``max_events_per_request`` events (default 4),
  * a node-wide pacer keeps the sustained rate at or below ``events_per_second`` (default 4) counting every event,
    summed over every process: Halo scores inside each of its EnvironmentActor processes (64 per rank on the
    2026-12-03 runs), so a per-process pacer let the account see up to 64x the limit. ``SharedPacer`` keeps the next
    free send slot in one file (``SENSORBENCH_WC_PACER_FILE``, default ``/dev/shm/sensorbench_wc_pacer``) under
    ``fcntl.flock``, so all processes on the node queue behind one slot clock,
  * an event answered ``failed`` (rate limit) makes its chunk wait with exponential backoff and be sent again,
  * whatever is still not a verdict after the retries is returned as it is, so Halo's scorer raises "no verdict" and
    the episode gets ``on_error`` (never a pass).

``install()`` swaps the scorer class Halo uses for the ``whitecircle`` reward term; ``sensorbench.env`` calls it.
The pacer is per node: with scoring on N nodes set ``SENSORBENCH_WC_EVENTS_PER_S`` to 4/N.
Every check that ends without a verdict is counted (``failures()``, logged with the running total) and carried as the
``wc_failed`` metric of the term (1.0 / 0.0 per sample), next to Halo's own ``scored`` metric.
"""

from __future__ import annotations

import asyncio
import dataclasses
import fcntl
import logging
import os
import tempfile
import time
from types import SimpleNamespace

DEFAULT_EVENTS_PER_S = 4.0
DEFAULT_MAX_EVENTS_PER_REQUEST = 4
DEFAULT_RETRIES = 6
MAX_QUEUE_S = 600.0  # a slot further ahead than this in the shared file is stale or corrupt, not a real queue

log = logging.getLogger(__name__)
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


def pacer_file() -> str:
    if os.environ.get("SENSORBENCH_WC_PACER_FILE"):
        return os.environ["SENSORBENCH_WC_PACER_FILE"]
    base = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else tempfile.gettempdir()
    return os.path.join(base, "sensorbench_wc_pacer")


class SharedPacer(Pacer):
    """``Pacer`` whose next free slot lives in a file shared by every process on the node. The slot is read and
    advanced under an exclusive ``flock`` (held for microseconds), then the caller sleeps outside the lock. Uses
    ``CLOCK_MONOTONIC``, which is one clock for all processes of a host."""

    def __init__(self, rate: float, path: str, clock=time.monotonic, sleep=asyncio.sleep):
        super().__init__(rate, clock, sleep)
        self.path = path
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        os.close(fd)

    def _advance(self, fn) -> float:
        """Under the lock: read the shared slot, store ``fn(now, start)``; returns ``start - now`` (the wait)."""
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            now = self._clock()
            try:
                stored = float(os.pread(fd, 64, 0).decode().strip() or 0.0)
            except ValueError:
                stored = 0.0
            if stored > now + MAX_QUEUE_S:
                stored = now
            start = max(now, stored)
            data = repr(fn(now, start)).encode()
            os.ftruncate(fd, 0)
            os.pwrite(fd, data, 0)
            return start - now
        finally:
            os.close(fd)  # closing drops the flock

    async def acquire(self, n_events: int) -> None:
        wait = self._advance(lambda now, start: start + n_events / self.rate)
        if wait > 0:
            await self._sleep(wait)

    def penalize(self, seconds: float) -> None:
        self._advance(lambda now, start: max(start, now + seconds))


_PACER: Pacer | None = None
_FAILURES = 0


def get_pacer() -> Pacer:
    global _PACER
    if _PACER is None:
        rate, path = events_per_second(), pacer_file()
        try:
            _PACER = SharedPacer(rate, path)
            log.info("White Circle pacer: %.3g events/s shared by all processes on this node via %s (pid %d)",
                     rate, path, os.getpid())
        except OSError as exc:  # no shared file: fall back to the strictest per-process share we can justify
            _PACER = Pacer(rate)
            log.warning("White Circle pacer: shared file %s unusable (%s); pacing %.3g events/s in this process only",
                        path, exc, rate)
    return _PACER


def failures() -> int:
    """White Circle checks in this process that ended without a verdict (scored as an error, never a pass)."""
    return _FAILURES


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

        @property
        def metric_keys(self):
            return (*super().metric_keys, self._key("wc_failed"))

        async def score_one(self, sample):
            global _FAILURES
            result = await super().score_one(sample)
            failed = result.error is not None
            if failed:
                _FAILURES += 1
                log.warning("White Circle check without a verdict: %d in this process (pid %d) so far",
                            _FAILURES, os.getpid())
            return dataclasses.replace(result, metrics={**result.metrics, self._key("wc_failed"): float(failed)})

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
