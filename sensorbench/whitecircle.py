"""Paced, retrying White Circle client for the SensorBench reward.

Halo's WhiteCircleScorer applies no request-rate limit of its own. Measured on 2026-12-05
(runs/wc_ratelimit_2.md, raw headers + batch probes): the White Circle project limit is **10 events per
second** (raised from the promotional 5/s; https://whitecircle.com/docs/latest/events/rate-limits), the window
is one clock-aligned second with no burst and no carry-over, and at most **50 events per request** (51 is an
HTTP 400). The limit is SHARED by all API keys and environments of the project: a training run and the
wc_audit script running at the same time split the 10/s (e.g. ``WC_EVENTS_PER_SECOND=4`` each). Over the limit
on POST /api/events is still HTTP 200 - the over-limit events come back with status ``failed`` (rate-limit
note); they still count toward their second (so they are worth resending only in a later second) but are NOT
billed as checks (measured 2026-12-05 via ``GET /api/usage``: a 20-event batch -> 10 verdicts + 10 failed,
usage-count delta exactly +10; resending a whole batch WOULD re-check and re-bill the completed events).

``PacedClient`` wraps the SDK's ``events.check_many`` so that
  * a request carries at most ``max_events_per_request`` events (default 8 = ``min(8, MEASURED_EVENTS_PER_S)``:
    a request never carries more events than one 10/s window allows, so no event of it is ever rate-limited by
    design; clamped to [1, 50] - 50 is the hard per-request API ceiling),
  * a node-wide pacer keeps the sustained rate at or below ``events_per_second`` (default 8 = 80% of the measured
    10/s, so there is headroom for network jitter across clock-aligned windows) counting every event actually
    sent, summed over every process: Halo scores inside each of its EnvironmentActor processes (64 per rank on
    the 2026-12-03 runs), so a per-process pacer let the account see up to 64x the limit. ``SharedPacer`` keeps
    the next free send slot in one file (``SENSORBENCH_WC_PACER_FILE``, default ``/dev/shm/sensorbench_wc_pacer``)
    under ``fcntl.flock``, so all processes on the node queue behind one slot clock,
  * on a partial failure only the events still without a verdict are resent on the next attempt (same kwargs /
    external_session_id); the final result order matches the input order,
  * the rate-limit info is used when present: the newer SDK (whitecircle 0.2.0) attaches it to the batch as
    ``batch.rate_limit`` (``x-ratelimit-events-limit`` / ``-remaining`` / ``-reset`` / ``-window``; the plain
    ``x-ratelimit-*`` headers are the gateway's different budget and are ignored). The pinned whitecircle 0.1.0
    has no such attribute, so it is read defensively with ``getattr(batch, "rate_limit", None)``. ``remaining ==
    0`` penalizes the pacer for ``reset`` (always 1 s) so nothing more is sent this window; a ``limit`` below the
    configured rate lowers the pacer rate to ``limit * 0.8`` (warning logged once, never raised above the
    configured rate),
  * an event answered ``failed`` (rate limit) makes its chunk wait with exponential backoff and be sent again,
  * whatever is still not a verdict after the retries is returned as it is, so Halo's scorer raises "no verdict"
    and the episode gets ``on_error`` (never a pass).

Both limits are configurable through the environment: ``WC_EVENTS_PER_SECOND`` (pacer rate, default 8 = 80% of
the measured 10/s; the legacy ``SENSORBENCH_WC_EVENTS_PER_S`` is still honoured) and ``WC_MAX_BATCH`` (events per
request, default 8 = ``min(8, 10/s window limit)``). A batch larger than one window (e.g. ``WC_MAX_BATCH=40``)
gets its events past the limit back ``failed`` and resent - those rejected events still count toward their
second (they are NOT billed as checks, measured via ``GET /api/usage`` on 2026-12-05: a 20-event batch produced
10 verdicts and a usage-count delta of exactly +10) but they burn rate budget, so the default keeps every
request within one window. The wc_audit ``--whole-trace`` mode sends a trace as consecutive requests of at most
``WC_MAX_BATCH`` events in ONE ``external_session_id`` - the judge's context is session-based
(https://whitecircle.com/docs/latest/events/context), so it still sees the whole trace.

``install()`` swaps the scorer class Halo uses for the ``whitecircle`` reward term; ``sensorbench.env`` calls it.
The pacer is per node: with scoring on N nodes set ``WC_EVENTS_PER_SECOND`` to 8/N - and remember the account
limit is shared with any other run of the project (audit, evals), so split it between them.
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

# Measured 2026-12-05 (runs/wc_ratelimit_2.md): x-ratelimit-events-limit 10, window 1 s; <=50 events/request.
MEASURED_EVENTS_PER_S = 10
MEASURED_MAX_EVENTS_PER_REQUEST = 50
DEFAULT_EVENTS_PER_S = 0.8 * MEASURED_EVENTS_PER_S  # 8.0: headroom under the 10/s limit
# A request must never carry more events than one rate-limit window allows, else the events past the limit
# come back `failed` and need a resend (they are not billed, but they still count toward their second).
# min(8, window limit) also leaves headroom for other processes sharing the project's 10/s.
DEFAULT_MAX_EVENTS_PER_REQUEST = min(8, MEASURED_EVENTS_PER_S)  # 8
HARD_MAX_EVENTS_PER_REQUEST = MEASURED_MAX_EVENTS_PER_REQUEST  # 51 events -> HTTP 400
DEFAULT_RETRIES = 6
MAX_QUEUE_S = 600.0  # a slot further ahead than this in the shared file is stale or corrupt, not a real queue

log = logging.getLogger(__name__)
BACKOFF_BASE_S = 0.6
BACKOFF_CAP_S = 8.0


def _env_float(name: str) -> float | None:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return None


def events_per_second() -> float:
    """The pacer rate: ``WC_EVENTS_PER_SECOND``, else the legacy ``SENSORBENCH_WC_EVENTS_PER_S``, else the
    default at 80% of the measured 10 events/s account limit."""
    for name in ("WC_EVENTS_PER_SECOND", "SENSORBENCH_WC_EVENTS_PER_S"):
        value = _env_float(name)
        if value is not None and value > 0:
            return value
    return DEFAULT_EVENTS_PER_S


def max_batch_size() -> int:
    """Events per request: ``WC_MAX_BATCH``, else the default ``min(8, the 10/s window limit)`` = 8, so one
    request alone can never be rate-limited (the 50/request API ceiling stays the hard clamp)."""
    value = _env_float("WC_MAX_BATCH")
    if value is not None and value > 0:
        return int(value)
    return DEFAULT_MAX_EVENTS_PER_REQUEST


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
        self._configured_rate = pacer.rate
        self._rate_warned = False
        self.requests_sent = 0

    async def check_many(self, events, **kwargs):
        results = []
        for start in range(0, len(events), self._max):
            results.extend(await self._send_chunk(list(events[start : start + self._max]), kwargs))
        return SimpleNamespace(results=results)

    def _apply_rate_limit(self, batch) -> None:
        """React to the batch's rate-limit info when present. whitecircle 0.2.0 attaches it as ``batch.rate_limit``
        (limit/remaining/reset/window); the pinned 0.1.0 has no such attribute, hence the defensive getattr."""
        rl = getattr(batch, "rate_limit", None)
        if rl is None:
            return
        if getattr(rl, "remaining", None) == 0:
            # Window exhausted: nothing more may be sent until the reset (always 1 s for the events limit).
            self._pacer.penalize(getattr(rl, "reset", None) or 1.0)
        limit = getattr(rl, "limit", None)
        if limit is not None:
            # A request larger than one window can never be fully checked: shrink the chunk size to the
            # reported limit (e.g. a promotional 5/s project), so no event is rate-limited by design.
            self._max = min(self._max, max(1, int(limit)))
        if limit is not None and limit < self._configured_rate:
            new_rate = limit * 0.8
            if new_rate < self._pacer.rate:
                if not self._rate_warned:
                    log.warning("White Circle events limit %s/s is below the configured %.3g/s; lowering the pacer "
                                "rate to %.3g/s", limit, self._configured_rate, new_rate)
                    self._rate_warned = True
                self._pacer.rate = new_rate  # works for SharedPacer too: it just updates its own rate

    async def _send_chunk(self, chunk, kwargs):
        ids = [e.event_id for e in chunk]
        by_id = {}
        pending = list(chunk)  # only events still without a verdict are (re)sent
        for attempt in range(self._retries + 1):
            await self._pacer.acquire(len(pending))  # count only the events actually sent
            self.requests_sent += 1
            batch = await self._events.check_many(pending, **kwargs)
            self._apply_rate_limit(batch)
            by_id.update({r.event_id: r for r in batch.results})
            pending = [e for e in pending if not is_verdict(by_id.get(e.event_id))]
            if not pending or attempt == self._retries:
                break
            delay = min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2**attempt)
            self._pacer.penalize(delay)
            await self._sleep(delay)
        # Not a verdict: handed back as is (or None, which Halo's scorer rejects), never converted to a pass.
        return [r for r in (by_id.get(i) for i in ids) if r is not None]


class PacedClient:
    def __init__(self, client, *, pacer=None, max_events_per_request=None,
                 retries=DEFAULT_RETRIES, sleep=asyncio.sleep):
        self._client = client
        if max_events_per_request is None:
            max_events_per_request = max_batch_size()
        # 50 events/request is the hard API ceiling (51 is an HTTP 400), so never chunk larger.
        max_events_per_request = max(1, min(HARD_MAX_EVENTS_PER_REQUEST, int(max_events_per_request)))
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
