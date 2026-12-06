"""Client deadline for a Modal eval container.

Modal's timeout counts from container start (image pull and boot included), not from the first request. A deadline
measured from the eval's own start therefore outlives the container: Modal kills it first and anything not yet
uploaded is lost. This module computes the seconds left before ``container_start + timeout - margin``.
"""
from __future__ import annotations

import argparse
import math
import time

DEFAULT_MARGIN_S = 240.0


def client_deadline_s(timeout_s: float, container_start: float, now: float, margin_s: float = DEFAULT_MARGIN_S,
                      cap_s: float | None = None) -> float:
    """Seconds from ``now`` that the eval may keep starting or continuing episodes.

    The deadline ends ``margin_s`` before ``container_start + timeout_s``. ``cap_s`` (an explicit EVAL_DEADLINE_S)
    can only lower it. Never negative."""
    left = container_start + timeout_s - margin_s - now
    if cap_s is not None:
        left = min(left, cap_s)
    return max(0.0, left)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Print the eval deadline in whole seconds.")
    ap.add_argument("--container-start", type=float, required=True, help="container start, epoch seconds")
    ap.add_argument("--timeout-s", type=float, required=True, help="Modal timeout for the container, seconds")
    ap.add_argument("--margin-s", type=float, default=DEFAULT_MARGIN_S)
    ap.add_argument("--cap-s", type=float, default=None, help="explicit EVAL_DEADLINE_S; only lowers the result")
    ap.add_argument("--now", type=float, default=None, help="epoch seconds (default: current time)")
    a = ap.parse_args(argv)
    now = time.time() if a.now is None else a.now
    left = client_deadline_s(a.timeout_s, a.container_start, now, a.margin_s, a.cap_s)
    print(math.floor(left))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
