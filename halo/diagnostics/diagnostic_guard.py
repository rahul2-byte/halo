"""Runs one diagnostic line writer so that a failure in it cannot end the run. The first exception logs one warning and
turns the writer off for the rest of the run. Torch-free, so a test can check it with plain callables."""

import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


class DiagnosticGuard:
    def __init__(self, label: str) -> None:
        self.label = label
        self.enabled = True

    def run(self, write: Callable[..., Any], *args: Any) -> None:
        if not self.enabled:
            return
        try:
            write(*args)
        except Exception as exc:
            self.enabled = False
            logger.warning(
                "%s lines are off for the rest of this run after %s: %s. PHASE timing continues.",
                self.label,
                type(exc).__name__,
                exc,
            )
