"""A host clock a test steps by hand, with no GPU, so every phase mark is a clock reading. Targets are strings, so this
module imports no halo code: the import happens only when a test asks for the fixture."""

import pytest


@pytest.fixture
def clock(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("halo.diagnostics.phase_timers.time.perf_counter", lambda: now[0])
    monkeypatch.setattr("halo.diagnostics.phase_timers.torch.cuda.is_available", lambda: False)
    return now
