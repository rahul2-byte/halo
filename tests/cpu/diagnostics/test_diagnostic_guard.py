"""halo/diagnostics/diagnostic_guard.py: a failing MICRO/BATCH writer logs one warning and is off for the rest of the run.

Loaded by file path, so the test needs no torch and runs on the laptop as well as in the image."""

import importlib.util
import logging
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("diagnostic_guard", ROOT / "halo" / "diagnostics" / "diagnostic_guard.py")
diagnostic_guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(diagnostic_guard)
DiagnosticGuard = diagnostic_guard.DiagnosticGuard


def test_a_healthy_writer_runs_with_its_arguments_and_stays_on():
    seen = []
    guard = DiagnosticGuard("MICRO")
    guard.run(lambda *args: seen.append(args), 1, "a")
    guard.run(lambda *args: seen.append(args), 2, "b")
    assert seen == [(1, "a"), (2, "b")]
    assert guard.enabled


def test_a_failing_writer_logs_one_warning_with_the_exception_and_turns_off(caplog):
    def broken(_batch):
        raise TypeError("list indices must be integers or slices, not str")

    guard = DiagnosticGuard("MICRO and BATCH")
    with caplog.at_level(logging.WARNING):
        guard.run(broken, [{"prompt": "a"}])  # must not raise
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "MICRO and BATCH lines are off" in message
    assert "TypeError: list indices must be integers or slices, not str" in message
    assert "PHASE timing continues" in message
    assert not guard.enabled


def test_once_off_the_writer_is_not_called_again_and_no_more_warnings_are_logged(caplog):
    calls = []

    def flaky(n):
        calls.append(n)
        if n == 1:
            raise ValueError("bad shape")

    guard = DiagnosticGuard("BATCH")
    with caplog.at_level(logging.WARNING):
        for n in (1, 2, 3):
            guard.run(flaky, n)
    assert calls == [1]
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1


def test_an_interrupt_is_not_swallowed():
    def interrupted():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        DiagnosticGuard("MICRO").run(interrupted)
