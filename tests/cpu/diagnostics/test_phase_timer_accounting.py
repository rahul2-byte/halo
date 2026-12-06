"""halo/diagnostics/phase_timers.py and the phase callback: exclusive spans, the unaccounted remainder, the per-step
report, and the PHASE lines as each span opens and closes. Torch-free apart from the stubbed clock."""

import pytest

from halo.callbacks.phase_timer_callback import MICRO_STEP_END, PhaseTimerCallback
from halo.diagnostics import phase_timers
from halo.diagnostics.phase_timers import UNACCOUNTED, Phase, PhaseTimers


def test_a_disabled_timer_takes_no_mark_and_reports_nothing(monkeypatch):
    def forbidden():
        raise AssertionError("a disabled timer took a mark")

    monkeypatch.setattr(phase_timers, "mark_boundary", forbidden)
    monkeypatch.setattr(phase_timers.time, "perf_counter", forbidden)
    timers = PhaseTimers(enabled=False)
    with timers.span("micro_step"):
        timers.checkpoint(MICRO_STEP_END)
    timers.since(MICRO_STEP_END, "reduce")
    timers.begin_run()
    timers.finish_step()
    assert timers.span("a") is timers.span("b"), "the shared no-op, not an allocation per span"
    assert timers.drain() == {}


def test_a_suspended_timer_records_no_span_but_the_wall_time_counts(clock):
    timers = PhaseTimers(enabled=True)
    timers.begin_run()
    with timers.suspended():
        with timers.span("loss_forward"):
            clock[0] = 4.0
        timers.checkpoint(MICRO_STEP_END)
    clock[0] = 6.0
    timers.finish_step()

    assert timers.drain() == {UNACCOUNTED: 6.0}
    with timers.span("loss_forward"):
        pass
    assert "loss_forward" in {span.name for span in timers._spans}, "recording resumes after the block"


def test_a_span_reports_its_time_less_the_spans_nested_in_it(clock):
    timers = PhaseTimers(enabled=True)
    timers.begin_run()
    clock[0] = 1.0
    with timers.span("micro_step"):
        clock[0] = 2.0
        with timers.span("rollout", "host"):
            clock[0] = 5.0
        clock[0] = 6.0
    clock[0] = 10.0
    timers.finish_step()

    report = timers.drain()
    assert report["rollout"] == 3.0
    assert report["micro_step"] == 2.0, "5 s inside the span, 3 of them the rollout's"
    assert report[UNACCOUNTED] == 5.0, "10 s of wall time, 5 s in spans"


@pytest.mark.parametrize(("timed", "untimed_seconds"), [(("rollout", "build"), 0.0), (("rollout",), 4.0)])
def test_unaccounted_shows_a_phase_nobody_timed(clock, timed, untimed_seconds):
    """Both steps run two 4 s phases; the second times only one of them."""
    timers = PhaseTimers(enabled=True)
    timers.begin_run()
    for name in ("rollout", "build"):
        if name in timed:
            with timers.span(name):
                clock[0] += 4.0
        else:
            clock[0] += 4.0
    timers.finish_step()
    assert timers.drain()[UNACCOUNTED] == untimed_seconds


def test_the_report_is_per_step_and_resets(clock):
    timers = PhaseTimers(enabled=True)
    timers.begin_run()
    for _ in range(2):
        with timers.span("optimizer"):
            clock[0] += 2.0
        timers.finish_step()
    assert timers.drain()["optimizer"] == 2.0
    assert timers.drain() == {}, "drained spans and steps are gone"


def test_nothing_is_reported_before_a_step_ends(clock):
    timers = PhaseTimers(enabled=True)
    with timers.span("rollout"):
        clock[0] = 1.0
    assert timers.drain() == {}


def test_the_callback_times_the_reduce_and_the_optimizer_between_the_micro_steps_and_the_step_end(clock):
    timers = PhaseTimers(enabled=True)
    callback = PhaseTimerCallback(timers)
    callback.on_train_begin(None, None, None)
    clock[0] = 3.0
    timers.checkpoint(MICRO_STEP_END)
    clock[0] = 4.5
    callback.on_pre_optimizer_step(None, None, None)
    clock[0] = 8.5
    callback.on_optimizer_step(None, None, None)
    clock[0] = 9.0
    callback.on_step_end(None, None, None)

    report = timers.drain()
    assert report["reduce"] == 1.5
    assert report["optimizer"] == 4.0
    assert report[UNACCOUNTED] == 9.0 - 5.5


class _RecordingLines:
    """The line sink a timer prints to, recording each event in the order it happens."""

    def __init__(self):
        self.events: list[tuple] = []

    def opened(self, step, name):
        self.events.append(("opened", step, name))

    def closed(self, step, name, seconds):
        self.events.append(("closed", step, name, seconds))


def test_each_span_prints_its_opening_and_its_closing_as_it_happens(clock):
    lines = _RecordingLines()
    timers = PhaseTimers(enabled=True, lines=lines)
    timers.begin_run()
    with timers.span("micro_step"):
        clock[0] = 1.0
        with timers.span("rollout", "host"):
            clock[0] = 4.0
        assert lines.events == [("opened", 1, "micro_step"), ("opened", 1, "rollout"), ("closed", 1, "rollout", 3.0)]
    timers.finish_step()
    assert lines.events[-1] == ("closed", 1, "micro_step", 4.0), "the closing line carries the inclusive time"

    with timers.span("optimizer"):
        pass
    assert lines.events[-2:] == [("opened", 2, "optimizer"), ("closed", 2, "optimizer", 0.0)], "numbered from one"


def test_a_checkpointed_phase_announces_its_start_and_prints_its_close_at_since(clock):
    lines = _RecordingLines()
    timers = PhaseTimers(enabled=True, lines=lines)
    timers.begin_run()
    timers.checkpoint(MICRO_STEP_END)
    clock[0] = 2.5
    timers.announce(Phase.OPTIMIZER)
    assert lines.events == [("opened", 1, "optimizer")]
    timers.since(MICRO_STEP_END, Phase.REDUCE)
    assert lines.events[-1] == ("closed", 1, "reduce", 2.5)


def test_a_suspended_block_prints_no_span_line(clock):
    lines = _RecordingLines()
    timers = PhaseTimers(enabled=True, lines=lines)
    timers.begin_run()
    with timers.suspended():
        with timers.span("loss_forward"):
            clock[0] = 4.0
        timers.announce(Phase.OPTIMIZER)
    assert lines.events == []


def test_the_micro_batch_index_restarts_with_each_optimizer_step(clock):
    timers = PhaseTimers(enabled=True)
    timers.begin_run()
    assert [timers.next_micro_batch(), timers.next_micro_batch()] == [1, 2]
    timers.finish_step()
    assert timers.current_step == 2
    assert timers.next_micro_batch() == 1

