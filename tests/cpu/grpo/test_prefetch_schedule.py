#!/usr/bin/env python
"""The prefetch batch schedule is pure Python: every batch is rolled out once, ahead of its step, in order."""

import importlib.util
import sys
from pathlib import Path

import pytest

# Loaded by path: the module is stdlib-only, and this keeps the test runnable where ``import halo`` (torch) is not.
_PATH = Path(__file__).resolve().parents[3] / "halo/trainers/grpo/environmental/prefetch_schedule.py"
_SPEC = importlib.util.spec_from_file_location("prefetch_schedule_under_test", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
BatchLookahead, PrefetchSchedule = _MODULE.BatchLookahead, _MODULE.PrefetchSchedule


def _simulate(batches: int, depth: int, limit: int | None = None, resumed: int = 0, repeat: int = 1):
    """Drive the schedule as the trainer does: returns (batch trained per step, submissions in order)."""
    items = [b for b in range(batches) for _ in range(repeat)]
    lookahead = BatchLookahead(iter(items), repeat)
    schedule = PrefetchSchedule(limit=batches if limit is None else limit, next_submit=resumed)
    pending = list(range(resumed))
    submitted = list(range(resumed))
    trained = []
    for step in range(batches):
        for _ in range(repeat):
            next(lookahead)
        if pending:
            trained.append(pending.pop(0))
        else:
            trained.append(step)  # collected synchronously
        schedule.finish_step()
        lookahead.forget_before(schedule.cursor)
        for index in schedule.to_submit(len(pending), depth):
            if lookahead.peek(index) is None:
                break
            pending.append(index)
            submitted.append(index)
            schedule.mark_submitted(index)
        assert len(pending) == min(depth, batches - step - 1), "the pipeline holds depth rounds, none past the end"
    return trained, submitted, pending


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("repeat", [1, 2])
def test_cold_start_trains_each_batch_once_in_order_and_submits_each_once(depth, repeat):
    trained, submitted, pending = _simulate(7, depth, repeat=repeat)
    assert trained == list(range(7))
    assert submitted == list(range(1, 7)), "the cold step's own batch is never submitted"
    assert pending == [], "the last step leaves nothing in flight"


@pytest.mark.parametrize("depth", [1, 2])
def test_a_resume_with_its_saved_rounds_trains_what_an_uninterrupted_run_does(depth):
    """Saved at a step boundary the pipeline holds the next ``depth`` batches; the dataloader restarts at the first."""
    total, saved_at = 9, 4
    whole, _, _ = _simulate(total, depth)
    resumed, submitted, pending = _simulate(total - saved_at, depth, resumed=depth)
    assert [saved_at + b for b in resumed] == whole[saved_at:]
    assert submitted == list(range(total - saved_at)), "each remaining batch is submitted once, saved rounds first"
    assert pending == []


def test_a_resume_with_fewer_rounds_than_the_depth_collects_nothing_twice():
    trained, submitted, _ = _simulate(6, depth=3, resumed=1)
    assert trained == list(range(6))
    assert submitted == list(range(6))


def test_the_limit_stops_submission_past_the_last_step():
    assert list(PrefetchSchedule(limit=5, next_submit=3).to_submit(inflight=0, depth=3)) == [3, 4]
    assert list(PrefetchSchedule(limit=5, next_submit=5).to_submit(inflight=0, depth=3)) == []
    assert list(PrefetchSchedule(limit=None, next_submit=5).to_submit(inflight=1, depth=3)) == [5, 6]


def test_a_new_epoch_numbers_batches_from_zero_and_spends_the_limit():
    schedule = PrefetchSchedule(limit=10)
    for _ in range(4):
        schedule.finish_step()
    schedule.start_epoch()
    assert (schedule.cursor, schedule.next_submit, schedule.limit) == (0, 0, 6)
    assert list(schedule.to_submit(0, 2)) == [0, 1]


def test_lookahead_yields_every_item_unchanged_and_in_order_after_peeking():
    lookahead = BatchLookahead(iter("aabbcc"), repeat=2)
    assert lookahead.peek(2) == "c" and lookahead.peek(1) == "b" and lookahead.peek(3) is None
    assert list(lookahead) == list("aabbcc")


def test_peek_after_the_window_was_drawn_still_sees_the_batch():
    """The loop draws a whole accumulation window of batches before the first trains."""
    lookahead = BatchLookahead(iter("aabbcc"), repeat=1)
    assert [next(lookahead) for _ in range(3)] == ["a", "a", "b"]
    assert lookahead.peek(2) == "b"
    lookahead.forget_before(3)
    assert lookahead.peek(2) is None


def test_lookahead_ends_when_the_source_does():
    lookahead = BatchLookahead(iter([1]), repeat=1)
    assert lookahead.peek(5) is None
    assert next(lookahead) == 1
    with pytest.raises(StopIteration):
        next(lookahead)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
