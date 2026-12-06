#!/usr/bin/env python
"""The phase timers' accounting (exclusive spans, the unaccounted remainder), the optimizer-side callback, the trainer
mixin's report over the ranks."""

from types import SimpleNamespace

import pytest
import torch

from halo.callbacks.phase_timer_callback import MICRO_STEP_END, PhaseTimerCallback
from halo.diagnostics import phase_timers
from halo.diagnostics.phase_timers import UNACCOUNTED, Phase, PhaseTimers
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.logprob_scoring import ChunkedGRPOLogprobsMixin, ProtectedTokenEntropyMixin
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer
from halo.trainers.grpo.phase_timing import PhaseTimedMixin
from tests.common.gloo import run_gloo_ranks


@pytest.fixture
def clock(monkeypatch):
    """A host clock the test steps by hand, and no GPU, so every mark is a clock reading."""
    now = [0.0]
    monkeypatch.setattr(phase_timers.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(phase_timers.torch.cuda, "is_available", lambda: False)
    return now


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


class _Loop:
    """What the mixin wraps: records the order of the inherited calls."""

    eval_clock = None

    def __init__(self):
        self.calls = []
        self.model = SimpleNamespace(training=True)
        self.callbacks = []

    def add_callback(self, callback):
        self.callbacks.append(callback)

    def training_step(self, model, inputs, num_items_in_batch=None):
        self.calls.append("training_step")
        return torch.tensor(1.0)

    def _compute_loss(self, model, inputs):
        self.calls.append("_compute_loss")
        return torch.tensor(2.0)

    def _finish_fsdp2_backward(self, model):
        self.calls.append("_finish_fsdp2_backward")

    def _get_per_token_logps_and_entropies(self, *args, **kwargs):
        self.calls.append("_get_per_token_logps_and_entropies")
        return torch.zeros(1), None, None

    def log(self, logs, start_time=None):
        self.calls.append("log")

    def evaluate(self, *args, **kwargs):
        """An eval round runs the loss forward and the post-backward completion the train step times."""
        self._compute_loss(None, None)
        self._finish_fsdp2_backward(None)
        self.eval_clock[0] += 5.0
        return {}


class _Timed(PhaseTimedMixin, _Loop):
    pass


def _timed(enabled: bool) -> _Timed:
    trainer = _Timed()
    trainer._log_phase_times = enabled
    trainer._configure_phase_timers()
    return trainer


def test_the_flag_off_keeps_the_loop_untouched(clock):
    trainer = _timed(False)
    logs = {}
    assert trainer.training_step(None, None).item() == 1.0
    trainer._compute_loss(None, None)
    trainer._finish_fsdp2_backward(None)
    trainer.log(logs)
    assert trainer.calls == ["training_step", "_compute_loss", "_finish_fsdp2_backward", "log"]
    assert not trainer._phase_timers.enabled and not trainer.callbacks and logs == {}


def test_the_flag_on_reports_each_wrapped_phase_at_the_next_log(clock):
    trainer = _timed(True)
    assert len(trainer.callbacks) == 1
    trainer._configure_phase_timers()
    assert len(trainer.callbacks) == 1, "idempotent"
    timers = trainer._phase_timers
    timers.begin_run()
    for name in ("training_step", "_compute_loss", "_finish_fsdp2_backward"):
        clock[0] += 1.0
        if name == "training_step":
            trainer.training_step(None, None)
        elif name == "_compute_loss":
            trainer._compute_loss(None, None)
        else:
            trainer._finish_fsdp2_backward(None)
    timers.finish_step()

    logs = {}
    trainer.log(logs)
    assert set(logs) == {
        f"phase_time/{phase}{suffix}"
        for phase in ("micro_step", "loss_forward", "post_backward_finish", UNACCOUNTED)
        for suffix in ("_s", "_max_s")
    }
    assert logs["phase_time/loss_forward_s"] == logs["phase_time/loss_forward_max_s"]
    assert trainer.calls[-1] == "log"


def _timed_run(trainer, clock, body) -> dict:
    timers = trainer._phase_timers
    timers.begin_run()
    body()
    clock[0] += 1.0
    timers.finish_step()
    return timers.drain()


def test_a_no_grad_scoring_pass_is_timed_as_no_grad_and_a_grad_pass_is_not(clock):
    trainer = _timed(True)

    def body():
        with torch.no_grad():
            trainer._get_per_token_logps_and_entropies(None, None, None, 1)
        trainer._get_per_token_logps_and_entropies(None, None, None, 1)

    report = _timed_run(trainer, clock, body)
    assert Phase.NO_GRAD in report and trainer.calls.count("_get_per_token_logps_and_entropies") == 2
    assert set(report) == {Phase.NO_GRAD, UNACCOUNTED}, "the grad-enabled loss forward opens no scoring span"


@pytest.mark.parametrize("outer", [Phase.NO_GRAD, Phase.NO_GRAD_REF])
def test_a_scoring_pass_inside_a_caller_timed_no_grad_phase_adds_no_span(clock, outer):
    """The environmental trainer wraps its recompute and reference passes in their own spans, which keep their names."""
    trainer = _timed(True)

    def body():
        with torch.no_grad(), trainer._phase_timers.span(outer):
            clock[0] += 2.0
            trainer._get_per_token_logps_and_entropies(None, None, None, 1)

    report = _timed_run(trainer, clock, body)
    assert report[outer] == 2.0 and {Phase.NO_GRAD, Phase.NO_GRAD_REF} & set(report) == {outer}


@pytest.mark.parametrize("trainer", [DistributedOnlineGRPOTrainer, DistributedAsyncEnvironmentalGRPOTrainer])
def test_the_timed_scorer_sits_ahead_of_the_chunked_one_that_never_calls_super(trainer):
    mro = trainer.__mro__
    assert mro.index(PhaseTimedMixin) < mro.index(ProtectedTokenEntropyMixin) < mro.index(ChunkedGRPOLogprobsMixin)
    assert (
        trainer._get_per_token_logps_and_entropies is not ChunkedGRPOLogprobsMixin._get_per_token_logps_and_entropies
    )


def test_a_scoring_pass_is_untouched_with_the_timers_off(clock):
    trainer = _timed(False)
    with torch.no_grad():
        trainer._get_per_token_logps_and_entropies(None, None, None, 1)
    assert trainer._phase_timers.drain() == {} and trainer.calls == ["_get_per_token_logps_and_entropies"]


def test_an_eval_log_reduces_nothing(clock):
    trainer = _timed(True)
    trainer.model.training = False
    logs = {}
    trainer.log(logs)
    assert logs == {} and trainer.calls == ["log"]


def test_an_eval_round_adds_no_span_to_the_next_drain_and_its_time_is_unaccounted(clock):
    trainer = _timed(True)
    trainer.eval_clock = clock
    timers = trainer._phase_timers
    timers.begin_run()
    trainer.training_step(None, None)
    trainer.evaluate()
    clock[0] += 1.0
    timers.finish_step()

    report = timers.drain()
    assert set(report) == {Phase.MICRO_STEP, UNACCOUNTED}, (
        "no loss_forward or post_backward_finish from the eval round"
    )
    assert report[UNACCOUNTED] == 6.0, "the eval round's 5 s plus the 1 s after it, in no phase"
    assert trainer.calls == ["training_step", "_compute_loss", "_finish_fsdp2_backward"]


def _reduce_worker(rank: int) -> None:
    now = [0.0]
    phase_timers.time.perf_counter = lambda: now[0]
    trainer = _timed(True)
    trainer._phase_timers.begin_run()
    with trainer._phase_timers.span("rollout", "host"):
        now[0] = 1.0 + 2.0 * rank
    trainer._phase_timers.finish_step()
    logs = {}
    trainer.log(logs)
    assert logs["phase_time/rollout_s"] == 2.0, "the rank mean of 1 s and 3 s"
    assert logs["phase_time/rollout_max_s"] == 3.0, "the slowest rank"


def test_the_report_is_the_rank_mean_and_the_slowest_rank():
    run_gloo_ranks(_reduce_worker, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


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


class _MicroLines:
    """Stands in for PhaseLines: records each MICRO line's fields."""

    def __init__(self):
        self.micro = []

    def micro_batch(self, step, index, rows, tokens, trained_tokens, width):
        self.micro.append((step, index, rows, tokens, trained_tokens, width))


class _PreparingLoop(_Loop):
    """The transformers step: it hands the dataloader's batch to ``_prepare_inputs``, which generates and scores it."""

    _packs_microbatches = False

    def __init__(self, prepared):
        super().__init__()
        self.prepared = prepared
        self.seen = []

    def training_step(self, model, inputs, num_items_in_batch=None):
        self.calls.append("training_step")
        self._prepare_inputs(inputs)
        return torch.tensor(1.0)

    def _prepare_inputs(self, generation_batch):
        self.seen.append(generation_batch)
        return self.prepared


class _TimedPreparing(PhaseTimedMixin, _PreparingLoop):
    pass


def _scored_micro_batch() -> dict:
    """Two rows: 5 prompt and 4 completion attention tokens, 2 trained tokens, padded to 3 + 4."""
    return {
        "prompt_ids": torch.zeros(2, 3, dtype=torch.long),
        "prompt_mask": torch.tensor([[1, 1, 0], [1, 1, 1]]),
        "completion_ids": torch.zeros(2, 4, dtype=torch.long),
        "completion_mask": torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0]]),
        "tool_mask": torch.tensor([[0, 1, 1, 0], [0, 0, 0, 0]]),
    }


def _preparing_trainer(prepared, *, enabled=True) -> _TimedPreparing:
    trainer = _TimedPreparing(prepared)
    trainer._log_phase_times = enabled
    trainer._configure_phase_timers()
    trainer._phase_lines = _MicroLines()
    trainer._phase_timers.begin_run()
    return trainer


def test_the_micro_line_reads_the_scored_batch_when_the_step_is_handed_the_raw_row_list(clock):
    """The environmental trainer's step receives the dataloader's list of rows; its scored batch is what the line counts."""
    trainer = _preparing_trainer(_scored_micro_batch())
    raw_rows = [{"prompt": "a"}, {"prompt": "b"}]
    trainer.training_step(None, raw_rows)
    assert trainer.seen == [raw_rows]
    assert trainer._phase_lines.micro == [(trainer._phase_timers.current_step, 1, 2, 9, 2, 7)]


def test_each_training_micro_batch_gets_its_own_index(clock):
    trainer = _preparing_trainer(_scored_micro_batch())
    trainer.training_step(None, [{"prompt": "a"}])
    trainer.training_step(None, [{"prompt": "b"}])
    assert [line[1] for line in trainer._phase_lines.micro] == [1, 2]


def test_an_eval_batch_gets_no_micro_line_and_takes_no_index(clock):
    trainer = _preparing_trainer(_scored_micro_batch())
    trainer.model.training = False
    trainer.training_step(None, [{"prompt": "a"}])
    assert trainer._phase_lines.micro == []
    assert trainer._phase_timers.next_micro_batch() == 1


def test_packed_micro_batches_are_not_counted_from_the_round_batch(clock):
    trainer = _preparing_trainer(_scored_micro_batch())
    trainer._packs_microbatches = True
    trainer.training_step(None, [{"prompt": "a"}])
    assert trainer._phase_lines.micro == []


def test_the_flag_off_never_reads_the_prepared_batch(clock):
    trainer = _preparing_trainer(_scored_micro_batch(), enabled=False)
    trainer.training_step(None, [{"prompt": "a"}])
    assert trainer._phase_lines.micro == [] and trainer.seen


def test_recording_a_raw_row_list_fails_loud(clock):
    trainer = _preparing_trainer(_scored_micro_batch())
    with pytest.raises(TypeError, match="scored micro-batch"):
        trainer._record_micro_batch([{"prompt": "a"}])
