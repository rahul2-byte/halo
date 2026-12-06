"""The on-policy GRPO trainers' phase timers: the spans around the step loop's phases and their report at each log."""

from typing import TYPE_CHECKING

import torch

from halo.callbacks.phase_timer_callback import MICRO_STEP_END, PhaseTimerCallback
from halo.diagnostics.diagnostic_guard import DiagnosticGuard
from halo.diagnostics.micro_batch_shape import micro_batch_shape
from halo.diagnostics.phase_events import PhaseLines
from halo.diagnostics.phase_timers import Phase, PhaseTimers
from halo.runtime.ranks import is_global_main_process
from halo.trainers.metrics.world_metrics import WorldMetrics

if TYPE_CHECKING:
    from halo.trainers.grpo.environmental.step_batch import StepRows

PHASE_TIME_PREFIX = "phase_time/"


class PhaseTimedMixin:
    """Mixed in ahead of ``ProtectedTokenEntropyMixin`` (the chunked scorer behind it never calls ``super()``) and of
    ``DistributedTrainerMixin`` and ``DecoupledCompletionsLogMixin``, so its ``training_step`` and ``log`` wrap theirs.
    The host provides ``_log_phase_times`` before :meth:`_configure_phase_timers` runs."""

    _log_phase_times = False
    # Shared while disabled: a disabled timer holds no state.
    _phase_timers = PhaseTimers(enabled=False)
    _phase_lines: PhaseLines | None = None
    _shape_lines: DiagnosticGuard | None = None

    def _configure_phase_timers(self) -> None:
        """Idempotent. Needs the callback handler, so it runs after TRL's constructor. Rank 0 prints the PHASE, MICRO
        and BATCH lines; every rank times its spans."""
        if not self._log_phase_times or self._phase_timers.enabled:
            return
        self._phase_lines = PhaseLines(is_global_main_process)
        self._phase_timers = PhaseTimers(enabled=True, lines=self._phase_lines)
        self._phase_metrics = WorldMetrics()
        self._shape_lines = DiagnosticGuard("MICRO and BATCH")
        self.add_callback(PhaseTimerCallback(self._phase_timers))

    def training_step(self, model, inputs, num_items_in_batch=None):
        """The span holds the generation round a window's first micro-step triggers, whose own spans nest in it, so
        what it reports is the backward and the rest of the step's body."""
        with self._phase_timers.span(Phase.MICRO_STEP):
            loss = super().training_step(model, inputs, num_items_in_batch)
        self._phase_timers.checkpoint(MICRO_STEP_END)
        return loss

    def _prepare_inputs(self, generation_batch):
        """Transformers' training step calls this on the dataloader's batch, which GRPO trainers hold as a list of rows
        before any generation. Its result is the scored micro-batch, the one the MICRO line describes."""
        prepared = super()._prepare_inputs(generation_batch)
        # A training micro-batch only: eval rounds are not timed as steps. Packed micro-batches get their slot view
        # from the packing mixin after this returns, so the batch here is the whole round, not the slot.
        if self._phase_timers.enabled and self.model.training and not self._packs_microbatches:
            self._shape_lines.run(self._record_micro_batch, prepared)
        return prepared

    def _record_micro_batch(self, batch) -> None:
        """One MICRO line per micro-batch: its rows, its real and trained tokens, and the padded width it runs at, so a
        micro-batch that pads to a long row shows as ``tokens`` far below ``width``. Reads the batch, so it syncs."""
        index = self._phase_timers.next_micro_batch()
        shape = micro_batch_shape(batch)
        self._phase_lines.micro_batch(
            self._phase_timers.current_step,
            index,
            shape.rows,
            shape.tokens,
            shape.trained_tokens,
            shape.width,
        )

    def _record_batch_shape(self, step: "StepRows") -> None:
        """One BATCH line per optimizer step, over this rank's rows: all rows, the rows that train a token, the loss
        tokens of those, and the attention-valid length of the trained rows. Called only when the timers are on."""
        self._shape_lines.run(self._write_batch_shape, step)

    def _write_batch_shape(self, step: "StepRows") -> None:
        row_lengths = step.prompt_mask.sum(dim=1) + step.completion_mask.sum(dim=1)
        trained = step.tool_mask.sum(dim=1) > 0
        trained_lengths = row_lengths[trained]
        trained_rows = int(trained.sum())
        has_rows = trained_rows > 0
        self._phase_lines.batch_shape(
            self._phase_timers.current_step,
            step.prompt_ids.size(0),
            trained_rows,
            int(step.tool_mask.sum()),
            int(trained_lengths.max()) if has_rows else 0,
            float(trained_lengths.float().mean()) if has_rows else 0.0,
        )

    def evaluate(self, *args, **kwargs):
        """COLLECTIVE. An eval round's spans are not the train step's: its wall time lands in ``unaccounted``."""
        with self._phase_timers.suspended():
            return super().evaluate(*args, **kwargs)

    def _get_per_token_logps_and_entropies(self, *args, **kwargs):
        """A no-grad scoring pass is timed as ``no_grad`` where nothing around it already times one: TRL's old and
        reference passes run inside its round build, while the environmental trainer wraps its own."""
        if torch.is_grad_enabled() or self._phase_timers.is_open(Phase.NO_GRAD, Phase.NO_GRAD_REF):
            return super()._get_per_token_logps_and_entropies(*args, **kwargs)
        with self._phase_timers.span(Phase.NO_GRAD):
            return super()._get_per_token_logps_and_entropies(*args, **kwargs)

    def _compute_loss(self, model, inputs):
        with self._phase_timers.span(Phase.LOSS_FORWARD):
            return super()._compute_loss(model, inputs)

    def _finish_fsdp2_backward(self, model) -> None:
        with self._phase_timers.span(Phase.POST_BACKWARD_FINISH):
            super()._finish_fsdp2_backward(model)

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        """COLLECTIVE in train mode with the timers on: the phases since the last log are reduced over the ranks."""
        if self._phase_timers.enabled and self.model.training:
            logs.update(self._reduce_phase_times())
        with self._phase_timers.span(Phase.LOG_EMIT, "host"):
            super().log(logs, start_time)

    def _reduce_phase_times(self) -> dict[str, float]:
        for phase, seconds in self._phase_timers.drain().items():
            self._phase_metrics.mean(f"{PHASE_TIME_PREFIX}{phase}_s", seconds)
            self._phase_metrics.maximum(f"{PHASE_TIME_PREFIX}{phase}_max_s", seconds)
        return self._phase_metrics.flush(
            key_mismatch_error=lambda keys_by_rank: RuntimeError(
                f"Phase-time keys differ across ranks: {keys_by_rank}. Every rank must run each timed span, since log "
                f"reduces each phase over the world."
            )
        )
