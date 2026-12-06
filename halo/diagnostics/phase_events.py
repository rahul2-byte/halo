"""The ``log_phase_times`` line stream: a ``PHASE`` line as each phase opens and as it closes, a ``MICRO`` line per
micro-batch and a ``BATCH`` line per optimizer step. Each line is flushed as it is written, so a phase that never
closes still shows its opening line in the job log. Pure text, with no torch import."""

from collections.abc import Callable

from halo.log import info_logger

logger = info_logger(__name__)


def phase_opened_line(step: int, name: str) -> str:
    return f"PHASE step={step} name={name} start"


def phase_closed_line(step: int, name: str, seconds: float) -> str:
    return f"PHASE step={step} name={name} seconds={seconds:.3f}"


def micro_batch_line(step: int, index: int, rows: int, tokens: int, trained_tokens: int, width: int) -> str:
    return f"MICRO step={step} index={index} rows={rows} tokens={tokens} trained_tokens={trained_tokens} width={width}"


def batch_shape_line(
    step: int, rows: int, trained_rows: int, trained_tokens: int, row_len_max: int, row_len_mean: float
) -> str:
    return (
        f"BATCH step={step} rows={rows} trained_rows={trained_rows} trained_tokens={trained_tokens} "
        f"row_len_max={row_len_max} row_len_mean={row_len_mean:.1f}"
    )


class PhaseLines:
    """Logs each line at INFO, from the processes ``should_print`` allows (rank 0 in a trainer). The stream handler flushes
    each record as it is written."""

    def __init__(self, should_print: Callable[[], bool]) -> None:
        self._should_print = should_print

    def opened(self, step: int, name: str) -> None:
        self._write(phase_opened_line(step, name))

    def closed(self, step: int, name: str, seconds: float) -> None:
        self._write(phase_closed_line(step, name, seconds))

    def micro_batch(self, step: int, index: int, rows: int, tokens: int, trained_tokens: int, width: int) -> None:
        self._write(micro_batch_line(step, index, rows, tokens, trained_tokens, width))

    def batch_shape(
        self, step: int, rows: int, trained_rows: int, trained_tokens: int, row_len_max: int, row_len_mean: float
    ) -> None:
        self._write(batch_shape_line(step, rows, trained_rows, trained_tokens, row_len_max, row_len_mean))

    def _write(self, line: str) -> None:
        if self._should_print():
            logger.info(line)
