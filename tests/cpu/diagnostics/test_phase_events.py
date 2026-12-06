"""The ``log_phase_times`` line stream: the exact text of each line the job log is grepped for, logged at INFO, and only from the process the writer
allows."""

import logging

from halo.diagnostics import phase_events
from halo.diagnostics.phase_events import PhaseLines


def test_the_phase_lines_read_as_the_log_is_grepped():
    assert phase_events.phase_opened_line(3, "rollout") == "PHASE step=3 name=rollout start"
    assert phase_events.phase_closed_line(3, "rollout", 73.0) == "PHASE step=3 name=rollout seconds=73.000"
    assert phase_events.phase_closed_line(1, "sync", 0.0123456) == "PHASE step=1 name=sync seconds=0.012"


def test_the_micro_batch_and_batch_shape_lines_name_every_field():
    assert phase_events.micro_batch_line(2, 5, 1, 1500, 900, 8192) == (
        "MICRO step=2 index=5 rows=1 tokens=1500 trained_tokens=900 width=8192"
    )
    assert phase_events.batch_shape_line(2, 40, 32, 60000, 4096, 1875.5) == (
        "BATCH step=2 rows=40 trained_rows=32 trained_tokens=60000 row_len_max=4096 row_len_mean=1875.5"
    )


def test_each_line_is_logged_at_info_in_order(caplog):
    lines = PhaseLines(lambda: True)
    with caplog.at_level(logging.INFO, logger=phase_events.logger.name):
        lines.opened(1, "rollout")
        lines.closed(1, "rollout", 2.0)
    assert [record.getMessage() for record in caplog.records] == [
        "PHASE step=1 name=rollout start",
        "PHASE step=1 name=rollout seconds=2.000",
    ]


def test_only_the_allowed_process_logs(caplog):
    with caplog.at_level(logging.INFO, logger=phase_events.logger.name):
        PhaseLines(lambda: False).opened(1, "optimizer")
        PhaseLines(lambda: False).micro_batch(1, 1, 1, 10, 5, 16)
    assert caplog.records == []
