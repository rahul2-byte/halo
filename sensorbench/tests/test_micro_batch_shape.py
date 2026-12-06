"""halo/diagnostics/micro_batch_shape.py: the MICRO line's counts, checked with stub fields (no torch needed).

The in-image test (tests/cpu/trainers/test_phase_timers.py) checks the same counts on real tensors through the trainer.
"""

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "micro_batch_shape", ROOT / "halo" / "diagnostics" / "micro_batch_shape.py"
)
micro_batch_shape_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(micro_batch_shape_mod)
micro_batch_shape = micro_batch_shape_mod.micro_batch_shape


class Field:
    """A 2-D stub with the two methods the counts read: ``size`` and ``sum``."""

    def __init__(self, rows):
        self.rows = rows

    def size(self, dim):
        return len(self.rows) if dim == 0 else len(self.rows[0])

    def sum(self):
        return sum(sum(row) for row in self.rows)


def _scored_batch():
    """The same two-row micro-batch the in-image test uses: 5 prompt and 4 completion attention tokens, 2 trained."""
    return {
        "prompt_ids": Field([[0, 0, 0], [0, 0, 0]]),
        "prompt_mask": Field([[1, 1, 0], [1, 1, 1]]),
        "completion_ids": Field([[0, 0, 0, 0], [0, 0, 0, 0]]),
        "completion_mask": Field([[1, 1, 1, 0], [1, 0, 0, 0]]),
        "tool_mask": Field([[0, 1, 1, 0], [0, 0, 0, 0]]),
    }


def test_rows_tokens_trained_tokens_and_padded_width_of_a_scored_micro_batch():
    shape = micro_batch_shape(_scored_batch())
    assert (shape.rows, shape.tokens, shape.trained_tokens, shape.width) == (2, 9, 2, 7)


def test_a_one_row_batch_counts_its_own_width_not_the_round_width():
    batch = _scored_batch()
    batch["prompt_ids"] = Field([[0, 0]])
    batch["prompt_mask"] = Field([[1, 0]])
    batch["completion_ids"] = Field([[0, 0, 0, 0, 0]])
    batch["completion_mask"] = Field([[1, 1, 0, 0, 0]])
    batch["tool_mask"] = Field([[0, 0, 0, 0, 0]])
    shape = micro_batch_shape(batch)
    assert (shape.rows, shape.tokens, shape.trained_tokens, shape.width) == (1, 3, 0, 7)


def test_the_raw_row_list_the_dataloader_yields_is_refused_with_the_remedy():
    raw_rows = [{"prompt": "a"}, {"prompt": "b"}]
    with pytest.raises(TypeError, match="scored micro-batch"):
        micro_batch_shape(raw_rows)


def test_a_missing_field_fails_loud():
    batch = _scored_batch()
    del batch["tool_mask"]
    with pytest.raises(KeyError):
        micro_batch_shape(batch)
