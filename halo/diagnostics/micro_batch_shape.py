"""Row, token and width counts of one scored micro-batch, for the MICRO phase line. Torch-free: it reads only ``size``,
``sum`` and ``int`` on each field, so a test can check it with stubs."""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class MicroBatchShape:
    rows: int
    tokens: int
    trained_tokens: int
    width: int


def micro_batch_shape(batch: Mapping) -> MicroBatchShape:
    """Counts of a scored micro-batch: rows, real tokens (prompt plus completion attention), trained tokens
    (``tool_mask``) and the padded width. Each ``sum`` is read on the host, so the call syncs. Raises TypeError for
    anything but a mapping of fields: the generation batch a trainer receives before scoring is a list of rows."""
    if not isinstance(batch, Mapping):
        raise TypeError(
            f"micro_batch_shape needs the scored micro-batch (a mapping of tensors), got {type(batch).__name__}; "
            "read it after the trainer's _prepare_inputs, not from the raw dataloader batch."
        )
    prompt_ids = batch["prompt_ids"]
    completion_ids = batch["completion_ids"]
    return MicroBatchShape(
        rows=int(prompt_ids.size(0)),
        tokens=int(batch["prompt_mask"].sum()) + int(batch["completion_mask"].sum()),
        trained_tokens=int(batch["tool_mask"].sum()),
        width=int(prompt_ids.size(1)) + int(completion_ids.size(1)),
    )
