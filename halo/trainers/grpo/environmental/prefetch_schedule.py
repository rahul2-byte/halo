"""Which dataset batch each prefetch round carries, so every batch trains once and in order. Pure Python."""

from collections import deque
from collections.abc import Iterable, Iterator
from hashlib import blake2b
from typing import Any

# The ids a step's log line carries: enough to tell two consecutive batches apart.
LOGGED_PROMPT_IDS = 3


def prompt_ids(prompts: Iterable[str], count: int = LOGGED_PROMPT_IDS) -> list[str]:
    """Short stable ids of the first ``count`` distinct prompts (a round repeats each one ``num_generations`` times)."""
    ids: list[str] = []
    for prompt in prompts:
        prompt_id = blake2b(prompt.encode(), digest_size=4).hexdigest()
        if prompt_id not in ids:
            ids.append(prompt_id)
            if len(ids) == count:
                break
    return ids


class BatchLookahead:
    """The epoch iterator, with the batch a number of generation rounds ahead readable before its step draws it.

    A generation batch arrives ``repeat`` times in a row (TRL's ``steps_per_generation * num_iterations``), so batch
    ``j`` is the item at position ``j * repeat``. Items are yielded unchanged and in order.
    """

    def __init__(self, source: Iterator, repeat: int = 1):
        self._source = source
        self._repeat = repeat
        self._ahead: deque = deque()
        self._firsts: dict[int, Any] = {}
        self._pulled = 0
        self._exhausted = False

    @property
    def source(self) -> Iterator:
        return self._source

    def __iter__(self) -> "BatchLookahead":
        return self

    def __next__(self):
        if not self._ahead:
            self._pull()
        return self._ahead.popleft()

    def peek(self, batch: int):
        """Generation batch ``batch`` of this iterator, or ``None`` past its end."""
        while batch not in self._firsts and not self._exhausted and self._pulled <= batch * self._repeat:
            if not self._try_pull():
                break
        return self._firsts.get(batch)

    def forget_before(self, batch: int) -> None:
        for stale in [index for index in self._firsts if index < batch]:
            del self._firsts[stale]

    def _try_pull(self) -> bool:
        try:
            self._pull()
        except StopIteration:
            return False
        return True

    def _pull(self) -> None:
        try:
            item = next(self._source)
        except StopIteration:
            self._exhausted = True
            raise
        if self._pulled % self._repeat == 0:
            self._firsts[self._pulled // self._repeat] = item
        self._pulled += 1
        self._ahead.append(item)


class PrefetchSchedule:
    """Batch indices local to one epoch iterator. Step ``n`` trains batch ``n``, collected ahead of it when its round is
    in the pipeline, and then tops the pipeline up with the next batches, so the pipeline holds batches
    ``n + 1 .. n + depth`` once step ``n`` ends and no batch is submitted twice.

    ``next_submit`` is the next batch to submit; ``limit`` is the count of batches the run still trains (``None``:
    unbounded), so the last steps submit nothing no step will train.
    """

    def __init__(self, limit: int | None = None, next_submit: int = 0):
        self.limit = limit
        self.cursor = 0
        self.next_submit = next_submit

    def finish_step(self) -> None:
        self.cursor += 1
        self.next_submit = max(self.next_submit, self.cursor)

    def to_submit(self, inflight: int, depth: int) -> range:
        """The batches to submit after a step, which have a step left to train them."""
        stop = self.next_submit + max(depth - inflight, 0)
        if self.limit is not None:
            stop = min(stop, self.limit)
        return range(self.next_submit, max(stop, self.next_submit))

    def mark_submitted(self, batch: int) -> None:
        self.next_submit = batch + 1

    def start_epoch(self) -> None:
        """A new epoch iterator numbers its batches from zero; the batches the finished one trained leave the limit."""
        if self.limit is not None:
            self.limit = max(self.limit - self.cursor, 0)
        self.cursor = 0
        self.next_submit = 0
