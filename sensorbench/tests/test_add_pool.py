"""add_pool.py: a pool item must come from a train-only source and must not be an eval id."""

from sensorbench.scripts import add_pool as A
from sensorbench.scripts import freeze_questions as F


def _it(**kw):
    base = {"source": "v3_train", "seed": 18210, "source_item_id": "ms-easy-018210"}
    base.update(kw)
    return base


def test_train_only_v3_item_passes():
    assert A._source_problem(_it(), set(), {"ms-easy-018210"}, set()) is None


def test_eval_range_seed_is_refused():
    why = A._source_problem(_it(seed=F.EVAL_SEED_FLOOR + 1), set(), {"ms-easy-018210"}, set())
    assert why == "source seed in eval range"


def test_non_train_source_is_refused():
    assert A._source_problem(_it(source="eval_v1"), set(), set(), set()).startswith("source not train-only")


def test_source_item_that_is_an_eval_id_is_refused():
    why = A._source_problem(_it(), {"ms-easy-018210"}, {"ms-easy-018210"}, set())
    assert why == "source item is an eval id"


def test_near_duplicate_threshold_separates_same_and_distinct_prompts():
    same = "You are given `a.csv` with asset id column `x`. Return the mean of `y`."
    other = "Count the sentinel rows in `b.csv`, grouped by `site`, and return the largest count."
    assert F.prompt_tokens(same) == F.prompt_tokens(same)
    t, u = F.prompt_tokens(same), F.prompt_tokens(other)
    assert len(t & u) / len(t | u) < A.NEAR_DUP
