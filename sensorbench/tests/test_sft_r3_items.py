"""SFT round 3 fresh items: held-out templates never reach the train set; train seeds stay off the eval pools."""
import json
from pathlib import Path

import pytest

from sensorbench.eval.run_eval import forbidden_train_templates
from sensorbench.generator.v2 import HELDOUT_V2, TRAIN_V2
from sensorbench.scripts import sft_r3_items as S

ITEMS = Path(__file__).resolve().parents[2] / "data" / "sft_r3" / "items" / "train.jsonl"
HELDOUT_EXAMPLE = "joins.region_median"


def test_build_guard_raises_on_a_heldout_template_row(tmp_path):
    fake = tmp_path / "train.jsonl"
    fake.write_text(json.dumps({"id": "x", "template": HELDOUT_EXAMPLE, "seed": S.SEED_FLOOR}) + "\n")
    with pytest.raises(SystemExit, match="HELDOUT TEMPLATE IN TRAIN SET"):
        S.check_train_file(fake)


def test_build_guard_raises_on_opsd_real_template(tmp_path):
    fake = tmp_path / "train.jsonl"
    fake.write_text(json.dumps({"id": "y", "template": "opsd.capacity_factor", "seed": S.SEED_FLOOR}) + "\n")
    with pytest.raises(SystemExit, match="HELDOUT TEMPLATE IN TRAIN SET"):
        S.check_train_file(fake)


def test_trained_and_heldout_sets_do_not_intersect():
    held = set(S.HELDOUT_7) | set(forbidden_train_templates()) | set(HELDOUT_V2)
    assert set(TRAIN_V2).isdisjoint(held)
    assert set(S.HELDOUT_7) <= set(HELDOUT_V2)
    assert len(TRAIN_V2) == 33


def test_trained_real_templates_exclude_heldout_real():
    real = {t for t, k in S.trained_templates().items() if k == "real"}
    assert len(real) == 12
    assert not any(t.startswith("opsd.") for t in real)
    assert real.isdisjoint(forbidden_train_templates())


def test_built_train_rows_use_trained_templates_and_fresh_seeds():
    if not ITEMS.exists():
        pytest.skip("data/sft_r3/items/train.jsonl not built yet")
    trained = set(TRAIN_V2) | {t for t, k in S.trained_templates().items() if k == "real"}
    rows = S.check_train_file(ITEMS)
    assert rows, "empty train set"
    assert all(r["template"] in trained for r in rows)
    assert all(r["split"] == "train" and r["seed"] >= S.SEED_FLOOR for r in rows)
