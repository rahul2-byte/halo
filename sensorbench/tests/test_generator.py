import json
import math
from collections import Counter

import pytest

from sensorbench.generator import HELDOUT_SCHEMA_IDS, HELDOUT_TEMPLATES, TRAIN_SCHEMA_IDS, TRAIN_TEMPLATES
from sensorbench.generator.build import build_split, generate, task_id
from sensorbench.generator.templates import ALL_TEMPLATES

TYPES = {"int", "float", "str", "timestamp", "list[str]"}


def test_fifteen_templates_five_families_three_tiers():
    assert len(ALL_TEMPLATES) == 15
    cells = Counter((t.family, t.tier) for t in ALL_TEMPLATES.values())
    assert len(cells) == 15 and set(cells.values()) == {1}
    assert len({t.family for t in ALL_TEMPLATES.values()}) == 5
    assert len(HELDOUT_TEMPLATES) == 3
    assert {ALL_TEMPLATES[t].tier for t in HELDOUT_TEMPLATES} == {"easy", "medium", "hard"}


@pytest.mark.parametrize("tid", list(ALL_TEMPLATES))
@pytest.mark.parametrize("split", ["train", "eval"])
def test_valid_rows(tid, split):
    if split == "train" and tid in HELDOUT_TEMPLATES:
        pytest.skip("held out")
    for seed in range(5):
        t = generate(tid, seed, split)
        row = json.loads(json.dumps(t.row(split, task_id(t))))
        assert set(row) == {"id", "template", "family", "tier", "schema_id", "seed", "files", "prompt", "answer", "context"}
        assert row["template"] == tid and row["seed"] == seed
        assert row["context"] == {"task_id": row["id"]}
        assert row["files"] and all(v == f"{split}/{row['id']}/{k}" for k, v in row["files"].items())
        a = row["answer"]
        assert set(a) == {"value", "type", "unit", "tol"} and a["type"] in TYPES
        if a["type"] == "int":
            assert isinstance(a["value"], int) and a["tol"] == 0
        if a["type"] == "float":
            assert math.isfinite(a["value"]) and a["value"] == round(a["value"], 3)
            assert a["tol"] == max(1e-3, 1e-4 * abs(a["value"]))
        if a["type"] == "timestamp":
            assert len(a["value"]) == 20 and a["value"].endswith("Z") and a["value"][10] == "T"
        if a["type"] == "list[str]":
            assert a["value"] == sorted(a["value"]) and a["value"]
        if a["unit"]:
            assert a["unit"] in row["prompt"]
        assert "FINAL_ANSWER" not in row["prompt"]
        for fname in t.files:
            assert fname in row["prompt"]
            assert t.files[fname].count("\n") >= 2


@pytest.mark.parametrize("tid", list(ALL_TEMPLATES))
def test_determinism(tid):
    split = "eval"
    for seed in (3, 11):
        a, b = generate(tid, seed, split), generate(tid, seed, split)
        assert a.files == b.files and a.prompt == b.prompt and a.answer() == b.answer()
    assert generate(tid, 3, split).files != generate(tid, 4, split).files


def test_build_cli_byte_identical(tmp_path):
    # eval_v1 = the old v1-only eval split (eval/fresh themselves are v2 now; see test_eval_v2_split.py)
    for d in ("a", "b"):
        build_split("eval_v1", 30, 5, tmp_path / d)
    assert (tmp_path / "a" / "eval_v1.jsonl").read_bytes() == (tmp_path / "b" / "eval_v1.jsonl").read_bytes()
    rows = [json.loads(l) for l in (tmp_path / "a" / "eval_v1.jsonl").read_text().splitlines()]
    assert len(rows) == 30 and len({r["id"] for r in rows}) == 30
    for r in rows:
        for name, rel in r["files"].items():
            fa, fb = tmp_path / "a" / "files" / rel, tmp_path / "b" / "files" / rel
            assert fa.read_bytes() == fb.read_bytes() and fa.stat().st_size > 0


def test_train_eval_disjoint(tmp_path):
    # eval_v1/fresh_v1 = the v1-only splits (v1 templates, v1 held-out schemas); `eval`/`fresh` are v2 (40 types)
    build_split("train", 36, 0, tmp_path)
    build_split("eval_v1", 45, 0, tmp_path)
    build_split("fresh_v1", 45, 0, tmp_path)
    load = lambda s: [json.loads(l) for l in (tmp_path / f"{s}.jsonl").read_text().splitlines()]
    tr, ev, fr = load("train"), load("eval_v1"), load("fresh_v1")
    assert not {r["template"] for r in tr} & set(HELDOUT_TEMPLATES)
    assert {r["template"] for r in ev} == set(ALL_TEMPLATES)
    assert {r["schema_id"] for r in tr} <= set(TRAIN_SCHEMA_IDS)
    assert {r["schema_id"] for r in ev + fr} <= set(HELDOUT_SCHEMA_IDS)
    assert not {r["seed"] for r in ev} & {r["seed"] for r in fr}
    assert not {r["seed"] for r in tr} & {r["seed"] for r in ev + fr}
    assert not {r["id"] for r in tr} & {r["id"] for r in ev + fr}
    assert set(TRAIN_TEMPLATES).isdisjoint(HELDOUT_TEMPLATES)


def test_train_refuses_heldout_template():
    with pytest.raises(ValueError):
        generate(HELDOUT_TEMPLATES[0], 0, "train")


@pytest.mark.parametrize("tid", list(ALL_TEMPLATES))
def test_answers_not_degenerate(tid):
    vals = []
    for seed in range(25):
        a = generate(tid, seed, "eval").answer()
        v = a["value"]
        if a["type"] == "float":
            assert not math.isnan(v)
        if a["type"] == "int":
            assert v > 0
        vals.append(json.dumps(v))
    assert len(set(vals)) >= 10
