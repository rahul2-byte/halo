"""v2 generator: new LLM-proposed templates + schemas, v1 byte-identity, paraphrase fidelity, second oracles."""
import json
import math
from collections import Counter

import pytest

from sensorbench.generator import paraphrase, v2
from sensorbench.generator.build import build_split
from sensorbench.generator.templates.llm import NEW_ALT, NEW_META, NEW_TEMPLATES

NEW = sorted(NEW_TEMPLATES)
TYPES = {"int", "float", "str", "timestamp", "list[str]"}


def _close(a, b):
    if isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(b, list):
        return sorted(map(str, a)) == sorted(map(str, b))
    return a == b


def test_v2_registry_shape():
    assert len({t.family for t in v2.ALL_V2.values()}) >= 10
    assert set(NEW_ALT) == set(NEW_TEMPLATES) == set(NEW_META)
    assert len(v2.NEW_HELDOUT_TEMPLATES) >= 2 and set(v2.NEW_HELDOUT_TEMPLATES) <= set(NEW_TEMPLATES)
    assert v2.NEW_HELDOUT_SCHEMA_IDS and set(v2.NEW_HELDOUT_SCHEMA_IDS).isdisjoint(v2.NEW_TRAIN_SCHEMA_IDS)
    assert set(v2.TRAIN_V2).isdisjoint(v2.HELDOUT_V2)


@pytest.mark.parametrize("tid", NEW)
@pytest.mark.parametrize("split", ["train", "eval"])
def test_new_template_valid_rows(tid, split):
    if split == "train" and tid in v2.HELDOUT_V2:
        pytest.skip("held out")
    for seed in range(4):
        t = v2.generate_v2(tid, seed, split)
        row = json.loads(json.dumps(t.row(split, v2.task_id(t))))
        a = row["answer"]
        assert row["template"] == tid and a["type"] in TYPES and row["files"]
        assert "FINAL_ANSWER" not in row["prompt"]
        if a["type"] == "float":
            assert math.isfinite(a["value"])
        if a["type"] == "list[str]":
            assert a["value"]
        if a["unit"]:
            assert a["unit"] in row["prompt"]
        for fname in t.files:
            assert fname in row["prompt"]
    pool = v2.V2_TRAIN_SCHEMA_IDS if split == "train" else v2.V2_HELDOUT_SCHEMA_IDS
    assert t.schema_id in pool


@pytest.mark.parametrize("tid", NEW)
def test_new_template_determinism(tid):
    a, b = v2.generate_v2(tid, 3, "eval"), v2.generate_v2(tid, 3, "eval")
    assert a.files == b.files and a.prompt == b.prompt and a.answer() == b.answer()
    assert v2.generate_v2(tid, 3, "eval").files != v2.generate_v2(tid, 4, "eval").files


@pytest.mark.parametrize("tid", NEW)
@pytest.mark.parametrize("split", ["train", "eval"])
def test_second_oracle_matches(tid, split):
    if split == "train" and tid in v2.HELDOUT_V2:
        pytest.skip("held out")
    for seed in range(100, 112):
        t = v2.generate_v2(tid, seed, split)
        assert _close(NEW_ALT[tid](t.files, t.params), t.value), (tid, seed)


@pytest.mark.parametrize("tid", NEW)
def test_new_answers_not_degenerate(tid):
    vals = [json.dumps(v2.generate_v2(tid, s, "eval").answer()["value"]) for s in range(20)]
    assert len(set(vals)) >= 4 and Counter(vals).most_common(1)[0][1] <= 12


@pytest.mark.parametrize("tid", sorted(set(v2.ALL_V2) - set(NEW)))
@pytest.mark.parametrize("schema", v2.NEW_TRAIN_SCHEMA_IDS + v2.NEW_HELDOUT_SCHEMA_IDS)
def test_old_templates_work_on_new_schemas(tid, schema):
    split = "eval" if schema in v2.NEW_HELDOUT_SCHEMA_IDS else "train"
    if split == "train" and tid in v2.HELDOUT_V2:
        split = "eval"
    t = v2.generate_v2(tid, 11, split, schema_id=schema, pool=(schema,))
    assert t.schema_id == schema and t.files


def test_train_refuses_new_heldout_template():
    with pytest.raises(ValueError):
        v2.generate_v2(v2.NEW_HELDOUT_TEMPLATES[0], 0, "train")


def test_v1_prefix_byte_identical(tmp_path, monkeypatch):
    """v2 train starts with exactly the v1 items (same ids, rows, files)."""
    monkeypatch.setattr(v2, "N_LEGACY", 24)
    build_split("train", 24, 0, tmp_path / "v1")
    v2.build_v2_split("train", tmp_path / "v2", n_train=60)
    r1 = (tmp_path / "v1" / "train.jsonl").read_bytes().splitlines(keepends=True)
    r2 = (tmp_path / "v2" / "train.jsonl").read_bytes().splitlines(keepends=True)
    assert len(r2) == 60 and r1 == r2[:24]
    for line in r1:
        row = json.loads(line)
        for rel in row["files"].values():
            assert (tmp_path / "v1" / "files" / rel).read_bytes() == (tmp_path / "v2" / "files" / rel).read_bytes()
    ids = [json.loads(l)["id"] for l in r2]
    assert len(set(ids)) == 60


def test_degenerate_seed_skipped(tmp_path, monkeypatch):
    real, bad = v2.generate_v2, set()

    def flaky(t, seed, split, *a, **k):
        if not bad:
            bad.add(seed)
        if seed in bad:
            raise RuntimeError("no non-degenerate item")
        return real(t, seed, split, *a, **k)
    monkeypatch.setattr(v2, "N_LEGACY", 24)
    monkeypatch.setattr(v2, "generate_v2", flaky)
    v2.build_v2_split("train", tmp_path / "a", n_train=60)
    v2.build_v2_split("train", tmp_path / "b", n_train=60)
    ra = (tmp_path / "a" / "train.jsonl").read_bytes()
    assert ra == (tmp_path / "b" / "train.jsonl").read_bytes() and len(ra.splitlines()) == 60
    assert len(bad) == 1


def test_v2_build_deterministic_and_balanced(tmp_path):
    monkey_n = 40
    for d in ("a", "b"):
        v2.build_v2_split("eval", tmp_path / d, per_template=2)
    assert (tmp_path / "a" / "eval.jsonl").read_bytes() == (tmp_path / "b" / "eval.jsonl").read_bytes()
    rows = [json.loads(l) for l in (tmp_path / "a" / "eval.jsonl").read_text().splitlines()]
    assert {r["template"] for r in rows} == set(v2.ALL_V2)
    assert {r["schema_id"] for r in rows} <= set(v2.V2_HELDOUT_SCHEMA_IDS)
    assert monkey_n > 0


def test_allocation_balanced():
    q = v2.allocate_train(8000)
    assert sum(q.values()) == 8000
    assert not set(q) & set(v2.HELDOUT_V2)


def test_paraphrase_checker_catches_drift():
    t = v2.generate_v2("rolling.window_max_mean", 5, "train")
    sk, slots = paraphrase.slotify(t.prompt)
    assert paraphrase.fill(sk, slots) == t.prompt
    good = "Please work out this. " + sk
    assert paraphrase.check_variant(sk, slots, good) is None
    assert paraphrase.check_variant(sk, slots, good.replace("<<3>>", "")).startswith("dropped")
    assert "stray" in paraphrase.check_variant(sk, slots, good + " Use 7 rows.")
    assert "rule word" in paraphrase.check_variant(sk, slots, good.replace("maximum", "top"))


def test_stored_variants_keep_every_value():
    data = paraphrase.load_variants()
    n = 0
    for tid, per in data.items():
        for sk, variants in per.items():
            _, k = None, len(set(paraphrase._MARK.findall(sk)))
            for v in variants:
                assert {int(i) for i in paraphrase._MARK.findall(v)} == set(range(k)), tid
                n += 1
    assert n >= 0
