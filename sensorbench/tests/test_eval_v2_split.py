"""`eval`/`fresh` splits cover ALL 40 registered v2 question types (33 trained + 7 held out).

`--split eval|fresh` round-robins over ALL_V2 with held-out schemas, no paraphrases and two-oracle agreement per
item (v2.build_eval_v2, wired through generator.build.build_split). `eval_v1|fresh_v1` keep the old v1-only 15-type
splits on the same seed bases. Eval items never collide with train seeds/ids (eval base 1e6, fresh 2e6, unseen 3e6;
train < 1e6).
"""
import json
import tarfile
from collections import Counter

import pytest

from sensorbench.eval import run_eval as re_
from sensorbench.generator import oracle_alt
from sensorbench.generator.build import DEFAULT_N, build_split, main
from sensorbench.generator.schemas import HELDOUT_SCHEMA_IDS, SPLIT_SEED_BASE
from sensorbench.generator.templates import ALL_TEMPLATES, HELDOUT_TEMPLATES
from sensorbench.generator.templates.llm import NEW_ALT
from sensorbench.generator.v2 import ALL_V2, HELDOUT_V2, V2_HELDOUT_SCHEMA_IDS

NO_ALT = sorted(set(ALL_V2) - set(NEW_ALT) - set(oracle_alt.ALT))  # v1 types without a second oracle


def _rows(root, split):
    return [json.loads(l) for l in (root / f"{split}.jsonl").read_text().splitlines()]


def test_eval_covers_all_40_types_with_7_held_out(tmp_path):
    res = build_split("eval", 200, 0, tmp_path)
    rows = _rows(tmp_path, "eval")
    assert res["rows"] == len(rows) == 200
    counts = Counter(r["template"] for r in rows)
    assert set(counts) == set(ALL_V2) and len(ALL_V2) == 40          # every registered type, balanced
    assert set(counts.values()) == {200 // 40}                        # n=200 -> exactly 5 per type
    assert set(counts) & set(HELDOUT_V2) == set(HELDOUT_V2)            # all 7 held-out types present in eval
    assert len(HELDOUT_V2) == 7 and set(HELDOUT_V2) <= set(ALL_V2)
    assert {r["schema_id"] for r in rows} <= set(V2_HELDOUT_SCHEMA_IDS)  # held-out schemas only
    assert len({r["id"] for r in rows}) == 200
    assert all((tmp_path / "files" / rel).exists() for r in rows for rel in r["files"].values())


def test_eval_two_oracle_agreement(tmp_path):
    res = build_split("eval", 200, 0, tmp_path)
    # every type with a second oracle was checked at build time (the v1 types in NO_ALT have none)
    assert res["two_oracle_checked"] == 200 - 5 * len(NO_ALT)
    assert res["degenerate_skips"] == 0


def test_eval_fresh_balanced_and_seed_bases_unchanged(tmp_path):
    for split, n in (("eval", 80), ("fresh", 80)):
        build_split(split, n, 0, tmp_path)
        rows = _rows(tmp_path, split)
        counts = Counter(r["template"] for r in rows)
        assert set(counts) == set(ALL_V2) and set(counts.values()) == {2}
        assert min(r["seed"] for r in rows) == SPLIT_SEED_BASE[split]      # eval 1e6, fresh 2e6
        assert {r["schema_id"] for r in rows} <= set(V2_HELDOUT_SCHEMA_IDS)
    ev, fr = _rows(tmp_path, "eval"), _rows(tmp_path, "fresh")
    assert not {r["seed"] for r in ev} & {r["seed"] for r in fr}
    assert not {r["id"] for r in ev} & {r["id"] for r in fr}


def test_eval_items_never_collide_with_train(tmp_path):
    build_split("train", 120, 0, tmp_path)          # v1 train items (seeds 0..119); v2 train seeds start at 10_000
    build_split("eval", 200, 0, tmp_path)
    build_split("fresh", 200, 0, tmp_path)
    tr = _rows(tmp_path, "train")
    for split in ("eval", "fresh"):
        rows = _rows(tmp_path, split)
        assert not {r["seed"] for r in rows} & {r["seed"] for r in tr}
        assert not {r["id"] for r in rows} & {r["id"] for r in tr}
        assert min(r["seed"] for r in rows) >= SPLIT_SEED_BASE[split] >= 1_000_000
    assert not {r["template"] for r in tr} & set(HELDOUT_V2)   # train never contains a held-out type


def test_eval_v1_fresh_v1_keep_old_v1_splits(tmp_path):
    for split, n, seed in (("eval_v1", 30, 5), ("fresh_v1", 45, 0)):
        build_split(split, n, seed, tmp_path)
        rows = _rows(tmp_path, split)
        counts = Counter(r["template"] for r in rows)
        assert set(counts) <= set(ALL_TEMPLATES) and len(ALL_TEMPLATES) == 15     # v1 types only
        if n >= 15:
            assert set(counts) == set(ALL_TEMPLATES)
        assert {r["schema_id"] for r in rows} <= set(HELDOUT_SCHEMA_IDS)            # v1 held-out schemas
        base = SPLIT_SEED_BASE[split.replace("_v1", "")]
        assert [r["seed"] for r in rows] == [base + seed + i for i in range(n)]    # old seed bases
    # deterministic byte-for-byte
    for d in ("a", "b"):
        build_split("eval_v1", 30, 5, tmp_path / d)
    assert (tmp_path / "a" / "eval_v1.jsonl").read_bytes() == (tmp_path / "b" / "eval_v1.jsonl").read_bytes()


def test_cli_accepts_new_splits_and_default_n():
    assert DEFAULT_N["eval"] == 200 and DEFAULT_N["fresh"] == 200      # judged eval default: 5 items per type
    assert DEFAULT_N["eval_v1"] == 600 and DEFAULT_N["fresh_v1"] == 600
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as td:
        main(["--split", "eval", "--n", "40", "--out", td])
        assert len(_rows(pathlib.Path(td), "eval")) == 40
        main(["--split", "fresh_v1", "--n", "15", "--out", td])
        assert len(_rows(pathlib.Path(td), "fresh_v1")) == 15
        with pytest.raises(SystemExit):
            main(["--split", "nope", "--out", td])


def test_heldout_templates_eval_includes_heldout_v2():
    assert re_.heldout_templates("eval") == set(HELDOUT_V2)
    assert re_.heldout_templates("fresh") == set(HELDOUT_V2)
    assert re_.heldout_templates() == set(HELDOUT_V2)
    assert re_.heldout_templates("eval_v1") == set(HELDOUT_TEMPLATES) and len(re_.heldout_templates("eval_v1")) == 3
    assert set(HELDOUT_V2) <= re_.forbidden_train_templates()


def test_package_items_batch_tars(tmp_path):
    from sensorbench.scripts import package_items
    out = tmp_path / "eval40_batch.tar"
    package_items.main(["--split", "eval", "--n", "40", "--seed", "0", "--batch-types", "5", "--out", str(out)])
    tars = sorted(tmp_path.glob("eval40_batch*.tar"))
    assert [t.name for t in tars] == [f"eval40_batch{i}.tar" for i in range(1, 9)]   # 40 types / 5 = 8 tars
    seen_types = set()
    for t in tars:
        with tarfile.open(t) as tf:
            names = tf.getnames()
            jl = next(n for n in names if n.endswith(".jsonl"))
            assert jl == "eval.jsonl"                       # split label `eval` -> works with eval.sh --split eval
            rows = [json.loads(l) for l in tf.extractfile(jl).read().decode().splitlines() if l.strip()]
            assert len(rows) == 5                            # 5 types x 1 item
            rels = {rel for r in rows for rel in r["files"].values()}
            assert all(f"files/{rel}" in names for rel in rels)
            assert all(r["template"] not in seen_types for r in rows)
            seen_types |= {r["template"] for r in rows}
    assert seen_types == set(ALL_V2)


def test_eval_build_deterministic(tmp_path):
    for d in ("a", "b"):
        build_split("eval", 200, 0, tmp_path / d)
    assert (tmp_path / "a" / "eval.jsonl").read_bytes() == (tmp_path / "b" / "eval.jsonl").read_bytes()
    ra = _rows(tmp_path / "a", "eval")
    for r in ra:
        for rel in r["files"].values():
            assert (tmp_path / "a" / "files" / rel).read_bytes() == (tmp_path / "b" / "files" / rel).read_bytes()
