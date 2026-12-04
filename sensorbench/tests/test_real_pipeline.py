"""Real-data pipeline: oracle agreement, split leakage, item format. Skips if raw data is not downloaded."""
import json
from pathlib import Path

import pandas as pd
import pytest

from sensorbench.generator.real import sources as S

pytestmark = pytest.mark.skipif(not (S.RAW / "bdg2_electricity.csv").exists(), reason="run sensorbench.scripts.fetch_real first")

from sensorbench.generator.real import oracles as O  # noqa: E402
from sensorbench.generator.real.build import build_split, generate  # noqa: E402
from sensorbench.generator.real.templates import TEMPLATES, heldout_template_ids, templates_for  # noqa: E402
from sensorbench.grader import grade_text  # noqa: E402

N_SEEDS = 12


@pytest.mark.parametrize("split", ["train_real", "eval_real", "heldout_real"])
def test_oracles_agree_many_seeds(split):
    for tid in templates_for(split):
        for seed in range(N_SEEDS):
            t = generate(tid, 7000 + seed, split)  # raises OracleMismatch on disagreement
            assert O.agree(O.PD[tid](t.files, t.params), O.STD[tid](t.files, t.params)), (tid, seed)
            assert t.prov["dataset"] in {"bdg2", "beijing", "pleia", "opsd"}


def test_generation_is_deterministic():
    for tid in ("bdg2.temp_join_corr", "beijing.worst_day", "real.longest_gap"):
        a, b = generate(tid, 31, "train_real"), generate(tid, 31, "train_real")
        assert a.files == b.files and a.prompt == b.prompt and a.answer() == b.answer()


def test_heldout_templates_never_in_pool_splits():
    for split in ("train_real", "eval_real"):
        assert not set(heldout_template_ids()) & set(templates_for(split))
        with pytest.raises(ValueError):
            generate("opsd.capacity_factor", 1, split)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("real")
    for split, n in (("train_real", 60), ("eval_real", 60), ("heldout_real", 24)):
        res = build_split(split, n, 3, out)
        assert res["oracle_mismatches"] == 0 and res["rows"] == n
    return out


def _rows(out, split):
    return [json.loads(l) for l in (out / f"{split}.jsonl").read_text().splitlines()]


def test_train_eval_assets_and_time_disjoint(built):
    tr, ev = _rows(built, "train_real"), _rows(built, "eval_real")
    for ds in ("bdg2", "beijing", "pleia"):
        a_tr = {a for r in tr if r["provenance"]["dataset"] == ds for a in r["provenance"]["assets"]}
        a_ev = {a for r in ev if r["provenance"]["dataset"] == ds for a in r["provenance"]["assets"]}
        assert a_tr and a_ev and not a_tr & a_ev, ds
        t_tr = max(pd.Timestamp(r["provenance"]["end"]) for r in tr if r["provenance"]["dataset"] == ds)
        t_ev = min(pd.Timestamp(r["provenance"]["start"]) for r in ev if r["provenance"]["dataset"] == ds)
        assert t_tr < t_ev, ds
    assert {r["provenance"]["dataset"] for r in tr + ev} <= {"bdg2", "beijing", "pleia"}
    assert {r["provenance"]["dataset"] for r in _rows(built, "heldout_real")} == {"opsd"}
    assert not {r["id"] for r in tr} & {r["id"] for r in ev}
    # no byte-identical file shared between train and eval
    ftr = {(built / "files" / "train_real" / r["id"] / n).read_text() for r in tr for n in r["files"]}
    fev = {(built / "files" / "eval_real" / r["id"] / n).read_text() for r in ev for n in r["files"]}
    assert not ftr & fev


def test_split_policy_functions():
    for ds, assets in (("bdg2", [f"b{i}" for i in range(100)]), ("beijing", [f"s{i}" for i in range(12)])):
        tr, ev = S.split_assets(ds, "train_real", assets), S.split_assets(ds, "eval_real", assets)
        assert tr and ev and not set(tr) & set(ev) and set(tr) | set(ev) == set(assets)
    assert S.split_assets("opsd", "train_real", ["DE"]) == [] and S.split_assets("opsd", "eval_real", ["DE"]) == []
    for ds in ("bdg2", "beijing", "pleia"):
        assert S.time_range(ds, "train_real")[1] < S.time_range(ds, "eval_real")[0]


def test_items_load_in_run_eval_format_and_gold_grades(built):
    from sensorbench.eval.run_eval import load_items
    for split in ("train_real", "eval_real", "heldout_real"):
        items = load_items(built / f"{split}.jsonl", None, split=split if split == "train_real" else None)
        assert items
        for it in items:
            assert set(it) >= {"id", "template", "family", "tier", "schema_id", "seed", "files", "prompt", "answer", "context"}
            a = it["answer"]
            assert set(a) == {"value", "type", "unit", "tol"} and a["type"] in ("int", "float", "str")
            assert it["tier"] in TEMPLATES[it["template"]].tier
            for name, rel in it["files"].items():
                assert rel == f"{split}/{it['id']}/{name}" and (built / "files" / rel).exists()
            gold = "FINAL_ANSWER: " + json.dumps({"value": a["value"], "unit": a["unit"]})
            assert grade_text(gold, a) == 1.0
            wrong = a["value"] + 1 if a["type"] != "str" else "1999-01-01"
            assert grade_text("FINAL_ANSWER: " + json.dumps({"value": wrong, "unit": a["unit"]}), a) == 0.0


def test_provenance_recorded(built):
    for r in _rows(built, "train_real"):
        p = r["provenance"]
        assert p["dataset"] and p["assets"] is not None and p["start"] < p["end"] and p["license"]
