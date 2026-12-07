"""eval-hard-v1: composition, hardness ranking, leakage checks (unit + on the built set), subset, report maths."""
import io
import json
import random
import tarfile
from collections import Counter
from pathlib import Path

import pytest

from sensorbench.eval import compare_hard as CH
from sensorbench.eval import hard_v1 as H
from sensorbench.eval import leakage as LK
from sensorbench.generator.real.templates import TEMPLATES as REAL
from sensorbench.generator.v2 import ALL_V2, HELDOUT_V2

BUILT = Path(__file__).resolve().parents[2] / "data" / "eval_hard_v1"


# ------------------------------------------------------------------ composition / hardness
def test_composition_covers_every_template_with_at_least_4():
    comp = H.composition()
    assert set(comp) == set(REAL) | set(ALL_V2)
    assert all(q >= 4 for _, q in comp.values())
    assert sum(q for _, q in comp.values()) >= 300
    strata = Counter(s for s, _ in comp.values())
    assert strata == {"real": 14, "held-out": 7, "trained-hard": 33}
    assert {t for t, (s, _) in comp.items() if s == "held-out"} == set(HELDOUT_V2)
    for t in H.WEAK:
        assert comp[t][1] > max(q for x, (s, q) in comp.items() if s == "trained-hard")


def test_hardness_ranks_the_harder_item_first():
    easy = {"rows": 10, "files": 1, "cols": 3, "missing_frac": 0.0, "utc_offsets": 0, "prompt_chars": 100}
    mid = {**easy, "rows": 500, "missing_frac": 0.1}
    hard = {"rows": 9000, "files": 3, "cols": 9, "missing_frac": 0.2, "utc_offsets": 3, "prompt_chars": 900}
    h = H.hardness([easy, hard, mid])
    assert h[1] == 1.0 and h[0] < h[2] < h[1]


def test_features_count_missing_and_offsets():
    f = H.features({"a.csv": "t,v\n2024-01-01T00:00:00+02:00,1\n2024-01-01T00:00:00-05:00,-999\n,\n"}, "q")
    assert f["rows"] == 3 and f["files"] == 1 and f["utc_offsets"] == 2
    assert f["missing_frac"] == pytest.approx(3 / 6)


# ------------------------------------------------------------------ leakage (unit)
def _tar(path, members):
    with tarfile.open(path, "w") as tf:
        for name, data in members.items():
            b = data.encode()
            ti = tarfile.TarInfo(name)
            ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))


@pytest.fixture
def index(tmp_path):
    pool = tmp_path / "data" / "pool.jsonl"
    pool.parent.mkdir()
    rows = [{"id": "ac-med-010001", "template": "autocorr.lag1_autocorrelation", "seed": 10001,
             "prompt": "How many   Readings?", "files_sha": LK.files_hash({"x.csv": "a\n1\n"}),
             "params": {"k": 1}}]
    pool.write_text("".join(json.dumps(r) + "\n" for r in rows))
    _tar(tmp_path / "data" / "ev.tar", {"eval.jsonl": json.dumps({"id": "old-1", "prompt": "p"}) + "\n",
                                        "files/eval/old-1/a.csv": "t,v\n1,2\n"})
    _tar(tmp_path / "data" / "eval_hard_v1.tar", {"eval.jsonl": json.dumps({"id": "self-1", "prompt": "s"}) + "\n"})
    return LK.build_index(("data/*.jsonl", "data/*.tar", "data/none*.jsonl"), root=tmp_path)


def _probe(**kw):
    base = {"id": "new-1", "template": "t.x", "seed": 7_000_001, "prompt": "fresh question"}
    return {**base, **kw}


@pytest.mark.parametrize("item,files,key", [
    (_probe(id="ac-med-010001"), None, "id"),
    (_probe(template="autocorr.lag1_autocorrelation", seed=10001), None, "template_seed"),
    (_probe(template="autocorr.lag1_autocorrelation", params={"k": 1}), None, "template_params"),
    (_probe(prompt="how many readings?"), None, "question_text"),
    (_probe(), {"x.csv": "a\n1\n"}, "files_item"),
    (_probe(), {"q.csv": "t,v\n1,2\n"}, "file_bytes"),
])
def test_each_leak_key_is_caught(index, item, files, key):
    res = LK.check_pools([item], index, {item["id"]: files} if files else None)
    assert key in res["hits"] and res["n_hits"] >= 1


def test_clean_item_passes_and_self_and_missing_are_handled(index):
    res = LK.check_pools([_probe()], index, {"new-1": {"z.csv": "q\n9\n"}})
    assert res["n_hits"] == 0
    assert "self-1" not in index.ids                       # the set under test never indexes itself
    assert "data/none*.jsonl" in res["pools_missing"]      # an empty glob is reported


def test_internal_duplicates():
    rows = [_probe(), _probe(id="new-2")]
    d = LK.internal_duplicates(rows)
    assert d["template_seed"] == ["new-2"] and d["question_text"] == ["new-2"]


# ------------------------------------------------------------------ subset
def _rows():
    rows, k = [], 0
    for t, (s, q) in H.composition().items():
        for j in range(q):
            rows.append({"id": f"{t}-{j}", "template": t, "stratum": s, "hard": {"index": random.Random(k).random()}})
            k += 1
    return rows


def test_subset_is_balanced_and_deterministic():
    rows = _rows()
    a, b = H.subset_ids(rows), H.subset_ids(list(reversed(rows)))
    assert a == b and len(a) == 200 and len(set(a)) == 200
    by = {r["id"]: r for r in rows}
    per = Counter(by[i]["stratum"] for i in a)
    assert max(per.values()) - min(per.values()) <= 1
    tr = Counter(by[i]["template"] for i in a if by[i]["stratum"] == "trained-hard")
    assert len(tr) == 33 and max(tr.values()) - min(tr.values()) <= 1


# ------------------------------------------------------------------ the built set (runs when it exists)
@pytest.mark.skipif(not (BUILT / "eval.jsonl").exists(), reason="eval-hard-v1 not built here")
def test_built_set_is_complete_disjoint_and_leak_free():
    rows = [json.loads(l) for l in (BUILT / "eval.jsonl").read_text().splitlines() if l.strip()]
    assert len(rows) >= 300
    per_t = Counter(r["template"] for r in rows)
    assert set(per_t) == set(H.composition()) and min(per_t.values()) >= 4
    assert {r["stratum"] for r in rows} == {"real", "held-out", "trained-hard"}
    assert all(r["seed"] >= H.SEED_FLOOR for r in rows)
    rep = json.loads((BUILT / "build_report.json").read_text())
    assert rep["verify"]["ran"] and rep["verify"]["ref_all_pass"] and rep["verify"]["checked"] >= len(rows)
    files = {r["id"]: {n: (BUILT / "files" / rel).read_text() for n, rel in r["files"].items()} for r in rows}
    idx = LK.build_index()
    if not any("sft_pool" in p for p in idx.sources):
        pytest.skip("training pools are not on this machine")
    res = LK.check_pools(rows, idx, files)
    assert res["n_hits"] == 0, res["hits"]
    assert not LK.internal_duplicates(rows)
    sub = (BUILT / "subset200_ids.txt").read_text().split()
    assert sub == H.subset_ids(rows)


# ------------------------------------------------------------------ small end-to-end build (sandbox reference)
def test_small_build_verifies_every_item_in_the_sandbox(tmp_path):
    rep = H.build(tmp_path, templates=["resample.bucket_mean"], pools=False)
    assert rep["n_items"] == 4 and rep["verify"]["checked"] == 4 and rep["verify"]["ref_all_pass"]
    again = H.build(tmp_path / "b", templates=["resample.bucket_mean"], pools=False, verify=False)
    assert again["items_sha256"] == rep["items_sha256"]       # deterministic


# ------------------------------------------------------------------ report maths
def _eps(name_acc, seeds=(0,)):
    return [{"id": i, "seed": s, "template": "t", "objective": float(v), "format_ok": True, "n_tool_calls": 2,
             "n_errors": 0, "completion_tokens": 10} for s in seeds for i, v in name_acc.items()]


def test_completeness_and_paired_diff():
    items = {f"i{k}": {"id": f"i{k}", "template": "t", "stratum": "real" if k < 5 else "held-out"} for k in range(10)}
    a = _eps({f"i{k}": 1 for k in range(10)}, seeds=(0, 1, 2))
    b = _eps({f"i{k}": int(k % 2 == 0) for k in range(10)})
    assert CH.completeness(a, sorted(items))["ok"]
    assert not CH.completeness(a[:-1], sorted(items))["ok"]
    pr = CH.paired(a, b, items, random.Random(0))
    assert pr["all"]["diff_pts"] == 50.0 and pr["all"]["ci95_pts"][0] > 0
    assert pr["mcnemar"]["a_only"] == 5 and pr["mcnemar"]["b_only"] == 0


def test_cause_breakdown():
    assert CH.cause({"objective": 0, "format_ok": True}) == "wrong value (answered)"
    assert CH.cause({"objective": 0, "format_ok": False, "messages": [
        {"role": "assistant", "content": "", "finish_reason": "length"}]}) == "no answer: token cut"


@pytest.mark.skipif(not (BUILT / "eval.jsonl").exists(), reason="eval-hard-v1 not built here")
def test_committed_manifest_matches_the_built_set():
    import hashlib
    man = json.loads((Path(H.__file__).parent / "hard_v1_manifest.json").read_text())
    rows = [json.loads(l) for l in (BUILT / "eval.jsonl").read_text().splitlines() if l.strip()]
    assert man["ids"] == [r["id"] for r in rows]
    assert man["items_sha256"] == hashlib.sha256((BUILT / "eval.jsonl").read_bytes()).hexdigest()
    assert man["subset200_ids"] == (BUILT / "subset200_ids.txt").read_text().split()
