"""SensorBench-Hard leakage checks on small synthetic sources (no real data, no API)."""
import io
import json
import tarfile

import pytest

from sensorbench.generator.hard import leakage as LK


def _tar(path, members):
    with tarfile.open(path, "w") as tf:
        for name, data in members.items():
            b = data.encode() if isinstance(data, str) else data
            info = tarfile.TarInfo(name)
            info.size = len(b)
            tf.addfile(info, io.BytesIO(b))


@pytest.fixture
def existing(tmp_path):
    csv = "t,v\n1,2\n"
    row = {"id": "old-1", "prompt": "How many  Readings?", "files": {"a.csv": "eval/old-1/a.csv"}}
    tar = tmp_path / "eval40.tar"
    _tar(tar, {"eval.jsonl": json.dumps(row) + "\n", "files/eval/old-1/a.csv": csv})
    return LK.scan_existing(tars=[tar], jsonls=[], dirs=[])


def _item(iid, files, question):
    return {"id": iid, "turns": [{"question": question}]}


def test_id_file_and_prompt_hits_are_counted(existing):
    ids_hit = {"id": "old-1", "turns": [{"question": "unrelated"}]}
    res = LK.check_against_existing([ids_hit], {"old-1": {"a.csv": "x"}}, existing)
    assert res["hits"]["id"] == 1 and res["hits"]["files"] == 0

    file_hit = _item("new-1", None, "unrelated")
    res = LK.check_against_existing([file_hit], {"new-1": {"a.csv": "t,v\n1,2\n"}}, existing)
    assert res["hits"]["files"] == 1

    prompt_hit = _item("new-2", None, "how many readings?")
    res = LK.check_against_existing([prompt_hit], {"new-2": {"z.csv": "q\n1\n"}}, existing)
    assert res["hits"]["prompt"] == 1


def test_clean_item_has_zero_hits(existing):
    it = _item("new-3", None, "something entirely new")
    res = LK.check_against_existing([it], {"new-3": {"z.csv": "q\n9\n"}}, existing)
    assert sum(res["hits"].values()) == 0


def test_missing_sources_are_reported_not_ignored(tmp_path):
    res = LK.scan_existing(tars=[tmp_path / "nope.tar"], jsonls=[tmp_path / "nope.jsonl"], dirs=[tmp_path / "d"])
    assert len(res["missing"]) == 3


def _row(iid, ds, assets, window, kind="HK-01"):
    return {"id": iid, "kind": kind, "source_dataset": ds, "turns": [], "provenance": {"assets": assets,
                                                                                   "window": window}}


def test_entity_overlap_and_held_out_kind_are_problems():
    ev = [_row("e1", "bdg2", ["Bldg-1"], ["2016-03-01 00:00:00", "2016-03-02 00:00:00"])]
    pl = [_row("p1", "bdg2", ["Bldg-1"], ["2016-01-05 00:00:00", "2016-01-06 00:00:00"], kind="HK-01"),
          _row("p2", "bdg2", ["Bldg-2"], ["2016-01-05 00:00:00", "2016-01-06 00:00:00"], kind="HK-07")]
    res = LK.check_entities(ev, pl)
    assert res["overlap"] == ["bdg2:Bldg-1"]
    assert any("held-out kind HK-07" in p for p in res["problems"])


def test_window_outside_split_range_is_a_problem():
    # eval windows must start inside the last 30% of the dataset span (sources.time_range)
    bad = [_row("e2", "bdg2", ["Bldg-9"], ["2016-01-02 00:00:00", "2016-01-03 00:00:00"])]
    res = LK.check_entities(bad, [])
    assert any("outside eval_real range" in p for p in res["problems"])
