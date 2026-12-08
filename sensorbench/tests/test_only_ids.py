"""run_eval --only_ids: a rerun keeps exactly the listed items, unchanged, and refuses an unknown id."""
import json

import pytest

from sensorbench.eval import run_eval as re_

ROWS = [{"id": f"i{k}", "template": "t.a" if k % 2 == 0 else "t.b", "answer": k} for k in range(6)]


def _write(tmp_path):
    p = tmp_path / "eval.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    return p


def test_parse_only_ids_forms(tmp_path):
    assert re_.parse_only_ids("") is None
    assert re_.parse_only_ids("  ") is None
    assert re_.parse_only_ids("i1, i4 ,i1") == {"i1", "i4"}
    f = tmp_path / "ids.txt"
    f.write_text("i2\n\n i5 \n")
    assert re_.parse_only_ids(f"@{f}") == {"i2", "i5"}
    empty = tmp_path / "empty.txt"
    empty.write_text("\n")
    with pytest.raises(SystemExit):
        re_.parse_only_ids(f"@{empty}")


def test_only_ids_keeps_listed_items_unchanged_in_file_order(tmp_path):
    p = _write(tmp_path)
    full = {r["id"]: r for r in re_.load_items(p, None, split="eval")}
    got = re_.load_items(p, None, split="eval", only_ids={"i4", "i1"})
    assert [r["id"] for r in got] == ["i1", "i4"]  # file order, not argument order
    assert all(r == full[r["id"]] for r in got)  # same record as a full run sees


def test_no_filter_keeps_every_item(tmp_path):
    p = _write(tmp_path)
    assert len(re_.load_items(p, None, split="eval", only_ids=None)) == len(ROWS)


def test_unknown_id_fails_loudly(tmp_path):
    p = _write(tmp_path)
    with pytest.raises(SystemExit, match="1 id"):
        re_.load_items(p, None, split="eval", only_ids={"i1", "nope"})


def test_only_ids_respects_template_filter(tmp_path):
    p = _write(tmp_path)
    with pytest.raises(SystemExit):  # i1 is template t.b, excluded by the template filter
        re_.load_items(p, None, templates={"t.a"}, split="eval", only_ids={"i1"})
    got = re_.load_items(p, None, templates={"t.a"}, split="eval", only_ids={"i0", "i2"})
    assert [r["id"] for r in got] == ["i0", "i2"]
