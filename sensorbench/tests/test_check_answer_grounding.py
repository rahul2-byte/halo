import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sensorbench.scripts import build_sft_mix as b
from sensorbench.scripts import check_answer_grounding as cag


def tc(i):
    return {"id": f"c{i}", "type": "function", "function": {"name": "run_python", "arguments": "{}"}}


def row(id, tool_contents, value, template="t.ok", unit=None):
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": f"q {id}"}]
    for i, c in enumerate(tool_contents):
        msgs.append({"role": "assistant", "content": f"step{i}", "tool_calls": [tc(i)]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "name": "run_python", "content": c})
    msgs.append({"role": "assistant", "content": "FINAL_ANSWER: " + json.dumps({"value": value, "unit": unit})})
    return {"prompt": msgs, "tools": None, "id": id, "template": template, "family": "f", "tier": "easy",
            "generated_with": "m"}


def grounded(r):
    return cag.check_row(r)["grounded"]


def test_numeric_tolerance_and_rounding():
    # full-precision print of a rounded answer
    assert grounded(row("a", ["x = 150.02100000000002\n[tool calls left: 15]"], 150.021))
    # int answer vs float print: 134 == 134.0
    assert grounded(row("b", ["mean = 134.0"], 134))
    # float arithmetic noise
    assert grounded(row("c", ["0.1 + 0.2 = 0.30000000000000004"], 0.3))
    # printed number equal after rounding to the answer's decimal places (grader tol and rel 1e-6 both miss)
    assert grounded(row("d", ["estimate 2.6849"], 2.68))
    # thousands separators in the print
    assert grounded(row("e", ["total = 1,234.5 kWh"], 1234.5, unit="kWh"))
    # a nearby but distinct number is NOT within tolerance of a small float
    assert not grounded(row("f", ["x = 0.009"], 0.005))


def test_date_inside_timestamp_and_format_variants():
    assert grounded(row("a", ["ts 2014-04-14 00:00:00+00:00 rows=5"], "2014-04-14"))
    # "T" vs space, trailing "Z" vs "+00:00"
    assert grounded(row("b", ["peak at 2014-04-14 05:00:00+00:00"], "2014-04-14T05:00:00Z"))
    # same instant, different tz representation
    assert grounded(row("c", ["2014-04-14T05:00:00Z"], "2014-04-14T06:00:00+01:00"))
    # a different date is not grounded
    assert not grounded(row("d", ["2014-04-15 00:00:00+00:00"], "2014-04-14"))


def test_labels_case_insensitive_substring():
    assert grounded(row("a", ["site_code values: ['north', 'SOUTH']"], "South"))
    assert not grounded(row("b", ["site_code values: ['north']"], "South"))


def test_literal_answer_missing_from_outputs_is_flagged():
    r = row("a", ["count 1459\nmean 146.747759\n[tool calls left: 13]"], 987654.321)
    res = cag.check_row(r)
    assert not res["grounded"] and res["parsed"]["value"] == 987654.321


def test_reminder_line_does_not_create_a_false_match():
    assert not grounded(row("a", ["computed the stats\n[tool calls left: 13]"], 13))
    assert not grounded(row("b", ["done\n[tool calls left: 0] No tool calls left, answer now."], 0))
    assert not grounded(row("c", ["[tool calls left: 13]"], 13))


def test_list_and_dict_every_element_must_be_grounded():
    assert grounded(row("a", ["values: ALPHA, beta"], ["alpha", "Beta"]))
    assert not grounded(row("b", ["values: ALPHA"], ["alpha", "Beta"]))
    assert grounded(row("c", ["1.5 and site x"], {"v": 1.5, "s": "x"}))
    assert not grounded(row("d", ["1.5 and site y"], {"v": 1.5, "s": "x"}))


def test_unparseable_final_answer_is_ungrounded():
    r = row("a", ["out 1"], 1)
    r["prompt"][-1]["content"] = "no final answer here"
    assert not cag.check_row(r)["grounded"]


def test_row_sha_matches_the_build_output(tmp_path):
    # a row written by b.final and read back has the sha the checker computes from the file
    src = tmp_path / "src.jsonl"
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "step", "tool_calls": [tc(0)]},
            {"role": "tool", "tool_call_id": "c0", "name": "run_python", "content": "out 1\n[tool calls left: 15]"},
            {"role": "assistant", "content": 'FINAL_ANSWER: {"value": 42, "unit": null}'}]
    src.write_text(json.dumps({"prompt": msgs, "tools": None, "id": "a-x-000001", "template": "t.ok",
                               "family": "f", "tier": "easy", "generated_with": "m"}) + "\n")
    b.final({"teacher_old": src}, tmp_path / "out", max_turns=16, replay_frac=0.0, val_frac=0.0, tokenizer="chars")
    written = [json.loads(l) for l in (tmp_path / "out" / "sft_final_t16.jsonl").read_text().splitlines()]
    assert len(written) == 1
    # the sha the checker computes from the WRITTEN file equals the one build_sft_mix computes on the
    # in-memory NORMALISED prompt (the contract --drop-rows relies on)
    cv = b.convert(json.loads(src.read_text()), max_turns=16, variant="efficient", sci_libs=False)
    assert cag.check_row(written[0])["sha"] == b.row_sha(cv["prompt"]) == b.row_sha(written[0]["prompt"])


def test_run_writes_report_and_ungrounded_ids(tmp_path):
    rows = [
        row("g-x-000001", ["mean = 150.021\n[tool calls left: 15]"], 150.021),
        row("u-x-000002", ["mean = 12.5\n[tool calls left: 14]"], 987654.321),
        row("rep-1", ["chat"], 1, template=None),  # replay row: skipped
    ]
    inp = tmp_path / "in.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "grounding"
    summary = cag.run([inp], out, n_examples=15)
    assert summary["rows"] == 2 and summary["grounded"] == 1 and summary["ungrounded"] == 1
    ids = (out / "ungrounded_ids.txt").read_text().splitlines()
    assert len(ids) == 1
    rid, sha = ids[0].split("\t")
    assert rid == "u-x-000002" and sha == b.row_sha(rows[1]["prompt"]) and len(sha) == 16
    report = (out / "report.md").read_text()
    assert "ungrounded: 1" in report and "u-x-000002" in report and "987654.321" in report
    assert "mean = 12.5" in report  # last tool output in the example
    assert "teacher" in report  # per-source table names the inferred source


def test_date_as_separate_year_month_day_columns():
    table = "year month day hour  PM2.5\n2013 3     26   24  182.958333\n2013 3     27   24  90.1"
    assert grounded(row("a", [table], "2013-03-26"))
    assert grounded(row("b", ["worst day\nName: (2013, 3, 26), dtype: float64"], "2013-03-26"))
    assert grounded(row("c", ["idx ('2013', '03', '26')"], "2013-03-26"))
    assert grounded(row("d", ["2013-3-26 mean 5"], "2013-03-26"))
    # different day / digits glued to a longer number are not matches
    assert not grounded(row("e", ["2013 3     27   24  182.9"], "2013-03-26"))
    assert not grounded(row("f", ["2013 3     267   24  1.0"], "2013-03-26"))
    assert not grounded(row("g", ["12013 3 26 5"], "2013-03-26"))
