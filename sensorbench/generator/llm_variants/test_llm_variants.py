"""Unit tests for the llm_variants pipeline (pure / local only, no paid calls, no eval data).

Lightweight command (from halo-private/):

    uv run --offline --no-project --python 3.12 --with pytest,pandas==2.3.3,numpy==2.4.6 \
        python -m pytest sensorbench/generator/llm_variants/test_llm_variants.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sensorbench.env import tool_schema  # noqa: E402
from sensorbench.eval.run_eval import add_turn_reminders, heldout_templates  # noqa: E402
from sensorbench.generator.llm_variants import author_kinds, common as C, finalize, instantiate, judge_leakage  # noqa: E402

HERE = Path(__file__).parent


# ---------------------------------------------------------------- held-out reference
def test_heldout_reference_matches_eval_registry():
    ref = judge_leakage.load_reference()
    assert set(ref["heldout_templates"]) == set(heldout_templates("eval")) == {
        "anomaly.episode_count", "bins.dominant_decile_label", "joins.region_median",
        "missing.interpolation_completeness_gain_asset", "quality.longest_sentinel_aware_gap",
        "ratio.time_weighted_mean_ratio", "timezones.mixed_offset_nearest_join"}
    assert len(ref["keywords"]) >= 10


def test_keyword_filter_catches_heldout_vocabulary():
    kind = {"kind_id": "x.y", "name": "dominant decile label",
            "definition": "compute the dominant decile", "question_template": "which decile dominates",
            "example_question": "..."}
    hits = judge_leakage.keyword_hits(kind, judge_leakage.load_reference()["keywords"])
    assert any("decile" in h for h in hits)


# ---------------------------------------------------------------- author parsing / validation
def test_parse_kinds_tolerates_fences():
    text = '```json\n[{"kind_id": "a.b", "answer_type": "int"}]\n```\nthanks'
    assert author_kinds.parse_kinds(text) == [{"kind_id": "a.b", "answer_type": "int"}]


def test_validate_kind_rejects_bad_placeholder_and_type():
    good = {"kind_id": "stats.iqr", "answer_type": "float", "name": "n", "definition": "d",
            "question_template": "median of {metric_col} in {file}", "example_question": "e"}
    assert author_kinds.validate_kind(good, set()) == []
    bad = {**good, "question_template": "value of {magic_col}"}
    assert any("placeholders" in p for p in author_kinds.validate_kind(bad, set()))
    bad2 = {**good, "answer_type": "bool"}
    assert any("answer_type" in p for p in author_kinds.validate_kind(bad2, set()))


# ---------------------------------------------------------------- instantiation (local CSVs)
def _write_item(tmp_path: Path) -> dict:
    import pandas as pd
    root = tmp_path / "files" / "train" / "xx-easy-000001"
    root.mkdir(parents=True)
    df = pd.DataFrame({
        "ts": ["2025-03-04 17:05:09", "2025-03-04 17:06:09", "2025-03-04 17:07:09", "2025-03-04 17:08:09"],
        "asset_id": ["TRK-1", "TRK-1", "TRK-2", "TRK-2"],
        "load_kw": [1.0, 2.0, 3.0, 4.0],
        "firmware": ["v1.2", "v1.2", "v2.0", "v2.0"],
    })
    df.to_csv(root / "readings.csv", index=False)
    return {"id": "xx-easy-000001", "seed": 1, "files": {"readings.csv": "train/xx-easy-000001/readings.csv"},
            "_data_root": str(tmp_path), "_source": "v3_train", "template": "resample.bucket_mean"}


def test_detect_roles_and_render(tmp_path):
    item = _write_item(tmp_path)
    frames = instantiate.load_frames(item)
    roles = instantiate.detect_roles(frames)
    assert roles["main"] == "readings.csv" and roles["ts_col"] == "ts" and roles["asset_col"] == "asset_id"
    assert roles["metrics"][0] == "load_kw" and roles["n_rows"] == 4
    kind = {"kind_id": "stats.range_asset", "question_template":
            "For asset {asset}, what is max({metric_col}) - min({metric_col}) over its rows in {file}? "
            "Timestamps: {ts_desc} Rows: {n_rows}. Columns: {cols}. Asset column: {asset_col}, time column: {ts_col}.",
            "tier": "easy"}
    import numpy as np
    rng = np.random.default_rng(0)
    q = instantiate.render_question(kind, roles, "TRK-1", rng)
    assert "`readings.csv`" in q and "`TRK-1`" in q and "`load_kw`" in q and "{asset}" not in q
    assert "Unix epoch" not in q and "2025-03-04 17:05:09" in q


def test_render_rejects_unfilled_placeholders():
    import pandas as pd
    df = pd.DataFrame({"ts": ["2025-01-01 00:00:00"], "a": ["A1"], "m": [1.0]})
    roles = {"readings": [{"name": "r.csv", "df": df}], "main": "r.csv", "ts_col": "ts", "asset_col": "a",
             "metrics": ["m"], "n_rows": 3, "cols": ["ts", "a", "m"]}
    kind = {"kind_id": "x.y", "question_template": "value of {nope} in {file}", "tier": "easy"}
    with pytest.raises(ValueError, match="unfilled"):
        instantiate.render_question(kind, roles, "A1", None)


# ---------------------------------------------------------------- consensus
def _q(answer_type="float", tol=None, unit="kW"):
    return {"qid": "nv-easy-400000", "id": "nv-easy-400000", "kind": "k", "answer_type": answer_type,
            "tol": tol, "unit": unit, "question": "q", "prompt": "q", "files": {}, "data_root": "/tmp",
            "source": "v3_train", "source_item_id": "x", "source_seed": 1, "template": "llm_variants.k",
            "family": "llm_variants", "tier": "easy"}


def test_agree_within_grader_tolerance():
    q = _q()
    assert finalize.agree(q, {"value": 2.0001, "unit": "kW"}, {"value": 2.0002, "unit": "kW"})  # tol 1e-3
    assert not finalize.agree(q, {"value": 2.5, "unit": "kW"}, {"value": 2.0, "unit": "kW"})
    assert not finalize.agree(q, {"value": 2.0, "unit": "kW"}, {"value": 2.0, "unit": "W"})  # unit mismatch
    qi = _q("int", 0, None)
    assert finalize.agree(qi, {"value": 7}, {"value": 7.0})
    assert not finalize.agree(qi, {"value": 7}, {"value": 8})
    qs = _q("str", 0, None)
    assert finalize.agree(qs, {"value": "Bravo"}, {"value": "bravo "})
    qt = _q("timestamp", 0, None)
    assert finalize.agree(qt, {"value": "2025-01-01T00:00:00Z"}, {"value": "2025-01-01T02:00:00+02:00"})
    assert not finalize.agree(qt, {"value": "2025-01-01T00:00:00Z"}, {"value": "2025-01-01T00:00:01Z"})


# ---------------------------------------------------------------- end-to-end finalize + build_sft_mix compatibility
def _trace_messages(question: str, answer_json: str, with_reasoning: bool = True) -> list[dict]:
    from sensorbench import prompts
    msgs = [{"role": "system", "content": prompts.PROMPT_VARIANTS["efficient_libs"]},
            {"role": "user", "content": question}]
    a1 = {"role": "assistant", "content": "I will read the file.", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": "print(1)"})}}]}
    if with_reasoning:
        a1["reasoning"] = "thinking about the file layout"
    msgs.append(a1)
    msgs.append({"role": "tool", "tool_call_id": "c1", "name": "run_python", "content": "1"})
    msgs.append({"role": "assistant", "content": f"FINAL_ANSWER: {answer_json}"})
    return add_turn_reminders(msgs, 16, True)


def test_finalize_writes_guard_clean_t16libs_rows(tmp_path):
    from sensorbench.scripts import build_sft_mix as b
    q_ok = _q()
    q_bad = {**_q(), "qid": "nv-easy-400001", "id": "nv-easy-400001", "kind": "k2"}
    questions = [q_ok, q_bad]
    raw = []
    for q, val in ((q_ok, "2.0"), (q_bad, "9.9")):
        for m, v in (("zai-org/GLM-5.3-Flash", val), ("deepseek-ai/DeepSeek-V4-Pro-0813", "2.0" if q is q_ok else "1.1")):
            raw.append({"qid": q["qid"], "id": q["id"], "kind": q["kind"], "model": m, "completed": True,
                        "format_ok": True, "n_tool_calls": 1, "n_errors": 0, "parsed": {"value": float(v), "unit": "kW"},
                        "prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 3, "usd": 0.001,
                        "wall_s": 1.0, "failure": None, "error": None, "reasoning_turns": 1, "reasoning_chars": 20,
                        "messages": _trace_messages(q["question"], json.dumps({"value": float(v), "unit": "kW"}))})
    stats = finalize.finalize(questions, raw, tmp_path, ["zai-org/GLM-5.3-Flash", "deepseek-ai/DeepSeek-V4-Pro-0813"])
    assert stats["items_written"] == 1 and stats["traces_written"] == 1  # k2 disagrees -> kind dropped (<50%)
    assert stats["per_kind"]["k2"]["agreement_rate"] == 0.0 and stats["per_kind"]["k2"]["agree"] == 0
    assert stats["per_kind"]["k"]["agreement_rate"] == 1.0 and stats["kinds_dropped"] == ["k2"]
    items = C.read_jsonl(tmp_path / "items.jsonl")
    traces = C.read_jsonl(tmp_path / "sft_traces.jsonl")
    assert len(items) == len(traces) == 1
    it, tr = items[0], traces[0]
    assert it["answer"]["value"] == 2.0 and it["provenance"]["agreement"]
    assert list(tr.keys()) == finalize.ROW_KEYS
    assert C.id_seed(tr["id"]) < C.EVAL_SEED_FLOOR
    # reasoning kept in its own field, content clean
    a_turns = [m for m in tr["prompt"] if m.get("role") == "assistant"]
    assert any(m.get("reasoning") for m in a_turns) and all("<think>" not in (m.get("content") or "") for m in a_turns)
    # build_sft_mix final machinery: leakage guard + t16libs normalisation accept the row
    banned = b.banned_templates()
    b.guard_leakage([tr], "new_types", banned, excl=set(), real_ids=None, floor=C.EVAL_SEED_FLOOR)
    cv = b.convert(tr, max_turns=16, variant="efficient_libs", sci_libs=True)
    assert cv is not None and b.check_t12all({k: cv[k] for k in b.ROW_KEYS}, max_turns=16, variant="efficient_libs",
                                             sci_libs=True) == []
    # and a held-out template row would be refused by the same guard
    bad_row = {**tr, "template": "bins.dominant_decile_label"}
    with pytest.raises(SystemExit, match="LEAKAGE"):
        b.guard_leakage([bad_row], "new_types", banned, excl=set(), real_ids=None, floor=C.EVAL_SEED_FLOOR)


def test_train_item_guard_rejects_eval_and_heldout():
    banned = {"bins.dominant_decile_label"}
    ok = {"id": "xx-easy-000001", "seed": 5, "split": "train", "template": "resample.bucket_mean"}
    C.check_train_item(ok, "train.jsonl", "v3_train", banned)  # no raise
    with pytest.raises(SystemExit, match="LEAKAGE"):
        C.check_train_item({**ok, "seed": 1_000_000}, "eval.jsonl", "v3_train", banned)
    with pytest.raises(SystemExit, match="LEAKAGE"):
        C.check_train_item({**ok, "split": "eval"}, "eval.jsonl", "v3_train", banned)
    with pytest.raises(SystemExit, match="LEAKAGE"):
        C.check_train_item({**ok, "template": "bins.dominant_decile_label"}, "t.jsonl", "v3_train", banned)
    with pytest.raises(SystemExit, match="LEAKAGE"):
        C.check_train_item({**ok, "id": "xx-easy-1000000"}, "t.jsonl", "v3_train", banned)


def test_qid_format_passes_id_seed_floor():
    qid = "nv-medium-400123"
    assert C.QID_RE.match(qid) and C.id_seed(qid) == 400123 < C.EVAL_SEED_FLOOR


def test_text_reply_to_numeric_question_is_disagreement_not_crash():
    q = _q()  # float, unit kW
    assert finalize.agree(q, {"value": 2.0, "unit": "kW"}, {"value": "undefined (NaN)", "unit": None}) is False
    assert finalize.agree(q, {"value": float("nan"), "unit": "kW"}, {"value": 2.0, "unit": "kW"}) is False
    qi = _q("int", 0, None)
    assert finalize.agree(qi, {"value": 3}, {"value": True}) is False
