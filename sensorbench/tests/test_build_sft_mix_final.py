import json
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sensorbench import prompts
from sensorbench.env import tool_schema
from sensorbench.eval import run_eval
from sensorbench.scripts import build_sft_mix as b


def tc(i):
    return {"id": f"c{i}", "type": "function", "function": {"name": "run_python", "arguments": "{}"}}


def trace(i, n=2, template="t.ok", path=None, forced=False, tag="", remind=15, **extra):
    """A teacher trace row (default system prompt, stateful tool, stale reminder lines `remind - k`)."""
    msgs = [{"role": "system", "content": prompts.SYSTEM_PROMPT}, {"role": "user", "content": f"q {i}"}]
    for k in range(n):
        msgs.append({"role": "assistant", "content": f"step{k}{tag}", "tool_calls": [tc(k)]})
        msgs.append({"role": "tool", "tool_call_id": f"c{k}", "name": "run_python", "content": f"out{k}\n[tool calls left: {remind - k}]"})
    if forced:
        msgs.append({"role": "user", "content": prompts.FORCE_FINAL_MESSAGE})
    msgs.append({"role": "assistant", "content": 'FINAL_ANSWER: {"value": 1, "unit": null}'})
    r = {"prompt": msgs, "tools": tool_schema(True), "id": i, "template": template, "family": "f", "tier": "easy",
         "generated_with": "m", "schema_id": "gen"}
    r.update(extra)
    if path is not None:
        r["path_index"] = str(path)
    return r


def write(p, rows):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def build(tmp_path, srcs, **kw):
    tmp_path = Path(tmp_path)
    paths = {}
    for name, rows in srcs.items():
        paths[name] = tmp_path / f"src_{name}.jsonl"
        write(paths[name], rows)
    kw = {"max_turns": 16, "replay_frac": 0.0, "val_frac": 0.0, "tokenizer": "chars", **kw}
    return b.final(paths, tmp_path / "out", **kw)


def out_rows(tmp_path, name="sft_final_t16.jsonl"):
    return [json.loads(l) for l in (Path(tmp_path) / "out" / name).read_text().splitlines() if l.strip()]


def test_real_frac_downsamples_larger_side(tmp_path):
    other = [trace(f"o{i}-x-{i:06d}", template=f"t.{i % 4}") for i in range(80)]
    real = [trace(f"r{i}-x-{i:06d}", template=f"real.{i % 4}") for i in range(80)]
    m = build(tmp_path / "a", {"teacher_old": other, "real": real})  # 50% real > 0.40 -> real is cut
    assert m["real_balance"]["action"] == "downsampled_real"
    assert m["by_source_final"]["real"] == round(80 * 0.35 / 0.65) and m["by_source_final"]["teacher_old"] == 80
    assert abs(m["real_fraction_nonreplay"] - 0.35) < 0.01
    m = build(tmp_path / "b", {"teacher_old": other, "real": real[:10]})  # 11% < 0.30 -> other is cut
    assert m["real_balance"]["action"] == "downsampled_other" and m["by_source_final"]["real"] == 10
    assert abs(m["real_fraction_nonreplay"] - 0.35) < 0.05
    m = build(tmp_path / "c", {"teacher_old": other[:65], "real": real[:35]})  # 35%: in range, untouched
    assert m["real_balance"]["action"] == "in_range" and m["rows"]["train"] == 100


def test_leakage_guard_raises(tmp_path):
    held = sorted(run_eval.forbidden_train_templates())[0]
    ok = [trace(f"a-x-{i:06d}") for i in range(3)]
    excl_file = tmp_path / "excl.jsonl"
    write(excl_file, [{"id": "c-x-000002", "split": "eval"}, {"id": "keep-x-000001", "split": "train"}])
    cases = [
        {"teacher_old": ok + [trace("h-x-000001", template=held)]},                    # held-out question type
        {"teacher_old": ok + [trace("e-x-1000007")]},                                    # eval/fresh/unseen seed range
        {"teacher_old": ok + [trace("c-x-000002")]},                                     # id in an excluded split file
        {"teacher_old": ok + [trace("op-x-000003", template="real.degree_days")]},       # OPSD id prefix
        {"teacher_old": ok + [trace("o-x-000004", template="opsd.capacity_factor")]},     # OPSD template
        {"teacher_old": ok + [trace("g-x-000005", family="real_grid")]},                 # real_grid family
        {"teacher_old": ok + [trace("s-x-000006", schema_id="real_opsd")]},              # real_opsd schema
    ]
    for k, srcs in enumerate(cases):
        with pytest.raises(SystemExit, match="LEAKAGE"):
            build(tmp_path / f"case{k}", srcs, exclude_ids=[excl_file])
    with pytest.raises(SystemExit, match="not_in_train_real"):
        ri = tmp_path / "train_real.jsonl"
        write(ri, [{"id": "r-x-000001"}])
        build(tmp_path / "caseR", {"real": [trace("r-x-000009", template="real.a")]}, real_items=ri)
    assert build(tmp_path / "ok", {"teacher_old": ok}, exclude_ids=[excl_file])["rows"]["train"] == 3


def test_val_split_by_item_keeps_paths_together(tmp_path):
    rows = [trace(f"i{i}-x-{i:06d}", path=p, tag=str(p)) for i in range(40) for p in (1, 2, 3)]
    m = build(tmp_path, {"teacher_v3": rows}, val_frac=0.1)
    tr, va = out_rows(tmp_path), out_rows(tmp_path, "val_final_t16.jsonl")
    assert len(va) == 12 and len(tr) == 108 and m["items"]["val"] == 4 and m["val_item_overlap_with_train"] == 0
    assert not {r["id"] for r in tr} & {r["id"] for r in va}
    assert all(sum(x["id"] == r["id"] for x in va) == 3 for r in va)  # all paths of a val item land in val


def test_forced_final_dropped_and_rows_normalised(tmp_path):
    rows = [trace("a-x-000001"), trace("a-x-000002", forced=True), trace("a-x-000003", n=17), trace("a-x-000004", n=3),
            trace("a-x-000001")]
    m = build(tmp_path, {"teacher_old": rows}, sci_libs=True)
    c = m["per_source"]["teacher_old"]
    assert c["raw"] == 5 and c["dropped_forced_final"] == 1 and c["dropped_over_max_calls"] == 1
    assert c["dropped_duplicate_messages"] == 1 and c["after_filters"] == 2
    got = out_rows(tmp_path)
    assert sorted(r["id"] for r in got) == ["a-x-000001", "a-x-000004"]
    assert all(list(r) == b.ROW_KEYS for r in got)
    r = got[0]
    assert isinstance(r["tools"], str) and json.loads(r["tools"]) == tool_schema(True, True)
    assert r["prompt"][0]["content"] == prompts.PROMPT_VARIANTS["efficient_libs"]
    assert [m_["content"].splitlines()[-1] for m_ in r["prompt"] if m_["role"] == "tool"] == ["[tool calls left: 15]", "[tool calls left: 14]"]
    man = json.loads((tmp_path / "out" / "manifest_t16.json").read_text())
    assert man["token_counter"].startswith("chars/3.5") and set(man["tokens_train"]) == {"p50", "p90", "p99", "max"}
    assert man["sci_libs"] is True and man["variant"] == "efficient_libs"


def test_path_cap_token_filter_replay_and_determinism(tmp_path):
    rows = [trace("a-x-000001", path=p, tag=str(p)) for p in range(1, 6)]
    big = trace("a-x-000002")
    big["prompt"][1]["content"] = "z" * 20000
    rp = [{"prompt": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "a"}],
           "tools": (json.dumps([{"type": "function", "function": {"name": "f"}}]) if i % 2 else None),
           "id": f"replay-{i}", "category": "chat", "source": "s", "license": "x"} for i in range(20)]
    replay_p = tmp_path / "replay.jsonl"
    write(replay_p, rp)
    kw = dict(max_paths=3, max_tokens=2000, replay=replay_p, replay_frac=0.15)
    m = build(tmp_path / "r1", {"teacher_v3": rows + [big]}, **kw)
    m2 = build(tmp_path / "r2", {"teacher_v3": rows + [big]}, **kw)
    assert m["per_source"]["teacher_v3"]["dropped_path_cap"] == 2 and m["per_source"]["teacher_v3"]["dropped_over_max_tokens"] == 1
    assert m["per_source"]["teacher_v3"]["after_balance"] == 3
    assert m["replay"]["rows"] == round(3 * 0.15 / 0.85) and m["rows"]["train"] == 3 + m["replay"]["rows"]
    got = out_rows(tmp_path / "r1")
    assert (tmp_path / "r1" / "out" / "sft_final_t16.jsonl").read_bytes() == (tmp_path / "r2" / "out" / "sft_final_t16.jsonl").read_bytes()
    sb = [r for r in got if r["id"].startswith("a-")]
    rp_out = [r for r in got if r["id"].startswith("replay-")]
    assert len(sb) == 3 and all(isinstance(r["tools"], str) for r in sb)
    assert len(rp_out) == m["replay"]["rows"] and all(r["tools"] is None or isinstance(r["tools"], str) for r in rp_out)
    assert m2["rows"] == m["rows"]


def test_every_output_row_has_row_keys_and_replay_rows_are_normalised(tmp_path):
    rows = [trace(f"a-x-{i:06d}", path=p, tag=str(p)) for i in range(8) for p in (1, 2)]
    rp = [{"prompt": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "a"}],
           "tools": (json.dumps([{"type": "function", "function": {"name": "f"}}]) if i % 2 else None),
           "id": f"replay-{i}", "category": ["chat", "math", "tools"][i % 3], "source": "s", "license": "x"}
          for i in range(30)]
    replay_p = tmp_path / "replay.jsonl"
    write(replay_p, rp)
    m = build(tmp_path, {"teacher_old": rows}, replay=replay_p, replay_frac=0.15, val_frac=0.25)
    for name in ("sft_final_t16.jsonl", "val_final_t16.jsonl"):
        for r in out_rows(tmp_path, name):
            assert list(r) == b.ROW_KEYS
    tr = out_rows(tmp_path)
    rep = [r for r in tr if r["id"].startswith("replay-")]
    assert len(rep) == m["replay"]["rows"] > 0
    assert all(r["template"] is None and r["family"] == "replay" and r["tier"] in {"chat", "math", "tools"}
               and r["generated_with"] == "s" for r in rep)
    assert all(r["tools"] is None or isinstance(r["tools"], str) for r in tr)
    man = json.loads((tmp_path / "out" / "manifest_t16.json").read_text())
    for key in ("by_category", "by_source", "by_license"):
        assert sum(man["replay"][key].values()) == len(rep)


def test_stale_t12_reminders_replaced_when_built_for_t20(tmp_path):
    # t12-style stale reminder lines (11 - k) in the source trace; output built for N=20
    m = build(tmp_path, {"teacher_old": [trace("a-x-000001", n=3, remind=11)]}, max_turns=20)
    assert m["max_turns"] == 20
    got = out_rows(tmp_path, "sft_final_t20.jsonl")
    assert len(got) == 1 and list(got[0]) == b.ROW_KEYS
    tool_msgs = [x for x in got[0]["prompt"] if x["role"] == "tool"]
    assert len(tool_msgs) == 3
    for k, x in enumerate(tool_msgs, start=1):
        hits = [l for l in x["content"].splitlines() if "[tool calls left:" in l]
        assert hits == [f"[tool calls left: {20 - k}]"]


def replay_pool(n=30):
    return [{"prompt": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "a"}],
             "tools": None, "id": f"replay-{i}", "category": "chat", "source": "s", "license": "x"} for i in range(n)]


def test_sample_rows_count_real_frac_whole_items_split_after(tmp_path):
    other = [trace(f"o{i}-x-{i:06d}", template=f"t.{i % 4}", path=p, tag=str(p)) for i in range(60) for p in (1, 2, 3)]
    real = [trace(f"r{i}-x-{i:06d}", template=f"real.{i % 4}", path=p, tag=str(p)) for i in range(60) for p in (1, 2, 3)]
    srcs = {"teacher_old": other, "real": real}
    m = build(tmp_path, srcs, sample_rows=100, val_frac=0.2)
    s = m["sample_rows"]
    assert s["requested"] == 100 and s["real_target"] + s["other_target"] == 100
    nonrep = m["rows"]["train_nonreplay"] + m["rows"]["val_nonreplay"]
    assert 100 <= nonrep <= 106  # whole items of 3 rows: at most one overshoot per side
    tr, va = out_rows(tmp_path), out_rows(tmp_path, "val_final_t16.jsonl")
    assert len(tr) + len(va) == nonrep  # val split ran after sampling, on the sampled rows only
    real_out = [r for r in tr + va if str(r["template"]).startswith("real.")]
    assert abs(len(real_out) / nonrep - 0.35) < 0.05  # real fraction survived the sampling
    per_id = Counter(r["id"] for r in tr + va)
    assert set(per_id.values()) <= {3}  # whole items only: every kept item keeps all 3 paths
    assert not {r["id"] for r in tr} & {r["id"] for r in va}
    assert m["per_source"]["real"]["after_sample"] == len(real_out)
    ref = build(tmp_path / "ref", srcs, val_frac=0.2)
    big = build(tmp_path / "big", srcs, sample_rows=100000, val_frac=0.2)  # target above supply: nothing sampled away
    assert big["rows"]["train_nonreplay"] + big["rows"]["val_nonreplay"] == ref["rows"]["train_nonreplay"] + ref["rows"]["val_nonreplay"]


def test_drop_source_skips_source_and_records_it(tmp_path):
    rows = [trace(f"a-x-{i:06d}") for i in range(6)]
    sd = [trace(f"s-x-{i:06d}") for i in range(6)]
    m = build(tmp_path, {"teacher_old": rows, "selfdistill": sd}, drop_sources=["selfdistill"])
    assert m["dropped_sources"] == ["selfdistill"] and "selfdistill" not in m["per_source"]
    assert {r["id"] for r in out_rows(tmp_path)} == {f"a-x-{i:06d}" for i in range(6)}
    with pytest.raises(SystemExit, match="drop-source"):
        build(tmp_path / "bad", {"teacher_old": rows}, drop_sources=["nope"])


def test_no_real_bypasses_balance_and_real_min_check(tmp_path):
    other = [trace(f"o{i}-x-{i:06d}", template=f"t.{i % 4}") for i in range(50)]
    real = [trace(f"r{i}-x-{i:06d}", template=f"real.{i % 4}") for i in range(50)]
    m = build(tmp_path, {"teacher_old": other, "real": real}, no_real=True)
    assert m["dropped_sources"] == ["real"] and "real" not in m["per_source"]
    assert m["real_balance"]["action"] == "skipped_dropped_real" and m["real_fraction_nonreplay"] == 0.0
    assert m["rows"]["train_nonreplay"] == 50 and all(not r["id"].startswith("r-") for r in out_rows(tmp_path))
    # the real_min > 0 / range check is bypassed with --no-real
    m2 = build(tmp_path / "b", {"teacher_old": other, "real": real}, no_real=True, real_min=0.0, real_frac=0.0, real_max=0.0)
    assert m2["real_fraction_nonreplay"] == 0.0
    with pytest.raises(SystemExit, match="real_min"):
        build(tmp_path / "c", {"teacher_old": other}, real_min=0.0)


def test_replay_frac_zero_adds_no_replay_rows(tmp_path):
    rows = [trace(f"a-x-{i:06d}") for i in range(10)]
    replay_p = tmp_path / "replay.jsonl"
    write(replay_p, replay_pool())
    m = build(tmp_path, {"teacher_old": rows}, replay=replay_p, replay_frac=0.0)
    assert m["replay"]["rows"] == 0 and m["replay"]["requested_frac"] == 0.0
    assert m["rows"]["train"] == 10 and "replay" not in m["by_source_final"]
    assert all(not r["id"].startswith("replay-") for r in out_rows(tmp_path))


def test_max_paths_one_keeps_a_single_path_per_item(tmp_path):
    rows = [trace(f"a-x-{i:06d}", path=p, tag=str(p)) for i in range(5) for p in (1, 2, 3)]
    m = build(tmp_path, {"teacher_v3": rows}, max_paths=1)
    assert m["per_source"]["teacher_v3"]["dropped_path_cap"] == 10
    got = out_rows(tmp_path)
    assert len(got) == 5 and len({r["id"] for r in got}) == 5 and m["rows_per_item"] == 1.0


def test_tag_suffixes_output_files(tmp_path):
    rows = [trace(f"a-x-{i:06d}") for i in range(4)]
    m = build(tmp_path, {"teacher_old": rows}, tag="m1")
    out = tmp_path / "out"
    assert m["tag"] == "m1"
    for fn in ("sft_final_t16_m1.jsonl", "val_final_t16_m1.jsonl", "manifest_t16_m1.json"):
        assert (out / fn).exists()
    assert not (out / "manifest_t16.json").exists()
    assert json.loads((out / "manifest_t16_m1.json").read_text())["tag"] == "m1"


def norm_prompt(row, **kw):
    """The prompt of the row as `final` normalises it with the build() defaults (t16, efficient, no sci-libs)."""
    fmt = dict(max_turns=16, variant="efficient", sci_libs=False)
    fmt.update(kw)
    return b.convert(row, **fmt)["prompt"]


def test_drop_rows_id_sha_drops_one_path_only(tmp_path):
    rows = [trace("a-x-000001", path=p, tag=str(p)) for p in (1, 2, 3)] + [trace("a-x-000002")]
    sha2 = b.row_sha(norm_prompt(trace("a-x-000001", path=2, tag="2")))
    drop = tmp_path / "drop.txt"
    drop.write_text(f"a-x-000001\t{sha2}\n")
    m = build(tmp_path / "a", {"teacher_old": rows}, drop_rows=[drop])
    got = out_rows(tmp_path / "a")
    assert len(got) == 3 and sum(r["id"] == "a-x-000001" for r in got) == 2
    assert not any("step02" in (mm.get("content") or "") for r in got for mm in r["prompt"] if mm["role"] == "assistant")
    c = m["per_source"]["teacher_old"]
    assert c["dropped_listed"] == 1 and c["after_filters"] == 3 and c["dropped_path_cap"] == 0
    man = json.loads((tmp_path / "a" / "out" / "manifest_t16.json").read_text())
    assert man["drop_rows"]["files"] == [str(drop)]
    assert man["drop_rows"]["id_sha_entries"] == 1 and man["drop_rows"]["bare_id_entries"] == 0
    assert man["drop_rows"]["dropped_total"] == 1 and man["drop_rows"]["per_source"] == {"teacher_old": 1}
    assert man["per_source"]["teacher_old"]["dropped_listed"] == 1


def test_drop_rows_bare_id_drops_all_paths_of_the_item(tmp_path):
    rows = [trace("a-x-000001", path=p, tag=str(p)) for p in (1, 2, 3)] + [trace("b-x-000002", path=p, tag=str(p)) for p in (1, 2)]
    drop = tmp_path / "drop.txt"
    drop.write_text("a-x-000001\n")
    m = build(tmp_path / "a", {"teacher_old": rows}, drop_rows=[drop])
    got = out_rows(tmp_path / "a")
    assert {r["id"] for r in got} == {"b-x-000002"} and len(got) == 2
    c = m["per_source"]["teacher_old"]
    assert c["dropped_listed"] == 3 and c["after_filters"] == 2
    man = json.loads((tmp_path / "a" / "out" / "manifest_t16.json").read_text())
    assert man["drop_rows"]["bare_id_entries"] == 1 and man["drop_rows"]["dropped_total"] == 3
    assert man["drop_rows"]["per_source"] == {"teacher_old": 3}


def test_drop_rows_repeatable_files_and_sha_from_another_build_does_not_match(tmp_path):
    rows = [trace("a-x-000001", path=p, tag=str(p)) for p in (1, 2, 3)] + [trace("b-x-000002")]
    sha1 = b.row_sha(norm_prompt(trace("a-x-000001", path=1, tag="1")))
    other = b.row_sha(norm_prompt(trace("a-x-000001", path=2, tag="2"), variant="efficient_libs", sci_libs=True))
    d1, d2 = tmp_path / "d1.txt", tmp_path / "d2.txt"
    d1.write_text(f"a-x-000001\t{sha1}\na-x-000001\t{other}\n")  # the second sha is from another normalisation
    d2.write_text("b-x-000002\n")
    m = build(tmp_path / "a", {"teacher_old": rows}, drop_rows=[d1, d2])
    got = out_rows(tmp_path / "a")
    assert len(got) == 2 and sum(r["id"] == "a-x-000001" for r in got) == 2  # only path 1 dropped
    assert m["per_source"]["teacher_old"]["dropped_listed"] == 2  # path 1 (sha) + b-x-000002 (bare id)
    man = json.loads((tmp_path / "a" / "out" / "manifest_t16.json").read_text())
    assert man["drop_rows"]["files"] == [str(d1), str(d2)]
    assert man["drop_rows"]["id_sha_entries"] == 2 and man["drop_rows"]["bare_id_entries"] == 1


def test_drop_rows_absent_by_default_output_identical(tmp_path):
    rows = [trace("a-x-000001", path=p, tag=str(p)) for p in (1, 2, 3)] + [trace("b-x-000002")]
    m0 = build(tmp_path / "plain", {"teacher_old": rows})
    m1 = build(tmp_path / "empty", {"teacher_old": rows}, drop_rows=[])
    assert "drop_rows" not in m0 and "drop_rows" not in m1
    assert m0["per_source"]["teacher_old"].get("dropped_listed", 0) == 0
    for fn in ("sft_final_t16.jsonl", "val_final_t16.jsonl", "manifest_t16.json"):
        assert (tmp_path / "plain" / "out" / fn).read_bytes() == (tmp_path / "empty" / "out" / fn).read_bytes()
