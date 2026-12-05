"""Pure parts of the calibration runner: stage-2 selection, the per-kind table, price lookup and the output guard."""

import pytest

from sensorbench.scripts import hard_calibrate as hc


def rec(item_id, model, session, turn_scores, kind="k1", diff="hard", usd=0.01, tools=2, reason=100, wall=3.0):
    return {"id": item_id, "model": model, "session_correct": session, "turn_scores": turn_scores, "kind": kind,
            "difficulty": diff, "usd": usd, "n_tool_calls": tools, "reasoning_tokens": reason, "wall_s": wall}


def test_stage2_keeps_only_items_no_stage1_model_solved():
    items = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    stage1 = [rec("a", "cheap1", True, [1.0, 1.0]), rec("b", "cheap1", False, [1.0, 0.0]),
              rec("b", "cheap2", False, [0.0, 0.0]), rec("c", "cheap2", True, [1.0])]
    assert [it["id"] for it in hc.select_stage2_items(items, stage1)] == ["b"]


def test_stage2_keeps_an_item_no_stage1_record_covers():
    assert [it["id"] for it in hc.select_stage2_items([{"id": "z"}], [])] == ["z"]


def test_table_rows_per_kind_difficulty_model():
    rows = hc.build_table([
        rec("a", "m", True, [1.0, 1.0], usd=0.02),
        rec("b", "m", False, [1.0, 0.0, 1.0], usd=0.03),
        rec("c", "m", True, [1.0], kind="k2", diff="easy", usd=0.01),
    ])
    by = {(r["kind"], r["difficulty"]): r for r in rows}
    k1 = by[("k1", "hard")]
    assert k1["n"] == 2 and k1["session_acc"] == 0.5
    assert k1["turn_acc"] == pytest.approx(4 / 5)
    assert k1["mean_turns"] == pytest.approx(2.5)
    assert k1["usd"] == pytest.approx(0.05)
    assert by[("k2", "easy")]["session_acc"] == 1.0
    assert "| k1 | hard | m | 2 |" in hc.render_table(rows)


def test_price_table_marks_verified_and_default():
    assert hc.price_for("openrouter", "deepseek/deepseek-v4-pro")[3] == "verified-json"
    pi, po, pc, status = hc.price_for("nebius", "some/unknown-model")
    assert status == "default-unverified" and pi > 0 and po > 0


def test_output_outside_calibrate_root_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        hc.guard_out(tmp_path / "x")
    with pytest.raises(SystemExit):
        hc.guard_out(hc.CALIBRATE_ROOT / "teacher_out")
    assert hc.guard_out(hc.CALIBRATE_ROOT / "smoke" / "run") == (hc.CALIBRATE_ROOT / "smoke" / "run").resolve()


def test_pacer_cool_down_delays_the_next_start():
    p = hc.Pacer(concurrency=2, min_interval=0.0)
    p.cool_down(5.0)
    import time
    t0 = time.time()
    with p.slot():
        pass
    assert time.time() - t0 >= 4.0  # the cool-down, not the (zero) minimum interval, sets the wait
