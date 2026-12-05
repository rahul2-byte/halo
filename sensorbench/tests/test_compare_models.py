"""compare_models tests: output schema of build_summary + the runs/bigmodel-only output guard. No network."""
import json
from pathlib import Path

import pytest

from sensorbench.scripts import compare_models as cm


def _rec(**over):
    r = {"id": "x-1", "seed": 0, "template": "trend.linear_slope_per_day", "family": "trend", "tier": "easy",
         "schema_id": "grid_v3", "objective": 1.0, "completed": True, "format_ok": True, "n_tool_calls": 3,
         "n_errors": 0, "completion_tokens": 500, "prompt_tokens": 4000, "usd": 0.01, "wall_s": 12.0,
         "failure": None, "error": None, "model": "fake"}
    r.update(over)
    return r


HELDOUT = {"ratio.time_weighted_mean_ratio"}


def test_build_summary_schema():
    records = [_rec(), _rec(id="x-2", template="ratio.time_weighted_mean_ratio", objective=0.0, completed=False,
                          format_ok=False, usd=0.02, wall_s=30.0, failure="api", error="boom")]
    s = cm.build_summary(records, HELDOUT, model="fake-model", provider="nebius", price=(1.0, 2.0, 0.5),
                         conditions={"seed": 0})
    assert s["schema"] == "bigmodel-compare/v1"
    assert s["model"] == "fake-model" and s["provider"] == "nebius"
    assert s["n_items"] == 2 and s["n_episodes"] == 2
    assert s["accuracy"] == 0.5
    assert s["trained_accuracy"] == 1.0 and s["trained_n"] == 1
    assert s["heldout_accuracy"] == 0.0 and s["heldout_n"] == 1
    assert s["no_answer_rate"] == 0.5
    assert s["format_ok_rate"] == 0.5
    assert s["mean_tool_calls"] == 3.0
    assert s["mean_wall_s"] == 21.0
    assert s["prompt_tokens"] == 8000 and s["completion_tokens"] == 1000
    assert s["cost_usd"] == pytest.approx(0.03)
    assert s["cost_per_1000_questions"] == pytest.approx(15.0)
    assert s["price_per_M_in_out_cached"] == [1.0, 2.0, 0.5]
    assert s["failures"]["total"] == 1 and s["failures"]["api"] == 1
    assert "trend.linear_slope_per_day" in s["per_template"]
    assert s["conditions"] == {"seed": 0}
    # the whole summary must be JSON-serializable (result.json is written with json.dumps)
    json.dumps(s)


def test_build_summary_empty():
    s = cm.build_summary([], HELDOUT, model="m", provider="nebius", price=(1, 2, 1), conditions={})
    assert s["schema"] == cm.SCHEMA and s["n_episodes"] == 0
    assert s["no_answer_rate"] is None and s["cost_per_1000_questions"] is None
    json.dumps(s)


def test_guard_out_only_under_runs_bigmodel(tmp_path, monkeypatch):
    root = cm.BIGMODEL_ROOT
    assert cm.guard_out(root / "mymodel") == (root / "mymodel").resolve()
    with pytest.raises(SystemExit):
        cm.guard_out(tmp_path / "elsewhere")
    with pytest.raises(SystemExit):
        cm.guard_out(root.parent / "data" / "x" / "teacher_out")
    with pytest.raises(SystemExit):
        cm.guard_out(root / "teacher_out_model")
    with pytest.raises(SystemExit):
        cm.guard_out(cm.WHITE / "runs" / "eval40" / "raw")


def test_cost_usd_cached():
    assert cm.cost_usd((1.0, 2.0, 0.5), tin=1000, tout=100, cached=400) == pytest.approx((600 * 1.0 + 400 * 0.5 + 100 * 2.0) / 1e6)
    assert cm.cost_usd((1.0, 2.0, 0.5), tin=100, tout=0, cached=999) == pytest.approx(100 * 0.5 / 1e6)  # cached clamped to tin
