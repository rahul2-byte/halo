"""Held-out guard for training data: check_train_dataset refuses rows that name a held-out template.

The list is run_eval.heldout_set(); the guard must refuse every template that list names, and a row without a template.
"""
import json
from pathlib import Path

import pytest

from sensorbench.eval import run_eval
from sensorbench.scripts import check_train_dataset as G

ROOT = Path(__file__).resolve().parents[2]
MIX = ROOT / "data" / "sft_r3" / "train" / "sft_r3_mix.jsonl"
TRACES = ROOT / "data" / "sft_r3" / "traces_qwen38.jsonl"


def test_refuses_a_heldout_row_in_a_file(tmp_path):
    held = sorted(run_eval.forbidden_train_templates())[0]
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"id": "x", "template": held}) + "\n"
                    + json.dumps({"id": "y", "template": "resample.bucket_mean"}) + "\n")
    with pytest.raises(SystemExit, match="HELDOUT TEMPLATE IN TRAINING DATA"):
        G.check_file(path)


def test_refuses_opsd_rows_by_prefix():
    with pytest.raises(SystemExit, match="opsd.capacity_factor"):
        G.check_rows([{"template": "opsd.capacity_factor"}])


def test_clean_rows_pass_and_are_counted():
    assert G.check_rows([{"template": "real.week_over_week"}, {"template": "resample.bucket_mean"}]) == 2


def test_the_guard_reads_the_eval_held_out_list(monkeypatch):
    monkeypatch.setattr(run_eval, "forbidden_train_templates", lambda: {f"fake.t{i}" for i in range(9)} | {"fake.only"})
    with pytest.raises(SystemExit, match="fake.only"):
        G.check_rows([{"template": "fake.only"}])
    with pytest.raises(SystemExit, match="fake.t1"):
        G.check_rows([{"template": "fake.t1"}])
    assert G.check_rows([{"template": "real.week_over_week"}]) == 1


def test_a_held_out_list_that_is_too_small_is_refused(monkeypatch):
    monkeypatch.setattr(run_eval, "forbidden_train_templates", lambda: {"fake.only"})
    with pytest.raises(SystemExit, match="generator import failed"):
        G.check_rows([{"template": "real.week_over_week"}])


def test_a_row_without_a_template_is_refused():
    with pytest.raises(SystemExit, match="without a template id"):
        G.check_rows([{"id": "no-template"}])


@pytest.mark.skipif(not TRACES.exists(), reason="r3 traces not built on this machine")
def test_the_r3_traces_are_clean():
    assert G.check_file(TRACES) == 1050


@pytest.mark.skipif(not MIX.exists(), reason="r3 mix not built on this machine")
def test_the_r3_mix_is_clean():
    assert G.check_file(MIX) == 1500
