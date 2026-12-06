"""Incremental trajectory writes: every finished episode is on disk before the run ends, so a kill keeps it."""
import json
from pathlib import Path

import pytest

from sensorbench.eval import run_eval as re_


def _traj(i):
    return {"id": f"t{i}", "seed": 0, "objective": 1.0, "messages": [{"role": "assistant", "content": f"a{i}"}]}


def test_each_episode_is_on_disk_before_the_run_ends(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    sink = re_.TrajectorySink(path)
    sink({"id": "t0"}, [_traj(0)])
    # the process is killed here: no close(), no end-of-run write
    assert [json.loads(l)["id"] for l in path.read_text().splitlines()] == ["t0"]
    sink({"id": "t1"}, [_traj(1)])
    assert [json.loads(l)["id"] for l in path.read_text().splitlines()] == ["t0", "t1"]
    sink.close()


def test_one_line_per_trajectory_and_messages_survive(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    sink = re_.TrajectorySink(path)
    sink({"id": "t0"}, [_traj(0), _traj(1)])
    sink.close()
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    assert [r["messages"][0]["content"] for r in rows] == ["a0", "a1"]


def test_sink_truncates_an_existing_file(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    path.write_text('{"stale": true}\n')
    sink = re_.TrajectorySink(path)
    sink.close()
    assert path.read_text() == ""


def test_non_json_values_are_written_as_strings(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    sink = re_.TrajectorySink(path)
    sink({"id": "t0"}, [{"id": "t0", "when": object()}])
    sink.close()
    assert json.loads(path.read_text())["when"].startswith("<object object")


def test_main_writes_trajectories_as_episodes_finish(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    import shutil

    from sensorbench.sandbox import SubprocessBackend

    fix = Path(__file__).parent / "fixtures" / "env"
    openai = pytest.importorskip("openai")
    shutil.copytree(fix / "files", tmp_path / "files")
    items = [json.loads(fix.joinpath("items.jsonl").read_text().splitlines()[0])]
    items_path = tmp_path / "eval.jsonl"
    items_path.write_text(json.dumps(items[0]) + "\n")
    final = 'FINAL_ANSWER: {"value": 3, "unit": null}'

    class Client:
        def __init__(self, **_kw):
            self.chat = NS(completions=NS(create=self.create))

        async def create(self, **_kw):
            return NS(choices=[NS(message=NS(content=final, tool_calls=None), finish_reason="stop")],
                      usage=NS(completion_tokens=7))

    monkeypatch.setattr(openai, "AsyncOpenAI", Client)
    monkeypatch.setattr(re_, "make_sandbox", lambda *_a, **_k: SubprocessBackend())
    out = tmp_path / "out"
    res = re_.main(["--base_url", "http://x/v1", "--model", "fake", "--data_root", str(tmp_path), "--split", "eval",
                    "--items", str(items_path), "--seeds", "0,1", "--out", str(out), "--metrics_every_s", "0",
                    "--retries", "0"])
    assert res["status"]["ok"]
    rows = [json.loads(l) for l in (out / "trajectories.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and {r["seed"] for r in rows} == {0, 1}
    assert all(r["retries"] == 0 and r["replies"] == 1 and r["wall_s"] >= 0 for r in rows)
    assert (out / "result.json").exists()
