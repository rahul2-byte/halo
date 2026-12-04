"""select_items (pure selection + tar layout) and eval.sh --items_tar untarring; no network."""
import json
import subprocess
import sys
import tarfile
from pathlib import Path

from sensorbench.scripts import select_items as si

EVAL_SH = Path(__file__).resolve().parents[1] / "scripts" / "eval.sh"


def _rows(n_legacy=3, per=6):
    rows = [{"id": f"L{i}", "template": "a", "files": {}} for i in range(si.N_LEGACY)]
    for t in ("a", "b", "c", "h"):
        rows += [{"id": f"{t}{i}", "template": t, "files": {}} for i in range(per)]
    return rows


def test_select_rules():
    rows = _rows()
    per = {"a": {"accuracy": 0.5}, "b": {"accuracy": 0.9}}
    teacher, selfd = si.select(rows, {"a0"}, per, {"a", "b"}, {"a", "b", "c", "h"}, {"h"},
                               n_new=4, n_weak=3, n_self=7)
    tids = {r["id"] for r in teacher}
    sids = {r["id"] for r in selfd}
    assert not tids & sids and "a0" not in tids | sids
    assert not any(r["template"] == "h" for r in teacher + selfd)
    assert {r["template"] for r in teacher} == {"a", "c"}            # weak v1 + v2-only; strong v1 (b) skipped
    assert sum(r["template"] == "c" for r in teacher) == 4 and sum(r["template"] == "a" for r in teacher) == 3
    assert all(not r["id"].startswith("L") for r in teacher + selfd)  # beyond the legacy prefix
    assert len(selfd) == 7
    assert si.select(rows, {"a0"}, per, {"a", "b"}, {"a", "b", "c", "h"}, {"h"}, 4, 3, n_self=7) == (teacher, selfd)


def test_write_set_and_eval_untar(tmp_path):
    d = tmp_path / "d"
    (d / "files/train/x1").mkdir(parents=True)
    (d / "files/train/x1/f.csv").write_text("a\n1\n")
    row = {"id": "x1", "template": "a", "files": {"f.csv": "train/x1/f.csv"}}
    si.write_set([row], "s", d)
    with tarfile.open(d / "s.tar") as tf:
        assert sorted(tf.getnames()) == ["files/train/x1/f.csv", "train.jsonl"]
    dest = tmp_path / "dest"; dest.mkdir()
    r = subprocess.run(["bash", "-c", f'. "{EVAL_SH}"\nfetch_items_tar "{d / "s.tar"}" "{dest}"'],
                       capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "PY": sys.executable})
    assert r.returncode == 0, r.stderr
    assert json.loads((dest / "train.jsonl").read_text())["id"] == "x1" and (dest / "files/train/x1/f.csv").exists()


def test_package_items_tar_any_split(tmp_path):
    from sensorbench.scripts import package_items as pk
    src = tmp_path / "src"; (src / "files/heldout_real/x1").mkdir(parents=True)
    (src / "files/heldout_real/x1/f.csv").write_text("a\n1\n")
    (src / "heldout_real.jsonl").write_text(json.dumps({"id": "x1", "files": {"f": "heldout_real/x1/f.csv"}}) + "\n")
    t = tmp_path / "t.tar"
    assert pk.pack(src, "heldout_real", t) == ["x1"]
    dest = tmp_path / "dest"; dest.mkdir()
    env = {"PATH": "/usr/bin:/bin", "PY": sys.executable}
    ok = subprocess.run(["bash", "-c", f'. "{EVAL_SH}"\nfetch_items_tar "{t}" "{dest}" heldout_real'], capture_output=True, text=True, env=env)
    assert ok.returncode == 0, ok.stderr
    assert (dest / "heldout_real.jsonl").exists()
    bad = subprocess.run(["bash", "-c", f'. "{EVAL_SH}"\nfetch_items_tar "{t}" "{dest}" train'], capture_output=True, text=True, env=env)
    assert bad.returncode != 0
