"""SensorBench-Hard bundles: determinism, recorded messiness, entity split, registry rules (no API calls)."""
import io

import pandas as pd
import pytest

from sensorbench.generator.real import sources as S

pytestmark = pytest.mark.skipif(not (S.RAW / "bdg2_electricity.csv").exists(),
                                reason="run sensorbench.scripts.fetch_real first")

from sensorbench.generator.hard import bundles as B  # noqa: E402
from sensorbench.generator.hard.kinds import KINDS, buildable  # noqa: E402


def _bundles(ds, pool, lvl, n=6):
    out = []
    for i in range(n):
        b = B.build_bundle(5_000_000 + i, ds, pool, lvl)
        if b is not None:
            out.append(b)
    return out


@pytest.mark.parametrize("ds", ["bdg2", "beijing", "pleia"])
def test_bundle_is_deterministic(ds):
    a = B.build_bundle(5_000_002, ds, "eval", 2)
    b = B.build_bundle(5_000_002, ds, "eval", 2)
    assert a is not None and b is not None
    assert a.files == b.files and a.injections == b.injections and a.notes == b.notes


def test_bundle_seed_changes_content():
    a = B.build_bundle(5_000_002, "beijing", "eval", 1)
    b = B.build_bundle(5_000_003, "beijing", "eval", 1)
    assert a.files != b.files


@pytest.mark.parametrize("lvl", [1, 2, 3])
def test_injection_count_and_notes_match_difficulty(lvl):
    for b in _bundles("beijing", "eval", lvl):
        ops = [i["op"] for i in b.injections]
        assert len(ops) == {1: 2, 2: 3, 3: 4}[lvl]
        assert len(set(ops)) == len(ops)
        assert set(ops) <= set(B.INJECTIONS)
        if "sentinel" in ops:
            assert any("-999" in n for n in b.notes)
            assert "-999" in next(iter(b.files.values()))


def test_unit_switch_writes_reading_unit_column():
    hits = [b for b in _bundles("bdg2", "eval", 3, n=12) if any(i["op"] == "unit_switch" for i in b.injections)]
    if not hits:
        pytest.skip("no unit_switch draw in this sample")
    head = hits[0].files["electricity_readings.csv"].splitlines()[0]
    assert "reading_unit" in head.split(",")
    assert "Wh" in hits[0].files["electricity_readings.csv"]


def test_eval_and_pool_entities_are_disjoint():
    ev = {a for b in _bundles("beijing", "eval", 1, n=10) for a in b.assets}
    pl = {a for b in _bundles("beijing", "pool", 1, n=10) for a in b.assets}
    assert ev and pl
    assert not (ev & pl)


def test_registry_excludes_held_out_and_unavailable_from_pool():
    pool = {k.id for k in buildable("pool")}
    assert not pool & {"HK-03", "HK-07", "HK-09", "HK-14"}
    assert "HK-14" not in {k.id for k in buildable("eval")}
    assert not KINDS["HK-14"].available
    assert len(buildable("eval")) >= 10


def test_schema_text_has_no_full_data():
    b = B.build_bundle(5_000_002, "bdg2", "eval", 3)
    text = B.schema_text(b.files)
    n_rows = len(pd.read_csv(io.StringIO(b.files["electricity_readings.csv"])))
    assert f"electricity_readings.csv: {n_rows} rows" in text
    assert text.count("\n") < 200
