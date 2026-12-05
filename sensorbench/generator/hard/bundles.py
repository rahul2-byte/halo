"""Real-data bundles for SensorBench-Hard: a real slice (sources.py) plus 2-4 messiness injections (by difficulty).

Eval-side bundles use the `eval_real` entity split, pool-side bundles the `train_real` split (sources.split_assets).
Every injection is a deterministic function of the rng, and the injections applied are recorded in `meta` so the
generator is told which quirks exist (as a data dictionary) and the leakage checks can read them back.
"""
from __future__ import annotations

import io
import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..real import sources as S
from ..noise import mixed_offset_strings

DAYS = {1: 7, 2: 14, 3: 21}
N_ASSETS = {1: 1, 2: 2, 3: 3}
MAIN = {
    "bdg2": "electricity_readings.csv",
    "beijing": "air_quality.csv",
    "pleia": "indoor_temp.csv",
}
VALUE = {"bdg2": "electricity_kwh", "beijing": "PM2.5", "pleia": "indoor_temp_c"}
KEY = {"bdg2": ["timestamp", "building_id"], "beijing": ["station", "year", "month", "day", "hour"],
       "pleia": ["timestamp", "building"]}
TS = {"bdg2": "timestamp", "pleia": "timestamp", "beijing": "timestamp"}
INJECTIONS = ("sentinel", "blanks", "shuffle", "gaps", "conflict_dups", "unit_switch", "mixed_offset")
TIME_COLS = ("timestamp",)
SENTINEL_VALUE = -999.0


@dataclass
class Bundle:
    bundle_id: str
    dataset: str
    pool: str                       # 'eval' or 'pool'
    difficulty: int
    files: dict                    # filename -> csv text
    assets: list
    window: tuple
    injections: list
    notes: list = field(default_factory=list)
    license: str = ""


def _rng(seed: int, dataset: str, pool: str, difficulty: int, salt: str = "") -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(f"{dataset}:{pool}:{difficulty}:{salt}".encode())])


def _slice(rng, dataset: str, split: str, difficulty: int, weather: bool):
    days, n = DAYS[difficulty], N_ASSETS[difficulty]
    if dataset == "bdg2":
        return S.bdg2_slice(rng, split, days, n_b=n, weather=weather, min_valid=0.7)
    if dataset == "beijing":
        return S.beijing_slice(rng, split, days, n_st=min(n, 2), weather=weather, min_valid=0.6)
    if dataset == "pleia":
        return S.pleia_slice(rng, split, days, kind="temp", weather=False)
    raise ValueError(dataset)


def _ts_epoch(s: pd.Series) -> np.ndarray:
    """Epoch seconds. Naive strings are read as UTC for ordering; offset strings (pleia) are converted."""
    return (pd.to_datetime(s, utc=True, format="mixed") - pd.Timestamp("1970-01-01", tz="UTC")
            ).dt.total_seconds().astype(np.int64).to_numpy()


def _prepare_beijing(df: pd.DataFrame) -> pd.DataFrame:
    """Beijing rows have no timestamp column: build an ISO UTC one so the timestamp injection has a field to act on."""
    df = df.copy()
    ts = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df.insert(0, "timestamp", ts.dt.strftime(S.TS_FMT))
    return df


def messify(rng, dataset: str, files: dict, difficulty: int) -> tuple[dict, list]:
    """Apply 2 / 3 / 4 injections (by difficulty) to the main file. Returns (files, injections applied)."""
    main = MAIN[dataset]
    df = pd.read_csv(io.StringIO(files[main]), keep_default_na=False, na_values=[])
    if dataset == "beijing":
        df = _prepare_beijing(df)
    value = VALUE[dataset]
    pool = ["sentinel", "blanks", "shuffle", "gaps"]
    advanced = ["conflict_dups", "mixed_offset"] + (["unit_switch"] if dataset in ("bdg2", "pleia") else [])
    want = {1: 2, 2: 3, 3: 4}[difficulty]
    chosen = [pool[i] for i in rng.permutation(len(pool))[:2]]
    extra = want - len(chosen)
    adv = [advanced[i] for i in rng.permutation(len(advanced))[:extra]]
    chosen = chosen + adv
    applied = []
    df[value] = pd.to_numeric(df[value], errors="coerce")
    if "sentinel" in chosen:
        m = rng.random(len(df)) < 0.03
        df.loc[m, value] = SENTINEL_VALUE
        applied.append({"op": "sentinel", "column": value, "value": -999})
    if "blanks" in chosen:
        m = rng.random(len(df)) < 0.03
        df.loc[m, value] = np.nan
        applied.append({"op": "blanks", "column": value})
    if "gaps" in chosen:
        for _ in range(2):
            ln = int(rng.integers(6, 25))
            s = int(rng.integers(1, max(2, len(df) - ln)))
            df = df.drop(index=df.index[s: s + ln])
        applied.append({"op": "gaps", "blocks": 2})
    if "unit_switch" in chosen and dataset in ("bdg2", "pleia"):
        order = np.argsort(_ts_epoch(df[TS[dataset]]), kind="stable") if TS[dataset] else np.arange(len(df))
        cut = int(len(df) * float(rng.uniform(0.35, 0.65)))
        before = df.index[order[:cut]]
        df["reading_unit"] = "kWh"
        df.loc[before, value] = np.round(df.loc[before, value] * 1000.0, 3)
        df.loc[before, "reading_unit"] = "Wh"
        applied.append({"op": "unit_switch", "column": value, "from": "Wh", "to": "kWh"})
    if "conflict_dups" in chosen:
        keys = KEY[dataset]
        k = max(3, int(len(df) * 0.04))
        pick = rng.choice(df.index.to_numpy(), size=min(k, len(df)), replace=False)
        dup = df.loc[pick].copy()
        dup[value] = np.round(dup[value].astype(float) * (1 + rng.uniform(0.05, 0.3, len(dup))) + 0.25, 3)
        df["received_at"] = np.arange(len(df))
        dup["received_at"] = len(df) + np.arange(len(dup))
        df = pd.concat([df, dup]).sort_values(keys[0], kind="stable")
        applied.append({"op": "conflict_dups", "key": keys, "n_dups": int(len(dup))})
    if "shuffle" in chosen:
        df = df.iloc[rng.permutation(len(df))]
        applied.append({"op": "shuffle"})
    if "mixed_offset" in chosen and TS[dataset]:
        secs = _ts_epoch(df[TS[dataset]])
        df[TS[dataset]] = mixed_offset_strings(rng, secs)
        applied.append({"op": "mixed_offset", "column": TS[dataset]})
    out = dict(files)
    out[main] = df.reset_index(drop=True).to_csv(index=False, lineterminator="\n", na_rep="")
    return out, applied


def build_bundle(seed: int, dataset: str, pool: str, difficulty: int, weather: bool = False) -> Bundle | None:
    """Deterministic in (seed, dataset, pool, difficulty). None if the slice fails the sources' validity checks."""
    if pool not in ("eval", "pool"):
        raise ValueError(pool)
    split = "eval_real" if pool == "eval" else "train_real"
    rng = _rng(seed, dataset, pool, difficulty)
    sl = _slice(rng, dataset, split, difficulty, weather=weather and dataset == "bdg2")
    if sl is None:
        return None
    files, applied = messify(_rng(seed, dataset, pool, difficulty, "mess"), dataset, sl.files, difficulty)
    assets = list(sl.params.get("buildings") or sl.params.get("stations") or [sl.params.get("building")
                                                                             or sl.params.get("country")])
    bid = f"hb-{dataset}-{pool}-d{difficulty}-{seed:07d}"
    return Bundle(bundle_id=bid, dataset=dataset, pool=pool, difficulty=difficulty, files=files,
                  assets=[str(a) for a in assets if a is not None],
                  window=(str(sl.params["start"]), str(sl.params["end"])), injections=applied,
                  notes=_notes(files, dataset, applied), license=S.LICENSES[dataset])


def _notes(files: dict, dataset: str, applied: list) -> list[str]:
    """Data-dictionary facts about the bundle (no answers): what is in the files and which quirks exist."""
    out = []
    v = VALUE[dataset]
    for op in applied:
        if op["op"] == "sentinel":
            out.append(f"{v} uses -999 for missing in some rows.")
        elif op["op"] == "blanks":
            out.append(f"Some {v} cells are empty.")
        elif op["op"] == "shuffle":
            out.append("Rows are not in time order.")
        elif op["op"] == "gaps":
            out.append("Some stretches of time have no rows.")
        elif op["op"] == "conflict_dups":
            out.append(f"Some {'+'.join(op['key'][:2])} keys appear more than once with different values; "
                       "received_at is the arrival sequence number.")
        elif op["op"] == "unit_switch":
            out.append("The reading_unit column changes from Wh to kWh partway through the file.")
        elif op["op"] == "mixed_offset":
            out.append(f"The {op['column']} strings carry mixed UTC offsets.")
    return out


def schema_text(files: dict) -> str:
    """Column list, row count, and numeric ranges per file. No row values beyond a 4-row head."""
    lines = []
    for name, text in files.items():
        df = pd.read_csv(io.StringIO(text), keep_default_na=False, na_values=[])
        lines.append(f"## {name}: {len(df)} rows; columns: {', '.join(df.columns)}")
        num = df.apply(pd.to_numeric, errors="coerce")
        for c in df.columns:
            if num[c].notna().mean() > 0.5:
                lines.append(f"  {c}: numeric, min {num[c].min()}, max {num[c].max()}")
            else:
                lines.append(f"  {c}: text, e.g. {df[c].iloc[0]!r}")
        lines.append("  head:\n" + df.head(4).to_csv(index=False, lineterminator="\n"))
    return "\n".join(lines)


def bundle_entity_key(b: Bundle) -> list[str]:
    return [f"{b.dataset}:{a}" for a in b.assets]
