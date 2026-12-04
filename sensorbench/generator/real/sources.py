"""Loaders, split policy and slicers for the real datasets. Raw files live in data/real/raw (see scripts/fetch_real.py).

Leakage policy (enforced here, tested in tests/test_real_*.py):
  * train_real and eval_real use DISJOINT assets (hash-ranked 70/30 split of buildings / stations; PLEIA: A,B vs C)
    AND disjoint time ranges (train: first 60% of each dataset's span, eval: last 30%, a 10% gap between).
  * heldout_real uses only the OPSD dataset, which train_real / eval_real never touch.
"""
from __future__ import annotations

import functools
import os
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(os.environ.get("SENSORBENCH_REAL_RAW") or Path(__file__).resolve().parents[3] / "data" / "real" / "raw")
SPLITS = ("train_real", "eval_real", "heldout_real")
POOL_DATASETS = ("bdg2", "beijing", "pleia")   # used by train_real / eval_real
HELDOUT_DATASET = "opsd"                        # used only by heldout_real
LICENSES = {
    "bdg2": "CC BY-SA 4.0", "beijing": "CC BY 4.0", "pleia": "CC BY 4.0",
    "opsd": "CC BY 4.0 intended (data license string not verified; see manifest)",
}
TS_FMT = "%Y-%m-%d %H:%M:%S"
OPSD_TZ = {"AT": "Europe/Vienna", "BE": "Europe/Brussels", "DE": "Europe/Berlin", "DK": "Europe/Copenhagen",
           "ES": "Europe/Madrid", "FR": "Europe/Paris", "IT": "Europe/Rome", "NL": "Europe/Amsterdam",
           "SE": "Europe/Stockholm", "CH": "Europe/Zurich", "PL": "Europe/Warsaw", "CZ": "Europe/Prague",
           "NO": "Europe/Oslo", "FI": "Europe/Helsinki", "PT": "Europe/Lisbon", "HU": "Europe/Budapest",
           "GR": "Europe/Athens", "IE": "Europe/Dublin", "RO": "Europe/Bucharest", "SK": "Europe/Bratislava"}


@dataclass
class Slice:
    files: dict                    # filename -> csv text
    params: dict                   # template-agnostic params (asset ids, columns, window)
    prov: dict = field(default_factory=dict)


# ------------------------------------------------------------------ loaders (cached)
@functools.lru_cache(maxsize=None)
def bdg2():
    el = pd.read_csv(RAW / "bdg2_electricity.csv", index_col=0, parse_dates=True)
    meta = pd.read_csv(RAW / "bdg2_metadata.csv").set_index("building_id")
    w = pd.read_csv(RAW / "bdg2_weather.csv", parse_dates=["timestamp"])
    return el, meta, {s: g.drop(columns="site_id").set_index("timestamp") for s, g in w.groupby("site_id")}


@functools.lru_cache(maxsize=None)
def beijing() -> pd.DataFrame:
    parts = []
    for f in sorted((RAW / "beijing").rglob("PRSA_Data_*.csv")):
        parts.append(pd.read_csv(f, na_values=["NA"]))
    df = pd.concat(parts, ignore_index=True).drop(columns="No")
    df["ts"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    return df


@functools.lru_cache(maxsize=None)
def pleia():
    base = next((RAW / "pleia").rglob("processed_data"))
    out = {}
    for b in "ABC":
        c = pd.read_csv(base / f"cons{b}-60T.csv", sep=";")[["Date", "dif_cons_real"]]
        t = pd.read_csv(base / f"temp-sensor{b}-60T.csv", sep=";").rename(columns={"V2": "indoor_temp_c"})
        out[b] = (c, t)
    w = pd.read_csv(base / "data-weather-60T.csv", sep=";")[["Date", "tmed", "vvmed"]]
    return out, w


def _pl_index(df):
    return pd.to_datetime(df["Date"].str[:19])


@functools.lru_cache(maxsize=None)
def opsd():
    head = pd.read_csv(RAW / "opsd_60min.csv", nrows=0).columns
    keep = ["utc_timestamp"] + [c for c in head if re.match(r"^[A-Z]{2}_(load_actual_entsoe_transparency|(solar|wind|wind_onshore|wind_offshore)_(capacity|generation_actual))$", c)]
    df = pd.read_csv(RAW / "opsd_60min.csv", usecols=keep)
    df["ts"] = pd.to_datetime(df["utc_timestamp"].str[:19].str.replace("T", " "))
    return df


def opsd_load_countries() -> list:
    return sorted(c[:2] for c in opsd().columns if c.endswith("_load_actual_entsoe_transparency") and c[:2] in OPSD_TZ)


def opsd_gen_series() -> list:
    """(country, kind) with both generation and capacity columns."""
    cols = set(opsd().columns)
    return sorted((c[:2], c[3:-len("_generation_actual")]) for c in cols
                  if c.endswith("_generation_actual") and c.replace("_generation_actual", "_capacity") in cols)


# ------------------------------------------------------------------ split policy
def split_assets(dataset: str, split: str, assets) -> list:
    a = sorted(assets)
    if split == "heldout_real":
        return a if dataset == HELDOUT_DATASET else []
    if dataset == HELDOUT_DATASET:
        return []
    if dataset == "pleia":
        return ["C"] if split == "eval_real" else ["A", "B"]
    ranked = sorted(a, key=lambda x: zlib.crc32(f"{dataset}:{x}".encode()))
    ev = {ranked[i] for i in range(len(ranked)) if i % 10 >= 7}
    return [x for x in a if (x in ev) == (split == "eval_real")]


@functools.lru_cache(maxsize=None)
def span(dataset: str) -> tuple:
    if dataset == "bdg2":
        return pd.Timestamp("2016-01-01"), pd.Timestamp("2018-01-01")
    if dataset == "beijing":
        return pd.Timestamp("2013-03-01"), pd.Timestamp("2017-03-01")
    if dataset == "pleia":
        _, w = pleia()
        i = _pl_index(w)
        return i.min().normalize(), i.max().normalize() + pd.Timedelta(days=1)
    i = opsd()["ts"]
    return pd.Timestamp("2015-01-01"), pd.Timestamp("2020-10-01")


def time_range(dataset: str, split: str) -> tuple:
    s, e = span(dataset)
    if split == "heldout_real":
        return s, e
    d = (e - s).days
    if split == "train_real":
        return s, s + pd.Timedelta(days=int(d * 0.60))
    return s + pd.Timedelta(days=int(d * 0.70)), e


def pick_window(rng, dataset: str, split: str, days: int, start: pd.Timestamp | None = None) -> tuple:
    lo, hi = time_range(dataset, split)
    n = (hi - lo).days - days
    if n < 1:
        raise ValueError("window longer than range")
    if start is None:
        start = lo + pd.Timedelta(days=int(rng.integers(0, n + 1)))
    return start, start + pd.Timedelta(days=days)


def csv_text(df: pd.DataFrame, na_rep: str = "") -> str:
    return df.to_csv(index=False, lineterminator="\n", na_rep=na_rep)


# ------------------------------------------------------------------ slicers
def bdg2_slice(rng, split, days, n_b=1, weather=False, min_valid=0.75):
    el, meta, wx = bdg2()
    ok = [b for b in el.columns if el[b].notna().mean() >= 0.5 and meta.loc[b, "site_id"] in wx]
    pool = split_assets("bdg2", split, ok)
    b0 = pool[int(rng.integers(len(pool)))]
    site = meta.loc[b0, "site_id"]
    mates = [b for b in pool if meta.loc[b, "site_id"] == site]
    others = [b for b in mates if b != b0]
    bs = [b0] + [others[i] for i in rng.permutation(len(others))[: n_b - 1]]
    start, end = pick_window(rng, "bdg2", split, days)
    sub = el.loc[start:end - pd.Timedelta(hours=1), bs]
    if (sub.notna().mean() < min_valid).any():
        return None
    long = sub.stack(future_stack=True).rename("electricity_kwh").reset_index()
    long.columns = ["timestamp", "building_id", "electricity_kwh"]
    long = long.sort_values(["building_id", "timestamp"], kind="stable")
    long["timestamp"] = long["timestamp"].dt.strftime(TS_FMT)
    files = {"electricity_readings.csv": csv_text(long)}
    m = meta.loc[bs, ["site_id", "primaryspaceusage", "sqm", "timezone"]].reset_index()
    files["buildings.csv"] = csv_text(m)
    if weather:
        w = wx[site].loc[start:end - pd.Timedelta(hours=1), ["airTemperature", "dewTemperature", "windSpeed"]]
        if len(w) < 24 * days * 0.5 or w.index.duplicated().any():
            return None
        w = w.reset_index()
        w["timestamp"] = w["timestamp"].dt.strftime(TS_FMT)
        files["weather.csv"] = csv_text(w)
    return Slice(files, {"buildings": bs, "start": start, "end": end, "site": site},
                 {"dataset": "bdg2", "assets": bs, "site": site, "start": str(start), "end": str(end),
                  "license": LICENSES["bdg2"]})


def beijing_slice(rng, split, days, n_st=1, weather=False, min_valid=0.7):
    df = beijing()
    pool = split_assets("beijing", split, df["station"].unique())
    sts = [pool[i] for i in rng.permutation(len(pool))[:n_st]]
    start, end = pick_window(rng, "beijing", split, days)
    sub = df[(df["station"].isin(sts)) & (df["ts"] >= start) & (df["ts"] < end)].sort_values(["station", "ts"], kind="stable")
    if len(sub) < 24 * days * n_st or sub.groupby("station")["PM2.5"].apply(lambda s: s.notna().mean()).min() < min_valid:
        return None
    aq = sub[["station", "year", "month", "day", "hour", "PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]]
    files = {"air_quality.csv": csv_text(aq, "NA")}
    if weather:
        w = sub[["station", "ts", "TEMP", "PRES", "DEWP", "RAIN", "wd", "WSPM"]].copy()
        w.insert(1, "time", w.pop("ts").dt.strftime(TS_FMT))
        files["weather.csv"] = csv_text(w, "NA")
    return Slice(files, {"stations": sts, "start": start, "end": end},
                 {"dataset": "beijing", "assets": sts, "start": str(start), "end": str(end), "license": LICENSES["beijing"]})


def pleia_slice(rng, split, days, kind="cons", weather=False):
    data, w = pleia()
    pool = split_assets("pleia", split, list(data))
    b = pool[int(rng.integers(len(pool)))]
    start, end = pick_window(rng, "pleia", split, days)
    src = data[b][0 if kind == "cons" else 1]
    idx = _pl_index(src)
    sub = src[(idx >= start) & (idx < end)].rename(columns={"Date": "timestamp"})
    if len(sub) < 24 * days * 0.6:
        return None
    name = "consumption.csv" if kind == "cons" else "indoor_temp.csv"
    sub = sub.assign(building=b)
    sub = sub[["timestamp", "building"] + [c for c in sub.columns if c not in ("timestamp", "building")]]
    files = {name: csv_text(sub)}
    if weather:
        wi = _pl_index(w)
        ws = w[(wi >= start) & (wi < end)].rename(columns={"Date": "timestamp"})
        if len(ws) < 24 * days * 0.6:
            return None
        files["weather.csv"] = csv_text(ws)
    return Slice(files, {"building": b, "start": start, "end": end},
                 {"dataset": "pleia", "assets": [b], "start": str(start), "end": str(end), "license": LICENSES["pleia"]})


def opsd_slice(rng, split, days, cols, country, start=None):
    """cols: list of source columns to emit with utc_timestamp (original names kept)."""
    df = opsd()
    start, end = pick_window(rng, "opsd", split, days, start)
    sub = df[(df["ts"] >= start) & (df["ts"] < end)]
    if len(sub) < 24 * days * 0.9:
        return None
    out = sub[["utc_timestamp"] + list(cols)]
    return Slice({"grid_hourly.csv": csv_text(out)}, {"country": country, "start": start, "end": end},
                 {"dataset": "opsd", "assets": [country], "start": str(start), "end": str(end), "license": LICENSES["opsd"]})
