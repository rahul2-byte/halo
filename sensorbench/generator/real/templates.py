"""Real-data templates. Each builder returns a Task whose answer both oracles (pandas, stdlib) computed and agreed on.

Questions are fixed deterministic text with drawn parameters; no LLM text. Provenance goes on `task.prov`.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..schemas import Task
from . import oracles as O
from . import sources as S


class OracleMismatch(RuntimeError):
    pass


@dataclass(frozen=True)
class RTemplate:
    id: str
    family: str
    tier: str
    atype: str
    unit: str | None
    build: Callable
    heldout: bool = False     # only built for heldout_real (OPSD)


def _cols(files, name):
    return ", ".join(pd.read_csv(io.StringIO(files[name]), nrows=0).columns)


def _days(rng, tier):
    lo, hi = {"easy": (7, 14), "medium": (14, 28), "hard": (21, 42)}[tier]
    return int(rng.integers(lo, hi + 1))


def _fmt(t) -> str:
    return pd.Timestamp(t).strftime(S.TS_FMT)


def _finish(tpl: RTemplate, sl: S.Slice, files: dict, p: dict, prompt: str, dataset: str) -> Task | None:
    try:
        v1, v2 = O.PD[tpl.id](files, p), O.STD[tpl.id](files, p)
    except (ZeroDivisionError, ValueError, KeyError, IndexError, TypeError):
        return None
    if isinstance(v1, float) and not math.isfinite(v1):
        return None
    if not O.agree(v1, v2):
        raise OracleMismatch(f"{tpl.id}: pandas={v1!r} stdlib={v2!r}")
    t = Task(tpl.id, tpl.family, tpl.tier, f"real_{dataset}", -1, dict(files), prompt, v1, tpl.atype, tpl.unit, p)
    t.prov = {**sl.prov, "params": {k: (str(v) if not isinstance(v, (int, float, str, type(None))) else v) for k, v in p.items()}}
    return t


# ------------------------------------------------------------------ BDG2
def _bdg2_common(rng, split, tier, n_b, weather=False, min_valid=0.75):
    return S.bdg2_slice(rng, split, _days(rng, tier), n_b=n_b, weather=weather, min_valid=min_valid)


_BDG2_DESC = ("`electricity_readings.csv` has hourly electricity meter readings in kWh (columns: {c}); timestamps are "
              "site-local wall-clock time and a missing reading is an empty cell. `buildings.csv` is the building "
              "metadata (columns: {m}).")


def _bdg2_prompt(files, q):
    return _BDG2_DESC.format(c=_cols(files, "electricity_readings.csv"), m=_cols(files, "buildings.csv")) + " " + q


def t_day_total(tpl, rng, split):
    sl = _bdg2_common(rng, split, tpl.tier, int(rng.integers(1, 4)))
    if sl is None:
        return None
    b = sl.params["buildings"][int(rng.integers(len(sl.params["buildings"])))]
    d = pd.read_csv(io.StringIO(sl.files["electricity_readings.csv"]))
    d = d[(d["building_id"] == b) & d["electricity_kwh"].notna()]
    day = str(d["timestamp"].str[:10].iloc[int(rng.integers(len(d)))])
    p = {"file": "electricity_readings.csv", "building": b, "date": day}
    q = (f"What is the total electricity use in kWh of building {b} on the calendar date {day}? Sum the available "
         f"readings of that building on that date and ignore missing readings.")
    return _finish(tpl, sl, sl.files, p, _bdg2_prompt(sl.files, q), "bdg2")


def t_mean_daily_complete(tpl, rng, split):
    sl = _bdg2_common(rng, split, tpl.tier, int(rng.integers(1, 3)))
    if sl is None:
        return None
    b = sl.params["buildings"][int(rng.integers(len(sl.params["buildings"])))]
    p = {"file": "electricity_readings.csv", "building": b}
    q = (f"For building {b}, compute each calendar day's total electricity use in kWh, but count only complete days "
         f"(days with 24 non-missing hourly readings for that building). What is the mean of those daily totals?")
    return _finish(tpl, sl, sl.files, p, _bdg2_prompt(sl.files, q), "bdg2")


def t_peak_hour(tpl, rng, split):
    sl = _bdg2_common(rng, split, tpl.tier, int(rng.integers(1, 3)))
    if sl is None:
        return None
    b = sl.params["buildings"][int(rng.integers(len(sl.params["buildings"])))]
    p = {"file": "electricity_readings.csv", "building": b}
    if O.peak_hour_margin(sl.files, p) < 1e-4:
        return None
    q = (f"For building {b}, average the non-missing readings for each hour of the day (0 to 23, from the timestamp). "
         f"Which hour of day has the highest average load? Answer with the hour number.")
    return _finish(tpl, sl, sl.files, p, _bdg2_prompt(sl.files, q), "bdg2")


def t_load_factor(tpl, rng, split):
    sl = _bdg2_common(rng, split, tpl.tier, int(rng.integers(1, 3)))
    if sl is None:
        return None
    b = sl.params["buildings"][int(rng.integers(len(sl.params["buildings"])))]
    p = {"file": "electricity_readings.csv", "building": b}
    q = (f"What is the load factor of building {b} over this file, defined as mean hourly load divided by peak hourly "
         f"load (both over non-missing readings), as a percentage?")
    return _finish(tpl, sl, sl.files, p, _bdg2_prompt(sl.files, q), "bdg2")


def t_temp_join_corr(tpl, rng, split):
    sl = _bdg2_common(rng, split, tpl.tier, 1, weather=True)
    if sl is None:
        return None
    b = sl.params["buildings"][0]
    p = {"file": "electricity_readings.csv", "wfile": "weather.csv", "building": b, "tol_h": 2}
    q = (f"`weather.csv` has hourly site weather (columns: {_cols(sl.files, 'weather.csv')}; airTemperature in "
         f"degrees Celsius), same local time as the meter file. Some hours are missing entirely (no row for that "
         f"hour), and some rows have an empty airTemperature cell. Join each non-missing reading of building {b} "
         f"to the most recent row of `weather.csv` at or before its timestamp. A row with an empty airTemperature "
         f"cell still counts as the most recent row. Accept the join only if that row is at most 2 hours older; "
         f"otherwise drop the reading. Then drop the joined rows whose airTemperature is empty. What is the Pearson "
         f"correlation between the building's electricity_kwh and airTemperature over the remaining joined rows? "
         f"Round to 3 decimals.")
    return _finish(tpl, sl, sl.files, p, _bdg2_prompt(sl.files, q), "bdg2")


# ------------------------------------------------------------------ generic (bdg2 / beijing / pleia / opsd)
def _generic_series(rng, split, tier, allowed, with_gap=False):
    """-> (slice, file, params-core, what) for a single hourly series from an allowed dataset."""
    pool = ["opsd"] if split == "heldout_real" else [d for d in S.POOL_DATASETS if d in allowed]
    ds = pool[int(rng.integers(len(pool)))]
    days = _days(rng, tier)
    if ds == "bdg2":
        sl = S.bdg2_slice(rng, split, days, n_b=1, min_valid=0.4)
        if sl is None:
            return None
        sl.files = {"electricity_readings.csv": sl.files["electricity_readings.csv"]}
        b = sl.params["buildings"][0]
        core = {"file": "electricity_readings.csv", "mode": "ts", "asset": "building_id", "asset_id": b, "val": "electricity_kwh"}
        what = f"hourly electricity readings of building {b} in kWh, site-local time"
    elif ds == "beijing":
        sl = S.beijing_slice(rng, split, days, n_st=int(rng.integers(1, 3)), min_valid=0.4)
        if sl is None:
            return None
        st = sl.params["stations"][0]
        core = {"file": "air_quality.csv", "mode": "ymdh", "asset": "station", "asset_id": st, "val": "PM2.5"}
        what = f"hourly air-quality readings for station {st} (and possibly others), PM2.5 in ug/m3, local time given as year/month/day/hour columns"
    elif ds == "pleia":
        sl = S.pleia_slice(rng, split, days, kind="cons")
        if sl is None:
            return None
        b = sl.params["building"]
        core = {"file": "consumption.csv", "mode": "ts", "asset": "building", "asset_id": b, "val": "dif_cons_real"}
        what = f"hourly consumption of building {b}, UTC timestamps"
    else:
        ctry = O_LOAD[int(rng.integers(len(O_LOAD)))] if (O_LOAD := S.opsd_load_countries()) else None
        col = f"{ctry}_load_actual_entsoe_transparency"
        start = None
        if with_gap:  # OPSD load is mostly gap-free: centre the window on a real missing hour
            df = S.opsd()
            bad = df.loc[df[col].isna() & (df["ts"] >= S.span("opsd")[0] + pd.Timedelta(days=days)), "ts"]
            if len(bad):
                start = (bad.iloc[int(rng.integers(len(bad)))] - pd.Timedelta(days=int(rng.integers(2, max(3, days - 1))))).normalize()
        sl = S.opsd_slice(rng, split, days, [col], ctry, start=start)
        if sl is None:
            return None
        core = {"file": "grid_hourly.csv", "mode": "ts", "tscol": "utc_timestamp", "asset": None, "asset_id": None, "val": col}
        what = f"hourly actual electricity load of {ctry} in MW, UTC timestamps"
    return ds, sl, core, what


def t_longest_gap(tpl, rng, split):
    r = _generic_series(rng, split, tpl.tier, ("bdg2", "beijing", "pleia"), with_gap=True)
    if r is None:
        return None
    ds, sl, core, what = r
    start, end = sl.params["start"], sl.params["end"]
    hours = int((end - start).total_seconds() // 3600)
    p = {**core, "start": _fmt(start), "hours": hours}
    t = _finish(tpl, sl, sl.files, p, "", ds)
    if t is None or t.value < (1 if ds == "opsd" else 3) or t.value > hours * 0.8:
        return None
    tsdesc = core.get("tscol", "timestamp") if core["mode"] == "ts" else "year, month, day, hour"
    prompt = (f"`{core['file']}` contains {what} (columns: {_cols(sl.files, core['file'])}). Missing readings are empty "
              f"or NA cells, and some hourly rows may be absent altogether. Consider the hourly slots from {p['start']} "
              f"(first slot) for {hours} consecutive hours, using the time given in {tsdesc}"
              + (f", looking only at {core['asset']} = {core['asset_id']}" if core["asset"] else "")
              + f". A slot counts as missing if there is no row for it or its `{core['val']}` value is missing. What is "
              f"the length, in hours, of the longest run of consecutive missing slots?")
    t.prompt = prompt
    return t


def t_week_over_week(tpl, rng, split):
    r = _generic_series(rng, split, tpl.tier, ("bdg2", "pleia"))
    if r is None:
        return None
    ds, sl, core, what = r
    if ds == "beijing":
        return None
    start = sl.params["start"]
    p = {**core, "start": str(start.date())}
    t = _finish(tpl, sl, sl.files, p, "", ds)
    if t is None or abs(t.value) > 1000:
        return None
    t.prompt = (f"`{core['file']}` contains {what} (columns: {_cols(sl.files, core['file'])}); missing readings are empty "
                f"cells. Dates are taken from the first 10 characters of the timestamp column "
                f"`{core.get('tscol', 'timestamp')}`. Week 1 is the 7 calendar days starting {p['start']} and week 2 is the "
                f"following 7 days. Using the sum of the available readings in each week"
                + (f" for {core['asset']} = {core['asset_id']}" if core["asset"] else "")
                + ", what is the percentage change from week 1 to week 2, (week2 - week1) / week1 * 100?")
    return t


def t_degree_days(tpl, rng, split):
    ds = ["bdg2", "pleia"][int(rng.integers(2))] if split != "heldout_real" else None
    if ds is None:
        return None
    days = _days(rng, tpl.tier)
    if ds == "bdg2":
        sl = S.bdg2_slice(rng, split, days, n_b=1, weather=True, min_valid=0.0)
        tcol, tz = "airTemperature", "site-local time"
    else:
        sl = S.pleia_slice(rng, split, days, kind="cons", weather=True)
        tcol, tz = "tmed", "UTC"
    if sl is None:
        return None
    files = {"weather.csv": sl.files["weather.csv"]}
    mode = ["HDD", "CDD"][int(rng.integers(2))]
    base = [15.5, 18.0, 18.3, 21.0][int(rng.integers(4))]
    p = {"wfile": "weather.csv", "tcol": tcol, "base": base, "mode": mode, "min_obs": 20}
    kind = ("heating degree-days, sum over days of max(0, base - daily mean temperature)" if mode == "HDD"
            else "cooling degree-days, sum over days of max(0, daily mean temperature - base)")
    prompt = (f"`weather.csv` has hourly weather observations (columns: {_cols(files, 'weather.csv')}); `{tcol}` is air "
              f"temperature in degrees Celsius and timestamps are {tz}. Some hours are missing. Group by calendar date "
              f"(first 10 characters of `timestamp`), take the daily mean of `{tcol}` over its non-missing values, and keep only "
              f"days with at least 20 non-missing observations. Using a base temperature of {base} degrees C, what are the total "
              f"{kind}, over the kept days?")
    t = _finish(tpl, sl, files, p, prompt, ds)
    return t if t is not None and t.value > 0 else None


# ------------------------------------------------------------------ Beijing
_AQI = {12.0: "Good", 35.4: "Moderate", 55.4: "Unhealthy for Sensitive Groups", 150.4: "Unhealthy"}


def t_hours_exceed(tpl, rng, split):
    sl = S.beijing_slice(rng, split, _days(rng, tpl.tier), n_st=2)
    if sl is None:
        return None
    st = sl.params["stations"][int(rng.integers(2))]
    thr = list(_AQI)[int(rng.integers(len(_AQI)))]
    p = {"file": "air_quality.csv", "station": st, "thr": thr}
    prompt = (f"`air_quality.csv` has hourly pollutant readings (columns: {_cols(sl.files, 'air_quality.csv')}; PM2.5 in ug/m3; "
              f"missing values are NA). For station {st}, how many hours have PM2.5 strictly above {thr} ug/m3 (the upper bound of "
              f"the US AQI '{_AQI[thr]}' category)? Ignore missing values.")
    t = _finish(tpl, sl, sl.files, p, prompt, "beijing")
    return t if t is not None and t.value >= 1 else None


def t_worst_day(tpl, rng, split):
    sl = S.beijing_slice(rng, split, _days(rng, tpl.tier), n_st=1)
    if sl is None:
        return None
    p = {"file": "air_quality.csv", "station": sl.params["stations"][0], "min_hours": 18}
    if O.worst_day_margin(sl.files, p) < 1e-6:
        return None
    prompt = (f"`air_quality.csv` has hourly pollutant readings for station {p['station']} (columns: "
              f"{_cols(sl.files, 'air_quality.csv')}; PM2.5 in ug/m3; missing values are NA). Using the year, month and day "
              f"columns, compute each calendar day's mean PM2.5 over its non-missing hours, considering only days with at "
              f"least 18 non-missing hours. Which date (YYYY-MM-DD) has the highest daily mean PM2.5?")
    return _finish(tpl, sl, sl.files, p, prompt, "beijing")


def t_pm25_wind_corr(tpl, rng, split):
    sl = S.beijing_slice(rng, split, _days(rng, tpl.tier), n_st=1, weather=True)
    if sl is None:
        return None
    p = {"file": "air_quality.csv", "wfile": "weather.csv", "station": sl.params["stations"][0]}
    prompt = (f"`air_quality.csv` (columns: {_cols(sl.files, 'air_quality.csv')}) has hourly pollutants for station "
              f"{p['station']} with the time split over year, month, day, hour columns; PM2.5 in ug/m3, missing values NA. "
              f"`weather.csv` (columns: {_cols(sl.files, 'weather.csv')}) has hourly weather with a `time` column "
              f"(YYYY-MM-DD HH:MM:SS, same local time); WSPM is wind speed in m/s. Align the two files on the hour and keep "
              f"hours where both PM2.5 and WSPM are present. What is the Pearson correlation between PM2.5 and WSPM? Round "
              f"to 3 decimals.")
    return _finish(tpl, sl, sl.files, p, prompt, "beijing")


# ------------------------------------------------------------------ PLEIA
def t_indoor_hours_above(tpl, rng, split):
    sl = S.pleia_slice(rng, split, _days(rng, tpl.tier), kind="temp")
    if sl is None:
        return None
    v = pd.read_csv(io.StringIO(sl.files["indoor_temp.csv"]))["indoor_temp_c"].dropna()
    if len(v) < 24:
        return None
    thr = round(float(np.quantile(v, rng.uniform(0.3, 0.8))) * 2) / 2
    p = {"file": "indoor_temp.csv", "thr": thr}
    prompt = (f"`indoor_temp.csv` has hourly mean indoor air temperature in degrees Celsius for building {sl.params['building']} "
              f"(columns: {_cols(sl.files, 'indoor_temp.csv')}); timestamps are UTC and some hourly rows are absent. How many "
              f"rows have indoor_temp_c strictly above {thr}?")
    t = _finish(tpl, sl, sl.files, p, prompt, "pleia")
    return t if t is not None and t.value >= 1 else None


# ------------------------------------------------------------------ OPSD (heldout dataset)
def t_capacity_factor(tpl, rng, split):
    series = S.opsd_gen_series()
    ctry, kind = series[int(rng.integers(len(series)))]
    gen, cap = f"{ctry}_{kind}_generation_actual", f"{ctry}_{kind}_capacity"
    sl = S.opsd_slice(rng, split, _days(rng, tpl.tier), [gen, cap], ctry)
    if sl is None:
        return None
    p = {"file": "grid_hourly.csv", "gen": gen, "cap": cap}
    prompt = (f"`grid_hourly.csv` has hourly {kind.replace('_', ' ')} generation (`{gen}`, MW) and installed capacity (`{cap}`, MW) "
              f"for {ctry}, with UTC timestamps (columns: {_cols(sl.files, 'grid_hourly.csv')}); missing values are empty. "
              f"For hours where both values are present and capacity is above zero, compute generation divided by capacity. "
              f"What is the mean of that ratio, as a percentage (the capacity factor)?")
    t = _finish(tpl, sl, sl.files, p, prompt, "opsd")
    return t if t is not None and t.value > 0 else None


def _dst_dates(tz, lo, hi):
    z, out, prev = ZoneInfo(tz), [], None
    d = lo
    while d < hi:
        off = datetime(d.year, d.month, d.day, 12, tzinfo=z).utcoffset()
        if prev is not None and off != prev:
            out.append(d)
        prev, d = off, d + pd.Timedelta(days=1)
    return out


def t_local_peak_hour(tpl, rng, split):
    ctrs = S.opsd_load_countries()
    ctry = ctrs[int(rng.integers(len(ctrs)))]
    tz, col = S.OPSD_TZ[ctry], f"{ctry}_load_actual_entsoe_transparency"
    days = _days(rng, tpl.tier)
    lo, hi = S.time_range("opsd", split)
    start = None
    if rng.random() < 0.6:  # window straddling a DST change
        ds = _dst_dates(tz, lo, hi)
        if ds:
            start = ds[int(rng.integers(len(ds)))] - pd.Timedelta(days=int(rng.integers(5, max(6, days - 4))))
            start = start.normalize()
    sl = S.opsd_slice(rng, split, days, [col], ctry, start=start)
    if sl is None:
        return None
    p = {"file": "grid_hourly.csv", "load": col, "tz": tz}
    if O.local_peak_margin(sl.files, p) < 1e-4:
        return None
    prompt = (f"`grid_hourly.csv` has hourly actual electricity load for {ctry} in MW (`{col}`) with UTC timestamps in "
              f"`utc_timestamp` (columns: {_cols(sl.files, 'grid_hourly.csv')}); missing values are empty. Convert the "
              f"timestamps to the IANA time zone {tz} (respecting daylight saving time), average the non-missing load for "
              f"each local hour of the day (0 to 23), and report the local hour with the highest average load.")
    return _finish(tpl, sl, sl.files, p, prompt, "opsd")


T = RTemplate
TEMPLATES = {t.id: t for t in [
    T("bdg2.day_total", "real_energy", "easy", "float", "kWh", t_day_total),
    T("bdg2.mean_daily_complete", "real_energy", "medium", "float", "kWh", t_mean_daily_complete),
    T("bdg2.peak_hour", "real_energy", "medium", "int", None, t_peak_hour),
    T("bdg2.load_factor", "real_energy", "medium", "float", "%", t_load_factor),
    T("bdg2.temp_join_corr", "real_energy", "hard", "float", None, t_temp_join_corr),
    T("real.degree_days", "real_weather", "medium", "float", None, t_degree_days),
    T("real.longest_gap", "real_quality", "medium", "int", "h", t_longest_gap),
    T("real.week_over_week", "real_energy", "easy", "float", "%", t_week_over_week),
    T("beijing.hours_exceed", "real_airquality", "easy", "int", None, t_hours_exceed),
    T("beijing.worst_day", "real_airquality", "medium", "str", None, t_worst_day),
    T("beijing.pm25_wind_corr", "real_airquality", "hard", "float", None, t_pm25_wind_corr),
    T("pleia.indoor_hours_above", "real_hvac", "easy", "int", None, t_indoor_hours_above),
    T("opsd.capacity_factor", "real_grid", "medium", "float", "%", t_capacity_factor, heldout=True),
    T("opsd.local_peak_hour", "real_grid", "hard", "int", None, t_local_peak_hour, heldout=True),
]}
GENERIC = ("real.longest_gap", "real.week_over_week")


def templates_for(split: str) -> list:
    if split == "heldout_real":
        return [t for t in TEMPLATES if TEMPLATES[t].heldout or t in GENERIC]
    return [t for t in TEMPLATES if not TEMPLATES[t].heldout]


def heldout_template_ids() -> tuple:
    return tuple(t for t in TEMPLATES if TEMPLATES[t].heldout)
