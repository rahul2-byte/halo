"""Two independent oracles per real template, both reading the emitted CSV text.

PD[tid](files, p)  : pandas / numpy.
STD[tid](files, p) : stdlib only (csv, datetime, zoneinfo, math, bisect).
Both take the files dict (filename -> csv text) and the params dict `p`, and must agree (see agree()).
"""
from __future__ import annotations

import bisect
import csv
import io
import math
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

MISSING = {"", "NA", "NaN", "nan", "null", "NULL", "N/A"}


# ------------------------------------------------------------------ helpers
def _df(files, name):
    return pd.read_csv(io.StringIO(files[name]))


def _rows(files, name):
    return list(csv.DictReader(io.StringIO(files[name])))


def _num(s):
    s = (s or "").strip()
    return None if s in MISSING else float(s)


def _pd_ts(df, mode, col="timestamp"):
    if mode == "ymdh":
        return pd.to_datetime(df[["year", "month", "day", "hour"]])
    return pd.to_datetime(df[col].str[:19].str.replace("T", " "), format="%Y-%m-%d %H:%M:%S")


def _std_ts(r, mode, col="timestamp"):
    if mode == "ymdh":
        return datetime(int(r["year"]), int(r["month"]), int(r["day"]), int(r["hour"]))
    return datetime.strptime(r[col][:19].replace("T", " "), "%Y-%m-%d %H:%M:%S")


def _std_corr(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    sxx = sum((a - mx) ** 2 for a in xs)
    syy = sum((b - my) ** 2 for b in ys)
    return sxy / math.sqrt(sxx * syy)


def agree(a, b) -> bool:
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        return abs(float(a) - float(b)) <= 1e-7 * max(1.0, abs(float(a)))
    return a == b


# ------------------------------------------------------------------ bdg2.day_total
def pd_day_total(files, p):
    d = _df(files, p["file"])
    d = d[(d["building_id"] == p["building"]) & (d["timestamp"].str[:10] == p["date"])]
    return float(d["electricity_kwh"].sum())


def std_day_total(files, p):
    tot = 0.0
    for r in _rows(files, p["file"]):
        v = _num(r["electricity_kwh"])
        if r["building_id"] == p["building"] and r["timestamp"][:10] == p["date"] and v is not None:
            tot += v
    return tot


# ------------------------------------------------------------------ bdg2.mean_daily_complete
def pd_mean_daily_complete(files, p):
    d = _df(files, p["file"])
    d = d[d["building_id"] == p["building"]].copy()
    d["day"] = d["timestamp"].str[:10]
    g = d.groupby("day")["electricity_kwh"].agg(["count", "sum"])
    full = g[g["count"] == 24]
    return float(full["sum"].mean())


def std_mean_daily_complete(files, p):
    cnt, tot = {}, {}
    for r in _rows(files, p["file"]):
        if r["building_id"] != p["building"]:
            continue
        v = _num(r["electricity_kwh"])
        if v is None:
            continue
        k = r["timestamp"][:10]
        cnt[k] = cnt.get(k, 0) + 1
        tot[k] = tot.get(k, 0.0) + v
    days = [tot[k] for k in cnt if cnt[k] == 24]
    return sum(days) / len(days)


# ------------------------------------------------------------------ bdg2.peak_hour
def pd_peak_hour(files, p):
    d = _df(files, p["file"])
    d = d[d["building_id"] == p["building"]]
    h = d["timestamp"].str[11:13].astype(int)
    m = d.groupby(h)["electricity_kwh"].mean()
    return int(m.idxmax())


def std_peak_hour(files, p):
    s, n = [0.0] * 24, [0] * 24
    for r in _rows(files, p["file"]):
        v = _num(r["electricity_kwh"])
        if r["building_id"] == p["building"] and v is not None:
            h = datetime.strptime(r["timestamp"], "%Y-%m-%d %H:%M:%S").hour
            s[h] += v
            n[h] += 1
    means = [s[h] / n[h] if n[h] else float("-inf") for h in range(24)]
    return max(range(24), key=lambda h: means[h])


def peak_hour_margin(files, p) -> float:
    """Relative gap between best and second-best hourly mean (degenerate-answer guard)."""
    d = _df(files, p["file"])
    d = d[d["building_id"] == p["building"]]
    m = d.groupby(d["timestamp"].str[11:13].astype(int))["electricity_kwh"].mean().sort_values(ascending=False)
    return float((m.iloc[0] - m.iloc[1]) / max(abs(m.iloc[0]), 1e-9))


# ------------------------------------------------------------------ bdg2.load_factor (percent)
def pd_load_factor(files, p):
    d = _df(files, p["file"])
    v = d.loc[d["building_id"] == p["building"], "electricity_kwh"].dropna()
    return float(v.mean() / v.max() * 100.0)


def std_load_factor(files, p):
    vs = [v for r in _rows(files, p["file"]) if r["building_id"] == p["building"]
          for v in [_num(r["electricity_kwh"])] if v is not None]
    return sum(vs) / len(vs) / max(vs) * 100.0


# ------------------------------------------------------------------ bdg2.temp_join_corr
def pd_temp_join_corr(files, p):
    m = _df(files, p["file"])
    m = m[(m["building_id"] == p["building"]) & m["electricity_kwh"].notna()].copy()
    m["t"] = pd.to_datetime(m["timestamp"])
    w = _df(files, p["wfile"])
    w["t"] = pd.to_datetime(w["timestamp"])
    j = pd.merge_asof(m.sort_values("t"), w.sort_values("t")[["t", "airTemperature"]], on="t",
                      direction="backward", tolerance=pd.Timedelta(hours=p["tol_h"])).dropna(subset=["airTemperature"])
    return float(j["electricity_kwh"].corr(j["airTemperature"]))


def std_temp_join_corr(files, p):
    w = sorted((datetime.strptime(r["timestamp"], "%Y-%m-%d %H:%M:%S"), _num(r["airTemperature"]))
               for r in _rows(files, p["wfile"]))
    wt = [t for t, _ in w]
    xs, ys = [], []
    tol = timedelta(hours=p["tol_h"])
    for r in _rows(files, p["file"]):
        v = _num(r["electricity_kwh"])
        if r["building_id"] != p["building"] or v is None:
            continue
        t = datetime.strptime(r["timestamp"], "%Y-%m-%d %H:%M:%S")
        i = bisect.bisect_right(wt, t) - 1
        if i < 0 or t - wt[i] > tol or w[i][1] is None:
            continue
        xs.append(v)
        ys.append(w[i][1])
    return _std_corr(xs, ys)


# ------------------------------------------------------------------ real.degree_days
def pd_degree_days(files, p):
    d = _df(files, p["wfile"])
    d["day"] = d["timestamp"].str[:10]
    g = d.groupby("day")[p["tcol"]].agg(["count", "mean"])
    g = g[g["count"] >= p["min_obs"]]
    x = (p["base"] - g["mean"]) if p["mode"] == "HDD" else (g["mean"] - p["base"])
    return float(x.clip(lower=0).sum())


def std_degree_days(files, p):
    s, n = {}, {}
    for r in _rows(files, p["wfile"]):
        v = _num(r[p["tcol"]])
        if v is None:
            continue
        k = r["timestamp"][:10]
        s[k] = s.get(k, 0.0) + v
        n[k] = n.get(k, 0) + 1
    tot = 0.0
    for k in s:
        if n[k] >= p["min_obs"]:
            mean = s[k] / n[k]
            tot += max(0.0, (p["base"] - mean) if p["mode"] == "HDD" else (mean - p["base"]))
    return tot


# ------------------------------------------------------------------ real.longest_gap (hours)
def pd_longest_gap(files, p):
    d = _df(files, p["file"])
    if p["asset"]:
        d = d[d[p["asset"]].astype(str) == str(p["asset_id"])]
    d = d[d[p["val"]].notna()]
    valid = set(_pd_ts(d, p["mode"], p.get("tscol", "timestamp")))
    grid = pd.date_range(p["start"], periods=p["hours"], freq="h")
    miss = pd.Series(~grid.isin(valid))
    grp = (miss != miss.shift()).cumsum()
    return int(miss.groupby(grp).sum().max())


def std_longest_gap(files, p):
    valid = set()
    for r in _rows(files, p["file"]):
        if p["asset"] and r[p["asset"]] != str(p["asset_id"]):
            continue
        if _num(r[p["val"]]) is not None:
            valid.add(_std_ts(r, p["mode"], p.get("tscol", "timestamp")))
    t0 = datetime.strptime(p["start"], "%Y-%m-%d %H:%M:%S")
    best = cur = 0
    for h in range(p["hours"]):
        if t0 + timedelta(hours=h) in valid:
            cur = 0
        else:
            cur += 1
            best = max(best, cur)
    return best


# ------------------------------------------------------------------ real.week_over_week (percent)
def pd_week_over_week(files, p):
    d = _df(files, p["file"])
    if p["asset"]:
        d = d[d[p["asset"]].astype(str) == str(p["asset_id"])]
    day = pd.to_datetime(d[p.get("tscol", "timestamp")].str[:10])
    k = (day - pd.Timestamp(p["start"])).dt.days // 7
    s = d[p["val"]].groupby(k).sum()
    return float((s.loc[1] - s.loc[0]) / s.loc[0] * 100.0)


def std_week_over_week(files, p):
    d0 = date.fromisoformat(p["start"])
    tot = [0.0, 0.0]
    for r in _rows(files, p["file"]):
        if p["asset"] and r[p["asset"]] != str(p["asset_id"]):
            continue
        v = _num(r[p["val"]])
        k = (date.fromisoformat(r[p.get("tscol", "timestamp")][:10]) - d0).days // 7
        if v is not None and k in (0, 1):
            tot[k] += v
    return (tot[1] - tot[0]) / tot[0] * 100.0


# ------------------------------------------------------------------ beijing.hours_exceed
def pd_hours_exceed(files, p):
    d = _df(files, p["file"])
    return int((d.loc[d["station"] == p["station"], "PM2.5"] > p["thr"]).sum())


def std_hours_exceed(files, p):
    n = 0
    for r in _rows(files, p["file"]):
        v = _num(r["PM2.5"])
        if r["station"] == p["station"] and v is not None and v > p["thr"]:
            n += 1
    return n


# ------------------------------------------------------------------ beijing.worst_day
def pd_worst_day(files, p):
    d = _df(files, p["file"])
    d = d[d["station"] == p["station"]].copy()
    d["day"] = pd.to_datetime(d[["year", "month", "day"]]).dt.strftime("%Y-%m-%d")
    g = d.groupby("day")["PM2.5"].agg(["count", "mean"])
    g = g[g["count"] >= p["min_hours"]]
    return str(g["mean"].idxmax())


def std_worst_day(files, p):
    s, n = {}, {}
    for r in _rows(files, p["file"]):
        v = _num(r["PM2.5"])
        if r["station"] != p["station"] or v is None:
            continue
        k = f"{int(r['year']):04d}-{int(r['month']):02d}-{int(r['day']):02d}"
        s[k] = s.get(k, 0.0) + v
        n[k] = n.get(k, 0) + 1
    best = max((k for k in s if n[k] >= p["min_hours"]), key=lambda k: s[k] / n[k])
    return best


def worst_day_margin(files, p) -> float:
    d = _df(files, p["file"])
    d = d[d["station"] == p["station"]].copy()
    d["day"] = pd.to_datetime(d[["year", "month", "day"]]).dt.strftime("%Y-%m-%d")
    g = d.groupby("day")["PM2.5"].agg(["count", "mean"])
    m = g[g["count"] >= p["min_hours"]]["mean"].sort_values(ascending=False)
    return float(m.iloc[0] - m.iloc[1])


# ------------------------------------------------------------------ beijing.pm25_wind_corr
def pd_pm25_wind_corr(files, p):
    a = _df(files, p["file"])
    a = a[a["station"] == p["station"]].copy()
    a["time"] = pd.to_datetime(a[["year", "month", "day", "hour"]]).dt.strftime("%Y-%m-%d %H:%M:%S")
    w = _df(files, p["wfile"])
    w = w[w["station"] == p["station"]]
    j = a.merge(w[["time", "WSPM"]], on="time", how="inner").dropna(subset=["PM2.5", "WSPM"])
    return float(j["PM2.5"].corr(j["WSPM"]))


def std_pm25_wind_corr(files, p):
    wind = {r["time"]: _num(r["WSPM"]) for r in _rows(files, p["wfile"]) if r["station"] == p["station"]}
    xs, ys = [], []
    for r in _rows(files, p["file"]):
        if r["station"] != p["station"]:
            continue
        t = f"{int(r['year']):04d}-{int(r['month']):02d}-{int(r['day']):02d} {int(r['hour']):02d}:00:00"
        x, y = _num(r["PM2.5"]), wind.get(t)
        if x is not None and y is not None:
            xs.append(x)
            ys.append(y)
    return _std_corr(xs, ys)


# ------------------------------------------------------------------ pleia.indoor_hours_above
def pd_indoor_hours_above(files, p):
    d = _df(files, p["file"])
    return int((d["indoor_temp_c"] > p["thr"]).sum())


def std_indoor_hours_above(files, p):
    return sum(1 for r in _rows(files, p["file"]) if (_num(r["indoor_temp_c"]) or float("-inf")) > p["thr"])


# ------------------------------------------------------------------ opsd.capacity_factor (percent)
def pd_capacity_factor(files, p):
    d = _df(files, p["file"])[[p["gen"], p["cap"]]].dropna()
    d = d[d[p["cap"]] > 0]
    return float((d[p["gen"]] / d[p["cap"]]).mean() * 100.0)


def std_capacity_factor(files, p):
    xs = []
    for r in _rows(files, p["file"]):
        g, c = _num(r[p["gen"]]), _num(r[p["cap"]])
        if g is not None and c is not None and c > 0:
            xs.append(g / c)
    return sum(xs) / len(xs) * 100.0


# ------------------------------------------------------------------ opsd.local_peak_hour
def pd_local_peak_hour(files, p):
    d = _df(files, p["file"]).dropna(subset=[p["load"]])
    t = pd.to_datetime(d["utc_timestamp"], utc=True).dt.tz_convert(p["tz"])
    return int(d[p["load"]].groupby(t.dt.hour).mean().idxmax())


def std_local_peak_hour(files, p):
    z = ZoneInfo(p["tz"])
    s, n = [0.0] * 24, [0] * 24
    for r in _rows(files, p["file"]):
        v = _num(r[p["load"]])
        if v is None:
            continue
        h = datetime.fromisoformat(r["utc_timestamp"].replace("Z", "+00:00")).astimezone(z).hour
        s[h] += v
        n[h] += 1
    return max(range(24), key=lambda h: s[h] / n[h] if n[h] else float("-inf"))


def local_peak_margin(files, p) -> float:
    d = _df(files, p["file"]).dropna(subset=[p["load"]])
    t = pd.to_datetime(d["utc_timestamp"], utc=True).dt.tz_convert(p["tz"])
    m = d[p["load"]].groupby(t.dt.hour).mean().sort_values(ascending=False)
    return float((m.iloc[0] - m.iloc[1]) / abs(m.iloc[0]))


PD = {"bdg2.day_total": pd_day_total, "bdg2.mean_daily_complete": pd_mean_daily_complete, "bdg2.peak_hour": pd_peak_hour,
      "bdg2.load_factor": pd_load_factor, "bdg2.temp_join_corr": pd_temp_join_corr, "real.degree_days": pd_degree_days,
      "real.longest_gap": pd_longest_gap, "real.week_over_week": pd_week_over_week,
      "beijing.hours_exceed": pd_hours_exceed, "beijing.worst_day": pd_worst_day,
      "beijing.pm25_wind_corr": pd_pm25_wind_corr, "pleia.indoor_hours_above": pd_indoor_hours_above,
      "opsd.capacity_factor": pd_capacity_factor, "opsd.local_peak_hour": pd_local_peak_hour}
STD = {"bdg2.day_total": std_day_total, "bdg2.mean_daily_complete": std_mean_daily_complete,
       "bdg2.peak_hour": std_peak_hour, "bdg2.load_factor": std_load_factor, "bdg2.temp_join_corr": std_temp_join_corr,
       "real.degree_days": std_degree_days, "real.longest_gap": std_longest_gap,
       "real.week_over_week": std_week_over_week, "beijing.hours_exceed": std_hours_exceed,
       "beijing.worst_day": std_worst_day, "beijing.pm25_wind_corr": std_pm25_wind_corr,
       "pleia.indoor_hours_above": std_indoor_hours_above, "opsd.capacity_factor": std_capacity_factor,
       "opsd.local_peak_hour": std_local_peak_hour}
