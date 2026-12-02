"""Pandas oracles. Each takes (tables, p): tables = {filename: DataFrame read from the CSV text the
solver sees}, p = the template parameters (column names, thresholds, ...). Never an LLM."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd


def tables_from(files: dict) -> dict:
    return {n: pd.read_csv(io.StringIO(t)) for n, t in files.items()}


def parse_ts(s: pd.Series, fmt: str) -> pd.Series:
    if fmt == "epoch":
        return pd.to_datetime(s.astype("int64"), unit="s", utc=True).dt.as_unit("ns")
    return pd.to_datetime(s, utc=True).dt.as_unit("ns")


def iso_z(ts: pd.Timestamp) -> str:
    return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def readings(tb: dict, p: dict) -> pd.DataFrame:
    df = pd.concat([tb[f] for f in p["rfiles"]], ignore_index=True)
    df["_ts"] = parse_ts(df[p["ts"]], p["ts_fmt"])
    return df


def _asset(df, p):
    return df[df[p["asset"]] == p["asset_id"]]


def bucket_mean(tb, p):
    df = _asset(readings(tb, p), p).sort_values("_ts", kind="stable")
    start = pd.Timestamp(p["start"])
    s = df.set_index("_ts")[p["val"]]
    r = s.resample(f"{p['n_min']}min", origin=start, closed="left", label="left").mean()
    return float(r.loc[start]) * p["mul"] + p["add"]


def dedupe_ffill_count(tb, p):
    df = _asset(readings(tb, p), p).drop_duplicates("_ts", keep="last").sort_values("_ts")
    r = df.set_index("_ts")[p["val"]].resample(f"{p['n_min']}min").last()
    return int(r.ffill(limit=p["k"]).isna().sum())


def trapezoid_energy(tb, p):
    df = _asset(readings(tb, p), p)
    t = (df["_ts"].astype("int64") // 10**9).to_numpy()
    d0 = int(pd.Timestamp(p["date"], tz="UTC").timestamp())
    m = (t >= d0) & (t < d0 + 86400)
    d = pd.DataFrame({"t": t[m], "p": df[p["val"]].to_numpy()[m]}).sort_values("t")
    dt = d["t"].diff()
    seg = 0.5 * (d["p"] + d["p"].shift()) * dt / 3600
    return float(seg[dt <= p["gap_s"]].sum()) * p["pscale"]


def window_max_mean(tb, p):
    df = _asset(readings(tb, p), p).sort_values("_ts", kind="stable")
    return float(df[p["val"]].rolling(p["w"], min_periods=p["w"]).mean().max())


def timewindow_std(tb, p):
    df = _asset(readings(tb, p), p).sort_values("_ts")
    s = df.set_index("_ts")[p["val"]]
    return float(s.rolling(f"{p['m_min']}min", min_periods=p["min_n"]).std(ddof=1).max())


def crossover_timestamp(tb, p):
    df = _asset(readings(tb, p), p).sort_values("_ts")
    s = df.set_index("_ts")[p["val"]]
    a = s.rolling(f"{p['m_min']}min", min_periods=p["min_n"]).mean()
    b = s.rolling(f"{p['l_min']}min", min_periods=p["min_n"]).mean()
    d = (a - b).dropna()
    d = d[d > 0]
    return iso_z(d.idxmax())


def threshold_count_sentinel(tb, p):
    v = _asset(readings(tb, p), p)[p["val"]].replace(p["sentinel"], np.nan)
    return int(((v < p["lo"]) | (v > p["hi"])).sum())


def episode_count(tb, p):
    df = _asset(readings(tb, p), p).sort_values("_ts", kind="stable")
    df = df[df[p["val"]] != p["sentinel"]]
    t = (df["_ts"].astype("int64") // 10**9).reset_index(drop=True)
    above = (df[p["val"]].reset_index(drop=True) > p["thresh"])
    cont = above.shift(fill_value=False) & (t.diff() <= p["gap_s"])
    ep = (above & ~cont).cumsum()
    dur = t[above].groupby(ep[above]).agg(lambda x: x.max() - x.min())
    return int((dur >= p["min_dur_s"]).sum())


def robust_z_assets(tb, p):
    df = readings(tb, p)
    out = []
    for a, g in df.groupby(p["asset"]):
        x = g[p["val"]]
        x = x[(x != p["sentinel"]) & x.notna()]
        med = x.median()
        mad = (x - med).abs().median()
        z = 0.6745 * (x - med) / mad
        if int((z.abs() > p["z"]).sum()) >= p["min_rows"]:
            out.append(str(a))
    return sorted(out)


def region_median(tb, p):
    m = readings(tb, p).merge(tb[p["afile"]], on=p["asset"], how="inner")
    if p["variant"] == "median":
        return float(m[m[p["region_col"]] == p["region"]][p["val"]].median())
    return str(m.groupby(p["region_col"])[p["val"]].median().idxmax())


def outside_maintenance(tb, p):
    r = readings(tb, p).reset_index(drop=True)
    mt = tb[p["mfile"]].copy()
    mt["_s"], mt["_e"] = parse_ts(mt[p["m_start"]], p["ts_fmt"]), parse_ts(mt[p["m_end"]], p["ts_fmt"])
    j = r[[p["asset"], "_ts"]].reset_index().merge(mt[[p["asset"], "_s", "_e"]], on=p["asset"], how="left")
    inside = j[(j["_ts"] >= j["_s"]) & (j["_ts"] <= j["_e"])]["index"].unique()
    return float(r.loc[~r.index.isin(inside), p["val"]].mean())


def calibration_asof(tb, p):
    r = readings(tb, p).sort_values("_ts", kind="stable")
    c = tb[p["cfile"]].copy()
    c["_ts"] = parse_ts(c[p["ts"]], p["ts_fmt"])
    c = c.sort_values("_ts")
    m = pd.merge_asof(r, c[["_ts", p["asset"], p["gain"], p["bias"]]], on="_ts", by=p["asset"],
                      direction="backward", tolerance=pd.Timedelta(minutes=p["tol_min"]))
    m = m.dropna(subset=[p["gain"]])
    return float((m[p["val"]] * m[p["gain"]] + m[p["bias"]]).mean())


def local_date_count(tb, p):
    ts = readings(tb, p)["_ts"].dt.tz_convert(p["tz"])
    return int((ts.dt.strftime("%Y-%m-%d") == p["date"]).sum())


def dst_fallback_elapsed(tb, p):
    df = pd.concat([tb[f] for f in p["rfiles"]], ignore_index=True)
    df = df[df[p["asset"]] == p["asset_id"]]
    local = pd.to_datetime(df[p["ts"]])
    flag = df[p["dst_col"]].astype(str).str.lower().eq("true").to_numpy()
    utc = local.dt.tz_localize(p["tz"], ambiguous=flag).dt.tz_convert("UTC")
    return float((utc.max() - utc.min()).total_seconds() / 60)


def mixed_offset_nearest_join(tb, p):
    r = readings(tb, p).sort_values("_ts", kind="stable")
    e = tb[p["efile"]].copy()
    e["_ts"] = pd.to_datetime(e[p["e_ts"]], utc=True, format="ISO8601").dt.as_unit("ns")
    e = e.sort_values("_ts")
    m = pd.merge_asof(e, r[["_ts", p["asset"], p["val"]]], on="_ts", by=p["asset"], direction="nearest",
                      tolerance=pd.Timedelta(seconds=p["tol_s"]))
    return float(m[p["val"]].dropna().mean())


ORACLE = {
    "resample.bucket_mean": bucket_mean,
    "resample.dedupe_ffill_count": dedupe_ffill_count,
    "resample.trapezoid_energy": trapezoid_energy,
    "rolling.window_max_mean": window_max_mean,
    "rolling.timewindow_std": timewindow_std,
    "rolling.crossover_timestamp": crossover_timestamp,
    "anomaly.threshold_count_sentinel": threshold_count_sentinel,
    "anomaly.episode_count": episode_count,
    "anomaly.robust_z_assets": robust_z_assets,
    "joins.region_median": region_median,
    "joins.outside_maintenance": outside_maintenance,
    "joins.calibration_asof": calibration_asof,
    "timezones.local_date_count": local_date_count,
    "timezones.dst_fallback_elapsed": dst_fallback_elapsed,
    "timezones.mixed_offset_nearest_join": mixed_offset_nearest_join,
}


def solve(template_id: str, files: dict, p: dict):
    return ORACLE[template_id](tables_from(files), p)
