from __future__ import annotations
import numpy as np
import pandas as pd
from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "missing.longest_missing_run_length"; FAMILY = "missing"; TIER = "easy"; ATYPE = "int"; NONZERO = True

def build(ctx):
    r = ctx.rng
    k = int(r.integers(1, 4))
    assets = ctx.asset_ids(k)
    col, unit = ctx.metric()
    step = int(ctx.choice([10, 20, 30], [15, 25, 40]))
    n_per = max(150, ctx.n_rows() // k)
    base = float(r.uniform(*ctx.level(unit)))
    n_gaps = int(r.integers(1, 4))
    gap_len = int(r.integers(2, 21))
    t0 = ctx.t0()
    frames = []
    for a in assets:
        g = noise.make_stream(r, [a], n_per, step, t0, (base, base), noise=0.015)
        frames.append(g)
    df = pd.concat(frames, ignore_index=True)
    asset = assets[int(r.integers(k))]
    g = df[df["asset"] == asset]
    g = g.sort_values("t")
    g = g.reset_index(drop=True)
    start_idx = int(r.integers(0, len(g) - gap_len))
    end_idx = start_idx + gap_len
    g.loc[start_idx:end_idx, "v"] = np.nan
    df.loc[df["asset"] == asset, "v"] = g["v"]
    df = noise.drop_gaps(r, df, n_gaps - 1, gap_len, gap_len)
    df = noise.blanks(r, df, "v", 0.02)
    start_ts = iso(g.loc[start_idx, "t"])
    end_ts = iso(g.loc[end_idx, "t"])
    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, asset_id=asset, start_ts=start_ts, end_ts=end_ts)
    prompt = (f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. Missing means NaN/None only; zero or negative values are valid readings. "
              f"For asset `{asset}`, filter the readings to the inclusive time window [{start_ts}, {end_ts}], sort by timestamp ascending, "
              f"and compute the length of the longest streak of consecutive missing values in the sensor column `{col}`. "
              f"If multiple streaks tie for the longest length, return that length. Return the count of rows in the longest streak as an integer.")
    return ctx.task(ID, prompt, p, ATYPE, None)

def reference(tb, p):
    df = readings(tb, p)
    df = df[(df["_ts"] >= pd.to_datetime(p["start_ts"]).tz_convert("UTC")) & (df["_ts"] <= pd.to_datetime(p["end_ts"]).tz_convert("UTC"))]
    df = df[df[p["asset"]] == p["asset_id"]].sort_values("_ts", kind="stable")
    df = df.reset_index(drop=True)
    df["missing"] = df[p["val"]].isna()
    df["group"] = (df["missing"] != df["missing"].shift(1)).cumsum()
    max_run = df[df["missing"]].groupby("group").size().max()
    return int(max_run) if not np.isnan(max_run) else 0

def alt(files, p):
    import csv
    from datetime import datetime, timezone

    def _secs(s, fmt):
        if fmt == "epoch":
            return int(s)
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return int(d.timestamp())

    def _num(x):
        return float("nan") if x == "" else float(x)

    def _rows(files, p):
        out = []
        for f in p["rfiles"]:
            for r in csv.DictReader(files[f].splitlines()):
                out.append({"t": _secs(r[p["ts"]], p["ts_fmt"]), "a": r[p["asset"]], "v": _num(r[p["val"]])})
        return out

    start_ts = _secs(p["start_ts"], "iso_z")
    end_ts = _secs(p["end_ts"], "iso_z")
    pts = sorted((r["t"], r["v"]) for r in _rows(files, p) if r["a"] == p["asset_id"] and start_ts <= r["t"] <= end_ts)
    max_run = 0
    current_run = 0
    for _, v in pts:
        if np.isnan(v):
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 0
    return max_run
