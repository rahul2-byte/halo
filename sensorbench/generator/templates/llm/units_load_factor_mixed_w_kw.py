from __future__ import annotations
import numpy as np
import pandas as pd
from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "units.load_factor_mixed_w_kw"; FAMILY = "units"; TIER = "easy"; ATYPE = "float"; NONZERO = False

def build(ctx):
    r = ctx.rng
    col, unit = ctx.metric()
    step = int(ctx.choice([60, 120], [90, 180]))
    n_per = int(ctx.rint((600, 1440), (900, 2400)))
    start_off = int(ctx.rint((0, 3600), (0, 7200)))
    win = int(ctx.rint((6 * 3600, 24 * 3600), (12 * 3600, 48 * 3600)))
    base = float(r.uniform(*ctx.level(unit)))
    t0 = ctx.t0()
    df = noise.make_stream(r, ["meter"], n_per, step, t0, (base, base), noise=0.015)
    df["unit"] = np.where(r.random(len(df)) < 0.5, "W", "kW")
    df["v"] = np.where(df["unit"] == "W", df["v"] * 1000.0, df["v"])
    df = noise.blanks(r, df, "v", 0.02)
    m = r.random(len(df)) < 0.02
    df.loc[m, "unit"] = np.nan
    start = t0 + start_off
    end = start + win
    out = frame(ctx, df, col)
    out["unit"] = df["unit"].to_numpy()
    names = ctx.emit("readings", out)
    p = ctx.base_params(names, col, start=start, end=end, unit_col="unit")
    prompt = (
        f"You are given {ctx.describe(names, 'power readings')}. Timestamps are {ctx.ts_desc()}. "
        f"The query window is [{iso(start)}, {iso(end)}): include the start timestamp, exclude the end timestamp. "
        f"Each row has a `unit` column that is either `W` or `kW`. Normalise power to kW: if `unit` is `W`, divide the "
        f"`{col}` value by 1000; if `unit` is `kW`, keep `{col}` as is. Drop any row where `{col}` or `unit` is missing. "
        f"Over the remaining rows inside the window, compute mean and max of the normalised kW values; load factor = mean / max. "
        f"If there are no valid rows in the window, return 0.0."
    )
    return ctx.task(ID, prompt, p, ATYPE, None)

def reference(tb, p):
    df = readings(tb, p)
    lo = pd.to_datetime(int(p["start"]), unit="s", utc=True)
    hi = pd.to_datetime(int(p["end"]), unit="s", utc=True)
    df = df[(df["_ts"] >= lo) & (df["_ts"] < hi)]
    df = df.dropna(subset=[p["val"], p["unit_col"]])
    if len(df) == 0:
        return 0.0
    power_kw = np.where(df[p["unit_col"]] == "W", df[p["val"]] / 1000.0, df[p["val"]])
    return float(power_kw.mean() / power_kw.max())

def alt(files, p):
    import csv
    import io
    import math
    from datetime import datetime, timezone

    def _secs(s, fmt):
        if fmt == "epoch":
            return int(s)
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return int(d.timestamp())

    def _num(x):
        return math.nan if x == "" else float(x)

    start = int(p["start"])
    end = int(p["end"])
    vals = []
    for f in p["rfiles"]:
        for row in csv.DictReader(io.StringIO(files[f])):
            t = _secs(row[p["ts"]], p["ts_fmt"])
            if not (start <= t < end):
                continue
            v = _num(row[p["val"]])
            u = row.get(p["unit_col"], "")
            if math.isnan(v) or u == "":
                continue
            if u == "W":
                vals.append(v / 1000.0)
            elif u == "kW":
                vals.append(v)
    if not vals:
        return 0.0
    return float((sum(vals) / len(vals)) / max(vals))
