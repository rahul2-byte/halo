from __future__ import annotations

import csv
import io
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "profiles.peak_hour_utc"; FAMILY = "profiles"; TIER = "easy"; ATYPE = "int"; NONZERO = False


def build(ctx):
    r = ctx.rng
    col, unit = ctx.metric()
    step = int(ctx.choice([10, 15, 20, 30], [12, 15, 20, 30]))  # minutes, divides 60
    n_days = ctx.rint((7, 30), (14, 30))
    lo, hi = ctx.level(unit)
    base_load = ctx.runif((lo, hi), (lo, hi))
    peak_factor = ctx.runif((2.0, 3.0), (2.5, 4.0))
    noise_std = base_load * ctx.runif((0.01, 0.05), (0.02, 0.08))
    missing_rate = ctx.runif((0.0, 0.08), (0.03, 0.12))
    peak_hour = int(r.integers(0, 24))

    asset = ctx.asset_ids(1)[0]
    t0 = ctx.t0()
    n_per_day = 1440 // step
    n_total = n_days * n_per_day
    t = t0 + np.arange(n_total) * step * 60

    values = np.full(n_total, base_load, dtype=float)
    per_hour = 60 // step
    for d in range(n_days):
        s = d * n_per_day + peak_hour * per_hour
        values[s:s + per_hour] = base_load * peak_factor
    values = values + r.normal(0.0, noise_std, n_total)
    values[r.random(n_total) < missing_rate] = np.nan

    df = pd.DataFrame({"t": t, "asset": asset, "v": np.round(values, 3)})
    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, asset_id=asset)
    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')} for asset `{asset}`. Timestamps are {ctx.ts_desc()}. "
        f"Drop rows where `{col}` is missing before aggregating. Group the remaining readings by hour-of-day (0-23, UTC) "
        f"and compute the mean `{col}` for each hour. Return the hour (integer 0-23) with the maximum mean; if multiple "
        f"hours tie for the maximum, return the smallest hour."
    )
    return ctx.task(ID, prompt, p, ATYPE, None)


def reference(tb, p):
    df = readings(tb, p)
    df = df.dropna(subset=[p["val"]])
    hour = df["_ts"].dt.hour
    means = df.groupby(hour)[p["val"]].mean()
    return int(means.idxmax())


def alt(files, p):
    def parse_hour(s):
        if p["ts_fmt"] == "epoch":
            return datetime.fromtimestamp(int(s), timezone.utc).hour
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d.astimezone(timezone.utc).hour

    sums = defaultdict(float)
    counts = defaultdict(int)
    for f in p["rfiles"]:
        reader = csv.DictReader(io.StringIO(files[f]))
        if reader.fieldnames:
            reader.fieldnames = [fn.lstrip("\ufeff") for fn in reader.fieldnames]
        for row in reader:
            raw = row[p["val"]]
            if raw == "":
                continue
            h = parse_hour(row[p["ts"]])
            sums[h] += float(raw)
            counts[h] += 1
    means = {h: sums[h] / counts[h] for h in sums}
    return int(min(means, key=lambda h: (-means[h], h)))
