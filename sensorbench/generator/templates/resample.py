from __future__ import annotations

import numpy as np
import pandas as pd

from .. import noise
from ..schemas import Template
from ._util import frame, iso, unit_clause

# (column, stored unit, reported unit, multiplier, addend, level range of stored values)
CONVERSIONS = [
    ("temp_c", "C", "F", 9 / 5, 32.0, (15, 80)),
    ("power_w", "W", "kW", 0.001, 0.0, (2e4, 5e5)),
    ("pressure_pa", "Pa", "kPa", 0.001, 0.0, (9e4, 4e5)),
]


def bucket_mean(ctx):
    r = ctx.rng
    k = int(r.integers(2, 5))
    assets = ctx.asset_ids(k)
    n_min = ctx.choice([5, 10, 15, 30], [20, 45, 60, 12])
    step = int(ctx.choice([30, 60, 120], [45, 90, 150]))
    n_per = max(80, ctx.n_rows() // k)
    if r.random() < 0.35:
        col, src, dst, mul, add, level = CONVERSIONS[int(r.integers(len(CONVERSIONS)))]
        unit, note = dst, f" The `{col}` column is stored in {src}; convert to {dst}."
    else:
        col, unit = ctx.metric()
        level, mul, add, note = ctx.level(unit), 1.0, 0.0, ""
    df = noise.make_stream(r, assets, n_per, step, ctx.t0(), level, jitter=0.3)
    df = noise.blanks(r, df, "v", 0.03)
    if r.random() < 0.5:
        df = df.sort_values("t", kind="stable").reset_index(drop=True)
    asset = assets[int(r.integers(k))]
    g = df[(df["asset"] == asset)]
    t_sel = int(g["t"].iloc[int(r.integers(len(g) // 5, len(g) * 4 // 5))])
    start = t_sel - t_sel % 60
    w = g[(g["t"] >= start) & (g["t"] < start + n_min * 60) & g["v"].notna()]
    if len(w) < 3:
        return None
    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, asset_id=asset, n_min=n_min, start=iso(start), mul=mul, add=add)
    prompt = (f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. "
              f"Consider only asset `{asset}`. Blank values are missing; ignore them.{note} "
              f"What is the mean `{col}` over the {n_min}-minute bucket starting at {iso(start)} "
              f"(left-closed, left-labeled: readings with {iso(start)} <= ts < start + {n_min} minutes)?"
              + unit_clause(unit))
    return ctx.task("resample.bucket_mean", prompt, p, "float", unit)


def dedupe_ffill_count(ctx):
    r = ctx.rng
    k = int(r.integers(1, 4))
    assets = ctx.asset_ids(k)
    n_min = ctx.choice([5, 10, 15, 30], [20, 45, 60, 12])
    m = int(r.choice([1, 2, 3]))
    step = max(10, n_min * 60 // m)
    kk = ctx.rint((1, 3), (2, 5))
    n_per = max(100, ctx.n_rows() // k)
    col, unit = ctx.metric()
    df = noise.make_stream(r, assets, n_per, step, ctx.t0() // 86400 * 86400, ctx.level(unit),
                           jitter=0.3 if m == 1 else 0.1)
    df = noise.drop_gaps(r, df, int(r.integers(3, 9)), 1, (2 * kk + 2) * m)
    df = df.sort_values("t", kind="stable").reset_index(drop=True)
    df = noise.inject_duplicates(r, df, float(r.uniform(0.04, 0.15)))
    asset = assets[int(r.integers(k))]
    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, asset_id=asset, n_min=n_min, k=kk)
    prompt = (f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. "
              f"Consider only asset `{asset}`. If several rows of that asset share the same timestamp, keep only the "
              f"last one in file order. Then resample to {n_min}-minute buckets aligned to the UTC clock "
              f"(bucket starts are multiples of {n_min} minutes after midnight UTC, left-closed, left-labeled), taking "
              f"the last reading in each bucket, covering every bucket from the first bucket that contains a reading "
              f"to the last bucket that contains a reading. Forward-fill missing buckets, but for at most {kk} "
              f"consecutive buckets after a bucket that has a value. How many buckets are still missing afterwards?")
    return ctx.task("resample.dedupe_ffill_count", prompt, p, "int", None)


def trapezoid_energy(ctx):
    r = ctx.rng
    k = int(r.integers(1, 3))
    assets = ctx.asset_ids(k)
    step = int(ctx.choice([60, 90, 120], [100, 150, 180]))
    col, unit = ctx.schema.power[int(r.integers(len(ctx.schema.power)))]
    mul = 1000.0 if unit == "W" else 1.0
    t0 = ctx.t0() // 86400 * 86400
    n_per = int(1.6 * 86400 / step)
    df = noise.make_stream(r, assets, n_per, step, t0, (20 * mul, 500 * mul), jitter=0.6, noise=0.05)
    df["v"] = np.round(df["v"], 1)
    df = noise.drop_gaps(r, df, int(r.integers(3, 7)), 1, 6)
    gap = int(step * ctx.choice([2.5, 3.0], [3.5, 4.0]))
    asset = assets[int(r.integers(k))]
    date = pd.Timestamp(t0, unit="s").strftime("%Y-%m-%d")
    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, asset_id=asset, date=date, gap_s=gap, pscale=1 / mul)
    prompt = (f"You are given {ctx.describe(names, 'instantaneous power readings')}. Timestamps are {ctx.ts_desc()}. "
              f"The `{col}` column is in {unit}. For asset `{asset}`, compute the total energy used on UTC date {date} "
              f"(00:00:00 inclusive to 24:00:00 exclusive) by integrating power over time with the trapezoidal rule "
              f"between consecutive readings of that asset (sorted by time, using only readings on that date). "
              f"Skip any segment whose two readings are more than {gap} seconds apart.{unit_clause('kWh')}")
    return ctx.task("resample.trapezoid_energy", prompt, p, "float", "kWh")


TEMPLATES = [
    Template("resample.bucket_mean", "resample", "easy", "float", bucket_mean),
    Template("resample.dedupe_ffill_count", "resample", "medium", "int", dedupe_ffill_count, nonzero=True),
    Template("resample.trapezoid_energy", "resample", "hard", "float", trapezoid_energy),
]
