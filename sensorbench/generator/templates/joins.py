from __future__ import annotations

import numpy as np
import pandas as pd

from .. import noise
from ..schemas import Template
from ._util import frame, unit_clause


def _asset_table(ctx, assets, extra_regions=None):
    r = ctx.rng
    regions = list(ctx.schema.regions)
    reg = [regions[int(r.integers(len(regions)))] for _ in assets]
    for i, rg in enumerate(regions[:len(assets)]):  # make sure several regions occur
        reg[i] = rg
    df = pd.DataFrame({ctx.asset_col(): assets, ctx.schema.region_col: reg})
    return df, reg


def region_median(ctx):
    r = ctx.rng
    k = int(r.integers(6, 13))
    assets = ctx.asset_ids(k + 2)
    known, orphan = assets[:k], assets[k:]
    col, unit = ctx.metric()
    lo, hi = ctx.level(unit)
    n_per = max(40, ctx.n_rows((200, 2500), (400, 4000)) // (k + 2))
    adf, reg = _asset_table(ctx, known)
    df = noise.make_stream(r, assets, n_per, int(r.choice([60, 120, 300])), ctx.t0(), (lo, hi), jitter=0.2)
    # shift each region so medians differ
    shift = {rg: r.uniform(-0.25, 0.25) * (hi - lo) for rg in ctx.schema.regions}
    off = {a: shift[rg] for a, rg in zip(known, reg)}
    df["v"] = np.round(df["v"] + df["asset"].map(off).fillna(0.0), 3)
    df = noise.blanks(r, df, "v", 0.03)
    df = noise.shuffle_rows(r, df)
    anames = ctx.emit("assets", adf, parts_ok=False)
    names = ctx.emit("readings", frame(ctx, df, col))
    variant = "median" if r.random() < 0.5 else "argmax"
    region = reg[int(r.integers(k))]
    p = ctx.base_params(names, col, afile=anames[0], region_col=ctx.schema.region_col, region=region, variant=variant)
    head = (f"You are given {ctx.describe(names, 'sensor readings')} and {ctx.describe(anames, 'asset registry')}. "
            f"Join the readings to the registry on `{ctx.asset_col()}` (inner join: readings of assets missing from the "
            f"registry are dropped). Blank `{col}` values are missing; ignore them. ")
    if variant == "median":
        prompt = head + f"What is the median `{col}` over all joined readings of assets in region `{region}`?" + unit_clause(unit)
        return ctx.task("joins.region_median", prompt, p, "float", unit)
    prompt = head + (f"Compute the median `{col}` per `{ctx.schema.region_col}` over the joined readings. Which "
                     f"`{ctx.schema.region_col}` has the highest median? Answer with its name as a string.")
    return ctx.task("joins.region_median", prompt, p, "str", None)


def outside_maintenance(ctx):
    r = ctx.rng
    k = int(r.integers(3, 7))
    assets = ctx.asset_ids(k)
    col, unit = ctx.metric()
    step = int(ctx.choice([60, 120, 300], [90, 180, 600]))
    n_per = max(100, ctx.n_rows() // k)
    df = noise.make_stream(r, assets, n_per, step, ctx.t0(), ctx.level(unit), jitter=0.0)
    rows = []
    for a in assets:
        ts = df[df["asset"] == a]["t"].to_numpy()
        for _ in range(int(r.integers(0, 4))):
            i = int(r.integers(2, len(ts) - 2))
            if r.random() < 0.5:  # bounds exactly on reading timestamps (inclusive trap)
                j = min(len(ts) - 1, i + int(r.integers(1, max(2, len(ts) // 10))))
                s, e = int(ts[i]), int(ts[j])
            else:
                s = int(ts[i]) + int(r.integers(1, step))
                e = s + int(r.integers(step, step * max(2, len(ts) // 8)))
            rows.append((a, s, e))
    if not rows:
        return None
    ms, me = ctx.schema.maint
    mdf = pd.DataFrame({ctx.asset_col(): [x[0] for x in rows],
                        ms: ctx.fmt_ts([x[1] for x in rows]), me: ctx.fmt_ts([x[2] for x in rows])})
    mdf = mdf.iloc[r.permutation(len(mdf))].reset_index(drop=True)
    names = ctx.emit("readings", frame(ctx, df, col))
    mnames = ctx.emit("maintenance", mdf, parts_ok=False)
    p = ctx.base_params(names, col, mfile=mnames[0], m_start=ms, m_end=me)
    prompt = (f"You are given {ctx.describe(names, 'sensor readings')} and {ctx.describe(mnames, 'maintenance windows')}. "
              f"Timestamps in both files are {ctx.ts_desc()}. A maintenance window applies to the asset in the same "
              f"`{ctx.asset_col()}` column and covers `{ms}` to `{me}` with both bounds inclusive; an asset can have several "
              f"windows (possibly overlapping) or none. What is the mean `{col}` across all readings that do not fall "
              f"inside any maintenance window of their own asset? Count each reading once." + unit_clause(unit))
    return ctx.task("joins.outside_maintenance", prompt, p, "float", unit)


def calibration_asof(ctx):
    r = ctx.rng
    k = int(r.integers(2, 5))
    assets = ctx.asset_ids(k)
    col, unit = ctx.metric()
    step = int(ctx.choice([60, 120, 300], [90, 180, 420]))
    n_per = max(100, ctx.n_rows() // k)
    df = noise.make_stream(r, assets, n_per, step, ctx.t0(), ctx.level(unit), jitter=0.0)
    tol = ctx.choice([30, 60, 90, 120], [45, 75, 150, 240])
    gain, bias = ctx.schema.gain
    crow = []
    for a in assets:
        ts = df[df["asset"] == a]["t"].to_numpy()
        t = int(ts[0]) + int(r.integers(-1800, 3 * step * 20))
        while t < ts[-1]:
            tt = int(ts[int(np.searchsorted(ts, t))]) if (r.random() < 0.3 and t < ts[-1]) else t
            crow.append((a, tt, round(float(r.uniform(0.9, 1.1)), 4), round(float(r.uniform(-2, 2)), 3)))
            t = tt + int(r.integers(1800, 3 * 3600))
    cdf = pd.DataFrame({ctx.asset_col(): [c[0] for c in crow], ctx.ts_col(): ctx.fmt_ts([c[1] for c in crow]),
                        gain: [c[2] for c in crow], bias: [c[3] for c in crow]})
    cdf = cdf.iloc[r.permutation(len(cdf))].reset_index(drop=True)
    names = ctx.emit("readings", frame(ctx, df, col))
    cnames = ctx.emit("calibrations", cdf, parts_ok=False)
    p = ctx.base_params(names, col, cfile=cnames[0], gain=gain, bias=bias, tol_min=tol)
    prompt = (f"You are given {ctx.describe(names, 'raw sensor readings')} and {ctx.describe(cnames, 'calibration records')}. "
              f"Timestamps in both files are {ctx.ts_desc()}. Match each reading to the most recent calibration record "
              f"of the same `{ctx.asset_col()}` with calibration time <= reading time (a calibration at exactly the "
              f"reading time counts), but only if it is at most {tol} minutes before the reading; readings with no such "
              f"calibration are dropped. The calibrated value is `{col}` * `{gain}` + `{bias}`. What is the mean "
              f"calibrated value over the matched readings?" + unit_clause(unit))
    return ctx.task("joins.calibration_asof", prompt, p, "float", unit)


TEMPLATES = [
    Template("joins.region_median", "joins", "easy", "float|str", region_median),
    Template("joins.outside_maintenance", "joins", "medium", "float", outside_maintenance),
    Template("joins.calibration_asof", "joins", "hard", "float", calibration_asof),
]
