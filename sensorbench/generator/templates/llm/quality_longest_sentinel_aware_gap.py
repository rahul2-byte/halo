from __future__ import annotations

import numpy as np
import pandas as pd

from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "quality.longest_sentinel_aware_gap"
FAMILY = "quality"
TIER = "hard"
ATYPE = "int"
NONZERO = True


def build(ctx):
    r = ctx.rng
    n_sensors = ctx.rint((5, 8), (6, 8))
    n_per = ctx.rint((250, 400), (300, 450))
    nominal = ctx.choice([300], [240, 300, 360])
    jitter = ctx.rint((60, 90), (90, 120))
    dup_rate = ctx.runif((0.01, 0.03), (0.02, 0.05))
    sentinel_rate = ctx.runif((0.01, 0.03), (0.02, 0.05))
    nan_rate = ctx.runif((0.01, 0.03), (0.02, 0.05))
    outage_count = ctx.rint((1, 2), (2, 4))
    outage_len_s = ctx.rint((3600, 7200), (7200, 14400))

    assets = ctx.asset_ids(n_sensors)
    col, unit = ctx.metric()
    lo, hi = ctx.level(unit)
    base = float(r.uniform(lo, hi))
    t0 = ctx.t0()

    frames = []
    for a in assets:
        start = t0 + int(r.integers(0, 3600))
        dt = np.maximum(1, nominal + r.integers(-jitter, jitter + 1, size=n_per)).astype(np.int64)
        t = start + np.cumsum(dt)
        v = np.round(
            base
            + r.normal(0, 0.03 * base, n_per)
            + np.cumsum(r.normal(0, 0.002 * base, n_per)),
            3,
        )
        keep = np.ones(n_per, dtype=bool)
        for _ in range(outage_count):
            s = int(r.integers(5, max(6, n_per - 5)))
            ln = max(2, int(outage_len_s // nominal))
            e = min(n_per, s + ln)
            keep[s:e] = False
        t = t[keep]
        v = v[keep]
        frames.append(pd.DataFrame({"t": t, "asset": a, col: v}))

    df = pd.concat(frames, ignore_index=True)
    df["row_id"] = np.arange(len(df), dtype=np.int64)

    k = max(1, int(len(df) * dup_rate))
    pick = r.choice(len(df), size=min(k, len(df)), replace=False)
    dup = df.iloc[pick].copy()
    dup["row_id"] = np.arange(len(df), len(df) + len(dup), dtype=np.int64)
    dup[col] = np.round(dup[col] + r.normal(0, 0.5, len(dup)) + 0.5, 3)
    df = pd.concat([df, dup], ignore_index=True)

    m = r.random(len(df)) < sentinel_rate
    df.loc[m, col] = -999.0
    m = r.random(len(df)) < nan_rate
    df.loc[m, col] = np.nan

    df = noise.shuffle_rows(r, df)

    out = pd.DataFrame({
        ctx.ts_col(): ctx.fmt_ts(df["t"].to_numpy()),
        ctx.asset_col(): df["asset"].to_numpy(),
        col: df[col].to_numpy(),
        "row_id": df["row_id"].to_numpy(),
    })
    names = ctx.emit("readings", out)
    p = ctx.base_params(names, col, sentinel=-999.0, row_id_col="row_id")

    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')}. All timestamps are UTC with second resolution "
        f"({ctx.ts_desc()}). The asset id column is `{ctx.asset_col()}`, the timestamp column is `{ctx.ts_col()}`, "
        f"the value column is `{col}`, and there is a `row_id` column. First, for any duplicate (asset id, timestamp) "
        "pairs keep only the row with the largest `row_id`; discard all other duplicate rows. Then discard rows whose "
        f"value is NaN or exactly -999.0. For each asset, sort its remaining rows ascending by timestamp and compute "
        "differences in seconds between consecutive timestamps of that same asset. Ignore differences of 0 seconds. "
        "What is the maximum positive difference across all assets, as a whole number of seconds (answer 0 if no "
        "positive difference exists)?" + unit_clause("seconds")
    )
    return ctx.task(ID, prompt, p, ATYPE, "seconds")


def reference(tb, p):
    df = readings(tb, p)
    a, ts, val, rid = p["asset"], "_ts", p["val"], p["row_id_col"]
    df = df.sort_values([a, ts, rid], kind="stable")
    df = df.drop_duplicates(subset=[a, ts], keep="last")
    df = df[df[val].notna() & (df[val] != p["sentinel"])]
    df = df.sort_values([a, ts], kind="stable")
    sec = df[ts].astype("int64") // 10**9
    gap = sec.groupby(df[a]).diff()
    mx = gap[gap > 0].max()
    return int(mx) if pd.notna(mx) else 0


def alt(files, p):
    import csv
    import datetime
    import io

    def secs(s):
        if p["ts_fmt"] == "epoch":
            return int(s)
        d = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=datetime.timezone.utc)
        return int(d.timestamp())

    def num(x):
        if x is None or x == "":
            return None
        return float(x)

    best = {}
    for f in p["rfiles"]:
        for row in csv.DictReader(io.StringIO(files[f])):
            key = (row[p["asset"]], secs(row[p["ts"]]))
            rid = int(row[p["row_id_col"]])
            v = num(row[p["val"]])
            if key not in best or rid > best[key][0]:
                best[key] = (rid, v)

    pts = sorted((a, t, v) for (a, t), (_, v) in best.items() if v is not None and v != p["sentinel"])
    mx = 0
    prev_a = None
    prev_t = None
    for a, t, _ in pts:
        if prev_a == a and t - prev_t > 0:
            mx = max(mx, t - prev_t)
        prev_a, prev_t = a, t
    return int(mx)
