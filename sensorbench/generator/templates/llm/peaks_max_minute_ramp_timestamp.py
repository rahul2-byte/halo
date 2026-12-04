from __future__ import annotations
import numpy as np
import pandas as pd
from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "peaks.max_minute_ramp_timestamp"; FAMILY = "peaks"; TIER = "easy"; ATYPE = "timestamp"; NONZERO = False

def build(ctx):
    r = ctx.rng
    n = ctx.rint((500, 3000), (800, 4000))
    t0 = ctx.t0()
    base = ctx.runif((100, 500), (200, 1000))
    amp = ctx.runif((10, 50), (20, 100))
    noise_std = ctx.runif((0.1, 0.5), (0.2, 1.0))
    missing_prob = ctx.runif((0.0, 0.1), (0.05, 0.15))
    col, unit = ctx.metric()
    asset = ctx.asset_ids(1)[0]

    t = np.arange(t0, t0 + n * 60, 60, dtype=np.int64)
    ramp_start = int(r.integers(int(0.2 * n), int(0.8 * n)))
    ramp_end = ramp_start + int(r.integers(int(0.05 * n), int(0.2 * n)))
    v = np.full(n, base, dtype=np.float64)
    v[ramp_start:ramp_end] = base + amp * np.linspace(0, 1, ramp_end - ramp_start)
    v = np.round(v + r.normal(0, noise_std, n), 3)
    mask = r.random(n) < missing_prob
    v[mask] = np.nan

    candidates = [j for j in range(1, n - 1) if not mask[j - 1] and not mask[j]]
    if not candidates:
        return None
    j = int(r.choice(candidates))
    v[j] = np.round(v[j - 1] + amp * 3.0 + 10.0, 3)

    df = pd.DataFrame({"t": t, "asset": asset, "v": v})
    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, asset_id=asset)

    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. "
        f"Parse all timestamps as UTC and return the answer as an ISO-8601 string ending in 'Z' "
        f"(e.g., 2025-03-01T12:34:00Z). For asset `{asset}`, sort rows by timestamp ascending, drop any row "
        f"where `{col}` is missing, then compute the change in `{col}` from each remaining reading to the next "
        f"remaining reading. Consider only changes strictly greater than zero. Return the ending timestamp of the "
        f"interval whose change is the largest. If several intervals tie for the largest change, return the earliest "
        f"ending timestamp."
    )
    return ctx.task(ID, prompt, p, ATYPE, None)

def reference(tb, p):
    df = readings(tb, p)
    df = df[df[p["asset"]] == p["asset_id"]].sort_values("_ts", kind="stable")
    df = df.dropna(subset=[p["val"]])
    v = df[p["val"]].to_numpy()
    diff = np.diff(v)
    max_diff = diff.max()
    if max_diff <= 0:
        raise ValueError("No positive changes found")
    earliest_idx = int(np.where(diff == max_diff)[0][0])
    ts = df.iloc[earliest_idx + 1]["_ts"]
    return iso(int(ts.timestamp()))

def alt(files, p):
    import csv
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
        return float("nan") if x == "" else float(x)

    rows = []
    for f in p["rfiles"]:
        for r in csv.DictReader(files[f].splitlines()):
            if r[p["asset"]] == p["asset_id"]:
                rows.append({"t": _secs(r[p["ts"]], p["ts_fmt"]), "v": _num(r[p["val"]])})

    rows.sort(key=lambda x: x["t"])
    rows = [r for r in rows if not math.isnan(r["v"])]

    max_change = None
    for i in range(1, len(rows)):
        d = rows[i]["v"] - rows[i - 1]["v"]
        if d > 0 and (max_change is None or d > max_change):
            max_change = d

    if max_change is None:
        raise ValueError("No positive changes found")

    earliest_idx = None
    for i in range(1, len(rows)):
        if rows[i]["v"] - rows[i - 1]["v"] == max_change:
            earliest_idx = i
            break

    return datetime.fromtimestamp(rows[earliest_idx]["t"], timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
