from __future__ import annotations
import numpy as np
import pandas as pd
from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "missing.ffill_limit_residual_daily_max"; FAMILY = "missing"; TIER = "medium"; ATYPE = "int"; NONZERO = False

def build(ctx):
    r = ctx.rng
    k = int(r.integers(3, 6))
    assets = ctx.asset_ids(k)
    col, unit = ctx.metric()
    step = int(ctx.choice([10, 20, 30], [15, 25, 40]))
    n_per = max(150, ctx.n_rows((200, 600), (300, 800)) // k)
    base = float(r.uniform(*ctx.level(unit)))
    limit = ctx.rint((1, 3), (1, 4))
    frames = []
    for a in assets:
        g = noise.make_stream(r, [a], n_per, step, ctx.t0(), (base, base), noise=0.015)
        frames.append(g)
    df = pd.concat(frames, ignore_index=True)
    df = noise.blanks(r, df, "v", ctx.runif((0.15, 0.35), (0.2, 0.4)))
    df = noise.drop_gaps(r, df, int(r.integers(3, 10)), 1, 1)
    asset = assets[int(r.integers(k))]
    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, asset_id=asset, limit=limit)
    prompt = (f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. For asset `{asset}`, "
              f"sort its readings by timestamp ascending. Forward-fill `{col}` with a limit of {limit}: each valid value "
              f"may fill at most the next {limit} consecutive NaN rows that immediately follow it. Group the resulting "
              f"rows by the UTC calendar date of their original timestamp, count how many NaN values remain unfilled in "
              f"each day, and return the largest such daily count across all days. If no NaN remains on any day, return 0.")
    return ctx.task(ID, prompt, p, ATYPE, None)

def reference(tb, p):
    df = readings(tb, p)
    df = df[df[p["asset"]] == p["asset_id"]].sort_values("_ts", kind="stable")
    df = df.reset_index(drop=True)
    df[p["val"]] = df[p["val"]].ffill(limit=p["limit"])
    df["date"] = df["_ts"].dt.date
    counts = df[df[p["val"]].isna()].groupby("date").size()
    return int(counts.max()) if not counts.empty else 0

def alt(files, p):
    import csv
    import io
    import math
    from collections import defaultdict
    from datetime import datetime, timezone

    def _secs(s: str, fmt: str) -> int:
        if fmt == "epoch":
            return int(s)
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return int(d.timestamp())

    def _num(x: str) -> float:
        return float("nan") if x == "" else float(x)

    rows = []
    for f in p["rfiles"]:
        for r in csv.DictReader(io.StringIO(files[f])):
            rows.append((_secs(r[p["ts"]], p["ts_fmt"]), r[p["asset"]], _num(r[p["val"]])))

    target = sorted((t, v) for t, a, v in rows if a == p["asset_id"])
    filled = []
    last_valid = None
    nan_run = 0
    for t, v in target:
        if not math.isnan(v):
            last_valid = v
            nan_run = 0
            filled.append((t, v))
        else:
            if last_valid is not None and nan_run < p["limit"]:
                filled.append((t, last_valid))
            else:
                filled.append((t, float("nan")))
            nan_run += 1

    daily = defaultdict(int)
    for t, v in filled:
        if math.isnan(v):
            daily[datetime.fromtimestamp(t, timezone.utc).date()] += 1
    return max(daily.values()) if daily else 0
