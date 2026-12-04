from __future__ import annotations
import csv
import io
import statistics
import datetime
import numpy as np
import pandas as pd
from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "period_compare.first_half_second_half_mean_delta"
FAMILY = "period_compare"
TIER = "medium"
ATYPE = "float"
NONZERO = False


def build(ctx):
    r = ctx.rng
    asset = ctx.asset_ids(1)[0]
    col, unit = ctx.metric()
    base = float(r.uniform(*ctx.level(unit)))

    # window: odd duration so midpoint is half a second, avoiding exact timestamp equality
    half_duration = ctx.rint((1800, 3600), (3600, 7200))
    duration = 2 * half_duration + 1
    start = ctx.t0() + int(r.integers(0, 3600))
    end = start + duration

    # drift between halves (non-zero, sign random)
    drift_frac = ctx.runif((0.05, 0.25), (0.10, 0.45)) * r.choice([-1, 1])
    drift = drift_frac * base

    # noise level
    noise_frac = ctx.runif((0.01, 0.05), (0.02, 0.08))

    # number of readings per half
    n_per_half = ctx.rint((20, 80), (40, 120))

    # generate unique sorted timestamps in each half
    first_range = np.arange(start, start + half_duration + 1)          # [start, start+half_duration]
    second_range = np.arange(start + half_duration + 1, end + 1)      # [start+half_duration+1, end]
    n1 = min(n_per_half, len(first_range))
    n2 = min(n_per_half, len(second_range))
    t1 = np.sort(r.choice(first_range, size=n1, replace=False))
    t2 = np.sort(r.choice(second_range, size=n2, replace=False))

    # values with drift and noise
    v1 = base + r.normal(0, noise_frac * base, n1)
    v2 = base + drift + r.normal(0, noise_frac * base, n2)

    df = pd.DataFrame({
        "t": np.concatenate([t1, t2]),
        "asset": asset,
        "v": np.concatenate([v1, v2]),
    }).sort_values("t", kind="stable").reset_index(drop=True)

    # inject duplicate timestamps (keeps last in file order)
    dup_frac = ctx.runif((0.05, 0.15), (0.10, 0.25))
    df = noise.inject_duplicates(r, df, frac=dup_frac, col="v", jitter=1.0)

    # drop some contiguous rows to create gaps
    n_gaps = ctx.rint((0, 2), (1, 4))
    gap_len = ctx.rint((1, 3), (2, 5))
    if n_gaps > 0:
        df = noise.drop_gaps(r, df, n_gaps=n_gaps, min_len=1, max_len=gap_len)

    # inject sentinels -999.0 and -1.0
    sentinel_frac = ctx.runif((0.02, 0.08), (0.05, 0.12))
    mask = r.random(len(df)) < sentinel_frac
    sentinel_vals = r.choice([-999.0, -1.0], size=mask.sum())
    df.loc[mask, "v"] = sentinel_vals

    # check that both halves still have enough valid (non-sentinel) rows
    valid = df["v"].isin([-999.0, -1.0]) == False
    t = df["t"].to_numpy()
    first_valid = valid & (t <= start + half_duration)
    second_valid = valid & (t > start + half_duration)
    if first_valid.sum() < 5 or second_valid.sum() < 5:
        return None

    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(
        names,
        col,
        asset_id=asset,
        start=start,
        end=end,
        sentinels=[-999.0, -1.0],
    )

    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')}. "
        f"Timestamps are {ctx.ts_desc()}. Rows are sorted by timestamp; "
        f"when multiple rows share a timestamp, keep the last row in the file order. "
        f"Consider the inclusive UTC window from `{iso(start)}` to `{iso(end)}`. "
        f"The midpoint is start + (end - start)/2 in UTC. "
        f"First half contains timestamps strictly less than the midpoint; "
        f"second half contains timestamps greater than or equal to the midpoint. "
        f"Drop rows where `{col}` is -999.0 or -1.0. "
        f"Then collapse duplicate timestamps keeping the last row in the file order. "
        f"Compute the arithmetic mean of `{col}` for each half. "
        f"Delta = mean(second half) - mean(first half), rounded to 6 decimal places. "
        f"If either half has no valid readings after cleaning, return 0.0."
        + unit_clause(unit)
    )
    return ctx.task(ID, prompt, p, ATYPE, unit)


def reference(tb, p):
    df = readings(tb, p)
    df = df[df[p["asset"]] == p["asset_id"]]

    start_ns = int(p["start"]) * 10**9
    end_ns = int(p["end"]) * 10**9
    df = df[(df["_ts"].astype("int64") >= start_ns) & (df["_ts"].astype("int64") <= end_ns)]

    # drop sentinels
    df = df[~df[p["val"]].isin(p["sentinels"])]

    # collapse duplicate timestamps keeping last in original file order
    df = df.groupby("_ts", sort=False).tail(1)
    df = df.sort_values("_ts", kind="stable")

    # midpoint in nanoseconds (exact because duration is odd and 1e9 is even)
    mid_ns = start_ns + (end_ns - start_ns) // 2

    first = df[df["_ts"].astype("int64") < mid_ns][p["val"]]
    second = df[df["_ts"].astype("int64") >= mid_ns][p["val"]]

    if len(first) == 0 or len(second) == 0:
        return 0.0
    return float(round(second.mean() - first.mean(), 6))


def alt(files, p):
    def _secs(s, fmt):
        if fmt == "epoch":
            return int(s)
        s2 = s.replace("Z", "+00:00") if fmt == "iso_z" else s
        dt = datetime.datetime.fromisoformat(s2)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return int(dt.timestamp())

    def _num(x):
        return float(x)

    rows = []
    for f in p["rfiles"]:
        for r in csv.DictReader(io.StringIO(files[f])):
            t = _secs(r[p["ts"]], p["ts_fmt"])
            if r[p["asset"]] != p["asset_id"]:
                continue
            if t < p["start"] or t > p["end"]:
                continue
            v = _num(r[p["val"]])
            if v in p["sentinels"]:
                continue
            rows.append((t, v))

    # collapse duplicates keeping last (later rows overwrite earlier)
    d = {}
    for t, v in rows:
        d[t] = v

    if not d:
        return 0.0

    # integer half point: first half t <= half_point, second half t > half_point
    half_point = p["start"] + (p["end"] - p["start"]) // 2
    first = [v for t, v in d.items() if t <= half_point]
    second = [v for t, v in d.items() if t > half_point]

    if not first or not second:
        return 0.0
    return round(statistics.mean(second) - statistics.mean(first), 6)
