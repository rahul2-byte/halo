from __future__ import annotations

import csv
import io
import statistics
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "spread.max_mad_asset"
FAMILY = "spread"
TIER = "hard"
ATYPE = "str"
NONZERO = False


def build(ctx):
    r = ctx.rng

    # Number of assets
    k = ctx.rint((3, 5), (4, 8))
    assets = ctx.asset_ids(k)

    # Metric column and unit
    col, unit = ctx.metric()

    # Window start and duration (UTC seconds)
    window_start = ctx.t0() + ctx.rint((0, 86400 * 7), (0, 86400 * 14))
    window_dur = ctx.rint((3600 * 6, 3600 * 24), (3600 * 12, 3600 * 48))
    window_end = window_start + window_dur

    # Per-asset sampling and noise parameters
    n_per = ctx.rint((30, 60), (40, 100))
    noise_scale = ctx.runif((0.01, 0.05), (0.02, 0.08))
    sentinel_frac = ctx.runif((0.01, 0.05), (0.02, 0.08))
    dup_frac = ctx.runif((0.05, 0.15), (0.10, 0.25))
    outlier_prob = ctx.runif((0.2, 0.5), (0.3, 0.6))

    frames = []
    for a in assets:
        base = float(r.uniform(*ctx.level(unit)))
        # Irregular timestamps within the inclusive window
        times = np.sort(r.choice(np.arange(window_start, window_end + 1), size=n_per, replace=False))
        v = base + r.normal(0, noise_scale * base, n_per)

        # Inject outliers for some assets
        if r.random() < outlier_prob:
            k_out = int(ctx.rint((1, 3), (2, 5)))
            idx = r.choice(n_per, size=min(k_out, n_per), replace=False)
            dev = base * ctx.choice([0.5, 1.0, 1.5], [0.8, 1.2, 2.0])
            v[idx] += dev * r.choice([-1, 1], size=len(idx))

        v = np.round(v, 3)

        # Sentinels: -999.0 and -1.0
        mask = r.random(n_per) < sentinel_frac
        v[mask] = r.choice([-999.0, -1.0], size=mask.sum())

        frames.append(pd.DataFrame({"t": times, "asset": a, "v": v}))

    df = pd.concat(frames, ignore_index=True)

    # Inject duplicate timestamps (same asset + t, different value)
    df = noise.inject_duplicates(r, df, frac=dup_frac, col="v", jitter=1.0)

    # Validate that the instance is non-degenerate
    clean = df[~df["v"].isin([-999.0, -1.0])]
    clean = clean.sort_values(["asset", "t"], kind="stable")
    clean = clean.groupby(["asset", "t"], sort=False).tail(1)

    counts = clean.groupby("asset").size()
    if (counts < 5).any():
        return None

    def mad(s):
        med = s.median()
        return (s - med).abs().median()

    mads = clean.groupby("asset")["v"].agg(mad)
    if mads.max() == 0 or (mads == mads.max()).sum() != 1:
        return None

    # Emit readings
    names = ctx.emit("readings", frame(ctx, df, col))

    # Parameters for reference/alt
    p = ctx.base_params(
        names,
        col,
        window_start=window_start,
        window_end=window_end,
        sentinels=[-999.0, -1.0],
        min_valid=5,
    )

    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. "
        f"Consider only readings with timestamp between {iso(window_start)} and {iso(window_end)} inclusive. "
        f"For each asset, drop rows where `{col}` is -999.0 or -1.0. "
        f"Then collapse duplicate timestamps for the same asset, keeping the row that appears last in the file "
        f"(after concatenating files in the listed order). "
        f"Exclude any asset with fewer than 5 valid readings after these steps. "
        f"For each remaining asset, compute the median absolute deviation (MAD) of its valid `{col}` values: "
        f"MAD = median(|value - median(value)|). "
        f"Return the asset id (from `{ctx.asset_col()}`) with the largest MAD. "
        f"If there is a tie, return the lexicographically smallest asset id. "
        f"Return the winning asset id as a string."
    )

    return ctx.task(ID, prompt, p, ATYPE, None)


def reference(tb, p):
    df = readings(tb, p)

    start = pd.Timestamp(p["window_start"], unit="s", tz="UTC")
    end = pd.Timestamp(p["window_end"], unit="s", tz="UTC")
    df = df[(df["_ts"] >= start) & (df["_ts"] <= end)]

    df = df[~df[p["val"]].isin(p["sentinels"])]

    df = df.sort_values([p["asset"], "_ts"], kind="stable")
    df = df.groupby([p["asset"], "_ts"], sort=False).tail(1)

    def mad(s):
        med = s.median()
        return (s - med).abs().median()

    res = df.groupby(p["asset"]).filter(lambda g: len(g) >= p["min_valid"])
    res = res.groupby(p["asset"])[p["val"]].agg(mad)

    res = res.reset_index()
    res.columns = [p["asset"], "mad"]
    res = res.sort_values(["mad", p["asset"]], ascending=[False, True])
    return str(res.iloc[0][p["asset"]])


def alt(files, p):
    # Parse timestamp to Unix seconds
    def parse_ts(s, fmt):
        if fmt == "epoch":
            return int(s)
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())

    # Collect rows in file order, overwriting duplicates to keep last
    unique_rows = {}
    for fname in p["rfiles"]:
        # Use io.StringIO instead of open to avoid banned name
        f = io.StringIO(files[fname])
        reader = csv.DictReader(f)
        for row in reader:
            t = parse_ts(row[p["ts"]], p["ts_fmt"])
            if t < p["window_start"] or t > p["window_end"]:
                continue
            v = float(row[p["val"]])
            if v in p["sentinels"]:
                continue
            asset = row[p["asset"]]
            unique_rows[(asset, t)] = v

    # Group by asset
    asset_values = defaultdict(list)
    for (asset, _), v in unique_rows.items():
        asset_values[asset].append(v)

    # Compute MAD for each asset with enough valid readings
    results = []
    for asset, vals in asset_values.items():
        if len(vals) < p["min_valid"]:
            continue
        med = statistics.median(vals)
        mad = statistics.median([abs(x - med) for x in vals])
        results.append((mad, asset))

    if not results:
        # Should not happen if build validated, but fallback
        return ""

    # Sort by MAD descending, then asset lexicographically ascending
    results.sort(key=lambda x: (-x[0], x[1]))
    return results[0][1]
