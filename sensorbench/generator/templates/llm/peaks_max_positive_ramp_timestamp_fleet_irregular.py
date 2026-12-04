from __future__ import annotations

import csv
import io
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "peaks.max_positive_ramp_timestamp_fleet_irregular"
FAMILY = "peaks"
TIER = "hard"
ATYPE = "timestamp"
unit = None
NONZERO = True


def build(ctx):
    r = ctx.rng
    k = ctx.rint((4, 6), (5, 8))
    n_per = ctx.rint((150, 350), (150, 450))
    assets = ctx.asset_ids(k)

    kpa = [m for m in ctx.schema.metrics if m[1] == "kPa"]
    if kpa:
        col, unit = kpa[int(r.integers(len(kpa)))]
    else:
        col, unit = ctx.metric()

    sentinel = -999
    min_el = 60
    max_el = 21600

    ramp_asset = assets[int(r.integers(k))]
    ramp_start = int(r.integers(10, n_per - 15))
    max_len = min(12, n_per - ramp_start - 1)
    ramp_len = int(r.integers(4, max_len + 1))
    ramp_rate = ctx.runif((25.0, 45.0), (35.0, 60.0))  # kPa/min, dominates noise

    dup_rate = ctx.runif((0.0, 0.05), (0.01, 0.08))
    sent_rate = ctx.runif((0.0, 0.03), (0.01, 0.05))
    miss_rate = ctx.runif((0.0, 0.03), (0.01, 0.05))

    frames = []
    row_id = 0
    ramp_base = None
    for a in assets:
        if a == ramp_asset:
            ramp_base = row_id
        t0 = ctx.t0() + int(r.integers(0, 3600))
        times = []
        t = t0
        for i in range(n_per):
            if a == ramp_asset and ramp_start <= i < ramp_start + ramp_len:
                step_min = int(r.integers(1, 46))
            else:
                step_min = int(r.integers(1, 46))
                if r.random() < 0.03:
                    step_min = int(r.integers(60, 481))
            t += step_min * 60
            times.append(t)
        base = float(r.uniform(*ctx.level(unit)))
        sd = 0.01 * base
        vals = base + r.normal(0.0, sd, n_per) + np.cumsum(r.normal(0.0, 0.001 * base, n_per))
        if a == ramp_asset:
            for j in range(ramp_len):
                idx = ramp_start + j
                vals[idx] = base + ramp_rate * (times[idx] - times[ramp_start]) / 60.0 + r.normal(0.0, 0.001 * base)
        df = pd.DataFrame({
            "row_id": np.arange(row_id, row_id + n_per, dtype=np.int64),
            ctx.ts_col(): ctx.fmt_ts(np.asarray(times, dtype=np.int64)),
            ctx.asset_col(): a,
            col: np.round(vals, 3),
        })
        frames.append(df)
        row_id += n_per

    df = pd.concat(frames, ignore_index=True)
    protected = set(range(ramp_base + ramp_start, ramp_base + ramp_start + ramp_len))

    sent_mask = (r.random(len(df)) < sent_rate) & (~df["row_id"].isin(protected))
    df.loc[sent_mask, col] = float(sentinel)
    blank_mask = (r.random(len(df)) < miss_rate) & (~df["row_id"].isin(protected)) & (~sent_mask)
    df.loc[blank_mask, col] = np.nan

    valid = df[df[col].notna() & (df[col] != sentinel) & (~df["row_id"].isin(protected))]
    n_dup = min(len(valid), int(len(df) * dup_rate))
    if n_dup > 0:
        pick = r.choice(valid.index.to_numpy(), size=n_dup, replace=False)
        dup = df.loc[pick].copy()
        dup["row_id"] = np.arange(row_id, row_id + n_dup, dtype=np.int64)
        dup[col] = np.round(dup[col].astype(float) + r.normal(0.0, 0.5, n_dup), 3)
        df = pd.concat([df, dup], ignore_index=True)
        row_id += n_dup

    df = noise.shuffle_rows(r, df)
    names = ctx.emit("readings", df)

    p = ctx.base_params(names, col, sentinel=sentinel, min_elapsed_s=min_el, max_elapsed_s=max_el)
    asset_col = ctx.asset_col()
    ts_col = ctx.ts_col()
    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. "
        f"The readings table has a `row_id` column, an asset id column `{asset_col}`, a timestamp column `{ts_col}`, "
        f"and a value column `{col}` in {unit}. "
        f"First discard rows where `{col}` is blank/NaN or equals {sentinel}; discarded rows do not break adjacency "
        f"between remaining valid readings of the same asset. After that, if multiple rows share the same `{asset_col}` "
        f"and `{ts_col}`, keep only the row with the largest `row_id`. For each asset, sort its remaining rows by "
        f"`{ts_col}` ascending and form pairs only between consecutive valid readings of the same asset; never pair across "
        f"assets. A pair qualifies only if {min_el} <= elapsed_seconds <= {max_el} inclusive, where elapsed_seconds is "
        f"later `{ts_col}` minus earlier `{ts_col}` in seconds. Compute rate = (later `{col}` - earlier `{col}`) / "
        f"(elapsed_seconds / 60.0); consider only rates strictly greater than 0. Do not round rates when comparing; select "
        f"the single pair with the maximum rate. Tie-break by earliest later timestamp, then lexicographically smallest "
        f"asset id. Return the later-reading timestamp of that pair in UTC ISO-8601 format like 2025-03-04T17:05:09Z."
    )
    return ctx.task(ID, prompt, p, ATYPE, None)


def reference(tb, p):
    df = readings(tb, p)
    df = df[df[p["val"]].notna() & (df[p["val"]] != p["sentinel"])]
    df = df.sort_values([p["asset"], "_ts", "row_id"], kind="stable")
    df = df.drop_duplicates(subset=[p["asset"], "_ts"], keep="last")
    df = df.sort_values([p["asset"], "_ts"], kind="stable")

    best = None  # (rate, later_secs, asset)
    for a, g in df.groupby(p["asset"], sort=True):
        t = (g["_ts"].astype("int64") // 10**9).to_numpy()
        v = g[p["val"]].astype(float).to_numpy()
        for i in range(1, len(g)):
            el = int(t[i] - t[i - 1])
            if p["min_elapsed_s"] <= el <= p["max_elapsed_s"]:
                rate = (v[i] - v[i - 1]) / (el / 60.0)
                if rate > 0:
                    later = int(t[i])
                    if best is None or rate > best[0] or (
                        rate == best[0] and (later < best[1] or (later == best[1] and a < best[2]))
                    ):
                        best = (rate, later, a)
    return pd.Timestamp(best[1], unit="s", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def alt(files, p):
    rows = []
    for f in p["rfiles"]:
        for r in csv.DictReader(io.StringIO(files[f])):
            s = r[p["ts"]]
            if p["ts_fmt"] == "epoch":
                t = int(s)
            else:
                d = datetime.fromisoformat(s.replace("Z", "+00:00"))
                if d.tzinfo is None:
                    d = d.replace(tzinfo=timezone.utc)
                t = int(d.timestamp())
            raw = r[p["val"]]
            v = float("nan") if raw == "" else float(raw)
            rows.append((r[p["asset"]], t, int(r["row_id"]), v))

    rows = [x for x in rows if not math.isnan(x[3]) and x[3] != p["sentinel"]]
    best_by = {}
    for a, t, rid, v in rows:
        key = (a, t)
        if key not in best_by or rid > best_by[key][0]:
            best_by[key] = (rid, v)

    by_asset = {}
    for (a, t), (rid, v) in best_by.items():
        by_asset.setdefault(a, []).append((t, v))

    best = None
    for a in sorted(by_asset):
        pts = sorted(by_asset[a])
        for i in range(1, len(pts)):
            el = pts[i][0] - pts[i - 1][0]
            if p["min_elapsed_s"] <= el <= p["max_elapsed_s"]:
                rate = (pts[i][1] - pts[i - 1][1]) / (el / 60.0)
                if rate > 0:
                    later = pts[i][0]
                    if best is None or rate > best[0] or (
                        rate == best[0] and (later < best[1] or (later == best[1] and a < best[2]))
                    ):
                        best = (rate, later, a)
    return datetime.fromtimestamp(best[1], timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
