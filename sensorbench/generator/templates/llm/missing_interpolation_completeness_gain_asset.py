from __future__ import annotations

import bisect
import csv
import io
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "missing.interpolation_completeness_gain_asset"
FAMILY = "missing"
TIER = "hard"
ATYPE = "str"
unit = None
NONZERO = False


def _secs(s: str, fmt: str) -> int:
    if fmt == "epoch":
        return int(s)
    d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return int(d.timestamp())


def _num(x: str) -> float:
    return math.nan if x == "" else float(x)


def _gains_from_rows(rows, p):
    """rows: iterable of (t:int, asset:str, v:float) in file order. Returns {asset: gain}."""
    last = {}
    for t, a, v in rows:
        last[(a, t)] = v
    by_asset = {}
    for (a, t), v in last.items():
        by_asset.setdefault(a, {})[t] = v
    start, end, G = int(p["start"]), int(p["end"]), int(p["G"])
    N = (end - start) // 60
    grid = [start + 60 * k for k in range(N)]
    gains = {}
    for a, obs in by_asset.items():
        valid = sorted(t for t, v in obs.items() if not math.isnan(v))
        vset = set(valid)
        before = len(valid)
        after = before
        for t in grid:
            if t in vset:
                continue
            i = bisect.bisect_right(valid, t) - 1
            if i >= 0 and i + 1 < len(valid):
                tb, ta = valid[i], valid[i + 1]
                if ta - tb <= G * 60:
                    after += 1
        gains[a] = 100.0 * (after - before) / N
    return gains


def build(ctx):
    r = ctx.rng
    k = ctx.rint((4, 6), (6, 8))
    assets = ctx.asset_ids(k)
    col, unit = ctx.metric()
    start = ctx.t0()
    N = ctx.rint((30, 80), (60, 120))
    end = start + N * 60
    p_absent = ctx.runif((0.05, 0.15), (0.15, 0.25))
    p_nan = ctx.runif((0.05, 0.12), (0.12, 0.20))
    G = ctx.rint((5, 12), (12, 20))
    lo, hi = ctx.level(unit)
    base = float(r.uniform(lo, hi))
    noise_amp = ctx.runif((0.01, 0.03), (0.02, 0.05)) * base

    long_gap_asset = assets[int(r.integers(k))]
    long_gap_len = G + ctx.rint((1, 5), (2, 8))

    frames = []
    for a in assets:
        t = start + 60 * np.arange(N, dtype=np.int64)
        v = np.round(base + r.normal(0, noise_amp, N) + 0.05 * base * np.sin(2 * np.pi * t / 86400.0), 3)
        absent = r.random(N) < p_absent
        if a == long_gap_asset:
            s = int(r.integers(2, max(3, N - long_gap_len - 2)))
            absent[s:s + long_gap_len] = True
        present = ~absent
        v[present & (r.random(N) < p_nan)] = np.nan
        g = pd.DataFrame({"t": t, "asset": a, "v": v})
        g = g[~absent].reset_index(drop=True)
        # duplicate some present rows immediately after the original; last in file order wins
        if len(g):
            ndup = max(1, int(len(g) * float(r.uniform(0.01, 0.06))))
            pick = r.choice(len(g), size=min(ndup, len(g)), replace=False)
            dup = g.iloc[pick].copy()
            make_nan = r.random(len(dup)) < 0.5
            dup.loc[make_nan, "v"] = np.nan
            dup.loc[~make_nan, "v"] = np.round(dup.loc[~make_nan, "v"] + r.normal(0, 0.5, int((~make_nan).sum())), 3)
            g["_k"] = np.arange(len(g), dtype=float)
            dup["_k"] = pick + 0.5
            g = pd.concat([g, dup]).sort_values("_k", kind="stable").drop(columns="_k").reset_index(drop=True)
        frames.append(g)
    df = pd.concat(frames, ignore_index=True)

    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, start=start, end=end, G=G, N=N)

    rows = [(int(t), a, float(v)) for t, a, v in zip(df["t"], df["asset"], df["v"])]
    gains = _gains_from_rows(rows, p)
    if not gains:
        return None
    best = max(gains.values())
    winners = sorted(a for a, g in gains.items() if abs(g - best) < 1e-12)
    if best <= 0 or len(winners) != 1:
        return None

    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. "
        f"The analysis window is [{iso(start)}, {iso(end)}) with start inclusive and end exclusive. "
        f"The 1-minute grid is start + k minutes for k = 0, 1, ..., N-1, where N = (end - start) in whole minutes = {N}. "
        f"An absent row and an explicit NaN value in `{col}` are both treated as missing. "
        f"If duplicate (asset id, timestamp) rows exist, keep the last row in file order for that asset/timestamp before reindexing; if its `{col}` value is NaN, that grid point remains missing. "
        f"Forward-fill and backward-fill are not allowed; only interior linear interpolation in time is allowed. "
        f"A missing grid point t is filled only if there is a nearest original non-NaN observation before t and a nearest original non-NaN observation after t, and t_after - t_before <= {G} minutes; interpolated values are not used as bracketing points for other gaps. "
        f"The interpolated value at t is v_before + (v_after - v_before) * (t - t_before) / (t_after - t_before). "
        f"Leading and trailing missing points, and gaps longer than {G} minutes, remain missing. "
        f"Completeness before/after interpolation is 100 * (# non-missing grid points) / {N}; gain is after_completeness - before_completeness in percentage points; do not round intermediate values. "
        f"Return the asset id with the largest gain; ties are broken by the lexicographically smallest asset id. If all assets have the same gain, return the lexicographically smallest asset id."
    )
    return ctx.task(ID, prompt, p, ATYPE, None)  # answer is an asset id: no unit


def reference(tb, p):
    df = readings(tb, p)
    df = df.drop_duplicates(subset=[p["asset"], p["ts"]], keep="last")
    start = pd.to_datetime(int(p["start"]), unit="s", utc=True)
    end = pd.to_datetime(int(p["end"]), unit="s", utc=True)
    grid = pd.date_range(start, end, freq="60s", inclusive="left")
    grid_secs = (grid.astype("int64") // 10**9).to_numpy()
    N = len(grid)
    G = int(p["G"])
    gains = {}
    for a in sorted(df[p["asset"]].unique()):
        sub = df[df[p["asset"]] == a]
        valid = sub[sub[p["val"]].notna()]
        vt = np.sort(valid["_ts"].astype("int64").to_numpy() // 10**9)
        vset = set(vt.tolist())
        before = len(vt)
        after = before
        for t in grid_secs:
            t = int(t)
            if t in vset:
                continue
            i = int(np.searchsorted(vt, t, side="right")) - 1
            if i >= 0 and i + 1 < len(vt):
                tb, ta = int(vt[i]), int(vt[i + 1])
                if ta - tb <= G * 60:
                    after += 1
        gains[a] = 100.0 * (after - before) / N
    best = None
    best_gain = -1.0
    for a in sorted(gains):
        if gains[a] > best_gain:
            best_gain = gains[a]
            best = a
    return str(best)


def alt(files, p):
    rows = []
    for f in p["rfiles"]:
        for r in csv.DictReader(io.StringIO(files[f])):
            rows.append((_secs(r[p["ts"]], p["ts_fmt"]), r[p["asset"]], _num(r[p["val"]])))
    gains = _gains_from_rows(rows, p)
    best = None
    best_gain = -1.0
    for a in sorted(gains):
        if gains[a] > best_gain:
            best_gain = gains[a]
            best = a
    return str(best)
