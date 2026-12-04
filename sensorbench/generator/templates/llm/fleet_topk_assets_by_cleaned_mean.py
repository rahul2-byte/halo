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

ID = "fleet.topk_assets_by_cleaned_mean"
FAMILY = "fleet"
TIER = "hard"
ATYPE = "list[str]"
NONZERO = True


def build(ctx):
    r = ctx.rng

    # --- parameters (train vs held-out ranges) ---
    n_assets = ctx.rint((8, 12), (10, 15))
    assets = ctx.asset_ids(n_assets)
    col, unit = ctx.metric()
    lo, hi = ctx.level(unit)

    t_start = ctx.t0()
    span = 3 * 86400  # ~3 days

    clip_lo = ctx.runif((0.05, 0.15), (0.08, 0.20))
    clip_hi = ctx.runif((0.05, 0.15), (0.08, 0.20))
    t0 = t_start + int(span * clip_lo)
    t1 = t_start + int(span * (1.0 - clip_hi))

    sent_rate = ctx.runif((0.02, 0.08), (0.03, 0.08))
    dup_rate = ctx.runif((0.02, 0.06), (0.03, 0.06))
    k = int(ctx.choice([3, 5], [3, 5]))
    min_samples = ctx.rint((20, 40), (25, 45))

    # --- generate base streams ---
    frames = []
    for a in assets:
        n = ctx.rint((60, 150), (100, 200))
        ts = np.unique(r.integers(t_start, t_start + span, n))
        n = len(ts)
        if n < 10:
            continue
        base = r.uniform(lo, hi)
        vals = np.round(base + r.normal(0, 0.05 * base, n), 3)
        frames.append(pd.DataFrame({"t": ts, "asset": a, "v": vals}))
    df = pd.concat(frames, ignore_index=True)

    # --- sentinel noise ---
    df = noise.sentinels(r, df, "v", sent_rate, -999.0)

    # --- one asset entirely sentinel ---
    all_sent = assets[int(r.integers(len(assets)))]
    df.loc[df["asset"] == all_sent, "v"] = -999.0

    # --- duplicate (asset, ts) rows with jittered values ---
    df = noise.inject_duplicates(r, df, dup_rate, "v", jitter=0.5)

    # --- engineered near-tie pair (identical constant => exact tie) ---
    candidates = [a for a in assets if a != all_sent]
    if len(candidates) >= 2:
        tie_a, tie_b = r.choice(candidates, size=2, replace=False)
        target = hi - 0.05 * (hi - lo)
        df.loc[df["asset"] == tie_a, "v"] = target
        df.loc[df["asset"] == tie_b, "v"] = target

    df = noise.shuffle_rows(r, df)

    names = ctx.emit("readings", frame(ctx, df, col))

    p = ctx.base_params(
        names, col,
        t0=t0, t1=t1, k=k, min_samples=min_samples, sentinel=-999.0,
    )

    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. "
        f"All timestamps are UTC; the window is inclusive at both ends: t0 <= `{ctx.ts_col()}` <= t1, "
        f"where t0 = {iso(t0)} and t1 = {iso(t1)}. "
        f"Rows with `{col}` equal to -999.0 are missing-value sentinels: drop those rows before any other step "
        f"(do not treat them as zeros or as valid numbers). "
        f"Duplicate rows sharing the same (`{ctx.asset_col()}`, `{ctx.ts_col()}`) must be collapsed to a single row "
        f"whose reading is the arithmetic mean of the duplicate readings; this collapse happens before windowing and before averaging. "
        f"An asset with fewer than {min_samples} valid (non-sentinel, in-window, post-collapse) rows is excluded from the ranking entirely; "
        f"an asset with zero valid rows is excluded. "
        f"The per-asset statistic is the plain (unweighted) arithmetic mean of its cleaned in-window readings; "
        f"keep full float precision and do not round before ranking. "
        f"Sort assets by mean reading descending; ties (including exact float equality) are broken by `{ctx.asset_col()}` ascending in ASCII/codepoint order. "
        f"Return exactly {k} asset_id strings as a JSON list, in ranked order (best first); do not include counts, means, or any other values."
    )

    return ctx.task(ID, prompt, p, ATYPE, None)


def reference(tb, p):
    df = readings(tb, p)
    # drop sentinels
    df = df[df[p["val"]] != p["sentinel"]]
    # collapse duplicates by (asset, ts) -> mean
    df = df.groupby([p["asset"], "_ts"], as_index=False)[p["val"]].mean()
    # inclusive UTC window
    t0 = pd.Timestamp(p["t0"], unit="s", tz="UTC")
    t1 = pd.Timestamp(p["t1"], unit="s", tz="UTC")
    df = df[(df["_ts"] >= t0) & (df["_ts"] <= t1)]
    # per-asset mean and count
    g = df.groupby(p["asset"])[p["val"]].agg(["mean", "count"]).reset_index()
    g = g[g["count"] >= p["min_samples"]]
    # rank: mean desc, asset asc
    g = g.sort_values(["mean", p["asset"]], ascending=[False, True], kind="stable")
    return g[p["asset"]].head(p["k"]).tolist()


def alt(files, p):
    def _secs(s: str, fmt: str) -> int:
        if fmt == "epoch":
            return int(s)
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return int(d.timestamp())

    rows = []
    for f in p["rfiles"]:
        for r in csv.DictReader(io.StringIO(files[f])):
            t = _secs(r[p["ts"]], p["ts_fmt"])
            a = r[p["asset"]]
            v = float(r[p["val"]])
            rows.append((t, a, v))

    # drop sentinels
    rows = [(t, a, v) for (t, a, v) in rows if v != p["sentinel"]]

    # collapse duplicates by (asset, ts)
    groups = defaultdict(list)
    for t, a, v in rows:
        groups[(a, t)].append(v)
    cleaned = [(a, t, sum(vs) / len(vs)) for (a, t), vs in groups.items()]

    # inclusive window
    t0, t1 = p["t0"], p["t1"]
    cleaned = [(a, t, v) for (a, t, v) in cleaned if t0 <= t <= t1]

    # per-asset aggregation
    asset_vals = defaultdict(list)
    for a, t, v in cleaned:
        asset_vals[a].append(v)

    scored = []
    for a, vs in asset_vals.items():
        if len(vs) >= p["min_samples"]:
            scored.append((sum(vs) / len(vs), a))

    # mean desc, asset asc
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [a for _, a in scored[:p["k"]]]
