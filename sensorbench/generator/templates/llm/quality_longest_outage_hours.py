from __future__ import annotations
import math
import numpy as np
import pandas as pd
from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "quality.longest_outage_hours"; FAMILY = "quality"; TIER = "medium"; ATYPE = "float"; NONZERO = True

def build(ctx):
    r = ctx.rng
    k = int(r.integers(2, 5))
    assets = ctx.asset_ids(k)
    col, unit = ctx.metric()
    step = int(ctx.choice([10, 20, 30], [15, 25, 40]) * 60)          # seconds
    total = ctx.rint((600, 2000), (800, 3500))
    n_per = max(120, total // k)
    base = float(r.uniform(*ctx.level(unit)))
    outage_threshold = ctx.choice([30, 45, 60], [20, 35, 50]) * 60      # seconds
    min_rows = max(1, int(outage_threshold / step))
    max_rows = max(min_rows + 1, min_rows * 2)

    frames = []
    for a in assets:
        frames.append(noise.make_stream(r, [a], n_per, step, ctx.t0(), (base, base),
                                        jitter=0.35, noise=0.015))
    df = pd.concat(frames, ignore_index=True)
    df = noise.drop_gaps(r, df, int(r.integers(2, 5)), min_rows, max_rows)
    df = noise.inject_duplicates(r, df, 0.05, "v", jitter=0.1)
    df = noise.sentinels(r, df, "v", 0.02, -999.9)
    df = noise.blanks(r, df, "v", 0.02)
    df = noise.shuffle_rows(r, df)

    # Prefer an asset that actually has at least one outage, so the answer is non-degenerate.
    limit = outage_threshold
    candidates = []
    for a in assets:
        g = df[df["asset"] == a]
        g = g[(g["v"] != -999.9) & g["v"].notna()]
        g = g.sort_values("t", kind="stable").drop_duplicates(subset=["t"], keep="first")
        if len(g) >= 2:
            gaps = np.diff(g["t"].to_numpy())
            if len(gaps) and float(gaps.max()) > limit:
                candidates.append(a)
    if not candidates:
        return None
    asset = candidates[int(r.integers(len(candidates)))]

    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, asset_id=asset, sentinel=-999.9,
                        outage_threshold_hours=outage_threshold / 3600.0)
    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. "
        f"Rows with `{col}` equal to -999.9 or blank are missing: remove them before computing gaps. "
        f"If duplicate timestamps remain for the same asset, keep only the first occurrence in original file order. "
        f"Sort the remaining rows for the asset by timestamp ascending. An outage is a gap between two consecutive "
        f"valid readings that is strictly greater than {outage_threshold / 3600} hours; gaps at the very start or end "
        f"of the record are not counted. For asset `{asset}`, what is the maximum outage duration?" + unit_clause("hours")
    )
    return ctx.task(ID, prompt, p, ATYPE, "hours")

def reference(tb, p):
    df = readings(tb, p)
    df = df[df[p["asset"]] == p["asset_id"]]
    df = df[df[p["val"]] != p["sentinel"]].dropna(subset=[p["val"]])
    df = df.sort_values("_ts", kind="stable")
    df = df.drop_duplicates(subset=[p["ts"]], keep="first")
    if len(df) < 2:
        return 0.0
    t = df["_ts"].astype("int64") // 10**9
    gaps = t.diff().dropna()
    outages = gaps[gaps > p["outage_threshold_hours"] * 3600.0]
    if len(outages) == 0:
        return 0.0
    return float(outages.max() / 3600.0)

def alt(files, p):
    import csv
    import io
    from datetime import datetime, timezone

    def _secs(s, fmt):
        if fmt == "epoch":
            return int(s)
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return int(d.timestamp())

    def _num(x):
        return float("nan") if x == "" else float(x)

    rows = []
    for f in p["rfiles"]:
        for r in csv.DictReader(io.StringIO(files[f])):
            rows.append({"t": _secs(r[p["ts"]], p["ts_fmt"]), "a": r[p["asset"]], "v": _num(r[p["val"]])})

    rows = [r for r in rows if r["a"] == p["asset_id"]]
    rows = [r for r in rows if r["v"] != p["sentinel"] and not math.isnan(r["v"])]
    rows.sort(key=lambda x: x["t"])

    seen = set()
    uniq = []
    for r in rows:
        if r["t"] not in seen:
            seen.add(r["t"])
            uniq.append(r)

    if len(uniq) < 2:
        return 0.0
    limit = p["outage_threshold_hours"] * 3600.0
    best = 0.0
    for i in range(1, len(uniq)):
        gap = uniq[i]["t"] - uniq[i - 1]["t"]
        if gap > limit:
            best = max(best, gap)
    return best / 3600.0
