from __future__ import annotations
import numpy as np
import pandas as pd
from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "autocorr.lag1_autocorrelation"
FAMILY = "autocorr"
TIER = "medium"
ATYPE = "float"
NONZERO = True


def build(ctx):
    r = ctx.rng
    col, unit = ctx.metric()
    asset = ctx.asset_ids(1)[0]

    # randomised parameters (train vs held-out ranges)
    phi = ctx.runif((0.3, 0.8), (0.2, 0.9))          # autocorrelation strength
    noise_sd = ctx.runif((0.01, 0.05), (0.02, 0.08)) # noise level relative to base
    jitter = ctx.runif((0.0, 0.3), (0.1, 0.5))       # sampling irregularity
    step = int(ctx.choice([10, 20, 30], [15, 25, 40]))
    n = int(ctx.rint((400, 900), (600, 1500)))
    dup_frac = ctx.runif((0.03, 0.10), (0.05, 0.15))
    sent_frac1 = ctx.runif((0.01, 0.04), (0.02, 0.06))
    sent_frac2 = ctx.runif((0.01, 0.04), (0.02, 0.06))

    base = float(r.uniform(*ctx.level(unit)))

    # irregular timestamps
    t0 = ctx.t0()
    dt = np.maximum(1, np.round(step * (1 + jitter * r.uniform(-1, 1, n)))).astype(np.int64)
    t = t0 + np.cumsum(dt)

    # AR(1) values
    v = np.empty(n)
    v[0] = base + r.normal(0, noise_sd * base)
    for i in range(1, n):
        v[i] = base + phi * (v[i - 1] - base) + r.normal(0, noise_sd * base)

    df = pd.DataFrame({"t": t, "asset": asset, "v": np.round(v, 3)})

    # inject duplicate timestamps (same t, different v)
    df = noise.inject_duplicates(r, df, dup_frac, col="v", jitter=0.5)

    # inject sentinels -999.0 and -1.0
    df = noise.sentinels(r, df, "v", sent_frac1, -999)
    df = noise.sentinels(r, df, "v", sent_frac2, -1)

    # compute valid unique timestamps after dropping sentinels and collapsing duplicates
    valid = df[~df["v"].isin([-999.0, -1.0])].copy()
    valid = valid.sort_values("t", kind="stable")
    valid = valid.drop_duplicates(subset="t", keep="last")
    if len(valid) < 10:
        return None

    # choose inclusive window that contains at least 3 valid readings
    lo = int(r.integers(0, len(valid) - 3))
    hi = int(r.integers(lo + 2, len(valid) - 1))
    window_start_s = int(valid.iloc[lo]["t"])
    window_end_s = int(valid.iloc[hi]["t"])

    # check degeneracy of the final correlation (avoid near-zero/constant answers)
    window_vals = valid.iloc[lo:hi + 1]["v"].to_numpy(dtype=float)
    if len(window_vals) < 3:
        return None
    x = window_vals[:-1]
    y = window_vals[1:]
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    corr_check = np.corrcoef(x, y)[0, 1]
    if not np.isfinite(corr_check) or abs(corr_check) < 0.05 or abs(corr_check) > 0.999:
        return None

    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(
        names,
        col,
        asset_id=asset,
        window_start_s=window_start_s,
        window_end_s=window_end_s,
        sentinels=[-999.0, -1.0],
    )

    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. "
        f"Consider asset `{asset}`. Drop rows where `{col}` is -999.0 or -1.0. "
        f"Collapse duplicate timestamps keeping the last row (after sorting by timestamp ascending, "
        f"among rows with identical timestamp keep the one that appears last in the file order). "
        f"Sort the remaining rows by timestamp ascending. "
        f"Keep only readings with timestamp between {iso(window_start_s)} and {iso(window_end_s)} inclusive. "
        f"Form consecutive pairs (v_i, v_{i+1}) from the sorted valid readings in this window. "
        f"Compute the Pearson correlation coefficient between the first and second elements of these pairs. "
        f"If fewer than 3 valid readings remain in the window, return 0.0. "
        f"Round your answer to 6 decimal places."
    )
    return ctx.task(ID, prompt, p, ATYPE, None)


def reference(tb, p):
    df = readings(tb, p)
    df = df[df[p["asset"]] == p["asset_id"]].copy()

    # drop sentinels
    df = df[~df[p["val"]].isin(p["sentinels"])]

    # sort by timestamp ascending (stable) and collapse duplicates keeping last
    df = df.sort_values("_ts", kind="stable")
    df = df.drop_duplicates(subset="_ts", keep="last")

    # inclusive window filter
    start = pd.Timestamp(p["window_start_s"], unit="s", tz="UTC")
    end = pd.Timestamp(p["window_end_s"], unit="s", tz="UTC")
    df = df[(df["_ts"] >= start) & (df["_ts"] <= end)]

    vals = df[p["val"]].to_numpy(dtype=float)
    if len(vals) < 3:
        return 0.0

    x = vals[:-1]
    y = vals[1:]
    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0

    corr = np.corrcoef(x, y)[0, 1]
    return round(float(corr), 6)


def alt(files, p):
    import csv
    import io
    import math
    from datetime import datetime, timezone

    def _secs(s, fmt):
        if fmt == "epoch":
            return int(s)
        if fmt == "space":
            dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
        elif fmt == "iso_z":
            dt = datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")
        elif fmt == "iso":
            dt = datetime.strptime(s, "%Y-%m-%dT%H:%M:%S")
        else:
            raise ValueError(f"unknown ts_fmt: {fmt}")
        return int(dt.replace(tzinfo=timezone.utc).timestamp())

    rows = []
    for fname in p["rfiles"]:
        reader = csv.DictReader(io.StringIO(files[fname]))
        for row in reader:
            if row[p["asset"]] != p["asset_id"]:
                continue
            t = _secs(row[p["ts"]], p["ts_fmt"])
            v = float(row[p["val"]])
            if v in p["sentinels"]:
                continue
            rows.append((t, v))

    # sort by timestamp ascending (stable)
    rows.sort(key=lambda x: x[0])

    # collapse duplicate timestamps keeping last
    unique = []
    for t, v in rows:
        if unique and unique[-1][0] == t:
            unique[-1] = (t, v)
        else:
            unique.append((t, v))

    # inclusive window filter
    start_s = p["window_start_s"]
    end_s = p["window_end_s"]
    vals = [v for t, v in unique if start_s <= t <= end_s]

    if len(vals) < 3:
        return 0.0

    x = vals[:-1]
    y = vals[1:]
    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)
    cov = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    var_x = sum((a - mean_x) ** 2 for a in x)
    var_y = sum((b - mean_y) ** 2 for b in y)

    if var_x == 0 or var_y == 0:
        return 0.0

    corr = cov / math.sqrt(var_x * var_y)
    return round(corr, 6)
