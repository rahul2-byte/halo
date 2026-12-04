from __future__ import annotations
import numpy as np
import pandas as pd
from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "crossings.upward_crossing_count"
FAMILY = "crossings"
TIER = "medium"
ATYPE = "int"
NONZERO = True

def build(ctx):
    r = ctx.rng
    col, unit = ctx.metric()
    asset = ctx.asset_ids(1)[0]

    # Randomised parameters (at least 3 use ctx.choice/rint/runif)
    n = ctx.rint((300, 800), (500, 1500))                 # number of rows
    step = ctx.choice([10, 20, 30], [15, 25, 40])         # base sampling interval (seconds)
    jitter = ctx.runif((0.0, 0.05), (0.05, 0.15))         # relative jitter
    base = float(r.uniform(*ctx.level(unit)))             # base level
    amp = base * ctx.runif((0.05, 0.15), (0.10, 0.25))    # sinusoidal amplitude
    period = float(r.uniform(3600, 86400))                # oscillation period (seconds)
    noise_frac = ctx.runif((0.01, 0.03), (0.02, 0.05))    # Gaussian noise fraction of base
    sentinel_frac = ctx.runif((0.02, 0.06), (0.04, 0.10)) # fraction of sentinel rows
    dup_frac = ctx.runif((0.02, 0.06), (0.04, 0.10))      # fraction of duplicate rows

    # Generate timestamps with jitter
    dt = np.maximum(1, np.round(step * (1 + jitter * r.uniform(-1, 1, n)))).astype(np.int64)
    t0 = ctx.t0()
    t = t0 + np.cumsum(dt)

    # Generate signal: base + sinusoidal + random walk + noise
    phase = r.uniform(0, 2 * np.pi)
    walk = np.cumsum(r.normal(0, 0.002 * base, n))
    noise_term = r.normal(0, noise_frac * base, n)
    v = base + amp * np.sin(2 * np.pi * t / period + phase) + walk + noise_term
    v = np.round(v, 3)

    df = pd.DataFrame({"t": t, "asset": asset, "v": v})

    # Inject sentinels (-999.0 and -1.0)
    n_sent = int(n * sentinel_frac)
    if n_sent > 0:
        idx = r.choice(n, size=n_sent, replace=False)
        sent_vals = r.choice([-999.0, -1.0], size=n_sent)
        df.loc[idx, "v"] = sent_vals

    # Inject duplicate rows (same timestamp, different value)
    if dup_frac > 0:
        df = noise.inject_duplicates(r, df, frac=dup_frac, col="v", jitter=1.0)

    # Shuffle rows to test sorting
    df = noise.shuffle_rows(r, df)

    # Choose threshold as mean of non-sentinel values (rounded to 2 decimals)
    valid_mask = ~df["v"].isin([-999.0, -1.0])
    threshold = round(float(df.loc[valid_mask, "v"].mean()), 2)

    # Choose window: middle 60% of time range
    t_sorted = np.sort(df["t"].to_numpy())
    window_start = int(np.percentile(t_sorted, 20))
    window_end = int(np.percentile(t_sorted, 80))

    # Check degeneracy: compute answer after cleaning (without emitting)
    def _clean_and_count(df, threshold, window_start, window_end):
        # Drop sentinels
        df = df[~df["v"].isin([-999.0, -1.0])].copy()
        # Sort by timestamp
        df = df.sort_values("t", kind="stable")
        # Collapse duplicates: keep last for each timestamp
        df = df.drop_duplicates(subset="t", keep="last")
        # Filter window (inclusive)
        df = df[(df["t"] >= window_start) & (df["t"] <= window_end)]
        if len(df) < 2:
            return 0
        vals = df["v"].to_numpy()
        crossings = ((vals[:-1] <= threshold) & (vals[1:] > threshold)).sum()
        return int(crossings)

    count = _clean_and_count(df, threshold, window_start, window_end)
    if count < 2 or count > 20:
        return None  # degenerate, resample

    # Emit readings CSV
    names = ctx.emit("readings", frame(ctx, df, col))

    # Build params
    p = ctx.base_params(
        names,
        col,
        asset_id=asset,
        threshold=threshold,
        window_start=window_start,
        window_end=window_end,
        sentinels=[-999.0, -1.0],
    )

    # Prompt
    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. "
        f"Rows may be in any order. For asset `{asset}`, perform the following cleaning steps in order:\n"
        f"1. Drop any row where `{col}` is exactly -999.0 or -1.0 (these are sentinel values).\n"
        f"2. Sort the remaining rows by timestamp ascending. For any timestamp with multiple rows, keep only the last row in that sorted order.\n"
        f"3. Filter to the inclusive time window from {iso(window_start)} to {iso(window_end)} (inclusive).\n"
        f"Then, consider the sequence of `{col}` values in timestamp order. Count the number of upward crossings of the threshold {threshold}: "
        f"an upward crossing occurs between two consecutive readings (v1, v2) when v1 <= {threshold} and v2 > {threshold}. "
        f"Equality with the threshold is treated as the low side. Return the total count as an integer."
    )

    return ctx.task(ID, prompt, p, ATYPE, None)

def reference(tb, p):
    df = readings(tb, p)
    df = df[df[p["asset"]] == p["asset_id"]]
    sentinels = p["sentinels"]
    df = df[~df[p["val"]].isin(sentinels)]
    df = df.sort_values("_ts", kind="stable")
    df = df.drop_duplicates(subset="_ts", keep="last")
    start = pd.to_datetime(p["window_start"], unit="s", utc=True)
    end = pd.to_datetime(p["window_end"], unit="s", utc=True)
    df = df[(df["_ts"] >= start) & (df["_ts"] <= end)]
    vals = df[p["val"]].to_numpy()
    crossings = ((vals[:-1] <= p["threshold"]) & (vals[1:] > p["threshold"])).sum()
    return int(crossings)

def alt(files, p):
    import csv
    import io
    from datetime import datetime, timezone

    def parse_ts(s, fmt):
        if fmt == "epoch":
            return int(s)
        # Handle ISO formats, possibly with 'Z' or offset
        s_clean = s.replace("Z", "+00:00")
        dt = datetime.fromisoformat(s_clean)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())

    rows = []
    for fname in p["rfiles"]:
        reader = csv.DictReader(io.StringIO(files[fname]))
        for row in reader:
            t = parse_ts(row[p["ts"]], p["ts_fmt"])
            a = row[p["asset"]]
            v = float(row[p["val"]])
            rows.append((t, a, v))

    # Filter asset
    rows = [r for r in rows if r[1] == p["asset_id"]]
    # Drop sentinels
    sentinels = set(p["sentinels"])
    rows = [r for r in rows if r[2] not in sentinels]
    # Sort by timestamp
    rows.sort(key=lambda x: x[0])
    # Collapse duplicates: keep last for each timestamp
    dedup = {}
    for t, a, v in rows:
        dedup[t] = (t, a, v)
    rows = list(dedup.values())
    # Filter window
    rows = [r for r in rows if p["window_start"] <= r[0] <= p["window_end"]]
    if len(rows) < 2:
        return 0
    vals = [r[2] for r in rows]
    crossings = 0
    for i in range(len(vals) - 1):
        if vals[i] <= p["threshold"] and vals[i + 1] > p["threshold"]:
            crossings += 1
    return crossings
