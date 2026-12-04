from __future__ import annotations

import io

import numpy as np
import pandas as pd

from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "ratio.time_weighted_mean_ratio"
FAMILY = "ratio"
TIER = "hard"
ATYPE = "float"
NONZERO = False


def build(ctx):
    r = ctx.rng

    # One asset, two distinct metrics
    asset = ctx.asset_ids(1)[0]
    col_a, unit_a = ctx.metric()
    col_b, unit_b = ctx.metric(exclude=(col_a,))

    lo_a, hi_a = ctx.level(unit_a)
    lo_b, hi_b = ctx.level(unit_b)
    base_a = float(r.uniform(lo_a, hi_a))
    base_b = float(r.uniform(lo_b, hi_b))

    # Randomised parameters (train vs held-out ranges)
    grid_step = ctx.choice([30, 60, 120, 300], [45, 90, 180, 600])
    max_gap_mult = ctx.rint((2, 4), (3, 5))
    max_gap = grid_step * max_gap_mult
    step_a = ctx.choice([10, 20, 30, 60], [15, 25, 40, 90])
    step_b = ctx.choice([10, 20, 30, 60], [15, 25, 40, 90])
    n_per = ctx.rint((200, 600), (300, 800))
    jitter = ctx.runif((0.1, 0.4), (0.2, 0.5))
    dup_frac = ctx.runif((0.02, 0.08), (0.03, 0.1))
    sent_frac1 = ctx.runif((0.01, 0.05), (0.02, 0.06))
    sent_frac2 = ctx.runif((0.01, 0.05), (0.02, 0.06))

    t0 = ctx.t0()

    # Sensor A
    df_a = noise.make_stream(r, [asset], n_per, step_a, t0, (base_a, base_a),
                             jitter=jitter, noise=0.02)
    df_a = noise.drop_gaps(r, df_a, ctx.rint((2, 6), (3, 8)), 1, 1)
    df_a = noise.inject_duplicates(r, df_a, dup_frac, col="v", jitter=0.5)
    df_a = noise.sentinels(r, df_a, "v", sent_frac1, sentinel=-999.0)
    df_a = noise.sentinels(r, df_a, "v", sent_frac2, sentinel=-1.0)

    # Sensor B (different irregular timestamps)
    df_b = noise.make_stream(r, [asset], n_per, step_b, t0 + int(r.integers(0, max(1, step_b))),
                             (base_b, base_b), jitter=jitter, noise=0.02)
    df_b = noise.drop_gaps(r, df_b, ctx.rint((2, 6), (3, 8)), 1, 1)
    df_b = noise.inject_duplicates(r, df_b, dup_frac, col="v", jitter=0.5)
    df_b = noise.sentinels(r, df_b, "v", sent_frac1, sentinel=-999.0)
    df_b = noise.sentinels(r, df_b, "v", sent_frac2, sentinel=-1.0)

    sentinels = [-999.0, -1.0]

    # Valid timestamps for window selection
    valid_a = df_a.loc[~df_a["v"].isin(sentinels), "t"]
    valid_b = df_b.loc[~df_b["v"].isin(sentinels), "t"]
    if len(valid_a) < 10 or len(valid_b) < 10:
        return None

    min_valid = int(min(valid_a.min(), valid_b.min()))
    max_valid = int(max(valid_a.max(), valid_b.max()))
    span = max_valid - min_valid
    if span < 5 * grid_step:
        return None

    off_start = ctx.rint((1, max(1, span // 5)), (1, max(1, span // 4)))
    off_end = ctx.rint((1, max(1, span // 5)), (1, max(1, span // 4)))
    window_start = min_valid + off_start
    window_end = max_valid - off_end
    if window_end - window_start < 4 * grid_step:
        return None

    # Build wide DataFrame: each row carries one sensor's value, the other is NaN
    n_a = len(df_a)
    n_b = len(df_b)
    ts_vals = np.concatenate([df_a["t"].to_numpy(), df_b["t"].to_numpy()])
    asset_vals = np.array([asset] * (n_a + n_b))
    col_a_vals = np.concatenate([df_a["v"].to_numpy(), np.full(n_b, np.nan)])
    col_b_vals = np.concatenate([np.full(n_a, np.nan), df_b["v"].to_numpy()])

    df_out = pd.DataFrame({
        ctx.ts_col(): ctx.fmt_ts(ts_vals),
        ctx.asset_col(): asset_vals,
        col_a: col_a_vals,
        col_b: col_b_vals,
    })
    df_out = noise.shuffle_rows(r, df_out)

    names = ctx.emit("readings", df_out)

    p = ctx.base_params(
        names,
        col_a,
        asset_id=asset,
        col_a=col_a,          # explicitly include col_a (base_params stores it as 'val' too)
        col_b=col_b,
        grid_step=grid_step,
        max_gap=max_gap,
        window_start=window_start,
        window_end=window_end,
        sentinels=sentinels,
    )

    # Check that the instance is non-degenerate before returning it
    tb = {n: pd.read_csv(io.StringIO(ctx.files[n])) for n in names}
    ans = reference(tb, p)
    if ans <= 0 or np.isnan(ans):
        return None

    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings for two sensors on the same asset')}. "
        f"Timestamps are {ctx.ts_desc()}. Rows may be in any order. "
        f"The file contains columns `{col_a}` and `{col_b}` for sensors A and B respectively, "
        f"along with `{ctx.ts_col()}` and `{ctx.asset_col()}`. "
        f"For asset `{asset}`, perform the following steps:\n"
        f"1. Treat any value equal to -999.0 or -1.0 in `{col_a}` or `{col_b}` as missing for that sensor "
        f"(drop the sentinel value, not the entire row).\n"
        f"2. Collapse duplicate timestamps for each sensor independently: for each timestamp and each sensor, "
        f"keep the last non-missing value in file order; if a timestamp has only one sensor's value, "
        f"the other sensor is missing at that timestamp.\n"
        f"3. Create a regular grid of UTC timestamps from {iso(window_start)} to {iso(window_end)} inclusive "
        f"with step {grid_step} seconds.\n"
        f"4. For each sensor, forward-fill its values onto the grid: at each grid point, use the most recent "
        f"non-missing value of that sensor at or before the grid point, but only if the time difference is at most "
        f"{max_gap} seconds; otherwise leave it missing.\n"
        f"5. At each grid point where both sensors have a value and `{col_b}` is not 0, compute "
        f"ratio = `{col_a}` / `{col_b}`.\n"
        f"6. Compute the time-weighted mean of these ratios as sum(ratio * dt) / sum(dt), where "
        f"dt = {grid_step} seconds for every grid point (so it is the arithmetic mean of the ratios)."
    )

    return ctx.task(ID, prompt, p, ATYPE, None)


def reference(tb, p):
    df = readings(tb, p)
    df = df[df[p["asset"]] == p["asset_id"]].copy()

    sentinels = p["sentinels"]
    for col in [p["col_a"], p["col_b"]]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col].isin(sentinels), col] = np.nan

    def last_valid(s):
        s = s.dropna()
        return s.iloc[-1] if len(s) else np.nan

    # Collapse duplicate timestamps keeping the last non-missing value per sensor
    df = (
        df.groupby("_ts", sort=True)
        .agg({p["col_a"]: last_valid, p["col_b"]: last_valid})
        .reset_index()
        .sort_values("_ts")
        .reset_index(drop=True)
    )

    grid_ts = pd.to_datetime(
        np.arange(p["window_start"], p["window_end"] + 1, p["grid_step"]),
        unit="s",
        utc=True,
    )
    grid = pd.DataFrame({"_ts": grid_ts})

    for col in [p["col_a"], p["col_b"]]:
        sensor = (
            df[["_ts", col]]
            .dropna(subset=[col])
            .sort_values("_ts")
            .rename(columns={"_ts": "sensor_ts"})
        )
        merged = pd.merge_asof(
            grid,
            sensor,
            left_on="_ts",
            right_on="sensor_ts",
            direction="backward",
            allow_exact_matches=True,
        )
        gap = (merged["_ts"] - merged["sensor_ts"]).dt.total_seconds()
        merged.loc[gap > p["max_gap"], col] = np.nan
        grid[col] = merged[col].to_numpy()

    valid = grid.dropna(subset=[p["col_a"], p["col_b"]])
    valid = valid[valid[p["col_b"]] != 0]
    if len(valid) == 0:
        return 0.0

    ratios = valid[p["col_a"]] / valid[p["col_b"]]
    mean = float(ratios.mean())
    return float(round(mean, 6))


def alt(files, p):
    import bisect
    import csv
    import datetime

    sentinels = set(p["sentinels"])

    def parse_ts(s, fmt):
        if fmt == "epoch":
            return int(s)
        s2 = s.replace("Z", "+00:00")
        dt = datetime.datetime.fromisoformat(s2)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return int(dt.timestamp())

    def parse_val(x):
        if x is None or x == "":
            return None
        try:
            v = float(x)
        except ValueError:
            return None
        if v in sentinels:
            return None
        return v

    rows = []
    for f in p["rfiles"]:
        reader = csv.DictReader(io.StringIO(files[f]))
        for r in reader:
            if r[p["asset"]] != p["asset_id"]:
                continue
            t = parse_ts(r[p["ts"]], p["ts_fmt"])
            a = parse_val(r.get(p["col_a"]))
            b = parse_val(r.get(p["col_b"]))
            rows.append((t, a, b))

    # Collapse duplicates per timestamp keeping last non-None per sensor
    collapsed = {}
    for t, a, b in rows:
        if t not in collapsed:
            collapsed[t] = [None, None]
        if a is not None:
            collapsed[t][0] = a
        if b is not None:
            collapsed[t][1] = b

    a_times, a_vals = [], []
    b_times, b_vals = [], []
    for t in sorted(collapsed):
        a, b = collapsed[t]
        if a is not None:
            a_times.append(t)
            a_vals.append(a)
        if b is not None:
            b_times.append(t)
            b_vals.append(b)

    ratios = []
    start = p["window_start"]
    end = p["window_end"]
    step = p["grid_step"]
    max_gap = p["max_gap"]

    for t in range(start, end + 1, step):
        idx = bisect.bisect_right(a_times, t) - 1
        a_val = a_vals[idx] if idx >= 0 and t - a_times[idx] <= max_gap else None

        idx = bisect.bisect_right(b_times, t) - 1
        b_val = b_vals[idx] if idx >= 0 and t - b_times[idx] <= max_gap else None

        if a_val is not None and b_val is not None and b_val != 0.0:
            ratios.append(a_val / b_val)

    if not ratios:
        return 0.0

    mean = sum(ratios) / len(ratios)
    return float(round(mean, 6))
