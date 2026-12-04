from __future__ import annotations
import csv
import io
import math
import statistics
from collections import defaultdict
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd

from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "streaks.longest_consecutive_days_above"
FAMILY = "streaks"
TIER = "medium"
ATYPE = "int"
NONZERO = False


def build(ctx):
    r = ctx.rng
    col, unit = ctx.metric()
    asset = ctx.asset_ids(1)[0]

    # --- parameter draws (train vs held-out ranges) ---
    base = ctx.runif(ctx.level(unit), ctx.level(unit))          # base level
    threshold_frac = ctx.runif((0.05, 0.15), (0.08, 0.20))
    threshold = round(base * (1 + threshold_frac), 2)
    margin_frac = ctx.runif((0.08, 0.15), (0.10, 0.20))
    margin = base * margin_frac
    noise_scale = ctx.runif((0.01, 0.03), (0.02, 0.04)) * base
    n_days = ctx.rint((90, 150), (120, 200))
    p_miss = ctx.runif((0.05, 0.15), (0.10, 0.25))
    p_above = ctx.runif((0.40, 0.60), (0.45, 0.65))
    dup_prob = ctx.runif((0.1, 0.3), (0.15, 0.35))
    sentinel_max = ctx.rint((0, 2), (1, 3))   # max sentinel rows per day

    # --- generate day statuses ---
    start_epoch = ctx.t0()
    day_seconds = 86400
    statuses = []
    for d in range(n_days):
        if r.random() < p_miss:
            statuses.append("missing")
        else:
            statuses.append("above" if r.random() < p_above else "below")

    # compute longest streak of 'above' (missing breaks)
    longest = 0
    cur = 0
    for s in statuses:
        if s == "above":
            cur += 1
            longest = max(longest, cur)
        else:
            cur = 0
    if longest < 3 or longest > 12:
        return None  # degenerate, resample

    # --- generate readings ---
    rows = []  # list of (epoch_seconds, value)
    for d, status in enumerate(statuses):
        day_start = start_epoch + d * day_seconds
        if status == "missing":
            # optionally add sentinel rows (they will be dropped)
            n_sent = int(r.integers(0, sentinel_max + 1))
            for _ in range(n_sent):
                t = day_start + int(r.integers(0, day_seconds))
                sent_val = -999.0 if r.random() < 0.5 else -1.0
                rows.append((t, sent_val))
            continue

        # valid readings for this day
        n_read = int(r.integers(2, 6))  # 2-5 readings per day
        target_mean = threshold + margin if status == "above" else threshold - margin
        valid_times = []
        valid_vals = []
        for _ in range(n_read):
            t = day_start + int(r.integers(0, day_seconds))
            v = target_mean + r.normal(0, noise_scale)
            v = round(float(v), 3)
            valid_times.append(t)
            valid_vals.append(v)

        # add duplicate timestamps: for some readings, add an earlier row with different value
        for t, v in zip(valid_times, valid_vals):
            if r.random() < dup_prob:
                # duplicate with a different value (will be overwritten by the later intended value)
                dup_v = v + r.normal(0, noise_scale * 0.5)
                rows.append((t, round(float(dup_v), 3)))
            rows.append((t, v))

        # add sentinel rows for this day
        n_sent = int(r.integers(0, sentinel_max + 1))
        for _ in range(n_sent):
            t = day_start + int(r.integers(0, day_seconds))
            sent_val = -999.0 if r.random() < 0.5 else -1.0
            rows.append((t, sent_val))

    # sort by epoch (stable to preserve duplicate order: intended last)
    rows.sort(key=lambda x: x[0])  # stable sort preserves original order for equal keys

    # create DataFrame for frame()
    df = pd.DataFrame({
        "t": [t for t, _ in rows],
        "asset": [asset] * len(rows),
        "v": [v for _, v in rows],
    })

    # emit readings file(s)
    framed = frame(ctx, df, col)
    names = ctx.emit("readings", framed)

    # parameters for reference/alt
    p = ctx.base_params(
        names,
        col,
        asset_id=asset,
        threshold=threshold,
        sentinels=[-999.0, -1.0],
    )

    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. "
        f"Rows with `{col}` equal to -999.0 or -1.0 are invalid: drop them before anything else. "
        f"Collapse duplicate timestamps (identical timestamp strings) keeping the last value in file order. "
        f"Then, for asset `{asset}`, bucket the remaining readings by UTC calendar date and compute the arithmetic mean of `{col}` for each day. "
        f"A calendar day with no valid readings does not satisfy the condition and breaks the streak. "
        f"The condition is that the daily mean is strictly greater than {threshold}. "
        f"What is the maximum number of consecutive calendar days (in UTC) where the daily mean is strictly greater than {threshold}? "
        f"Return the run length in whole days."
    )

    return ctx.task(ID, prompt, p, ATYPE, None)


def reference(tb, p):
    df = readings(tb, p)
    df = df[df[p["asset"]] == p["asset_id"]]
    # drop sentinels
    df = df[~df[p["val"]].isin(p["sentinels"])]
    # collapse duplicate timestamps keeping last
    df = df.groupby(p["ts"], sort=False).last().reset_index()
    # daily mean
    df["_date"] = df["_ts"].dt.date
    daily = df.groupby("_date")[p["val"]].mean()
    # longest streak of consecutive days with mean > threshold
    max_streak = 0
    cur = 0
    prev_date = None
    for date, mean_val in daily.items():
        if mean_val > p["threshold"]:
            if prev_date is not None and (date - prev_date).days == 1:
                cur += 1
            else:
                cur = 1
            max_streak = max(max_streak, cur)
        else:
            cur = 0
        prev_date = date
    return int(max_streak)


def alt(files, p):
    # parse timestamps to epoch seconds
    def parse_ts(s, fmt):
        if fmt == "epoch":
            return int(s)
        if fmt == "space":
            dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
        elif fmt == "iso_z":
            dt = datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")
        elif fmt == "iso":
            dt = datetime.strptime(s, "%Y-%m-%dT%H:%M:%S")
        else:
            raise ValueError(f"Unknown ts_fmt: {fmt}")
        return int(dt.replace(tzinfo=timezone.utc).timestamp())

    # collect rows: timestamp string -> (epoch, value) with last occurrence winning
    ts_to_data = {}
    for fname in p["rfiles"]:
        with io.StringIO(files[fname]) as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row[p["asset"]] != p["asset_id"]:
                    continue
                val = float(row[p["val"]])
                if val in p["sentinels"]:
                    continue
                ts_str = row[p["ts"]]
                epoch = parse_ts(ts_str, p["ts_fmt"])
                # overwrite with later occurrence
                ts_to_data[ts_str] = (epoch, val)

    # daily means: day number -> list of values
    day_vals = defaultdict(list)
    for epoch, val in ts_to_data.values():
        day_num = epoch // 86400
        day_vals[day_num].append(val)

    # compute daily means and find longest streak
    max_streak = 0
    cur = 0
    prev_day = None
    for day_num in sorted(day_vals.keys()):
        mean_val = statistics.mean(day_vals[day_num])
        if mean_val > p["threshold"]:
            if prev_day is not None and day_num - prev_day == 1:
                cur += 1
            else:
                cur = 1
            max_streak = max(max_streak, cur)
        else:
            cur = 0
        prev_day = day_num
    return int(max_streak)
