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

ID = "bins.dominant_decile_label"
FAMILY = "bins"
TIER = "easy"
ATYPE = "str"
NONZERO = False


def _gen_values(r, base, shape, n):
    """Generate n realistic sensor values around base with a given distribution shape."""
    if shape == "normal":
        vals = base + r.normal(0, 0.1 * base, n)
    elif shape == "skew_right":
        vals = base + r.exponential(0.15 * base, n)
    elif shape == "skew_left":
        vals = base - r.exponential(0.15 * base, n)
    elif shape == "bimodal":
        modes = r.choice([0.7, 1.3], size=n)
        vals = base * modes + r.normal(0, 0.05 * base, n)
    elif shape == "trimodal":
        modes = r.choice([0.6, 1.0, 1.4], size=n)
        vals = base * modes + r.normal(0, 0.05 * base, n)
    else:  # fallback
        vals = base + r.normal(0, 0.1 * base, n)
    vals = np.clip(vals, 0.1, None)
    return np.round(vals, 3)


def build(ctx):
    r = ctx.rng
    col, unit = ctx.metric()
    assets = ctx.asset_ids(1)
    asset = assets[0]

    # Randomised parameters (at least three use ctx.choice/rint/runif)
    base = float(r.uniform(*ctx.level(unit)))
    shape = ctx.choice(
        ["normal", "skew_right", "skew_left", "bimodal", "trimodal"],
        ["normal", "skew_right", "bimodal", "trimodal"],
    )
    target_valid = ctx.rint((20, 80), (40, 150))

    sent_lo_train, sent_hi_train = 2, max(2, target_valid // 10)
    sent_lo_held, sent_hi_held = 3, max(3, target_valid // 8)
    n_sentinel = ctx.rint((sent_lo_train, sent_hi_train), (sent_lo_held, sent_hi_held))

    n_unique = target_valid + n_sentinel
    n_dup = ctx.rint((0, n_unique // 3), (0, n_unique // 2))

    # UTC window
    t0 = ctx.t0()
    window_start = t0 + ctx.rint((0, 86400 * 3), (0, 86400 * 10))
    window_len = ctx.rint((3600, 86400), (7200, 172800))
    window_end = window_start + window_len

    if window_len + 1 < n_unique:
        return None

    # Unique timestamps inside the inclusive window
    times = np.sort(r.choice(np.arange(window_start, window_end + 1), size=n_unique, replace=False))

    # Values and sentinels
    vals = _gen_values(r, base, shape, n_unique)
    sent_idx = r.choice(n_unique, size=n_sentinel, replace=False)
    half = n_sentinel // 2
    vals[sent_idx[:half]] = -999.0
    vals[sent_idx[half:]] = -1.0

    valid_mask = ~np.isin(vals, [-999.0, -1.0])
    if valid_mask.sum() < 10 or np.ptp(vals[valid_mask]) < 1e-6:
        return None

    # Duplicate some valid rows (same timestamp, new value)
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        return None
    n_dup = min(n_dup, len(valid_idx))
    dup_src = r.choice(valid_idx, size=n_dup, replace=True)

    all_t = list(times)
    all_v = list(vals)
    for src in dup_src:
        all_t.append(times[src])
        all_v.append(_gen_values(r, base, shape, 1)[0])

    df = pd.DataFrame({"t": np.array(all_t, dtype=np.int64), "asset": asset, "v": np.array(all_v, dtype=float)})
    df = df.sort_values("t", kind="stable").reset_index(drop=True)

    names = ctx.emit("readings", frame(ctx, df, col))

    window_start_iso = iso(window_start)
    window_end_iso = iso(window_end)

    p = ctx.base_params(
        names,
        col,
        asset_id=asset,
        window_start=window_start_iso,
        window_end=window_end_iso,
        sentinels=[-999.0, -1.0],
    )

    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. "
        f"Consider only asset `{asset}` and readings with timestamp at or after `{window_start_iso}` and at or before "
        f"`{window_end_iso}` (inclusive). Drop rows where `{col}` is -999.0 or -1.0. Sort the remaining rows by "
        f"timestamp; for rows with identical timestamps, keep the last row in that sorted order (stable sort). "
        f"Let the valid readings be the resulting `{col}` values. If there are fewer than 10 valid readings, answer "
        f"\"D5\". Otherwise, let min and max be the minimum and maximum of the valid readings. Partition [min, max] "
        f"into 10 equal-width bins: D1 is [min, min+w), D2 is [min+w, min+2w), ..., D9 is [min+8w, min+9w), and D10 "
        f"is [min+9w, max] (includes max), where w = (max - min)/10. Count how many valid readings fall in each bin. "
        f"Return the label D1..D10 with the highest count; if there is a tie, choose the lower-numbered bin."
    )

    return ctx.task(ID, prompt, p, ATYPE, None)


def reference(tb, p):
    df = readings(tb, p)
    df = df[df[p["asset"]] == p["asset_id"]]

    start = pd.to_datetime(p["window_start"], utc=True)
    end = pd.to_datetime(p["window_end"], utc=True)
    df = df[(df["_ts"] >= start) & (df["_ts"] <= end)]

    df = df[~df[p["val"]].isin(p["sentinels"])]
    df = df.sort_values("_ts", kind="stable").drop_duplicates(subset="_ts", keep="last")

    values = df[p["val"]].astype(float).to_numpy()
    if len(values) < 10:
        return "D5"

    minv = float(values.min())
    maxv = float(values.max())
    width = (maxv - minv) / 10.0

    counts = np.zeros(10, dtype=int)
    for v in values:
        if v == maxv:
            idx = 9
        else:
            idx = min(9, int(np.floor((v - minv) / width + 1e-12)))
        counts[idx] += 1

    return f"D{int(np.argmax(counts)) + 1}"


def alt(files, p):
    def parse_ts(s, fmt):
        if fmt == "epoch":
            return int(s)
        if fmt == "space":
            dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
        elif fmt == "iso_z":
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        elif fmt == "iso":
            dt = datetime.fromisoformat(s)
        else:
            raise ValueError(f"Unknown ts_fmt: {fmt}")
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())

    def parse_iso(s):
        return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())

    start = parse_iso(p["window_start"])
    end = parse_iso(p["window_end"])
    sentinels = set(p["sentinels"])

    rows = []
    for fname in p["rfiles"]:
        text = files[fname]
        reader = csv.DictReader(io.StringIO(text))
        for row in reader:
            t = parse_ts(row[p["ts"]], p["ts_fmt"])
            if t < start or t > end:
                continue
            if row[p["asset"]] != p["asset_id"]:
                continue
            v = float(row[p["val"]])
            if v in sentinels:
                continue
            rows.append((t, v))

    if not rows:
        return "D5"

    rows.sort(key=lambda x: x[0])  # stable sort by timestamp

    # Collapse duplicate timestamps, keeping the last occurrence
    last = {}
    for t, v in rows:
        last[t] = v
    values = list(last.values())

    if len(values) < 10:
        return "D5"

    minv = min(values)
    maxv = max(values)
    width = (maxv - minv) / 10.0

    counts = [0] * 10
    for v in values:
        if v == maxv:
            idx = 9
        else:
            idx = min(9, int(math.floor((v - minv) / width + 1e-12)))
        counts[idx] += 1

    max_count = max(counts)
    idx = counts.index(max_count)
    return f"D{idx + 1}"
