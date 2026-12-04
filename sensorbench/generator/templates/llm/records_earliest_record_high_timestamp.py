from __future__ import annotations
import numpy as np
import pandas as pd
from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "records.earliest_record_high_timestamp"
FAMILY = "records"
TIER = "easy"
ATYPE = "timestamp"
NONZERO = False

def build(ctx):
    r = ctx.rng
    # --- sample parameters ---
    asset = ctx.asset_ids(1)[0]
    col, unit = ctx.metric()
    step = ctx.choice([30, 60, 120], [45, 90, 180])
    n = ctx.rint((200, 800), (400, 1200))
    lo, hi = ctx.level(unit)
    base = ctx.runif((lo, hi), (lo, hi))
    t0 = ctx.t0()

    # --- generate base stream ---
    df = noise.make_stream(r, [asset], n, step, t0, (base, base), noise=0.02)

    # --- high value and tied maxima ---
    factor = ctx.runif((1.5, 1.8), (1.6, 2.0))
    high_val = round(base * factor, 3)
    k = ctx.rint((2, 4), (3, 6))
    idxs = r.choice(n, size=k, replace=False)
    df.loc[idxs, 'v'] = high_val

    # --- sentinels ---
    sent_frac = ctx.runif((0.02, 0.05), (0.03, 0.07))
    n_sent = int(n * sent_frac)
    sent_indices = r.choice(np.setdiff1d(np.arange(n), idxs), size=n_sent, replace=False)
    sent_vals = r.choice([-999.0, -1.0], size=n_sent)
    df.loc[sent_indices, 'v'] = sent_vals

    # --- duplicates ---
    dup_frac = ctx.runif((0.05, 0.15), (0.08, 0.2))
    n_dup = int(n * dup_frac)
    eligible = np.setdiff1d(np.arange(n), np.concatenate([idxs, sent_indices]))
    dup_indices = r.choice(eligible, size=n_dup, replace=False)

    rows = []
    for i in range(n):
        rows.append(df.iloc[i])
        if i in dup_indices:
            dup_row = df.iloc[i].copy()
            noise_val = r.normal(0, 0.1)
            new_val = dup_row['v'] + noise_val
            # ensure not sentinel and not >= high_val
            if new_val in [-999.0, -1.0] or new_val >= high_val:
                new_val = high_val - 0.1
            dup_row['v'] = round(new_val, 3)
            rows.append(dup_row)
    df2 = pd.DataFrame(rows).reset_index(drop=True)

    # --- window start/end ---
    tied_ts = df2.loc[df2['v'] == high_val, 't'].values
    if len(tied_ts) < k:
        return None
    first_t = int(tied_ts.min())
    last_t = int(tied_ts.max())
    offset = step * ctx.rint((5, 20), (10, 30))
    ws = max(t0, first_t - offset)
    we = min(int(df2['t'].max()), last_t + offset)

    # --- validity check (before emitting) ---
    df_check = df2[df2['asset'] == asset].copy()
    df_check = df_check[~df_check['v'].isin([-999.0, -1.0])]
    df_check = df_check.sort_values('t', kind='stable')
    df_check = df_check.drop_duplicates(subset='t', keep='last')
    df_check = df_check[(df_check['t'] >= ws) & (df_check['t'] <= we)]
    if df_check.empty or df_check['v'].max() != high_val:
        return None

    # --- emit ---
    names = ctx.emit("readings", frame(ctx, df2, col))
    p = ctx.base_params(names, col, asset_id=asset, window_start=ws, window_end=we,
                        sentinels=[-999.0, -1.0])

    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. "
        f"Consider only asset `{asset}`. Drop rows where `{col}` is -999.0 or -1.0 (sentinels). "
        f"Sort the remaining rows by timestamp ascending; for rows with identical timestamps, keep the last row in that sorted order. "
        f"Consider only readings with timestamp between {iso(ws)} and {iso(we)} inclusive (UTC). "
        f"Find the maximum value of `{col}` among these readings. "
        f"Return the earliest UTC timestamp at which that maximum occurs, formatted as ISO-8601 UTC with seconds precision (e.g., 2024-03-01T12:00:00Z)."
    )
    return ctx.task(ID, prompt, p, ATYPE, None)


def reference(tb, p):
    df = readings(tb, p)
    df = df[df[p["asset"]] == p["asset_id"]]
    df = df[~df[p["val"]].isin(p["sentinels"])]
    df = df.sort_values("_ts", kind="stable")
    df = df.drop_duplicates(subset="_ts", keep="last")
    ws = pd.Timestamp(p["window_start"], unit="s", tz="UTC")
    we = pd.Timestamp(p["window_end"], unit="s", tz="UTC")
    df = df[(df["_ts"] >= ws) & (df["_ts"] <= we)]
    if df.empty:
        raise ValueError("No valid readings in window")
    max_val = df[p["val"]].max()
    earliest = df.loc[df[p["val"]] == max_val, "_ts"].min()
    return iso(int(earliest.timestamp()))


def alt(files, p):
    import csv
    import io
    import datetime

    rows = []
    for f in p["rfiles"]:
        reader = csv.DictReader(io.StringIO(files[f]))
        for r in reader:
            ts_str = r[p["ts"]]
            if p["ts_fmt"] == "epoch":
                t = int(ts_str)
            elif p["ts_fmt"] == "space":
                dt = datetime.datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
                dt = dt.replace(tzinfo=datetime.timezone.utc)
                t = int(dt.timestamp())
            elif p["ts_fmt"] == "iso_z":
                dt = datetime.datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                t = int(dt.timestamp())
            elif p["ts_fmt"] == "iso":
                dt = datetime.datetime.fromisoformat(ts_str)
                dt = dt.replace(tzinfo=datetime.timezone.utc)
                t = int(dt.timestamp())
            else:
                raise ValueError(f"Unknown ts_fmt: {p['ts_fmt']}")
            asset = r[p["asset"]]
            val = float(r[p["val"]]) if r[p["val"]] != "" else float('nan')
            rows.append((t, asset, val))

    rows = [r for r in rows if r[1] == p["asset_id"]]
    sentinels = set(p["sentinels"])
    rows = [r for r in rows if r[2] not in sentinels]
    rows.sort(key=lambda x: x[0])

    collapsed = {}
    for t, a, v in rows:
        collapsed[t] = v
    valid = [(t, v) for t, v in collapsed.items() if p["window_start"] <= t <= p["window_end"]]
    if not valid:
        raise ValueError("No valid readings in window")
    max_val = max(v for t, v in valid)
    earliest = min(t for t, v in valid if v == max_val)
    dt = datetime.datetime.fromtimestamp(earliest, datetime.timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
