from __future__ import annotations
import numpy as np
import pandas as pd
from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "trend.linear_slope_per_day"
FAMILY = "trend"
TIER = "medium"
ATYPE = "float"
NONZERO = False

def build(ctx):
    r = ctx.rng
    asset = ctx.asset_ids(1)[0]
    col, unit = ctx.metric()

    # sampling parameters (different train/held ranges)
    step = ctx.choice([3600, 7200, 14400], [5400, 10800, 21600])          # seconds
    jitter = ctx.runif((0.1, 0.5), (0.2, 0.6))                            # irregularity
    n_points = ctx.rint((80, 200), (120, 300))                            # base readings
    slope_mag = ctx.runif((0.5, 5.0), (2.0, 10.0))                        # units/day
    sign = ctx.choice([-1, 1], [-1, 1])
    slope_per_day = sign * slope_mag
    # intercept: use rng directly (already have enough ctx.* calls)
    lo, hi = ctx.level(unit)
    intercept = float(r.uniform(lo, hi))
    noise_frac = ctx.runif((0.005, 0.02), (0.01, 0.04))

    # generate irregular timestamps for one asset
    base = noise.make_stream(r, [asset], n_points, step, ctx.t0(), (0, 0), jitter=jitter, noise=0.0)
    t = base['t'].to_numpy()
    order = np.argsort(t, kind='stable')
    t = t[order]

    # linear trend + noise
    t0 = t[0]
    days = (t - t0) / 86400.0
    v = intercept + slope_per_day * days + r.normal(0, noise_frac * abs(intercept), len(t))
    df = pd.DataFrame({'t': t, 'asset': asset, 'v': np.round(v, 3)})

    # choose inclusive window inside the generated span
    total_span = t[-1] - t[0]
    margin_low = ctx.rint((int(0.05 * total_span), int(0.2 * total_span)),
                          (int(0.1 * total_span), int(0.25 * total_span)))
    margin_high = ctx.rint((int(0.05 * total_span), int(0.2 * total_span)),
                           (int(0.1 * total_span), int(0.25 * total_span)))
    window_start = t[0] + margin_low
    window_end = t[-1] - margin_high
    if window_end - window_start < 21 * 86400:
        return None

    # inject sentinels (-999.0 and -1.0)
    n_sent = ctx.rint((2, 10), (5, 15))
    sent_indices = r.choice(len(df), size=n_sent, replace=False)
    sent_vals = r.choice([-999.0, -1.0], size=n_sent)
    df.loc[sent_indices, 'v'] = sent_vals

    # inject duplicate timestamps (same t, different v)
    n_dup = ctx.rint((2, 8), (5, 12))
    dup_rows = []
    for _ in range(n_dup):
        idx = int(r.integers(len(df)))
        orig = df.iloc[idx]
        new_v = orig['v'] + r.normal(0, noise_frac * abs(intercept)) + 0.5
        dup_rows.append({'t': orig['t'], 'asset': orig['asset'], 'v': np.round(new_v, 3)})
    if dup_rows:
        df = pd.concat([df, pd.DataFrame(dup_rows)], ignore_index=True)

    # sort by t stable so duplicate timestamps are adjacent and file order is deterministic
    df = df.sort_values('t', kind='stable').reset_index(drop=True)

    # quick validity check: enough points after filtering, dropping sentinels, collapsing duplicates
    tmp = df[(df['t'] >= window_start) & (df['t'] <= window_end)]
    tmp = tmp[~tmp['v'].isin([-999.0, -1.0])]
    tmp = tmp.drop_duplicates(subset=['t'], keep='last')
    if len(tmp) < 10:
        return None

    # ensure the resulting slope is not too close to zero (non‑trivial answer)
    if len(tmp) >= 2:
        x = (tmp['t'].to_numpy() - tmp['t'].min()) / 86400.0
        y = tmp['v'].to_numpy(dtype=float)
        slope_check = np.polyfit(x, y, 1)[0]
        if abs(slope_check) < 0.1 * slope_mag:
            return None

    names = ctx.emit('readings', frame(ctx, df, col))
    p = ctx.base_params(names, col, asset_id=asset,
                        window_start=int(window_start), window_end=int(window_end),
                        sentinels=[-999.0, -1.0])

    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. "
        f"Consider only readings for asset `{asset}` with timestamps in the inclusive window "
        f"[{iso(window_start)}, {iso(window_end)}]. Drop rows where `{col}` is -999.0 or -1.0. "
        f"Collapse duplicate timestamps by keeping the last value in file order. "
        f"Convert each remaining timestamp to fractional days since the earliest remaining timestamp. "
        f"Compute the ordinary least‑squares slope of `{col}` against fractional days. "
        f"What is that slope?" + unit_clause(unit + "/day")
    )
    return ctx.task(ID, prompt, p, ATYPE, unit + "/day")


def reference(tb, p):
    df = readings(tb, p)
    df = df[df[p['asset']] == p['asset_id']]
    start = pd.Timestamp(p['window_start'], unit='s', tz='UTC')
    end = pd.Timestamp(p['window_end'], unit='s', tz='UTC')
    df = df[(df['_ts'] >= start) & (df['_ts'] <= end)]
    df = df[~df[p['val']].isin(p['sentinels'])]
    df = df.sort_values('_ts', kind='stable')
    df = df.drop_duplicates(subset=['_ts'], keep='last')
    if len(df) < 2:
        return 0.0
    t = df['_ts'].astype('int64') // 10**9
    x = (t - t.min()) / 86400.0
    y = df[p['val']].to_numpy(dtype=float)
    slope = np.polyfit(x, y, 1)[0]
    return float(slope)


def alt(files, p):
    import csv
    import io
    import datetime

    rows = []
    for fname in p['rfiles']:
        with io.StringIO(files[fname]) as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row[p['asset']] != p['asset_id']:
                    continue
                ts_str = row[p['ts']]
                if p['ts_fmt'] == 'epoch':
                    t = int(ts_str)
                else:
                    s = ts_str.replace('Z', '+00:00')
                    if ' ' in s and 'T' not in s:
                        s = s.replace(' ', 'T', 1)
                    dt = datetime.datetime.fromisoformat(s)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=datetime.timezone.utc)
                    t = int(dt.timestamp())
                if t < p['window_start'] or t > p['window_end']:
                    continue
                val = float(row[p['val']])
                if val in p['sentinels']:
                    continue
                rows.append((t, val))

    if len(rows) < 2:
        return 0.0

    # collapse duplicates: keep last in file order (rows are already in file order)
    last = {}
    for t, v in rows:
        last[t] = v

    items = sorted(last.items())
    t0 = items[0][0]
    xs = [(t - t0) / 86400.0 for t, v in items]
    ys = [v for t, v in items]

    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var = sum((x - mean_x) ** 2 for x in xs)
    slope = cov / var if var != 0 else 0.0
    return slope
