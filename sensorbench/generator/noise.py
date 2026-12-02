"""Noise injectors. Used only where the question states how to treat the noise."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_stream(rng, assets, n_per, step, t0, level, jitter=0.0, noise=0.02):
    """Rows (t secs int, asset, v) per asset; strictly increasing t per asset."""
    frames = []
    lo, hi = level
    for a in assets:
        if jitter:
            dt = np.maximum(1, np.round(step * (1 + jitter * rng.uniform(-1, 1, n_per)))).astype(np.int64)
        else:
            dt = np.full(n_per, int(step), dtype=np.int64)
        t = t0 + int(rng.integers(0, max(1, int(step)))) + np.cumsum(dt)
        b = rng.uniform(lo, hi)
        amp = rng.uniform(0.02, 0.1) * b
        per = rng.uniform(3600, 86400)
        v = (b + amp * np.sin(2 * np.pi * t / per + rng.uniform(0, 6.28))
             + rng.normal(0, noise * b, n_per) + np.cumsum(rng.normal(0, 0.002 * b, n_per)))
        frames.append(pd.DataFrame({"t": t, "asset": a, "v": np.round(v, 3)}))
    return pd.concat(frames, ignore_index=True)


def drop_gaps(rng, df, n_gaps, min_len, max_len):
    """Drop contiguous row stretches within each asset (df sorted by asset, t)."""
    keep = np.ones(len(df), dtype=bool)
    for _, idx in df.groupby("asset", sort=False).indices.items():
        for _ in range(n_gaps):
            if len(idx) <= max_len + 2:
                break
            ln = int(rng.integers(min_len, max_len + 1))
            s = int(rng.integers(1, len(idx) - ln))
            keep[idx[s:s + ln]] = False
    return df[keep].reset_index(drop=True)


def inject_duplicates(rng, df, frac, col="v", jitter=1.0):
    """Insert a duplicate row (same asset+t, different value) right after the original."""
    n = len(df)
    k = max(1, int(n * frac))
    pick = rng.choice(n, size=min(k, n), replace=False)
    dup = df.iloc[pick].copy()
    dup[col] = np.round(dup[col] + rng.normal(0, jitter, len(dup)) + 0.5, 3)
    a = df.copy()
    a["_k"] = np.arange(n, dtype=float)
    dup["_k"] = pick + 0.5
    out = pd.concat([a, dup]).sort_values("_k", kind="stable").drop(columns="_k")
    return out.reset_index(drop=True)


def sentinels(rng, df, col, frac, sentinel=-999):
    df = df.copy()
    m = rng.random(len(df)) < frac
    df[col] = df[col].astype(float)
    df.loc[m, col] = float(sentinel)
    return df


def blanks(rng, df, col, frac):
    df = df.copy()
    m = rng.random(len(df)) < frac
    df[col] = df[col].astype(float)
    df.loc[m, col] = np.nan
    return df


def spikes(rng, df, col, frac, scale):
    df = df.copy()
    m = rng.random(len(df)) < frac
    k = int(m.sum())
    df.loc[m, col] = np.round(df.loc[m, col] + scale * rng.choice([-1, 1], k) * rng.uniform(0.5, 1.5, k), 3)
    return df


def shuffle_rows(rng, df):
    return df.iloc[rng.permutation(len(df))].reset_index(drop=True)


def scale_unit(df, col, factor):
    df = df.copy()
    df[col] = np.round(df[col] * factor, 3)
    return df


def mixed_offset_strings(rng, secs, offsets=("Z", "+05:30", "-04:00", "+00:00", "+09:00", "-07:00")):
    """Format UTC epoch secs as ISO-8601 local strings with mixed numeric offsets."""
    out = []
    for s in secs:
        o = offsets[int(rng.integers(len(offsets)))]
        if o == "Z":
            off = 0
        else:
            sign = 1 if o[0] == "+" else -1
            off = sign * (int(o[1:3]) * 3600 + int(o[4:6]) * 60)
        t = pd.Timestamp(int(s) + off, unit="s")
        out.append(t.strftime("%Y-%m-%dT%H:%M:%S") + o)
    return np.array(out)
