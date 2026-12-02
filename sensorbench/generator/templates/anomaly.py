from __future__ import annotations

import numpy as np
import pandas as pd

from .. import noise
from ..schemas import Template
from ._util import frame


def threshold_count_sentinel(ctx):
    r = ctx.rng
    k = int(r.integers(2, 5))
    assets = ctx.asset_ids(k)
    col, unit = ctx.metric()
    level = ctx.level(unit)
    sentinel = int(ctx.choice([-999], [-999, -9999]))
    n_per = max(100, ctx.n_rows() // k)
    df = noise.make_stream(r, assets, n_per, int(r.choice([30, 60, 120])), ctx.t0(), level, jitter=0.2)
    df = noise.spikes(r, df, "v", 0.03, 0.4 * sum(level) / 2)
    df = noise.sentinels(r, df, "v", float(r.uniform(0.02, 0.08)), sentinel)
    df = noise.blanks(r, df, "v", 0.02)
    asset = assets[int(r.integers(k))]
    v = df[(df["asset"] == asset) & (df["v"] != sentinel)]["v"].dropna()
    if len(v) < 20:
        return None
    lo = round(float(v.quantile(r.uniform(0.03, 0.12))), 1)
    hi = round(float(v.quantile(r.uniform(0.88, 0.97))), 1)
    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, asset_id=asset, sentinel=sentinel, lo=lo, hi=hi)
    prompt = (f"You are given {ctx.describe(names, 'sensor readings')}. In `{col}`, the value {sentinel} is a sentinel "
              f"meaning 'no reading' and blank cells are also missing; treat both as missing. For asset `{asset}`, "
              f"how many rows have a non-missing `{col}` strictly below {lo} or strictly above {hi}?")
    return ctx.task("anomaly.threshold_count_sentinel", prompt, p, "int", None)


def episode_count(ctx):
    r = ctx.rng
    k = int(r.integers(1, 4))
    assets = ctx.asset_ids(k)
    col, unit = ctx.metric()
    step = int(ctx.choice([10, 20, 30], [15, 25, 40]))
    n_per = max(150, ctx.n_rows() // k)
    base = float(r.uniform(*ctx.level(unit)))
    thresh = round(base * 1.12, 2)
    min_dur = step * ctx.rint((3, 8), (5, 12))
    gap = int(step * 1.5)
    frames = []
    for a in assets:
        g = noise.make_stream(r, [a], n_per, step, ctx.t0(), (base, base), noise=0.015)
        v = np.round(base + r.normal(0, 0.02 * base, n_per), 3)
        i = int(r.integers(2, 12))
        while i < n_per - 2:
            ln = int(r.integers(1, 2 * min_dur // step + 3))
            v[i:i + ln] = np.round(base * 1.25 + r.normal(0, 0.02 * base, len(v[i:i + ln])), 3)
            i += ln + int(r.integers(2, 25))
        g["v"] = v
        frames.append(g)
    df = pd.concat(frames, ignore_index=True)
    df = noise.drop_gaps(r, df, int(r.integers(3, 10)), 1, 1)
    df = noise.sentinels(r, df, "v", 0.02, -999)
    asset = assets[int(r.integers(k))]
    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, asset_id=asset, sentinel=-999, thresh=thresh, min_dur_s=min_dur, gap_s=gap)
    prompt = (f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. Rows with "
              f"`{col}` equal to -999 are invalid: drop them before anything else. For asset `{asset}`, sort the "
              f"remaining readings by timestamp. An anomaly episode is a maximal run of consecutive readings (in that "
              f"order) that all have `{col}` strictly greater than {thresh}, where the time between two consecutive "
              f"readings in the run is at most {gap} seconds (a longer time gap, or a reading at or below {thresh}, "
              f"ends the episode). The duration of an episode is last timestamp minus first timestamp. How many "
              f"episodes last at least {min_dur} seconds?")
    return ctx.task("anomaly.episode_count", prompt, p, "int", None)


def robust_z_assets(ctx):
    r = ctx.rng
    k = int(r.integers(4, 9))
    assets = ctx.asset_ids(k)
    col, unit = ctx.metric()
    level = ctx.level(unit)
    n_per = int(r.integers(60, 300)) if not ctx.held else int(r.integers(80, 400))
    frames = []
    for a in assets:
        g = noise.make_stream(r, [a], n_per, 60, ctx.t0(), level, jitter=0.2, noise=0.03)
        frac = float(r.choice([0.0, 0.0, 0.005, 0.02, 0.05]))
        g = noise.spikes(r, g, "v", frac, 0.6 * sum(level) / 2) if frac else g
        frames.append(g)
    df = pd.concat(frames, ignore_index=True)
    df = noise.sentinels(r, df, "v", 0.03, -999)
    z = ctx.choice([3.0, 3.5, 4.0], [2.5, 4.5, 5.0])
    min_rows = ctx.rint((1, 3), (2, 4))
    if r.random() < 0.5:
        df = noise.shuffle_rows(r, df)
    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, sentinel=-999, z=z, min_rows=min_rows)
    prompt = (f"You are given {ctx.describe(names, 'sensor readings')}. In `{col}`, the value -999 is a sentinel "
              f"meaning 'no reading'; exclude those rows. For each asset separately, compute the median of `{col}` and "
              f"the MAD = median(|x - median|), and the robust z-score z = 0.6745 * (x - median) / MAD. Return the "
              f"asset ids that have at least {min_rows} rows with |z| strictly greater than {z}, as a list of strings.")
    task = ctx.task("anomaly.robust_z_assets", prompt, p, "list[str]", None)
    return task if 0 < len(task.value) < k else None


TEMPLATES = [
    Template("anomaly.threshold_count_sentinel", "anomaly", "easy", "int", threshold_count_sentinel, nonzero=True),
    Template("anomaly.episode_count", "anomaly", "medium", "int", episode_count, nonzero=True),
    Template("anomaly.robust_z_assets", "anomaly", "hard", "list[str]", robust_z_assets),
]
