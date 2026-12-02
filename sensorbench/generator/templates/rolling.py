from __future__ import annotations

import numpy as np

from .. import noise
from ..schemas import Template
from ._util import frame, unit_clause


def _setup(ctx, step_choices, jitter, k_lo=2, k_hi=4, spike=False):
    r = ctx.rng
    k = int(r.integers(k_lo, k_hi + 1))
    assets = ctx.asset_ids(k)
    step = int(ctx.choice(*step_choices))
    col, unit = ctx.metric()
    n_per = max(80, ctx.n_rows() // k)
    df = noise.make_stream(r, assets, n_per, step, ctx.t0(), ctx.level(unit), jitter=jitter)
    if spike:
        lo, hi = ctx.level(unit)
        df = noise.spikes(r, df, "v", 0.01, 0.15 * (lo + hi) / 2)
    return r, assets, step, col, unit, df


def window_max_mean(ctx):
    r, assets, step, col, unit, df = _setup(ctx, ([60, 120], [90, 180]), 0.3)
    w = ctx.choice([5, 10, 20, 30], [7, 15, 25, 50])
    asset = assets[int(r.integers(len(assets)))]
    if r.random() < 0.6:
        df = noise.shuffle_rows(r, df)
    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, asset_id=asset, w=w)
    prompt = (f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. Rows may be in "
              f"any order. For asset `{asset}`, sort its readings by timestamp, then compute the {w}-row rolling mean "
              f"of `{col}` (windows of exactly {w} consecutive readings; incomplete windows at the start are not "
              f"counted). What is the maximum of that rolling mean?" + unit_clause(unit))
    return ctx.task("rolling.window_max_mean", prompt, p, "float", unit)


def timewindow_std(ctx):
    r, assets, step, col, unit, df = _setup(ctx, ([30, 60, 90], [45, 75, 120]), 0.8, spike=True)
    m = ctx.choice([5, 10, 15], [8, 12, 25])
    min_n = ctx.rint((3, 5), (5, 7))
    if m * 60 / step < 1.6 * min_n:
        return None
    asset = assets[int(r.integers(len(assets)))]
    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, asset_id=asset, m_min=m, min_n=min_n)
    prompt = (f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. For asset "
              f"`{asset}`, sorted by timestamp, take at every reading time t the trailing {m}-minute window of "
              f"readings with t - {m} minutes < ts <= t (the current reading is included). Compute the sample standard "
              f"deviation (ddof=1) of `{col}` in each window, only for windows containing at least {min_n} readings. "
              f"What is the largest such standard deviation?" + unit_clause(unit))
    return ctx.task("rolling.timewindow_std", prompt, p, "float", unit)


def crossover_timestamp(ctx):
    r, assets, step, col, unit, df = _setup(ctx, ([60, 120], [90, 150]), 0.5, k_lo=1, k_hi=3, spike=True)
    m = ctx.choice([5, 10], [8, 12])
    big = ctx.choice([20, 30, 45], [40, 60, 90])
    min_n = ctx.rint((3, 4), (4, 6))
    if m * 60 / step < 1.6 * min_n:
        return None
    asset = assets[int(r.integers(len(assets)))]
    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, asset_id=asset, m_min=m, l_min=big, min_n=min_n)
    prompt = (f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. For asset "
              f"`{asset}`, sorted by timestamp, compute at every reading time t two trailing time-window means of "
              f"`{col}`: over readings with t - {m} min < ts <= t and over readings with t - {big} min < ts <= t. "
              f"A mean is only defined if its window has at least {min_n} readings. At which UTC timestamp is the "
              f"{m}-minute mean above the {big}-minute mean by the largest positive margin (both defined; earliest "
              f"timestamp on a tie)? Answer as an ISO-8601 UTC timestamp like 2025-03-04T17:05:09Z.")
    return ctx.task("rolling.crossover_timestamp", prompt, p, "timestamp", None)


TEMPLATES = [
    Template("rolling.window_max_mean", "rolling", "easy", "float", window_max_mean),
    Template("rolling.timewindow_std", "rolling", "medium", "float", timewindow_std),
    Template("rolling.crossover_timestamp", "rolling", "hard", "timestamp", crossover_timestamp),
]
