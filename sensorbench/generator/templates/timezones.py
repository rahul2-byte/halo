from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .. import noise
from ..schemas import Template
from ._util import frame, unit_clause

DATE_TZ = (["America/New_York", "Europe/Berlin", "America/Los_Angeles", "Asia/Tokyo", "America/Chicago", "Europe/London"],
           ["Asia/Kolkata", "Australia/Sydney", "America/St_Johns", "Pacific/Auckland", "Asia/Kathmandu", "America/Halifax"])
DST_TZ = (["America/New_York", "America/Chicago", "Europe/London", "Europe/Berlin", "America/Los_Angeles"],
          ["Australia/Sydney", "Pacific/Auckland", "America/Denver", "America/Halifax", "Europe/Paris"])


@lru_cache(maxsize=None)
def fallback_instants(tz: str) -> tuple:
    """UTC epoch seconds (hour resolution) at which the UTC offset of `tz` drops, 2024-2025."""
    z = ZoneInfo(tz)
    t0 = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp())
    out, prev = [], None
    for h in range(0, 24 * 731):
        t = t0 + h * 3600
        off = datetime.fromtimestamp(t, z).utcoffset()
        if prev is not None and off < prev:
            out.append(t)
        prev = off
    return tuple(out)


def local_date_count(ctx):
    r = ctx.rng
    k = int(r.integers(1, 4))
    assets = ctx.asset_ids(k)
    tz = ctx.choice(*DATE_TZ)
    col, unit = ctx.metric()
    step = int(ctx.choice([300, 600, 900], [420, 720, 1200]))
    n_per = max(100, ctx.n_rows() // k)
    df = noise.make_stream(r, assets, n_per, step, ctx.t0(), ctx.level(unit), jitter=0.3)
    df = noise.drop_gaps(r, df, int(r.integers(0, 4)), 1, 8)
    local = pd.to_datetime(df["t"].to_numpy(), unit="s", utc=True).tz_convert(tz)
    ld = local.strftime("%Y-%m-%d")
    dates = pd.Series(ld).value_counts()
    dates = dates[dates.index.isin(pd.Series(ld).iloc[len(df) // 5: len(df) * 4 // 5])]
    if len(dates) < 2:
        return None
    date = str(dates.index[int(r.integers(len(dates)))])
    df = df.sort_values("t", kind="stable").reset_index(drop=True)
    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, tz=tz, date=date)
    prompt = (f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. Convert them "
              f"to the IANA time zone {tz} (respecting daylight saving time). How many readings (rows, all assets) "
              f"fall on the local calendar date {date}?")
    return ctx.task("timezones.local_date_count", prompt, p, "int", None)


def dst_fallback_elapsed(ctx):
    r = ctx.rng
    tz = ctx.choice(*DST_TZ)
    inst = fallback_instants(tz)
    if not inst:
        return None
    u = int(inst[int(r.integers(len(inst)))])
    k = int(r.integers(1, 4))
    assets = ctx.asset_ids(k)
    col, unit = ctx.metric()
    step = int(ctx.choice([60, 120, 300], [90, 180, 600]))
    frames = []
    for a in assets:
        start = u - int(r.integers(2, 30)) * 3600 - int(r.integers(0, 3600))
        if r.random() < 0.6:
            end = u + int(r.integers(-3500, 3500))
        else:
            end = u + int(r.integers(1, 7)) * 3600 + int(r.integers(0, 3600))
        t = np.arange(start, end + 1, step) + int(r.integers(0, step))
        t = np.unique(np.concatenate([t[t <= end], [end]]))
        g = noise.make_stream(r, [a], len(t), step, 0, ctx.level(unit))
        g["t"] = t
        frames.append(g)
    df = pd.concat(frames, ignore_index=True).sort_values("t", kind="stable").reset_index(drop=True)
    idx = pd.to_datetime(df["t"].to_numpy(), unit="s", utc=True).tz_convert(tz)
    dst_col = str(ctx.name("dst", ["is_dst", "dst_flag"]))
    out = pd.DataFrame({
        ctx.ts_col(): idx.strftime("%Y-%m-%d %H:%M:%S").to_numpy(),
        ctx.asset_col(): df["asset"].to_numpy(),
        col: df["v"].to_numpy(),
        dst_col: [bool(x.dst()) for x in idx],
    })
    asset = assets[int(r.integers(k))]
    if (df["asset"] == asset).sum() < 2:
        return None
    names = ctx.emit("readings", out)
    p = ctx.base_params(names, col, tz=tz, asset_id=asset, dst_col=dst_col, ts_fmt="space")
    prompt = (f"You are given {ctx.describe(names, 'sensor readings')}. The `{ctx.ts_col()}` values are local wall-clock "
              f"times in the IANA time zone {tz} with no UTC offset, and rows are in chronological order. The "
              f"`{dst_col}` column is True when daylight saving time was in effect for that reading (use it to resolve "
              f"the repeated hour when clocks go back). For asset `{asset}`, convert its timestamps to UTC and report "
              f"the exact elapsed time in minutes between its first and last reading." + unit_clause("minutes"))
    return ctx.task("timezones.dst_fallback_elapsed", prompt, p, "float", "minutes")


def mixed_offset_nearest_join(ctx):
    r = ctx.rng
    k = int(r.integers(2, 5))
    assets = ctx.asset_ids(k)
    col, unit = ctx.metric()
    tol = int(ctx.choice([20, 30, 45], [15, 25, 50]))
    n_per = max(100, ctx.n_rows((200, 2500), (400, 4000)) // k)
    df = noise.make_stream(r, assets, n_per, int(r.integers(90, 151)), ctx.t0(), ctx.level(unit), jitter=0.25)
    ev = []
    for a in assets:
        g = df[df["asset"] == a].reset_index(drop=True)
        for _ in range(int(r.integers(10, max(12, n_per // 4)))):
            i = int(r.integers(1, len(g) - 1))
            d = int(r.integers(-int(tol * 1.6), int(tol * 1.6) + 1))
            t = int(g["t"].iloc[i]) + d
            dist = np.abs(g["t"].to_numpy() - t)
            near = np.sort(dist)[:2]
            if near[0] == near[1]:
                t += 1
            ev.append((a, t))
    secs = np.array([e[1] for e in ev])
    edf = pd.DataFrame({
        "event_id": np.arange(len(ev)),
        ctx.asset_col(): [e[0] for e in ev],
        "event_ts": noise.mixed_offset_strings(r, secs),
        "kind": r.choice(["trip", "alarm", "restart"], len(ev)),
    })
    edf = noise.shuffle_rows(r, edf)
    names = ctx.emit("readings", frame(ctx, df, col))
    enames = ctx.emit("events", edf, parts_ok=False)
    p = ctx.base_params(names, col, efile=enames[0], e_ts="event_ts", tol_s=tol)
    prompt = (f"You are given {ctx.describe(names, 'sensor readings')} and {ctx.describe(enames, 'events')}. Reading "
              f"timestamps are {ctx.ts_desc()}. The `event_ts` values are ISO-8601 strings with differing UTC offsets "
              f"(Z, +05:30, -04:00, ...); convert them to UTC. Match each event to the nearest reading in time of the "
              f"same `{ctx.asset_col()}`, keeping the match only if it is at most {tol} seconds away (inclusive); "
              f"events with no such reading are dropped. What is the mean `{col}` of the matched readings, one per "
              f"matched event?" + unit_clause(unit))
    return ctx.task("timezones.mixed_offset_nearest_join", prompt, p, "float", unit)


TEMPLATES = [
    Template("timezones.local_date_count", "timezones", "easy", "int", local_date_count, nonzero=True),
    Template("timezones.dst_fallback_elapsed", "timezones", "medium", "float", dst_fallback_elapsed),
    Template("timezones.mixed_offset_nearest_join", "timezones", "hard", "float", mixed_offset_nearest_join),
]
