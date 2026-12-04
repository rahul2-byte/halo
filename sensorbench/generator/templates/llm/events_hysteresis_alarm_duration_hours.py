from __future__ import annotations
import numpy as np
import pandas as pd
from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "events.hysteresis_alarm_duration_hours"; FAMILY = "events"; TIER = "medium"; ATYPE = "float"; NONZERO = False

def build(ctx):
    r = ctx.rng
    k = int(r.integers(3, 9))
    assets = ctx.asset_ids(k)
    col, unit = ctx.metric()
    step = int(ctx.choice([30, 60], [45, 90]))
    n_per = max(100, ctx.n_rows() // k)
    base = float(r.uniform(*ctx.level(unit)))
    enter_thresh = round(base * 1.15, 2)
    exit_thresh = round(base * 1.05, 2)
    jitter = ctx.runif((0.1, 0.3), (0.2, 0.4))
    noise_std = ctx.runif((0.01, 0.03), (0.02, 0.05))
    nan_prob = ctx.runif((0.01, 0.05), (0.03, 0.1))
    total_duration = int(ctx.choice([24, 48, 72], [36, 60, 84])) * 3600
    frames = []
    for a in assets:
        g = noise.make_stream(r, [a], n_per, step, ctx.t0(), (base, base), jitter=jitter, noise=noise_std)
        v = np.round(base + r.normal(0, noise_std * base, n_per), 3)
        i = int(r.integers(2, 12))
        while i < n_per - 2:
            ln = int(r.integers(1, 2 * total_duration // step + 3))
            v[i:i + ln] = np.round(base * 1.2 + r.normal(0, noise_std * base, len(v[i:i + ln])), 3)
            i += ln + int(r.integers(2, 25))
        g["v"] = v
        frames.append(g)
    df = pd.concat(frames, ignore_index=True)
    df = noise.drop_gaps(r, df, int(r.integers(3, 10)), 1, 1)
    df = noise.blanks(r, df, "v", nan_prob)
    asset = assets[int(r.integers(k))]
    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, asset_id=asset, enter_threshold=enter_thresh, exit_threshold=exit_thresh)
    prompt = (f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. Rows with "
              f"`{col}` equal to NaN are invalid: drop them before anything else. For asset `{asset}`, sort the "
              f"remaining readings by timestamp. An alarm state is entered when `{col}` rises to or above {enter_thresh} "
              f"and is cleared only when it later falls to or below {exit_thresh}. The initial state is 'normal' (not in alarm). "
              f"Compute the total time spent in the alarm state, treating each reading as a step function that holds until the next valid timestamp. "
              f"Sum all durations where the state is alarm, convert seconds to hours, and round to 3 decimal places. If the asset never enters the alarm state, return 0.0. "
              f"The last valid reading has no later timestamp: if the asset is still in the alarm state at the last valid reading, "
              f"count the alarm duration up to that last valid reading's timestamp (and no further), and a final reading on its own "
              f"cannot start an alarm.")
    return ctx.task(ID, prompt, p, ATYPE, "hours")

def reference(tb, p):
    df = readings(tb, p)
    df = df[df[p["asset"]] == p["asset_id"]]
    df = df.sort_values("_ts", kind="stable")
    df = df.dropna(subset=[p["val"]])
    if len(df) == 0:
        return 0.0
    t = (df["_ts"].astype("int64") // 10**9).reset_index(drop=True)
    v = df[p["val"]].reset_index(drop=True)
    state = "normal"
    total_duration = 0.0
    for i in range(len(t) - 1):
        if state == "normal" and v[i] >= p["enter_threshold"]:
            state = "alarm"
            start_time = t[i]
        elif state == "alarm" and v[i] <= p["exit_threshold"]:
            state = "normal"
            total_duration += (t[i] - start_time)
    if state == "alarm":
        total_duration += (t.iloc[-1] - start_time)
    return round(float(total_duration) / 3600, 3)  # Python float: np.float64 rounds half-way cases differently

def alt(files, p):
    import csv
    import io
    from datetime import datetime, timezone

    def _secs(s: str, fmt: str) -> int:
        if fmt == "epoch":
            return int(s)
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return int(d.timestamp())

    def _num(x: str) -> float:
        return float("nan") if x == "" else float(x)

    def _rows(files, p, names=None, with_val=True):
        out = []
        for f in (names or p["rfiles"]):
            for r in csv.DictReader(io.StringIO(files[f])):
                out.append({"t": _secs(r[p["ts"]], p["ts_fmt"]), "a": r[p["asset"]],
                            "v": _num(r[p["val"]]) if with_val else None})
        return out

    pts = sorted(((r["t"], r["v"]) for r in _rows(files, p) if r["a"] == p["asset_id"]), key=lambda x: x[0])  # stable, like the reference
    pts = [x for x in pts if not np.isnan(x[1])]
    if not pts:
        return 0.0
    state = "normal"
    total_duration = 0.0
    for i in range(len(pts) - 1):
        t, v = pts[i]
        if state == "normal" and v >= p["enter_threshold"]:
            state = "alarm"
            start_time = t
        elif state == "alarm" and v <= p["exit_threshold"]:
            state = "normal"
            total_duration += (pts[i][0] - start_time)
    if state == "alarm":
        total_duration += (pts[-1][0] - start_time)
    return round(total_duration / 3600, 3)
