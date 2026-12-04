from __future__ import annotations
import csv
import io
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "quality.out_of_order_transitions"; FAMILY = "quality"; TIER = "easy"; ATYPE = "int"; NONZERO = False


def build(ctx):
    r = ctx.rng
    k = int(r.integers(1, 4))
    assets = ctx.asset_ids(k)
    col, unit = ctx.metric()
    step = int(ctx.choice([60, 300], [120, 600]))
    n_per = max(150, ctx.n_rows() // k)
    base = float(r.uniform(*ctx.level(unit)))
    swap_prob = float(ctx.choice([0.01, 0.02, 0.03], [0.04, 0.05, 0.06]))
    frames = []
    for a in assets:
        g = noise.make_stream(r, [a], n_per, step, ctx.t0(), (base, base), noise=0.015)
        frames.append(g)
    df = pd.concat(frames, ignore_index=True)
    df = noise.drop_gaps(r, df, int(r.integers(3, 10)), 1, 1)
    df = noise.blanks(r, df, "v", 0.02)
    asset = assets[int(r.integers(k))]
    df = df[df["asset"] == asset]
    df = df.sort_values("t", kind="stable")
    df = _swap_adjacent_rows(r, df, swap_prob)
    names = ctx.emit("readings", frame(ctx, df, col))
    p = ctx.base_params(names, col, asset_id=asset)
    prompt = (f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. "
              f"Compare each row's timestamp to the immediately preceding row in file order. "
              f"Count only strictly negative differences (diff < 0); equal timestamps are not out-of-order. "
              f"Rows with missing or unparseable timestamps are excluded from the count. "
              f"Return 0 if there are no out-of-order transitions. "
              f"How many out-of-order timestamp transitions are there in the file?")
    return ctx.task(ID, prompt, p, ATYPE, None)


def _swap_adjacent_rows(rng, df, swap_prob):
    n = len(df)
    for i in range(n - 1):
        if rng.random() < swap_prob:
            a = df.iloc[i].copy()
            b = df.iloc[i + 1].copy()
            df.iloc[i] = b
            df.iloc[i + 1] = a
    return df


def reference(tb, p):
    df = readings(tb, p)
    df = df[df[p["asset"]] == p["asset_id"]]
    diff = df["_ts"].diff()
    return int((diff < pd.Timedelta(0)).sum())


def _secs(s: str, fmt: str) -> int | None:
    try:
        if fmt == "epoch":
            return int(s)
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return int(d.timestamp())
    except (ValueError, TypeError, AttributeError):
        return None


def alt(files, p):
    rows = []
    for f in p["rfiles"]:
        for r in csv.DictReader(io.StringIO(files[f])):
            if r[p["asset"]] == p["asset_id"]:
                t = _secs(r[p["ts"]], p["ts_fmt"])
                if t is not None:
                    rows.append(t)
    count = 0
    for i in range(1, len(rows)):
        if rows[i] < rows[i - 1]:
            count += 1
    return count
