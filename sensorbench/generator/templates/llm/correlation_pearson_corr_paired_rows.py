from __future__ import annotations
import numpy as np
import pandas as pd
from sensorbench.generator import noise
from sensorbench.generator.oracle import readings   # concat of rfiles with parsed UTC column `_ts`
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "correlation.pearson_corr_paired_rows"; FAMILY = "correlation"; TIER = "easy"; ATYPE = "float"; NONZERO = False

def build(ctx):
    r = ctx.rng
    col_a, unit_a = ctx.metric()
    col_b, unit_b = ctx.metric(exclude=(col_a,))
    n_rows = ctx.n_rows((30, 150), (50, 200))
    step = ctx.choice([30, 60, 120], [45, 90, 180])
    corr = ctx.runif((0.20, 0.60), (0.65, 0.95))
    noise_std = ctx.runif((0.05, 0.15), (0.10, 0.25))
    missing_frac = ctx.runif((0.00, 0.15), (0.10, 0.30))

    mean_a, mean_b = r.uniform(10, 50, 2)
    std_a, std_b = r.uniform(5, 15, 2)

    z = r.normal(0, 1, n_rows)
    a = mean_a + std_a * z
    b = mean_b + std_b * (corr * z + np.sqrt(1 - corr**2) * r.normal(0, 1, n_rows))
    a = a + r.normal(0, noise_std, n_rows)
    b = b + r.normal(0, noise_std, n_rows)

    if np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return None

    t = ctx.t0() + np.arange(n_rows, dtype=np.int64) * int(step)
    asset = ctx.asset_ids(1)[0]

    mask_a = r.random(n_rows) < missing_frac
    mask_b = r.random(n_rows) < missing_frac
    a = np.round(a, 3)
    b = np.round(b, 3)
    a[mask_a] = np.nan
    b[mask_b] = np.nan

    raw = pd.DataFrame({"t": t, "asset": np.repeat(asset, n_rows), "a": a, "b": b})
    raw = noise.shuffle_rows(r, raw)

    out = pd.DataFrame({
        ctx.ts_col(): ctx.fmt_ts(raw["t"].to_numpy()),
        ctx.asset_col(): raw["asset"].to_numpy(),
        col_a: raw["a"].to_numpy(),
        col_b: raw["b"].to_numpy(),
    })

    names = ctx.emit("readings", out)
    p = ctx.base_params(names, col_a, col_b=col_b)

    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. "
        f"Rows may be in any order. Exclude any row where either `{col_a}` or `{col_b}` is blank/NaN before computing; "
        f"use only the remaining paired rows (inner-join semantics on the two columns). "
        f"Compute the standard Pearson correlation coefficient between `{col_a}` and `{col_b}` on those paired rows "
        f"(equivalent to pandas DataFrame.corr(method='pearson') on the two retained columns). "
        f"The dataset is guaranteed to contain at least 2 paired rows with nonzero variance in both columns."
    )

    return ctx.task(ID, prompt, p, ATYPE, None)

def reference(tb, p):
    df = readings(tb, p)
    df = df[[p["val"], p["col_b"]]].dropna()
    return float(df.corr().iloc[0, 1])

def alt(files, p):
    import csv
    import io
    import math
    import statistics

    rows = []
    for f in p["rfiles"]:
        for row in csv.DictReader(io.StringIO(files[f])):
            sa = row.get(p["val"], "")
            sb = row.get(p["col_b"], "")
            if sa == "" or sb == "":
                continue
            try:
                a = float(sa)
                b = float(sb)
            except ValueError:
                continue
            if math.isnan(a) or math.isnan(b):
                continue
            rows.append((a, b))

    if len(rows) < 2:
        raise ValueError("Not enough paired rows to compute correlation")

    a_vals = [x[0] for x in rows]
    b_vals = [x[1] for x in rows]
    a_mean = statistics.mean(a_vals)
    b_mean = statistics.mean(b_vals)

    cov = sum((a - a_mean) * (b - b_mean) for a, b in rows) / len(rows)
    var_a = sum((a - a_mean) ** 2 for a in a_vals) / len(a_vals)
    var_b = sum((b - b_mean) ** 2 for b in b_vals) / len(b_vals)
    return float(cov / math.sqrt(var_a * var_b))
