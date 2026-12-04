from __future__ import annotations
import numpy as np
import pandas as pd
from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "fleet.region_with_highest_median_asset_timeweighted_mean"; FAMILY = "fleet"; TIER = "medium"; ATYPE = "str"; NONZERO = False

def build(ctx):
    r = ctx.rng
    k = ctx.rint((10, 20), (15, 25))
    assets = ctx.asset_ids(k)
    col, unit = ctx.metric()
    step = int(ctx.choice([10, 20, 30], [15, 25, 40]))
    n_per = max(150, ctx.n_rows() // k)
    base = float(r.uniform(*ctx.level(unit)))
    regions = ctx.schema.regions
    region_names = list(r.choice(regions, size=k, replace=True))
    region_assets = {reg: [] for reg in regions}
    for asset, reg in zip(assets, region_names):
        region_assets[reg].append(asset)

    frames = []
    for reg, reg_assets in region_assets.items():
        if not reg_assets:
            continue
        reg_base = base * (1 + r.uniform(-0.1, 0.1))
        reg_drift = r.uniform(-0.01, 0.01)
        for a in reg_assets:
            g = noise.make_stream(r, [a], n_per, step, ctx.t0(), (reg_base, reg_base), jitter=0.1, noise=0.02)
            g["v"] = np.round(g["v"] + reg_drift * np.arange(n_per), 3)
            frames.append(g)

    df = pd.concat(frames, ignore_index=True)
    df = noise.inject_duplicates(r, df, 0.05, "v", 0.5)
    df = noise.sentinels(r, df, "v", 0.02, -999)
    df = noise.blanks(r, df, "v", 0.02)
    df = noise.drop_gaps(r, df, int(r.integers(1, 3)), 1, 2)

    assets_df = pd.DataFrame({ctx.asset_col(): assets, ctx.schema.region_col: region_names})

    names = ctx.emit("readings", frame(ctx, df, col))
    assets_names = ctx.emit("assets", assets_df, distract=False)

    p = ctx.base_params(names, col, assets_file=assets_names[0], region_col=ctx.schema.region_col, sentinel=-999)

    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')} and {ctx.describe(assets_names, 'asset to region mapping')}. "
        f"All timestamps are UTC ISO-8601; parse them as timezone-aware UTC. When an asset has duplicate {ctx.ts_col()} values, "
        f"keep only the last occurrence in file order before any filtering. Exclude rows where {col} == -999 or {col} is NaN "
        f"before computing the time-weighted mean. Time-weighted mean per asset = sum over consecutive kept points of "
        f"({col}_i + {col}_{{i+1}})/2 * (t_{{i+1}} - t_i in seconds) divided by total seconds spanned; assets with fewer "
        f"than 2 kept points are excluded from the per-asset table. Join per-asset means to {assets_names[0]} on {ctx.asset_col()} "
        f"(inner join; assets with no valid readings are dropped). Compute the median of per-asset time-weighted means for each "
        f"{ctx.schema.region_col} (standard median, even count averages the two middle values). Return the {ctx.schema.region_col} name "
        f"with the maximum region median; if two or more {ctx.schema.region_col}s tie for the maximum, return the lexicographically "
        f"smallest {ctx.schema.region_col} name. Return the {ctx.schema.region_col} name as a plain string with no extra whitespace."
    )

    return ctx.task(ID, prompt, p, ATYPE, None)

def reference(tb, p):
    df = readings(tb, p)
    assets_df = tb[p["assets_file"]]

    df = df.sort_values([p["asset"], "_ts"], kind="stable")
    df = df.groupby([p["asset"], "_ts"], as_index=False).last()

    df = df[df[p["val"]] != p["sentinel"]]
    df = df.dropna(subset=[p["val"]])

    df["_ts"] = df["_ts"].astype("int64") // 10**9

    def time_weighted_mean(group):
        if len(group) < 2:
            return np.nan
        v = group[p["val"]].values
        t = group["_ts"].values
        total_seconds = t[-1] - t[0]
        if total_seconds == 0:
            return np.nan
        weighted_sum = np.sum((v[:-1] + v[1:]) / 2 * (t[1:] - t[:-1]))
        return weighted_sum / total_seconds

    asset_means = df.groupby(p["asset"]).apply(time_weighted_mean).reset_index()
    asset_means.columns = [p["asset"], "time_weighted_mean"]

    merged = pd.merge(assets_df, asset_means, on=p["asset"])
    merged = merged.dropna(subset=["time_weighted_mean"])

    region_medians = merged.groupby(p["region_col"])["time_weighted_mean"].median().reset_index()
    max_median = region_medians["time_weighted_mean"].max()
    result_regions = region_medians[region_medians["time_weighted_mean"] == max_median][p["region_col"]].tolist()
    result_regions.sort()

    return result_regions[0]

def alt(files, p):
    import csv
    import io
    import math
    from datetime import datetime, timezone
    from collections import defaultdict

    def parse_ts(s, fmt):
        if fmt == "epoch":
            return int(s)
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return int(d.timestamp())

    def num(x):
        return float("nan") if x == "" else float(x)

    ts_col = p["ts"]
    asset_col = p["asset"]
    val_col = p["val"]
    fmt = p["ts_fmt"]

    readings_data = []
    for f in p["rfiles"]:
        for row in csv.DictReader(io.StringIO(files[f])):
            readings_data.append({
                "t": parse_ts(row[ts_col], fmt),
                "a": row[asset_col],
                "v": num(row[val_col]),
            })

    assets_data = []
    for row in csv.DictReader(io.StringIO(files[p["assets_file"]])):
        assets_data.append({
            "a": row[asset_col],
            "r": row[p["region_col"]],
        })

    # keep only the last occurrence in file order for each (asset, timestamp)
    last = {}
    for row in readings_data:
        last[(row["a"], row["t"])] = row
    deduplicated = list(last.values())

    filtered = [row for row in deduplicated if row["v"] != p["sentinel"] and not math.isnan(row["v"])]

    asset_groups = defaultdict(list)
    for row in filtered:
        asset_groups[row["a"]].append((row["t"], row["v"]))

    asset_means = {}
    for a, points in asset_groups.items():
        if len(points) < 2:
            continue
        points.sort()
        total_seconds = points[-1][0] - points[0][0]
        if total_seconds == 0:
            continue
        weighted_sum = 0.0
        for i in range(len(points) - 1):
            weighted_sum += (points[i][1] + points[i + 1][1]) / 2 * (points[i + 1][0] - points[i][0])
        asset_means[a] = weighted_sum / total_seconds

    merged = []
    for a in assets_data:
        if a["a"] in asset_means:
            merged.append((a["r"], asset_means[a["a"]]))

    region_groups = defaultdict(list)
    for r, v in merged:
        region_groups[r].append(v)

    region_medians = {}
    for r, values in region_groups.items():
        values.sort()
        n = len(values)
        if n % 2 == 1:
            region_medians[r] = values[n // 2]
        else:
            region_medians[r] = (values[n // 2 - 1] + values[n // 2]) / 2

    max_median = max(region_medians.values())
    result_regions = [r for r, v in region_medians.items() if v == max_median]
    result_regions.sort()

    return result_regions[0]
