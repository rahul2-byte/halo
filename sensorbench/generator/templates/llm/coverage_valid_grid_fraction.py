from __future__ import annotations
import numpy as np
import pandas as pd
from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "coverage.valid_grid_fraction"
FAMILY = "coverage"
TIER = "easy"
ATYPE = "float"
NONZERO = False

def build(ctx):
    r = ctx.rng
    # 1. Choose asset and metric
    asset = ctx.asset_ids(1)[0]
    col, unit = ctx.metric()  # unit not used in answer, but metric name is used

    # 2. Randomised parameters (at least 3 use ctx.choice/rint/runif)
    N_minutes = ctx.rint((5, 30), (10, 60))          # grid interval in minutes
    num_slots = ctx.rint((20, 100), (30, 200))       # number of grid slots
    missing_frac = ctx.runif((0.1, 0.5), (0.2, 0.7)) # fraction of slots with no reading
    sentinel_count = ctx.rint((0, 5), (0, 10))       # number of slots with sentinel final value
    duplicate_count = ctx.rint((0, 10), (0, 20))     # number of slots with duplicate readings
    off_grid_count = ctx.rint((0, 20), (0, 50))      # extra off-grid readings

    # 3. Window start and end (UTC epoch seconds)
    start = ctx.t0() + ctx.rint((0, 3600 * 24), (0, 3600 * 48))
    N_sec = N_minutes * 60
    end = start + (num_slots - 1) * N_sec

    # 4. Generate grid timestamps
    grid_ts = [start + i * N_sec for i in range(num_slots)]

    # 5. Decide which slots are covered (have at least one reading)
    covered_mask = r.random(num_slots) >= missing_frac
    covered_indices = np.where(covered_mask)[0]
    # Cap sentinel and duplicate counts to number of covered slots
    sentinel_count = min(sentinel_count, len(covered_indices))
    duplicate_count = min(duplicate_count, len(covered_indices))

    # Randomly choose which covered slots will have sentinel final value
    sentinel_slots = set(r.choice(covered_indices, size=sentinel_count, replace=False)) if sentinel_count > 0 else set()
    # Randomly choose which covered slots will have duplicates
    duplicate_slots = set(r.choice(covered_indices, size=duplicate_count, replace=False)) if duplicate_count > 0 else set()

    # 6. Generate rows (t, asset, v) in a controlled order
    rows = []
    lo, hi = ctx.level(unit)
    for idx, ts in enumerate(grid_ts):
        if not covered_mask[idx]:
            continue  # missing slot, no reading
        # Base reading (valid)
        base_val = round(r.uniform(lo, hi) + r.normal(0, 0.02 * (hi - lo)), 3)
        rows.append((ts, asset, base_val))
        # If this slot has duplicates, add extra rows
        if idx in duplicate_slots:
            n_extra = int(r.integers(1, 4))  # 1-3 extra duplicates
            for _ in range(n_extra):
                # Extra value: either valid or sentinel (if this slot is sentinel, last extra must be sentinel)
                if idx in sentinel_slots:
                    # For sentinel slots, we will set the last extra to sentinel; earlier extras can be valid
                    extra_val = round(r.uniform(lo, hi) + r.normal(0, 0.02 * (hi - lo)), 3)
                else:
                    extra_val = round(r.uniform(lo, hi) + r.normal(0, 0.02 * (hi - lo)), 3)
                rows.append((ts, asset, extra_val))
            # If sentinel slot, override the last row's value with sentinel
            if idx in sentinel_slots:
                rows[-1] = (ts, asset, float(r.choice([-999.0, -1.0])))
        else:
            # No duplicates, but if sentinel slot, set the single reading to sentinel
            if idx in sentinel_slots:
                rows[-1] = (ts, asset, float(r.choice([-999.0, -1.0])))

    # 7. Add off-grid readings (valid values, random timestamps not on grid)
    for _ in range(off_grid_count):
        # Choose a random timestamp within a wider window, but not exactly on grid
        t_off = start + int(r.integers(-N_sec, (num_slots + 1) * N_sec))
        # Ensure not on grid
        if (t_off - start) % N_sec == 0:
            t_off += int(r.choice([-1, 1]))  # shift by 1 second
        val = round(r.uniform(lo, hi) + r.normal(0, 0.02 * (hi - lo)), 3)
        rows.append((t_off, asset, val))

    # 8. Build DataFrame and emit
    df = pd.DataFrame(rows, columns=["t", "asset", "v"])
    # Use frame to get proper column names and formatted timestamps
    out_df = frame(ctx, df, col)
    names = ctx.emit("readings", out_df)

    # 9. Compute fraction for degeneracy check
    # We need to compute covered slots after duplicate collapse and sentinel removal
    # We'll do a quick simulation using pandas (or manual) to check fraction
    # For simplicity, we can compute from rows directly
    # Build dict: ts -> last value (since rows are in order, last overwrites)
    last_vals = {}
    for t, a, v in rows:
        if a == asset:
            last_vals[t] = v
    valid_ts = {t for t, v in last_vals.items() if v not in (-999.0, -1.0)}
    covered = len(valid_ts.intersection(grid_ts))
    total = len(grid_ts)
    fraction = covered / total
    if fraction < 0.05 or fraction > 0.95:
        return None  # degenerate, resample

    # 10. Build params
    p = ctx.base_params(names, col, asset_id=asset,
                        N=N_minutes, start=start, end=end,
                        sentinel_values=[-999.0, -1.0])
    # 11. Prompt
    prompt = (
        f"You are given {ctx.describe(names, 'sensor readings')}. Timestamps are {ctx.ts_desc()}. "
        f"Asset `{asset}` is expected to report every {N_minutes} minutes on a fixed UTC grid from "
        f"{iso(start)} to {iso(end)} inclusive. Grid slots are start, start+{N_minutes}min, "
        f"start+2*{N_minutes}min, ... up to and including end, all UTC. "
        f"Sentinel values (-999.0, -1.0) are not valid. "
        f"Duplicate timestamps collapse to one reading keeping the last. "
        f"A slot is covered iff the reading kept for its timestamp is valid (not a sentinel) and that timestamp is exactly a grid slot. "
        f"Compute the fraction of grid slots that are covered. "
        f"Return covered_slots / total_slots rounded to 6 decimal places."
    )
    return ctx.task(ID, prompt, p, ATYPE, None)


def reference(tb, p):
    df = readings(tb, p)
    df = df[df[p["asset"]] == p["asset_id"]].sort_values("_ts", kind="stable")
    # Collapse duplicates: keep last occurrence per timestamp
    df_dedup = df.drop_duplicates(subset="_ts", keep="last")
    # Remove sentinel values
    valid = df_dedup[~df_dedup[p["val"]].isin(p["sentinel_values"])]
    valid_ts = set(valid["_ts"].astype("int64") // 10**9)  # epoch seconds
    # Generate grid timestamps
    N_sec = p["N"] * 60
    num_slots = (p["end"] - p["start"]) // N_sec + 1
    grid_ts = set(p["start"] + i * N_sec for i in range(num_slots))
    covered = len(valid_ts & grid_ts)
    total = len(grid_ts)
    return round(covered / total, 6)


def alt(files, p):
    import csv
    import io
    from datetime import datetime, timezone

    def _secs(s, fmt):
        if fmt == "epoch":
            return int(s)
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return int(d.timestamp())

    # Read all rows, filter asset
    rows = []
    for fname in p["rfiles"]:
        reader = csv.DictReader(io.StringIO(files[fname]))
        for row in reader:
            if row[p["asset"]] == p["asset_id"]:
                t = _secs(row[p["ts"]], p["ts_fmt"])
                v = float(row[p["val"]])
                rows.append((t, v))
    # Sort by timestamp (stable)
    rows.sort(key=lambda x: x[0])
    # Collapse duplicates: keep last value per timestamp
    last_vals = {}
    for t, v in rows:
        last_vals[t] = v
    # Remove sentinel values
    valid_ts = {t for t, v in last_vals.items() if v not in p["sentinel_values"]}
    # Grid timestamps
    N_sec = p["N"] * 60
    num_slots = (p["end"] - p["start"]) // N_sec + 1
    grid_ts = set(p["start"] + i * N_sec for i in range(num_slots))
    covered = len(valid_ts & grid_ts)
    total = len(grid_ts)
    return round(covered / total, 6)
