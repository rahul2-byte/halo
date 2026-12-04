from __future__ import annotations

import csv
import io
import math

import numpy as np
import pandas as pd

from sensorbench.generator import noise
from sensorbench.generator.oracle import readings
from sensorbench.generator.templates._util import frame, iso, unit_clause

ID = "units.apparent_power_pf_argmin"
FAMILY = "units"
TIER = "hard"
ATYPE = "str"
unit = None
NONZERO = True


def _pick_metric(ctx, want_unit, fallback):
    for c, u in ctx.schema.metrics:
        if u == want_unit:
            return c
    return fallback


def build(ctx):
    r = ctx.rng
    k = ctx.rint((3, 6), (3, 6))
    rows_per = ctx.rint((150, 500), (200, 600))
    bad_frac = ctx.runif((0.005, 0.015), (0.010, 0.030))
    sigma = ctx.runif((0.005, 0.020), (0.010, 0.030))

    assets = ctx.asset_ids(k)

    phases = [1, 3] + [int(r.choice([1, 3])) for _ in range(k - 2)]
    r.shuffle(phases)

    regimes = ["base", "scaled", "mixed"] + [str(r.choice(["base", "scaled", "mixed"])) for _ in range(k - 3)]
    r.shuffle(regimes)

    while True:
        targets = sorted(float(x) for x in r.uniform(0.70, 0.98, k))
        if all(targets[i] - targets[i - 1] >= 0.01 for i in range(1, k)) and targets[-1] <= 0.98:
            break
    r.shuffle(targets)

    ts_col = ctx.ts_col()
    asset_col = ctx.asset_col()
    voltage_col = _pick_metric(ctx, "V", "voltage_v")
    current_col = _pick_metric(ctx, "A", "current_a")
    real_col = next((c for c, u in ctx.schema.power if u == "W"), "real_power_w")

    frames = []
    t0_base = ctx.t0()
    for idx, asset in enumerate(assets):
        n = rows_per
        t0 = t0_base + int(r.integers(0, 3600))
        dt = r.integers(60, 901, n)
        t = t0 + np.cumsum(dt)

        base_v = float(r.uniform(*ctx.level("V")))
        base_i = float(r.uniform(*ctx.level("A")))
        pf = targets[idx]
        ph = phases[idx]

        v = np.maximum(base_v * (1.0 + r.normal(0.0, sigma, n)), 0.01)
        i = np.maximum(base_i * (1.0 + r.normal(0.0, sigma, n)), 0.01)
        s = v * i * (math.sqrt(3.0) if ph == 3 else 1.0)
        w = np.maximum(pf * s * (1.0 + r.normal(0.0, sigma, n)), 0.01)

        regime = regimes[idx]
        if regime == "base":
            v_raw, v_unit = v, np.full(n, "V")
            i_raw, i_unit = i, np.full(n, "A")
            w_raw, w_unit = w, np.full(n, "W")
        elif regime == "scaled":
            v_raw, v_unit = v / 1000.0, np.full(n, "kV")
            i_raw, i_unit = i * 1000.0, np.full(n, "mA")
            w_raw, w_unit = w / 1000.0, np.full(n, "kW")
        else:
            mv = r.random(n) < 0.5
            mi = r.random(n) < 0.5
            mw = r.random(n) < 0.5
            v_raw = np.where(mv, v / 1000.0, v)
            v_unit = np.where(mv, "kV", "V")
            i_raw = np.where(mi, i * 1000.0, i)
            i_unit = np.where(mi, "mA", "A")
            w_raw = np.where(mw, w / 1000.0, w)
            w_unit = np.where(mw, "kW", "W")

        v_raw = np.round(v_raw, 6)
        i_raw = np.round(i_raw, 6)
        w_raw = np.round(w_raw, 6)

        bad = r.random(n) < bad_frac
        if bad.any():
            which = r.integers(0, 3, int(bad.sum()))
            sentinel = r.random(int(bad.sum())) < 0.5
            for j, b in enumerate(np.where(bad)[0]):
                val = -999.0 if sentinel[j] else -5.0
                if which[j] == 0:
                    v_raw[b] = val
                elif which[j] == 1:
                    i_raw[b] = val
                else:
                    w_raw[b] = val

        frames.append(pd.DataFrame({
            ts_col: ctx.fmt_ts(t),
            asset_col: asset,
            voltage_col: v_raw,
            "voltage_unit": v_unit,
            current_col: i_raw,
            "current_unit": i_unit,
            real_col: w_raw,
            "real_power_unit": w_unit,
            "phases": ph,
        }))

    df = pd.concat(frames, ignore_index=True)
    df = noise.shuffle_rows(r, df)
    names = ctx.emit("readings", df)

    p = ctx.base_params(names, real_col,
                        voltage_col=voltage_col, current_col=current_col, real_col=real_col,
                        voltage_unit_col="voltage_unit", current_unit_col="current_unit",
                        real_unit_col="real_power_unit", phases_col="phases")
    desc = ctx.describe(names, "sensor readings")
    prompt = (
        f"You are given {desc}. Timestamps are {ctx.ts_desc()} and are not used in the computation; they exist only to make the file realistic. "
        f"Columns are `{asset_col}` (asset id), `{ts_col}` (timestamp), `{voltage_col}` (voltage), `voltage_unit` (V or kV), "
        f"`{current_col}` (current), `current_unit` (A or mA), `{real_col}` (real power), `real_power_unit` (W or kW), and `phases` (1 or 3). "
        "Unit normalisation is exact and case-sensitive: voltage in V is voltage*1000 when voltage_unit == 'kV'; current in A is current/1000 when current_unit == 'mA'; "
        "real_power in W is real_power*1000 when real_power_unit == 'kW'. Any other unit label is treated as the base unit. "
        "Apparent power in VA is S = voltage_V * current_A when phases == 1, and S = sqrt(3) * voltage_V * current_A when phases == 3 (voltage is line-to-line). "
        "A row is invalid and excluded when any of voltage, current or real_power equals -999, or when voltage <= 0, current <= 0, or real_power <= 0 after normalisation. "
        "Per-row power factor is PF = real_power_W / S. Rows with PF <= 0 or PF > 1.0 are excluded as physically impossible readings. "
        "Per-asset mean PF is the unweighted arithmetic mean of that asset's valid per-row PF values (NOT the ratio of mean real_power to mean apparent power), rounded to 6 decimal places before comparison. "
        "Assets with zero valid rows are excluded from the ranking. "
        "Return the exact asset_id string with the smallest mean PF; ties are broken by lexicographically smallest asset_id using Python string comparison. The returned value is a string, not a number."
    )
    return ctx.task(ID, prompt, p, ATYPE, unit)


def reference(tb, p):
    df = readings(tb, p)
    v_raw = df[p["voltage_col"]].astype(float)
    i_raw = df[p["current_col"]].astype(float)
    w_raw = df[p["real_col"]].astype(float)

    v = np.where(df[p["voltage_unit_col"]] == "kV", v_raw * 1000.0, v_raw)
    i = np.where(df[p["current_unit_col"]] == "mA", i_raw / 1000.0, i_raw)
    w = np.where(df[p["real_unit_col"]] == "kW", w_raw * 1000.0, w_raw)

    invalid = (v_raw == -999) | (i_raw == -999) | (w_raw == -999) | (v <= 0) | (i <= 0) | (w <= 0)
    s = v * i * np.where(df[p["phases_col"]] == 3, math.sqrt(3.0), 1.0)
    pf = w / s
    valid = (~invalid) & (pf > 0) & (pf <= 1.0)

    d = pd.DataFrame({p["asset"]: df[p["asset"]], "pf": pf})
    d = d[valid]
    means = d.groupby(p["asset"])["pf"].mean().round(6)
    return str(means.sort_index().idxmin())


def alt(files, p):
    sums = {}
    counts = {}
    for fname in p["rfiles"]:
        for row in csv.DictReader(io.StringIO(files[fname])):
            v_raw = float(row[p["voltage_col"]])
            i_raw = float(row[p["current_col"]])
            w_raw = float(row[p["real_col"]])
            if v_raw == -999 or i_raw == -999 or w_raw == -999:
                continue
            v = v_raw * 1000.0 if row[p["voltage_unit_col"]] == "kV" else v_raw
            i = i_raw / 1000.0 if row[p["current_unit_col"]] == "mA" else i_raw
            w = w_raw * 1000.0 if row[p["real_unit_col"]] == "kW" else w_raw
            if v <= 0 or i <= 0 or w <= 0:
                continue
            ph = int(row[p["phases_col"]])
            s = v * i * (math.sqrt(3.0) if ph == 3 else 1.0)
            pf = w / s
            if pf <= 0 or pf > 1.0:
                continue
            a = row[p["asset"]]
            sums[a] = sums.get(a, 0.0) + pf
            counts[a] = counts.get(a, 0) + 1

    means = {a: round(sums[a] / counts[a], 6) for a in sums if counts[a] > 0}
    return min(means.items(), key=lambda kv: (kv[1], kv[0]))[0]
