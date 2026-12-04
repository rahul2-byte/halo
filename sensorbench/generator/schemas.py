"""Dataset "worlds": schemas (column names, units, file names, formats) and the per-item context.

Train uses TRAIN_SCHEMA_IDS; eval/fresh use HELDOUT_SCHEMA_IDS (disjoint names, formats, tz pools).
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import oracle

TS_FORMATS = {
    "space": "%Y-%m-%d %H:%M:%S",
    "iso_z": "%Y-%m-%dT%H:%M:%SZ",
    "iso": "%Y-%m-%dT%H:%M:%S",
    "epoch": None,  # integer unix seconds (UTC)
}

# (low, high) typical base level per unit
UNIT_RANGE = {
    "C": (15, 80), "V": (200, 250), "kW": (20, 500), "kPa": (90, 400),
    "A": (2, 60), "%": (20, 90), "rpm": (900, 3000), "m3/h": (10, 300),
}


@dataclass(frozen=True)
class Schema:
    id: str
    ts: tuple
    asset: tuple
    asset_prefix: str
    metrics: tuple          # ((col, unit), ...)
    power: tuple            # ((col, unit), ...)  unit in {"kW","W"}
    region_col: str
    regions: tuple
    ts_fmt: str
    distractors: tuple      # names from DISTRACTORS
    files: dict = field(default_factory=dict)   # role -> filename
    gain: tuple = ("scale", "offset")
    maint: tuple = ("start_ts", "end_ts")


DISTRACTORS: dict[str, Callable[[np.random.Generator, int], Any]] = {
    "firmware": lambda r, n: r.choice(["v1.2", "v1.3", "v2.0"], n),
    "battery_pct": lambda r, n: np.round(r.uniform(20, 100, n), 1),
    "site_code": lambda r, n: r.choice(["N1", "N2", "S1", "W3"], n),
    "seq": lambda r, n: np.arange(n),
    "quality": lambda r, n: r.choice(["ok", "ok", "ok", "warn"], n),
    "rssi": lambda r, n: r.integers(-95, -40, n),
    "operator": lambda r, n: r.choice(["amy", "raj", "li", "omar"], n),
    "batch": lambda r, n: r.integers(1, 9, n),
}

SCHEMAS: dict[str, Schema] = {s.id: s for s in [
    Schema("fleet_v1", ("ts", "timestamp"), ("asset_id", "unit_id"), "TRK-",
           (("temp_c", "C"), ("voltage_v", "V"), ("load_kw", "kW"), ("pressure_kpa", "kPa")),
           (("power_kw", "kW"), ("power_w", "W")), "region", ("north", "south", "east", "west"),
           "space", ("firmware", "battery_pct", "seq"),
           {"readings": "readings.csv", "assets": "assets.csv", "maintenance": "maintenance.csv",
            "calibrations": "calibrations.csv", "events": "events.csv"}),
    Schema("fleet_v2", ("time_utc", "ts"), ("asset_id", "vehicle"), "V",
           (("coolant_temp_c", "C"), ("bus_voltage_v", "V"), ("draw_kw", "kW")),
           (("power_kw", "kW"), ("power_w", "W")), "depot", ("alpha", "bravo", "charlie"),
           "iso_z", ("site_code", "quality", "rssi"),
           {"readings": "telemetry.csv", "assets": "assets.csv", "maintenance": "maintenance.csv",
            "calibrations": "calibrations.csv", "events": "events.csv"}, ("gain", "bias"), ("from_ts", "to_ts")),
    Schema("meter_v1", ("reading_time", "ts"), ("meter_id", "asset_id"), "MTR",
           (("current_a", "A"), ("voltage_v", "V"), ("demand_kw", "kW")),
           (("power_kw", "kW"), ("power_w", "W")), "zone", ("z1", "z2", "z3", "z4"),
           "iso", ("batch", "operator", "seq"),
           {"readings": "meter_readings.csv", "assets": "meters.csv", "maintenance": "outages.csv",
            "calibrations": "calibrations.csv", "events": "alarms.csv"}, ("slope", "intercept"), ("outage_start", "outage_end")),
    Schema("hvac_v1", ("recorded_at", "ts"), ("asset_id", "device"), "AHU-",
           (("supply_temp_c", "C"), ("humidity_pct", "%"), ("fan_rpm", "rpm"), ("flow_m3h", "m3/h")),
           (("power_kw", "kW"), ("power_w", "W")), "building", ("A", "B", "C"),
           "space", ("firmware", "site_code", "quality"),
           {"readings": "hvac_log.csv", "assets": "devices.csv", "maintenance": "service_windows.csv",
            "calibrations": "cal_table.csv", "events": "events.csv"}, ("factor", "shift"), ("window_start", "window_end")),
    # ---- held out (eval / fresh only)
    Schema("grid_v3", ("epoch_s", "t"), ("node", "feeder_id"), "G",
           (("line_current_a", "A"), ("bus_voltage_v", "V"), ("transformer_temp_c", "C"), ("active_kw", "kW")),
           (("active_power_kw", "kW"), ("active_power_w", "W")), "district", ("riverside", "uptown", "harbor", "hills"),
           "epoch", ("rssi", "operator", "batch"),
           {"readings": "grid_samples.csv", "assets": "nodes.csv", "maintenance": "maint_windows.csv",
            "calibrations": "calib.csv", "events": "trip_events.csv"}, ("mult", "add"), ("begin", "finish")),
    Schema("plant_v4", ("sample_time", "ts"), ("sensor_id", "tag"), "PLC_",
           (("vibration_mm_s", "mm/s"), ("outlet_temp_c", "C"), ("pump_flow_m3h", "m3/h"), ("tank_level_pct", "%")),
           (("pump_kw", "kW"), ("pump_w", "W")), "line", ("L1", "L2", "L3", "L4", "L5"),
           "iso_z", ("quality", "seq", "site_code", "firmware"),
           {"readings": "plant_data.csv", "assets": "sensors.csv", "maintenance": "downtime.csv",
            "calibrations": "calibration_log.csv", "events": "incidents.csv"}, ("coef", "const"), ("down_from", "down_to")),
    Schema("cold_v5", ("logged", "ts"), ("probe", "asset_id"), "cold-",
           (("box_temp_c", "C"), ("door_open_pct", "%"), ("compressor_a", "A"), ("evap_pressure_kpa", "kPa")),
           (("compressor_kw", "kW"), ("compressor_w", "W")), "warehouse", ("w-east", "w-west", "w-dock"),
           "space", ("operator", "rssi", "battery_pct"),
           {"readings": "probe_log.csv", "assets": "probes.csv", "maintenance": "defrost_cycles.csv",
            "calibrations": "probe_cal.csv", "events": "door_events.csv"}, ("k", "b"), ("defrost_start", "defrost_end")),
]}
UNIT_RANGE.update({"mm/s": (1, 12)})

TRAIN_SCHEMA_IDS = ("fleet_v1", "fleet_v2", "meter_v1", "hvac_v1")
HELDOUT_SCHEMA_IDS = ("grid_v3", "plant_v4", "cold_v5")

SPLIT_SEED_BASE = {"train": 0, "eval": 1_000_000, "fresh": 2_000_000, "unseen": 3_000_000}


def is_held(split: str) -> bool:
    return split != "train"


@dataclass
class Task:
    template: str
    family: str
    tier: str
    schema_id: str
    seed: int
    files: dict            # filename -> csv text
    prompt: str
    value: Any
    type: str
    unit: str | None
    params: dict

    def answer(self) -> dict:
        v = self.value
        tol = 0
        if self.type == "float":
            v = round(float(v), 3)
            tol = max(1e-3, 1e-4 * abs(v))
        elif self.type == "int":
            v = int(v)
        elif self.type == "list[str]":
            v = sorted(str(x) for x in v)
        else:
            v = str(v)
        return {"value": v, "type": self.type, "unit": self.unit, "tol": tol}

    def row(self, split: str, task_id: str) -> dict:
        return {
            "id": task_id, "template": self.template, "family": self.family, "tier": self.tier,
            "schema_id": self.schema_id, "seed": self.seed,
            "files": {name: f"{split}/{task_id}/{name}" for name in self.files},
            "prompt": self.prompt, "answer": self.answer(), "context": {"task_id": task_id},
        }


class Ctx:
    """Per-item randomness + schema-aware helpers."""

    def __init__(self, rng: np.random.Generator, split: str, schema: Schema):
        self.rng, self.split, self.schema = rng, split, schema
        self.held = is_held(split)
        self.files: dict[str, str] = {}
        self.cols: dict[str, str] = {}
        self.col_lists: dict[str, list] = {}

    # ---- parameter draws (train vs held-out ranges)
    def choice(self, train, held):
        vals = held if self.held else train
        return vals[int(self.rng.integers(len(vals)))]

    def rint(self, train: tuple, held: tuple) -> int:
        lo, hi = held if self.held else train
        return int(self.rng.integers(lo, hi + 1))

    def runif(self, train: tuple, held: tuple) -> float:
        lo, hi = held if self.held else train
        return float(self.rng.uniform(lo, hi))

    def n_rows(self, train=(200, 2000), held=(400, 4000)) -> int:
        lo, hi = held if self.held else train
        n = int(self.rng.integers(lo, hi + 1))
        if self.held and self.rng.random() < 0.04:
            n = int(self.rng.integers(8000, 20001))
        return n

    # ---- naming
    def name(self, role: str, options) -> str:
        if role not in self.cols:
            self.cols[role] = options[int(self.rng.integers(len(options)))]
        return self.cols[role]

    def ts_col(self): return self.name("ts", self.schema.ts)
    def asset_col(self): return self.name("asset", self.schema.asset)

    def metric(self, exclude=()) -> tuple:
        opts = [m for m in self.schema.metrics if m[0] not in exclude]
        return opts[int(self.rng.integers(len(opts)))]

    def asset_ids(self, k: int) -> list:
        width = int(self.rng.integers(2, 4))
        nums = self.rng.choice(np.arange(1, 10 ** width), size=k, replace=False)
        return [f"{self.schema.asset_prefix}{int(x):0{width}d}" for x in sorted(nums)]

    def level(self, unit: str) -> tuple:
        lo, hi = UNIT_RANGE.get(unit, (10, 100))
        return lo, hi

    # ---- timestamps
    def t0(self) -> int:
        day = int(self.rng.integers(0, 600))
        return int(pd.Timestamp("2024-01-08", tz="UTC").timestamp()) + day * 86400

    def fmt_ts(self, secs, fmt: str | None = None):
        fmt = fmt or self.schema.ts_fmt
        secs = np.asarray(secs, dtype=np.int64)
        if fmt == "epoch":
            return secs
        return pd.to_datetime(secs, unit="s").strftime(TS_FORMATS[fmt]).to_numpy()

    def ts_desc(self, fmt: str | None = None) -> str:
        fmt = fmt or self.schema.ts_fmt
        if fmt == "epoch":
            return "integer Unix epoch seconds (UTC)"
        ex = pd.Timestamp("2025-03-04 17:05:09").strftime(TS_FORMATS[fmt])
        return f"UTC timestamps formatted like {ex}"

    # ---- emitting files
    def to_csv(self, df: pd.DataFrame, role: str | None = None, name: str | None = None,
               distract=True, shuffle_cols=True) -> str:
        df = df.copy()
        if distract:
            k = int(self.rng.integers(0, len(self.schema.distractors) + 1))
            for d in list(self.rng.permutation(list(self.schema.distractors))[:k]):
                df[str(d)] = DISTRACTORS[str(d)](self.rng, len(df))
        cols = list(df.columns)
        if shuffle_cols:
            cols = [cols[i] for i in self.rng.permutation(len(cols))]
        df = df[cols]
        buf = io.StringIO()
        df.to_csv(buf, index=False, lineterminator="\n")
        return buf.getvalue()

    def emit(self, role: str, df: pd.DataFrame, parts_ok=True, **kw) -> list:
        """Write df as 1-3 CSV files (same columns, split by row order). Returns file names in order."""
        fname = self.schema.files[role]
        k = 1
        if parts_ok and len(df) > 300:
            k = int(self.rng.choice([1, 1, 1, 2, 3]))
        text_cols = None
        if k == 1:
            self.files[fname] = self.to_csv(df, role, **kw)
            self.col_lists[fname] = list(pd.read_csv(io.StringIO(self.files[fname]), nrows=0).columns)
            return [fname]
        # build once (shared distractors / column order), then chunk rows
        full = self.to_csv(df, role, **kw)
        lines = full.split("\n")
        header, body = lines[0], [l for l in lines[1:] if l != ""]
        cuts = sorted(self.rng.choice(np.arange(1, len(body)), size=k - 1, replace=False))
        stem, ext = fname.rsplit(".", 1)
        names, prev = [], 0
        for i, c in enumerate(list(cuts) + [len(body)]):
            nm = f"{stem}_{i + 1}.{ext}"
            self.files[nm] = header + "\n" + "\n".join(body[prev:c]) + "\n"
            self.col_lists[nm] = header.split(",")
            names.append(nm)
            prev = c
        return names

    def describe(self, names: list, what: str) -> str:
        hdr = self.col_lists[names[0]]
        cols = ", ".join(hdr)
        ids = [f"{lab} column `{self.cols[k]}`" for k, lab in (("asset", "asset id"), ("ts", "time")) if self.cols.get(k) in hdr]
        if ids:
            what = f"{what}; " + ", ".join(ids)
        if len(names) == 1:
            return f"`{names[0]}` ({what}; columns: {cols})"
        fl = ", ".join(f"`{n}`" for n in names)
        return (f"{fl} ({what}, split across files in this order with identical columns: {cols}; "
                f"concatenate them in the listed order)")

    # ---- task assembly
    def base_params(self, rfiles: list, val: str, **extra) -> dict:
        p = {"rfiles": rfiles, "ts": self.ts_col(), "asset": self.asset_col(), "val": val,
             "ts_fmt": self.schema.ts_fmt}
        p.update(extra)
        return p

    def task(self, tid: str, prompt: str, p: dict, atype: str, unit: str | None) -> Task:
        family, tier = TEMPLATE_META[tid]
        value = oracle.solve(tid, self.files, p)
        if atype == "float|str":
            atype = "str" if isinstance(value, str) else "float"
        return Task(tid, family, tier, self.schema.id, -1, dict(self.files), prompt, value, atype, unit, p)


@dataclass(frozen=True)
class Template:
    id: str
    family: str
    tier: str
    atype: str
    build: Callable[[Ctx], Task | None]
    nonzero: bool = False


TEMPLATE_META = {
    "resample.bucket_mean": ("resample", "easy"),
    "resample.dedupe_ffill_count": ("resample", "medium"),
    "resample.trapezoid_energy": ("resample", "hard"),
    "rolling.window_max_mean": ("rolling", "easy"),
    "rolling.timewindow_std": ("rolling", "medium"),
    "rolling.crossover_timestamp": ("rolling", "hard"),
    "anomaly.threshold_count_sentinel": ("anomaly", "easy"),
    "anomaly.episode_count": ("anomaly", "medium"),
    "anomaly.robust_z_assets": ("anomaly", "hard"),
    "joins.region_median": ("joins", "easy"),
    "joins.outside_maintenance": ("joins", "medium"),
    "joins.calibration_asof": ("joins", "hard"),
    "timezones.local_date_count": ("timezones", "easy"),
    "timezones.dst_fallback_elapsed": ("timezones", "medium"),
    "timezones.mixed_offset_nearest_join": ("timezones", "hard"),
}
