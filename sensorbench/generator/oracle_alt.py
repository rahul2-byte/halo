"""Independent second implementations (csv module + plain Python / numpy), used only as test cross-checks."""
from __future__ import annotations

import csv
import io
from bisect import bisect_right
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np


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


def _iso(t: int) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def bucket_mean(files, p):
    start = _secs(p["start"], "iso_z")
    xs = [r["v"] for r in _rows(files, p) if r["a"] == p["asset_id"]
          and start <= r["t"] < start + p["n_min"] * 60 and r["v"] == r["v"]]
    return sum(xs) / len(xs) * p["mul"] + p["add"]


def dedupe_ffill_count(files, p):
    last = {}
    for r in _rows(files, p):
        if r["a"] == p["asset_id"]:
            last[r["t"]] = r["v"]
    width = p["n_min"] * 60
    have = {t // width for t in last}
    lo, hi = min(have), max(have)
    missing, run = 0, 0
    for b in range(lo, hi + 1):
        if b in have:
            run = 0
        else:
            run += 1
            if run > p["k"]:
                missing += 1
    return missing


def trapezoid_energy(files, p):
    d0 = _secs(p["date"] + "T00:00:00Z", "iso_z")
    pts = sorted((r["t"], r["v"]) for r in _rows(files, p) if r["a"] == p["asset_id"] and d0 <= r["t"] < d0 + 86400)
    t = np.array([x[0] for x in pts], float)
    v = np.array([x[1] for x in pts])
    dt = np.diff(t)
    e = 0.5 * (v[1:] + v[:-1]) * dt / 3600
    return float(e[dt <= p["gap_s"]].sum()) * p["pscale"]


def window_max_mean(files, p):
    v = np.array([x[1] for x in sorted((r["t"], r["v"]) for r in _rows(files, p) if r["a"] == p["asset_id"])])
    w = p["w"]
    c = np.concatenate([[0.0], np.cumsum(v)])
    return float(((c[w:] - c[:-w]) / w).max())


def timewindow_std(files, p):
    pts = sorted((r["t"], r["v"]) for r in _rows(files, p) if r["a"] == p["asset_id"])
    t = [x[0] for x in pts]
    v = np.array([x[1] for x in pts])
    best, j, width = -1.0, 0, p["m_min"] * 60
    for i in range(len(t)):
        while t[j] <= t[i] - width:
            j += 1
        if i - j + 1 >= p["min_n"]:
            best = max(best, float(np.std(v[j:i + 1], ddof=1)))
    return best


def threshold_count_sentinel(files, p):
    n = 0
    for r in _rows(files, p):
        if r["a"] == p["asset_id"] and r["v"] == r["v"] and r["v"] != p["sentinel"] and (r["v"] < p["lo"] or r["v"] > p["hi"]):
            n += 1
    return n


def episode_count(files, p):
    pts = sorted((r["t"], r["v"]) for r in _rows(files, p) if r["a"] == p["asset_id"])
    pts = [x for x in pts if x[1] != p["sentinel"]]
    n, cur = 0, None  # cur = [first_t, last_t]
    for t, v in pts:
        if v > p["thresh"]:
            if cur is not None and t - cur[1] <= p["gap_s"]:
                cur[1] = t
            else:
                if cur is not None and cur[1] - cur[0] >= p["min_dur_s"]:
                    n += 1
                cur = [t, t]
        else:
            if cur is not None and cur[1] - cur[0] >= p["min_dur_s"]:
                n += 1
            cur = None
    if cur is not None and cur[1] - cur[0] >= p["min_dur_s"]:
        n += 1
    return n


def robust_z_assets(files, p):
    by = {}
    for r in _rows(files, p):
        if r["v"] == r["v"] and r["v"] != p["sentinel"]:
            by.setdefault(r["a"], []).append(r["v"])
    out = []
    for a, xs in by.items():
        x = np.array(xs)
        med = np.median(x)
        mad = np.median(np.abs(x - med))
        if int((np.abs(0.6745 * (x - med) / mad) > p["z"]).sum()) >= p["min_rows"]:
            out.append(a)
    return sorted(out)


def outside_maintenance(files, p):
    wins = {}
    for r in csv.DictReader(io.StringIO(files[p["mfile"]])):
        wins.setdefault(r[p["asset"]], []).append((_secs(r[p["m_start"]], p["ts_fmt"]), _secs(r[p["m_end"]], p["ts_fmt"])))
    xs = [r["v"] for r in _rows(files, p)
          if not any(s <= r["t"] <= e for s, e in wins.get(r["a"], []))]
    return sum(xs) / len(xs)


def calibration_asof(files, p):
    cal = {}
    for r in csv.DictReader(io.StringIO(files[p["cfile"]])):
        cal.setdefault(r[p["asset"]], []).append((_secs(r[p["ts"]], p["ts_fmt"]), float(r[p["gain"]]), float(r[p["bias"]])))
    keys = {}
    for a, lst in cal.items():
        lst.sort()
        keys[a] = [x[0] for x in lst]
    vals = []
    for r in _rows(files, p):
        if r["a"] not in cal:
            continue
        i = bisect_right(keys[r["a"]], r["t"]) - 1
        if i >= 0 and r["t"] - keys[r["a"]][i] <= p["tol_min"] * 60:
            _, g, b = cal[r["a"]][i]
            vals.append(r["v"] * g + b)
    return sum(vals) / len(vals)


def local_date_count(files, p):
    z = ZoneInfo(p["tz"])
    return sum(1 for r in _rows(files, p, with_val=False)
               if datetime.fromtimestamp(r["t"], z).strftime("%Y-%m-%d") == p["date"])


def mixed_offset_nearest_join(files, p):
    by = {}
    for r in _rows(files, p):
        by.setdefault(r["a"], []).append((r["t"], r["v"]))
    for a in by:
        by[a].sort()
    vals = []
    for r in csv.DictReader(io.StringIO(files[p["efile"]])):
        t = int(datetime.fromisoformat(r[p["e_ts"]].replace("Z", "+00:00")).timestamp())
        lst = by.get(r[p["asset"]], [])
        if not lst:
            continue
        ks = [x[0] for x in lst]
        i = bisect_right(ks, t)
        cands = [lst[j] for j in (i - 1, i) if 0 <= j < len(lst)]
        best = min(cands, key=lambda c: abs(c[0] - t))
        if abs(best[0] - t) <= p["tol_s"]:
            vals.append(best[1])
    return sum(vals) / len(vals)


ALT = {f"{fam}.{fn.__name__}": fn for fam, fn in [
    ("resample", bucket_mean), ("resample", dedupe_ffill_count), ("resample", trapezoid_energy),
    ("rolling", window_max_mean), ("rolling", timewindow_std),
    ("anomaly", threshold_count_sentinel), ("anomaly", episode_count), ("anomaly", robust_z_assets),
    ("joins", outside_maintenance), ("joins", calibration_asof),
    ("timezones", local_date_count), ("timezones", mixed_offset_nearest_join),
]}
ALT["resample.trapezoid_energy"] = trapezoid_energy
