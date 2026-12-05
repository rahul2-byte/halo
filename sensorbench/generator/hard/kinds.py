"""Registry of the 15 SensorBench-Hard kinds (design: runs/hard_set_design.md, sections 3-4).

Each kind names the chained steps and edge rules the big generator is asked to use as a seed. The question
text itself is written by the generator model; this module only holds the seeds and the split policy.
"""
from __future__ import annotations

from dataclasses import dataclass

GLOBAL_EDGE_RULES = (
    "Missing: empty cell, NA, NaN, null, N/A, and sentinels -999 / -9999 are missing; a missing value is never zero. "
    "Duplicates: exact duplicates are dropped; for the same key with different values keep the row with the largest "
    "received_at. Energy: kWh = kW x delta_t/60, where delta_t is the gap to the next timestamp and is used only when "
    "it is at most 2 x the asset's median delta_t. Windows: half-open [start, end) in local time. Median: average of "
    "the two middle values. Ties: argmax ties go to the smallest id. Rounding: half-to-even at the stated decimals."
)


@dataclass(frozen=True)
class Kind:
    id: str
    name: str
    seed_steps: str          # chained steps the generator must use
    fails_because: str       # typical 4B failure, shown to the generator as a target
    dataset: tuple           # preferred real sources, first is default
    held_out: bool = False   # never in the train pool (design section 4.3)
    available: bool = True   # False when the data it needs is not in the bundle set
    unavailable_reason: str = ""


KINDS = {k.id: k for k in [
    Kind("HK-01", "Dedupe, sentinels, kW to kWh, local weekday/weekend ratio",
         "drop duplicates; mask sentinels; kWh from kW with the delta_t rule; convert to the building's local time; "
         "per-building median on weekdays and on weekends; ratio weekday/weekend; argmax over buildings",
         "sums kW without delta_t, or ignores the timezone", ("bdg2",)),
    Kind("HK-02", "Unit switch W to kW mid-series, then trapezoid energy",
         "rows before the switch are in W (divide by 1000); sort; trapezoid over valid consecutive pairs with "
         "gap <= 120 min; sum kWh in a window",
         "converts every row, or integrates across gaps", ("bdg2", "pleia")),
    Kind("HK-03", "Stuck-sensor (flatline) hours",
         "runs of at least 6 identical consecutive non-missing values are flatlines; runs of 0 do not count; clip at "
         "the window edge; sum hours per asset; fleet total",
         "counts rows instead of hours", ("beijing", "pleia"), held_out=True),
    Kind("HK-04", "Conflicting duplicates, out-of-order rows, max ramp timestamp",
         "resolve conflicts by received_at; sort by time; per-minute ramp between consecutive sorted rows with gap "
         "<= 30 min; argmax timestamp in local time",
         "diffs in file order, or keeps the first duplicate", ("beijing", "bdg2")),
    Kind("HK-05", "Reference-meter calibration slope",
         "drop sentinels; nearest-timestamp join to the reference meter within 10 min; OLS of the asset on the "
         "reference with intercept; asset whose slope is closest to 1",
         "backward asof join, or fits through the origin", ("bdg2",)),
    Kind("HK-06", "Mixed-offset timestamps, UTC hours, 3-of-4 quarter rule",
         "parse mixed offsets to UTC; hour [h, h+1) is valid only if at least 3 of its 4 quarter readings are valid; "
         "hourly mean; count hours above a threshold per asset; sum over fleet for a UTC date window",
         "uses local wall time, or skips the 3-of-4 rule", ("beijing", "pleia")),
    Kind("HK-07", "DST fall-back: energy per elapsed hour",
         "local day energy divided by the day's elapsed hours (23, 24 or 25); the repeated hour resolved with "
         "is_dst; maximum per-hour value across days in the window",
         "treats a 25-hour day as 24 hours", ("bdg2",), held_out=True),
    Kind("HK-08", "Capped interpolation residual",
         "expected 15-min grid; interpolate linearly only gaps of at most 3 missing steps; gaps at window edges are "
         "not interpolated; count grid cells still missing; fleet total",
         "interpolates every gap, or counts minutes", ("bdg2", "pleia")),
    Kind("HK-09", "Primary/fallback fusion and month-over-month change",
         "fused = primary if valid, else secondary aligned within 5 min (nearest, ties earlier); monthly median per "
         "local month; largest absolute percent change against the previous month (months with under 10 valid days "
         "skipped)",
         "uses the mean, or no alignment window", ("beijing",), held_out=True),
    Kind("HK-10", "Robust-z flags in business hours",
         "remove sentinels; per-station median and MAD; robust z = 0.6745 (x - median)/MAD; flag |z| > 3.5 where local "
         "time is Mon-Fri 08:00 <= t < 18:00; count stations with a flag; MAD = 0 skips the station",
         "global median, wrong constant, or includes weekends", ("beijing",)),
    Kind("HK-11", "Cross-zone peak hour in UTC",
         "each building's local-time peak hour (zone from metadata) converted to a UTC hour; most common UTC hour "
         "across buildings; ties to the smallest hour",
         "mixes local and UTC peaks, or ignores the metadata zone", ("bdg2",)),
    Kind("HK-12", "Time-based rolling mean with minimum count",
         "4-hour time-based rolling mean over (t-4h, t] requiring at least 3 valid samples; count windows whose mean "
         "exceeds a threshold while local time is 08:00-20:00",
         "row-count windows, or closed on both ends", ("pleia", "beijing")),
    Kind("HK-13", "Hysteresis alarm with blanks and minimum duration",
         "alarm ON when value > T_on, OFF when value < T_off; blanks and sentinels hold the state; alarms shorter "
         "than 30 min dropped; total retained hours; max over assets",
         "non-strict boundaries, or blanks reset the alarm", ("pleia",)),
    Kind("HK-14", "Weather join with ISD-Lite sentinels and scale",
         "ISD-Lite temperature: -9999 is missing, valid values divided by 10; nearest-hour join within 60 min; "
         "cooling degree-hours with base 18.0 C; CDH per kWh; argmax",
         "scales the sentinel, or uses daily means",
         ("isd_lite",), held_out=True, available=False,
         unavailable_reason="no ISD-Lite raw file in data/real/raw and the NCEI licence page is not read"),
    Kind("HK-15", "Trend over complete local days",
         "daily kWh for local days with at least 22 valid hours (delta_t rule); drop the first and last calendar day "
         "of the window; OLS slope per day, rounded to 2 decimals; argmax |slope| per building",
         "includes partial days, or uses UTC days", ("bdg2",)),
]}


def buildable(pool: str) -> list[Kind]:
    """Kinds that may be generated on the given side ('eval' or 'pool')."""
    out = []
    for k in KINDS.values():
        if not k.available:
            continue
        if pool == "pool" and k.held_out:
            continue
        out.append(k)
    return out
