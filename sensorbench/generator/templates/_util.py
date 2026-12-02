from __future__ import annotations

import numpy as np
import pandas as pd


def frame(ctx, df, val_col, ts_fmt=None):
    """(t, asset, v) -> output columns (ts, asset, val) using the item's column names."""
    return pd.DataFrame({
        ctx.ts_col(): ctx.fmt_ts(df["t"].to_numpy(), ts_fmt),
        ctx.asset_col(): df["asset"].to_numpy(),
        val_col: df["v"].to_numpy(),
    })


def iso(secs: int) -> str:
    return pd.Timestamp(int(secs), unit="s").strftime("%Y-%m-%dT%H:%M:%SZ")


def unit_clause(unit):
    return f" Report the result in {unit}." if unit else ""


def pick_asset_row(rng, df, asset, lo=0.2, hi=0.8):
    g = df[df["asset"] == asset]
    return g.iloc[int(rng.integers(int(len(g) * lo), max(int(len(g) * lo) + 1, int(len(g) * hi))))]
