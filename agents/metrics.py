"""Performance metrics for an equity (net-worth) curve."""

import numpy as np
import pandas as pd

BARS_PER_YEAR = {"1m": 252 * 390, "2m": 252 * 195, "5m": 252 * 78, "15m": 252 * 26,
                 "30m": 252 * 13, "60m": 252 * 7, "1h": 252 * 7, "1d": 252}


def summarize(curve, interval="5m", timestamps=None, n_trades=None, fees=None, name="agent"):
    """
    curve: list/array of net worth, curve[0] = starting capital.
    timestamps: optional, len(curve) - 1, used for the daily win-rate.
    """
    curve = np.asarray(curve, dtype=float)
    rets = np.diff(np.log(curve))
    bpy = BARS_PER_YEAR.get(interval, 252 * 78)
    vol = rets.std() * np.sqrt(bpy) if len(rets) > 1 else 0.0
    sharpe = (rets.mean() * bpy) / vol if vol > 0 else 0.0
    peak = np.maximum.accumulate(curve)
    max_dd = ((curve - peak) / peak).min()

    win_rate = np.nan
    if timestamps is not None and len(timestamps) == len(rets):
        daily = pd.Series(rets, index=pd.DatetimeIndex(timestamps)).groupby(
            pd.DatetimeIndex(timestamps).date).sum()
        win_rate = float((daily > 0).mean() * 100)

    out = {
        "strategy": name,
        "total_return_pct": (curve[-1] / curve[0] - 1) * 100,
        "ann_volatility_pct": vol * 100,
        "sharpe": sharpe,
        "max_drawdown_pct": max_dd * 100,
        "daily_win_rate_pct": win_rate,
        "final_net_worth": curve[-1],
    }
    if n_trades is not None:
        out["n_trades"] = n_trades
    if fees is not None:
        out["total_fees"] = fees
    return out


def sharpe_of(curve, interval="5m"):
    return summarize(curve, interval)["sharpe"]
