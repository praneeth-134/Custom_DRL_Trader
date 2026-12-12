"""
Synthetic 5-minute OHLCV data for OFFLINE smoke tests (no internet needed).

Prices follow a random walk whose drift is a slowly mean-reverting hidden
process, so there IS a weak, learnable momentum signal. This is only a sanity
check that the pipeline learns something when a signal exists; it says nothing
about real-market profitability.
"""

import numpy as np
import pandas as pd


def trading_index(n_days=60, end="2025-07-31"):
    days = pd.bdate_range(end=end, periods=n_days)
    stamps = []
    for d in days:
        start = pd.Timestamp(d.date()).tz_localize("America/New_York") + pd.Timedelta(hours=9, minutes=30)
        stamps.extend(start + pd.Timedelta(minutes=5 * i) for i in range(78))
    return pd.DatetimeIndex(stamps).tz_convert("UTC")


def make_synthetic(tickers=("AAA", "BBB", "CCC", "DDD", "EEE"), n_days=60, seed=0,
                   bar_vol=0.0015, drift_scale=0.0008, persistence=0.998):
    rng = np.random.default_rng(seed)
    idx = trading_index(n_days)
    n = len(idx)
    market = rng.normal(0, bar_vol * 0.6, n)
    out = {}
    for k, t in enumerate(tickers):
        drift = np.zeros(n)
        innov = rng.normal(0, drift_scale * np.sqrt(1 - persistence ** 2), n)
        for i in range(1, n):
            drift[i] = persistence * drift[i - 1] + innov[i]
        rets = drift + market + rng.normal(0, bar_vol, n)
        close = 100 * (1 + k * 0.5) * np.exp(np.cumsum(rets))
        open_ = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, bar_vol * 0.2, n))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, bar_vol * 0.5, n)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, bar_vol * 0.5, n)))
        vol = rng.lognormal(12, 0.4, n) * (1 + 50 * np.abs(rets))
        out[t] = pd.DataFrame({"Open": open_, "High": high, "Low": low,
                               "Close": close, "Volume": vol}, index=idx)
    return out
