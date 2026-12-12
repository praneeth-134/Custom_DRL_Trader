# f_sentiment_module.py
"""
Maps daily sentiment onto intraday bars for use as extra state features.

BUG FIXED: the old version indexed the daily tensor with the intraday STEP
number (tensor[step]) -> wrong day, and IndexError after ~len(dates) steps.
Now every bar gets the sentiment of the PREVIOUS trading day (no look-ahead:
today's headlines may be published after the bar).
"""
import numpy as np
import pandas as pd

COLS = ["score", "positive", "negative"]


class SentimentModule:
    def __init__(self, sentiment_df, tickers, bar_timestamps):
        self.tickers = list(tickers)
        df = sentiment_df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.date
        ts = pd.DatetimeIndex(bar_timestamps)
        if ts.tz is not None:
            ts = ts.tz_convert("America/New_York")
        bar_dates = ts.date

        self.tensor = np.zeros((len(ts), len(self.tickers), len(COLS)), np.float32)
        for j, t in enumerate(self.tickers):
            daily = df[df["ticker"] == t].set_index("date")[COLS].sort_index()
            if daily.empty:
                continue
            # value known at the start of each bar's day = last value strictly before that day
            lagged = daily.shift(1)
            lagged.index = pd.to_datetime(lagged.index)
            aligned = lagged.reindex(pd.to_datetime(bar_dates), method="ffill").fillna(0.0)
            self.tensor[:, j, :] = aligned.to_numpy()

    def get(self, step, asset_idx):
        return self.tensor[step, asset_idx]
