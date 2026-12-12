"""
trading_env.py
--------------
Data pipeline + Gymnasium environment for multi-asset intraday portfolio trading.

Key design decisions (and the bugs they fix vs. the original version):

* No look-ahead: at step t the agent only sees bars t-window .. t-1 (already
  closed). It trades at the OPEN of bar t and is marked to market at the CLOSE
  of bar t. (Old code showed bars t..t+4 and traded at (Open+Close)/2 of bar t,
  i.e. it peeked at the future.)
* Stationary, scaled features (returns, RSI, MACD/price, Bollinger position,
  OBV slope, volume z-score, time of day) instead of raw prices / raw OBV
  (~1e8) / raw cash balance (1e5), which made the network inputs explode.
* The scaler is fit on the TRAIN split only and saved with the model.
* Actions are target portfolio weights, so action 0 does not mean "buy 50%"
  and a tiny sign flip no longer flips between buying and selling.
* Reward = 100 * log(net_worth_t / net_worth_{t-1}) (percentage points), after
  slippage and fees, so the critic sees a signal of a sensible magnitude.
* Running out of data is a time-limit TRUNCATION, not a terminal state, so the
  critic keeps bootstrapping correctly.
"""

from __future__ import annotations

import json
import os

import gymnasium as gym
import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import MACD
from ta.volatility import BollingerBands
from ta.volume import OnBalanceVolumeIndicator

FEATURES = [
    "ret_1",       # 1-bar log return
    "ret_6",       # 6-bar log return  (30 min on 5m bars)
    "ret_12",      # 12-bar log return (1 h on 5m bars)
    "rsi",         # RSI(14) scaled to [-0.5, 0.5]
    "macd",        # MACD histogram / price
    "bb_pos",      # position inside Bollinger band (0 = middle)
    "bb_width",    # band width / price (volatility proxy)
    "obv_slope",   # OBV change over 12 bars / rolling volume
    "vol_z",       # log(volume / rolling mean volume)
    "minute_norm", # time of day, 0 = 09:30 ET, 1 = 16:00 ET
]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _flatten_yf_columns(df: pd.DataFrame) -> pd.DataFrame:
    """yfinance >= 0.2.5x returns MultiIndex columns like ('Close', 'AAPL')."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Return a frame with OHLCV plus the stationary FEATURES columns."""
    df = _flatten_yf_columns(df)[["Open", "High", "Low", "Close", "Volume"]].astype(float).copy()
    close = df["Close"]
    volume = df["Volume"].clip(lower=0)

    log_close = np.log(close)
    df["ret_1"] = log_close.diff()
    df["ret_6"] = log_close.diff(6)
    df["ret_12"] = log_close.diff(12)
    df["rsi"] = RSIIndicator(close=close, window=14).rsi() / 100.0 - 0.5
    df["macd"] = MACD(close=close).macd_diff() / close

    bb = BollingerBands(close=close, window=20, window_dev=2)
    width = (bb.bollinger_hband() - bb.bollinger_lband()).replace(0, np.nan)
    df["bb_pos"] = (close - bb.bollinger_mavg()) / width
    df["bb_width"] = width / close

    obv = OnBalanceVolumeIndicator(close=close, volume=volume).on_balance_volume()
    roll_vol = volume.rolling(78, min_periods=12).sum().replace(0, np.nan)
    df["obv_slope"] = obv.diff(12) / roll_vol
    mean_vol = volume.rolling(78, min_periods=12).mean().replace(0, np.nan)
    df["vol_z"] = np.log((volume + 1.0) / (mean_vol + 1.0))

    # Time of day must be computed in exchange time (yfinance often returns UTC).
    idx = df.index
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("America/New_York")
    minutes = idx.hour * 60 + idx.minute
    df["minute_norm"] = (np.asarray(minutes) - 570) / 390.0

    # Drop the indicator warm-up rows instead of back-filling them with
    # future values (bfill leaks the future into the past).
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return df


def align_assets(data_dict: dict) -> dict:
    """Keep only timestamps that every asset has (inner join)."""
    common = None
    for df in data_dict.values():
        common = df.index if common is None else common.intersection(df.index)
    common = common.sort_values()
    return {k: v.loc[common] for k, v in data_dict.items()}


def fetch_intraday(tickers, interval="5m", period="60d", min_rows=500, cache_dir=None):
    """
    Download OHLCV with yfinance, add features, align timestamps.
    NOTE: Yahoo only serves 5-minute bars for the last ~60 days.
    Keeps ALL aligned rows (the old version kept only the last 200 bars,
    i.e. ~2.5 trading days, which is far too little to learn anything).
    """
    import yfinance as yf

    data_dict = {}
    for ticker in tickers:
        try:
            raw = yf.download(ticker, interval=interval, period=period,
                              progress=False, auto_adjust=True)
            if raw is None or raw.empty:
                print(f"[SKIPPED] {ticker}: no data returned")
                continue
            raw = _flatten_yf_columns(raw)
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
                raw.to_csv(os.path.join(cache_dir, f"{ticker}_{interval}.csv"))
            df = add_indicators(raw)
            if len(df) < min_rows:
                print(f"[SKIPPED] {ticker}: only {len(df)} rows after indicators")
                continue
            data_dict[ticker] = df
        except Exception as e:  # network / parsing errors
            print(f"[ERROR] {ticker}: {e}")

    if not data_dict:
        return {}
    data_dict = align_assets(data_dict)
    n = len(next(iter(data_dict.values())))
    if n < min_rows:
        print(f"Only {n} common timestamps across tickers (< {min_rows}).")
        return {}
    return data_dict


def load_csv_dir(cache_dir, tickers, interval="5m"):
    """Re-use raw CSVs saved by fetch_intraday(cache_dir=...)."""
    data_dict = {}
    for t in tickers:
        path = os.path.join(cache_dir, f"{t}_{interval}.csv")
        if not os.path.exists(path):
            print(f"[MISSING] {path}")
            continue
        raw = pd.read_csv(path, index_col=0)
        raw.index = pd.to_datetime(raw.index, utc=True)
        data_dict[t] = add_indicators(raw)
    return align_assets(data_dict) if data_dict else {}


def split_by_time(data_dict, train_frac=0.7, val_frac=0.15):
    """Chronological train / validation / test split (no shuffling!)."""
    n = len(next(iter(data_dict.values())))
    i_tr = int(n * train_frac)
    i_va = int(n * (train_frac + val_frac))
    pick = lambda a, b: {k: v.iloc[a:b] for k, v in data_dict.items()}
    return pick(0, i_tr), pick(i_tr, i_va), pick(i_va, n)


class FeatureScaler:
    """Per-feature z-score, fit on the training split only, saved with the model."""

    def __init__(self, mean=None, std=None):
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float32)
        self.std = None if std is None else np.asarray(std, dtype=np.float32)

    def fit(self, data_dict):
        x = np.concatenate([df[FEATURES].to_numpy() for df in data_dict.values()])
        self.mean = x.mean(axis=0).astype(np.float32)
        std = x.std(axis=0)
        self.std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
        return self

    def transform(self, x):
        return np.clip((x - self.mean) / self.std, -5.0, 5.0).astype(np.float32)

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"features": FEATURES, "mean": self.mean.tolist(),
                       "std": self.std.tolist()}, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(d["mean"], d["std"])


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
class ShortTermDynamicTrader(gym.Env):
    """
    Observation (flat vector):
        window_size x n_assets x n_features scaled market features
        + current weight of each asset + cash weight
    Action: one value in [-1, 1] per asset -> target weight
        w_i = max_alloc_per_asset * (a_i + 1) / 2   (-1 = no position, +1 = max)
    One env step = `decision_interval` bars: rebalance at the open of the first
    bar, then hold. Deciding every bar made the agent churn and lose most of
    its edge to fees + slippage.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        data_dict,
        scaler: FeatureScaler,
        window_size=12,
        initial_balance=100_000,
        transaction_cost_pct=0.0005,
        slippage_pct=0.0005,
        max_alloc_per_asset=0.2,
        rebalance_band=0.02,
        decision_interval=6,
        turnover_penalty=0.0,
        action_smoothing=0.0,
        reward_mode="absolute",
        episode_length=None,
        random_start=True,
    ):
        super().__init__()
        self.asset_names = list(data_dict.keys())
        self.n_assets = len(self.asset_names)
        self.window_size = window_size
        self.initial_balance = float(initial_balance)
        self.transaction_cost_pct = transaction_cost_pct
        self.slippage_pct = slippage_pct
        self.max_alloc_per_asset = max_alloc_per_asset
        self.rebalance_band = rebalance_band
        self.decision_interval = max(1, int(decision_interval))
        self.turnover_penalty = turnover_penalty      # extra reward cost per unit of turnover
        self.action_smoothing = action_smoothing      # 0 = jump to target, 0.7 = move 30% of the way
        if reward_mode not in ("absolute", "relative"):
            raise ValueError("reward_mode must be 'absolute' or 'relative'")
        self.reward_mode = reward_mode                # relative = return minus equal-weight market return
        self.episode_length = episode_length
        self.random_start = random_start

        first = data_dict[self.asset_names[0]]
        self.timestamps = first.index
        self.opens = np.stack([data_dict[a]["Open"].to_numpy() for a in self.asset_names], axis=1)
        self.closes = np.stack([data_dict[a]["Close"].to_numpy() for a in self.asset_names], axis=1)
        feats = np.stack([data_dict[a][FEATURES].to_numpy() for a in self.asset_names], axis=1)
        self.features = scaler.transform(feats)          # (T, n_assets, n_features)
        self.n_steps = len(self.timestamps)
        if self.n_steps <= window_size + 1:
            raise ValueError("Not enough rows for the chosen window_size.")

        obs_len = window_size * self.n_assets * len(FEATURES) + self.n_assets + 1
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_len,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(self.n_assets,), dtype=np.float32)
        self.reset()

    # -- helpers ------------------------------------------------------------
    def action_to_weights(self, action):
        w = self.max_alloc_per_asset * (np.clip(action, -1, 1) + 1.0) / 2.0
        total = w.sum()
        return w / total if total > 1.0 else w

    def _weights(self, prices):
        values = self.units * prices
        nw = self.cash + values.sum()
        return values / nw, self.cash / nw

    def _get_obs(self):
        window = self.features[self.t - self.window_size:self.t]   # bars t-w .. t-1
        prev_close = self.closes[self.t - 1]
        w, cash_w = self._weights(prev_close)
        return np.concatenate([window.ravel(), w, [cash_w]]).astype(np.float32)

    # -- gym API --------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        first_t = self.window_size
        last_start = self.n_steps - 2
        if self.episode_length:
            last_start = max(first_t, self.n_steps - self.episode_length - 1)
        if self.random_start and last_start > first_t:
            self.t = int(self.np_random.integers(first_t, last_start))
        else:
            self.t = first_t
        self.start_t = self.t
        self.cash = self.initial_balance
        self.units = np.zeros(self.n_assets)
        self.prev_net_worth = self.initial_balance
        self.net_worths = [self.initial_balance]
        self.timestamps_seen = []
        self.n_trades = 0
        self.total_fees = 0.0
        return self._get_obs(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).reshape(self.n_assets)
        open_px = self.opens[self.t]

        # 1) Rebalance to target weights at the open of bar t.
        nw_open = self.cash + (self.units * open_px).sum()
        target_w = self.action_to_weights(action)
        if self.action_smoothing > 0:
            current_w = self.units * open_px / nw_open
            target_w = self.action_smoothing * current_w + (1 - self.action_smoothing) * target_w
        target_val = target_w * nw_open
        delta = target_val - self.units * open_px
        delta[np.abs(delta) < self.rebalance_band * nw_open] = 0.0   # no-trade band

        fees = 0.0
        turnover = 0.0
        for i in np.where(delta < 0)[0]:                              # sells first
            sell_units = min(self.units[i], -delta[i] / open_px[i])
            proceeds = sell_units * open_px[i] * (1 - self.slippage_pct)
            fee = proceeds * self.transaction_cost_pct
            self.units[i] -= sell_units
            self.cash += proceeds - fee
            fees += fee
            turnover += proceeds
            self.n_trades += 1

        buys = np.where(delta > 0, delta, 0.0)
        need = buys.sum() * (1 + self.transaction_cost_pct)
        if need > 0:
            scale = min(1.0, self.cash / need)
            for i in np.where(buys > 0)[0]:
                spend = buys[i] * scale
                self.units[i] += spend / (open_px[i] * (1 + self.slippage_pct))
                fee = spend * self.transaction_cost_pct
                self.cash -= spend + fee
                fees += fee
                turnover += spend
                self.n_trades += 1
        self.cash = max(self.cash, 0.0)   # guard against float round-off
        self.total_fees += fees

        # 2) Hold for `decision_interval` bars, marking to market at each close.
        last = min(self.t + self.decision_interval, self.n_steps)
        for k in range(self.t, last):
            close_px = self.closes[k]
            net_worth = self.cash + (self.units * close_px).sum()
            self.net_worths.append(net_worth)
            self.timestamps_seen.append(self.timestamps[k])
        log_ret = float(np.log(net_worth / self.prev_net_worth))
        reward = 100.0 * log_ret
        if self.reward_mode == "relative":
            # equal-weight market return over the same bars (previous close -> last close)
            mkt = float(np.log(np.mean(self.closes[last - 1] / self.closes[self.t - 1])))
            reward = 100.0 * (log_ret - mkt)
        reward -= 100.0 * self.turnover_penalty * turnover / nw_open
        self.prev_net_worth = net_worth
        ts = self.timestamps[last - 1]
        self.t = last

        terminated = bool(net_worth <= 0.05 * self.initial_balance)   # blown up
        truncated = self.t >= self.n_steps
        if self.episode_length and (self.t - self.start_t) >= self.episode_length:
            truncated = True

        w, cash_w = self._weights(close_px)
        info = {
            "timestamp": ts,
            "bars_elapsed": self.t - self.start_t,
            "net_worth": net_worth,
            "balance": self.cash,
            "positions": self.units.copy(),
            "weights": w,
            "cash_weight": cash_w,
            "portfolio_composition": {a: float(self.units[i] * close_px[i])
                                      for i, a in enumerate(self.asset_names)},
            "fees": fees,
            "turnover": turnover,
            "n_trades": self.n_trades,
        }
        # Valid even when t == n_steps (window = last w closed bars), so the
        # critic can still bootstrap from the final state on truncation.
        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        print(f"t={self.t} net_worth={self.prev_net_worth:,.2f} cash={self.cash:,.2f}")
        for i, a in enumerate(self.asset_names):
            print(f"  {a}: {self.units[i]:.3f} units")

    # -- benchmark ------------------------------------------------------------
    def buy_and_hold_curve(self, start_t=None):
        """Equal-weight buy & hold from start_t, same costs as the agent."""
        start_t = self.window_size if start_t is None else start_t
        open0 = self.opens[start_t]
        spend = self.initial_balance / (1 + self.transaction_cost_pct) / self.n_assets
        units = spend / (open0 * (1 + self.slippage_pct))
        return [self.initial_balance] + list((self.closes[start_t:] * units).sum(axis=1))
