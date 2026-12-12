# Code review: bugs found and fixed

## Why the old agent earned ~0%

| # | Problem | Effect | Fix |
|---|---------|--------|-----|
| 1 | `warm_up=5000`, but only ~4,860 transitions were ever collected (see the old `metadata.json`: `buffer_size: 4859`) | **The networks were never updated.** The saved "trained" model was random initial weights. | Warm-up = 5 episodes of data; 1 gradient step per env step |
| 2 | Even after warm-up, only 10 updates per episode | Far too little learning | 1 update per environment step |
| 3 | Only the **last 200 bars** were kept (`common_index[-min_rows:]`), about 2.5 trading days | Almost no data to learn from | Keep all ~60 days of 5m bars |
| 4 | No train/test split; "testing" ran on the training data | Results meant nothing | Chronological 70/15/15 train/val/test split; scaler fit on train only |
| 5 | Agent decided every 5 minutes with noisy actions | ~1,600 trades in 700 bars, so fees + slippage ate 6–10% | Decisions every 30 min (`--decision-interval 6`) plus a 2% no-trade band |
| 6 | No benchmark | No way to know if the agent helped | Equal-weight buy & hold on the same test period, same costs |

## Correctness bugs

| # | File | Bug | Fix |
|---|------|-----|-----|
| 7 | `trading_env.py` | **Look-ahead bias**: the observation was bars `t..t+4` but the trade happened at bar `t`, so the agent saw 4 future bars | Observation = bars `t-w..t-1`; trade at the open of `t` |
| 8 | `trading_env.py` | Trade price `(Open+Close)/2` used the bar's own close (future) | Trade at the open, mark to market at the close |
| 9 | `trading_env.py` | `bfill()` filled indicator warm-up NaNs with future values | `dropna()` |
| 10 | `trading_env.py` | Raw prices, OBV (~1e8) and cash (1e5) fed to the network | Stationary features (returns, RSI, MACD/price, BB position, OBV slope, volume z) and portfolio weights |
| 11 | `trading_env.py` | `minute_norm` computed in UTC but offset assumed New York time | Convert to America/New_York first |
| 12 | `trading_env.py` | Action 0 bought ~10% of cash, while -0.01 sold 1% of the position (discontinuous); buy order depended on asset order | Actions are target weights, so rebalancing is symmetric |
| 13 | `trading_env.py` | Episode end (out of data) flagged as terminal | Treated as truncation, so the critic still bootstraps |
| 14 | `actor_critic_agent.py` | Delayed actor update used `len(buffer) % 2`, which is constant once the buffer is full | Update counter |
| 15 | `actor_critic_agent.py` | Normaliser fit on 100 reset states (position = 0, cash = 100k gives std ≈ 1e-8) | Scaling moved to the data pipeline and saved as `scaler.json` |
| 16 | `actor_critic_agent.py` | Target updates through `get_weights/set_weights` (~8 s/episode) | `tf.Variable.assign` inside `tf.function` |
| 17 | `run_agent_training.py` | `train_agent` and `test_agent` were never imported (NameError); `timestamp` and `portfolio_composition` were missing from `info` | Replaced by `agents/train.py` |
| 18 | `b_sentimental_model.py` | **FinBERT label order wrong**: finbert-tone is `{0: Neutral, 1: Positive, 2: Negative}`, so "score" was P(Neg) − P(Neutral) | Read labels from `model.config.id2label` |
| 19 | `d_sentiment_loader.py` | Sentiment fetched for the first N S&P 500 companies alphabetically (MMM, AOS, …), not the traded stocks | Tickers passed explicitly |
| 20 | `f_sentiment_module.py` | Daily tensor indexed by intraday step, so wrong day and an IndexError | Each bar gets the previous day's sentiment (no look-ahead) |
| 21 | `dashboard/app.py` | Stopped if any one CSV was missing; paths depended on the launch folder; said "SB3 PPO/DDPG" | Loads what exists; paths relative to the repo; describes the actual agent |
| 22 | repo | Duplicate, older `environment/` folder; untrained `*(1).h5` weights; `tensorflow==2.20.0rc0` | Removed; requirements cleaned up |
