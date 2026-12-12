# AI in Finance – Smart Portfolio Optimization using Deep Reinforcement Learning

A Deep Reinforcement Learning agent that allocates capital across several US stocks using
5-minute bars and technical indicators, evaluated against buy & hold on data it never saw.
A separate FinBERT module scores financial-news sentiment, and a Streamlit dashboard
visualises everything.

## How it works

```
yfinance 5m OHLCV ─► indicators (RSI, MACD, Bollinger, OBV, returns, volume)
                 ─► chronological split: 70% train / 15% validation / 15% test
                 ─► scaler fit on train only
                 ─► Gym environment ─► TD3-style actor-critic (TensorFlow)
                 ─► best checkpoint chosen on validation Sharpe
                 ─► test: agent vs equal-weight buy & hold (after fees + slippage)
```

**Environment** (`agents/trading_env.py`)
- State: the last 12 closed bars of 10 scaled features per asset, plus current portfolio weights and cash weight.
- Action: one value in [-1, 1] per asset, mapped to a target weight (0 to 20% per asset).
- Execution: the agent decides every 30 minutes and trades at the next bar's open, with 0.05% fee and 0.05% slippage. Rebalances smaller than 2% are skipped.
- Reward: 100 × log change in net worth, after costs.
- No look-ahead: the agent never sees the bar it trades on.

**Agent** (`agents/actor_critic_agent.py`): a custom TensorFlow actor-critic in the TD3 style.
- Actor: Dense 128-128-64 with LayerNorm and a tanh output.
- Twin critics with clipped double-Q, plus target networks with soft (Polyak) updates.
- Target-policy smoothing, delayed actor updates, and an experience-replay buffer.
- Gaussian exploration noise that decays linearly.
- Validation-based checkpoint selection (early-stopping style).

## Quick start

```bash
git clone https://github.com/praneeth-134/Custom_DRL_Trader.git
cd Custom_DRL_Trader
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**Train and evaluate** (downloads the last 60 days of 5m bars; takes about 5–10 min on CPU):
```bash
python agents/train.py
python agents/train.py --episodes 200 --seed 7          # longer run / other seed
python agents/train.py --tickers AAPL MSFT NVDA AMZN META
python agents/train.py --synthetic --episodes 60        # offline smoke test, no internet
```
This prints an out-of-sample table (return, volatility, Sharpe, max drawdown, daily win rate,
trades, fees) for the agent and buy & hold, and writes:
- `models/latest/`: weights, `scaler.json`, configs
- `dashboard_data/`: CSVs for the dashboard
- `data/`: raw price CSVs (re-use them with `--csv-dir data`)

**Sentiment** (recent news only; Google News RSS doesn't go far back):
```bash
python sentiment/generate_sentiment_csvs.py --days 7
```

**Dashboard**
```bash
streamlit run dashboard/app.py
```

## Honest notes on performance
- Yahoo only serves about 60 days of 5-minute data, so the test window is around 9 trading days. One run is a small sample; compare several `--seed` values before drawing conclusions.
- Judge the agent against buy & hold on risk-adjusted metrics (Sharpe, drawdown), not only total return. In a strong rally, a half-invested agent will trail buy & hold on raw return.
- `--synthetic` data has a planted momentum signal. It shows the pipeline *can* learn when a signal exists. It is not evidence of real-market alpha.
- See [`FIXES.md`](FIXES.md) for the code review: every bug found in the previous version and why the old agent earned about 0%.

## Project structure
```
agents/
  trading_env.py          data pipeline, features, Gym environment, buy & hold benchmark
  actor_critic_agent.py   TD3-style actor-critic (TensorFlow)
  train.py                train -> validate -> test -> save model + dashboard CSVs
  metrics.py              return, volatility, Sharpe, drawdown, win rate
  synthetic_data.py       offline test data
sentiment/                FinBERT headline sentiment pipeline
dashboard/app.py          Streamlit dashboard
FIXES.md                  bug list
```

## Team
- **Praneeth**: DRL agent (TensorFlow actor-critic)
- **Chinmay**: Environment design & reward function
- **Naman**: Sentiment module using FinBERT
- **Himanshu**: Streamlit dashboard & integration

## Future work
- Feed the (lagged) sentiment features into the agent's state (`sentiment/f_sentiment_module.py` already aligns them to bars).
- Walk-forward evaluation across several periods, and multi-seed ensembles.
- Paper trading with a live data feed.
