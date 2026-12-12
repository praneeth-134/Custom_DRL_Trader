# AI in Finance – Smart Portfolio Optimization using Deep Reinforcement Learning

A Deep Reinforcement Learning agent that allocates capital across several US stocks using
hourly bars and technical indicators, evaluated on data it never saw against buy & hold and
against a passive portfolio with the same stock exposure.
A separate FinBERT module scores financial-news sentiment, and a Streamlit dashboard
visualises everything.

## How it works

```
yfinance 1h OHLCV ─► indicators (RSI, MACD, Bollinger, OBV, returns, volume)
                 ─► chronological split: 70% train / 15% validation / 15% test
                 ─► scaler fit on train only
                 ─► Gym environment ─► TD3-style actor-critic (TensorFlow)
                 ─► 3 agents (different seeds), each checkpointed on validation Sharpe
                 ─► ensemble = average of their actions
                 ─► test: agent vs passive same-exposure portfolio vs buy & hold (after costs)
```

**Environment** (`agents/trading_env.py`)
- State: the last 7 closed hourly bars (one trading day) of 10 scaled features per asset, plus current portfolio weights and cash weight.
- Action: one value in [-1, 1] per asset, mapped to a target weight (0 to 20% per asset).
- Execution: the agent decides once a day and trades at the next bar's open, with 0.05% fee and 0.05% slippage. Rebalances smaller than 5% are skipped.
- Reward: 100 × log change in net worth after costs, minus a turnover penalty (1% of traded value) during training, so the agent learns that trading itself is expensive.
- No look-ahead: the agent never sees the bar it trades on.
- Optional: `--reward relative` (reward = return minus the equal-weight market return) and `--smoothing` (move only part of the way to the target).

**Agent** (`agents/actor_critic_agent.py`): a custom TensorFlow actor-critic in the TD3 style.
- Actor: Dense 128-128-64 with LayerNorm and a tanh output.
- Twin critics with clipped double-Q, plus target networks with soft (Polyak) updates.
- Target-policy smoothing, delayed actor updates, and an experience-replay buffer.
- Gaussian exploration noise that decays linearly.
- Optional AdamW weight decay (`--weight-decay`).
- Validation-based checkpoint selection (early-stopping style), and a multi-seed ensemble.

## Quick start

```bash
git clone https://github.com/praneeth-134/Custom_DRL_Trader.git
cd Custom_DRL_Trader
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**Train and evaluate** (downloads 2 years of hourly bars; about 10–15 min on a laptop CPU, plugged in so it doesn't sleep):
```bash
python agents/train.py
python agents/train.py --csv-dir data                   # re-use the downloaded CSVs
python agents/train.py --seeds 1 --seed 7               # single agent, other seed
python agents/train.py --tickers AAPL MSFT NVDA AMZN META
python agents/train.py --turnover-penalty 0             # ablation: no turnover penalty
python agents/train.py --synthetic --interval 5m --decision-interval 6 --window 12 --episode-length 390 --episodes 60   # offline smoke test
```
This prints an out-of-sample table (return, volatility, Sharpe, max drawdown, daily win rate,
trades, fees) for the agent, a passive portfolio with the same average exposure, and buy & hold, and writes:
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

## Results (AAPL, GOOGL, MSFT, TSLA, AMZN; 1h bars, Jan 2024 – Dec 2026)

Settings were chosen on the validation period only. The test period (Jul 10 – Dec 11, 2026) was evaluated once.

| Test period | Return | Volatility | Sharpe | Max drawdown | Trades | Fees |
|---|---|---|---|---|---|---|
| **DRL agent** (3-seed ensemble) | **−0.26%** | 14.4% | **−0.04** | **−6.2%** | 83 | $284 |
| Passive, 50% invested (same exposure) | −1.54% | 13.7% | −0.27 | −6.3% | 5 | $25 |
| Buy & hold, 100% invested | −3.06% | 27.0% | −0.27 | −12.0% | – | – |

On validation (Feb – Jul 2026) the agent made +4.6% vs +1.8% for the same-exposure passive portfolio and +3.5% for buy & hold.

What made the difference (validation averages over seeds):
- **Hourly → daily decisions** and a 5% no-trade band. Deciding every hour cost about $10k in fees per test period.
- **Turnover penalty**: the agent beat buy & hold on validation with all 4 seeds tested, versus 1 of 2 without it.
- **Seed ensemble**: individual seeds ranged from +2.3% to +5.9% on validation; averaging their actions is more stable.

## Honest notes on performance
- Two periods of about five months each is a small sample. The edge over the passive portfolio (about 1–3 points) is encouraging, but not statistically proven.
- Compare the agent with the **same-exposure passive row**, not only with buy & hold. In a falling market, any half-invested strategy beats buy & hold.
- Simple timing rules (momentum, reversal) lose to buy & hold on this data after costs. Any edge here is small, and trading costs decide most of the outcome.
- `--synthetic` data has a planted momentum signal. It only shows the pipeline *can* learn when a signal exists.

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
```

## Team
- **Praneeth**: DRL agent (TensorFlow actor-critic)
- **Chinmay**: Environment design & reward function
- **Naman**: Sentiment module using FinBERT
- **Himanshu**: Streamlit dashboard & integration

## Future work
- Feed the (lagged) sentiment features into the agent's state (`sentiment/f_sentiment_module.py` already aligns them to bars).
- Walk-forward evaluation across several periods.
- Paper trading with a live data feed.
