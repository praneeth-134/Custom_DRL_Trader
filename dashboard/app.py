"""
Streamlit dashboard.   Run from the repo root:   streamlit run dashboard/app.py
"""
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(page_title="AI in Finance – Smart Portfolio Optimization", layout="wide")

AGENT_FILES = {
    "training_summary": "dashboard_data/training_summary.csv",
    "test_summary": "dashboard_data/test_summary.csv",
    "trade_log": "dashboard_data/trade_log.csv",
}
SENTIMENT_FILES = {
    "raw_headlines": "sentiment_dashboard_data/01_raw_headlines_with_sentiment.csv",
    "agg_sentiment": "sentiment_dashboard_data/02_daily_aggregated_sentiment.csv",
    "norm_sentiment": "sentiment_dashboard_data/03_normalized_daily_sentiment.csv",
    "price_data": "sentiment_dashboard_data/04_stock_price_data.csv",
    "merged_data": "sentiment_dashboard_data/05_final_merged_data.csv",
}


@st.cache_data
def load_all_data():
    data = {}
    for name, rel in {**AGENT_FILES, **SENTIMENT_FILES}.items():
        path = os.path.join(ROOT, rel)
        if os.path.exists(path):
            data[name] = pd.read_csv(path)
    if "merged_data" in data:
        data["merged_data"]["date"] = pd.to_datetime(data["merged_data"]["date"])
    if "trade_log" in data:
        data["trade_log"]["timestamp"] = pd.to_datetime(data["trade_log"]["timestamp"], errors="coerce")
    return data


data = load_all_data()
has_agent = all(k in data for k in AGENT_FILES)
has_sent = "merged_data" in data

st.sidebar.title("Dashboard Navigation")
page = st.sidebar.radio("Go to", ["Introduction", "DRL Agent Performance", "Trade Log Simulation",
                                  "Sentiment & Price Analysis", "Sentiment Signal Analysis"])

selected_tickers, available_tickers = [], []
if has_sent:
    st.sidebar.markdown("---")
    st.sidebar.header("Filters")
    available_tickers = sorted(data["merged_data"]["ticker"].unique())
    selected_tickers = st.sidebar.multiselect("Select Ticker(s)", options=available_tickers,
                                              default=available_tickers[:1])

st.title("AI in Finance – Smart Portfolio Optimization using DRL")


def need(ok, cmd):
    if not ok:
        st.warning(f"No data yet. Run `{cmd}` from the repo root first.")
        st.stop()


# ------------------------------------------------------------------ Introduction
if page == "Introduction":
    st.header("Project Overview")
    st.markdown("""
    A **Deep Reinforcement Learning** agent allocates capital across several stocks using
    hourly bars and technical indicators (RSI, MACD, Bollinger Bands, OBV), deciding once a day.
    Financial-news sentiment is scored separately with **FinBERT**.

    **Agent:** custom TensorFlow actor-critic (TD3-style: twin critics, target networks,
    target-policy smoothing, delayed actor updates, experience replay).
    **Evaluation:** chronological train / validation / test split. On data it never trained on,
    the agent is compared, after costs, with buy & hold and with a passive portfolio holding
    the same average fraction in stocks.
    """)
    with st.expander("Team & contributions"):
        st.markdown("""
        - **Praneeth**: DRL agent (TensorFlow actor-critic)
        - **Chinmay**: Environment design & reward function
        - **Naman**: Sentiment module using FinBERT
        - **Himanshu**: Streamlit dashboard & integration
        """)

# ------------------------------------------------------------------ Agent performance
elif page == "DRL Agent Performance":
    need(has_agent, "python agents/train.py")
    ts_df, test_df, log = data["training_summary"], data["test_summary"], data["trade_log"]
    st.header("Out-of-sample results (after costs)")
    st.dataframe(test_df.round(3), width="stretch")

    agent_row = test_df[test_df["strategy"].str.contains("agent") & test_df["strategy"].str.contains("test")]
    bh_row = test_df[test_df["strategy"].str.contains("Buy") & test_df["strategy"].str.contains("test")]
    if len(agent_row) and len(bh_row):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Agent test return", f"{agent_row['total_return_pct'].iloc[0]:.2f}%",
                  f"{agent_row['total_return_pct'].iloc[0] - bh_row['total_return_pct'].iloc[0]:.2f}% vs B&H")
        c2.metric("Agent Sharpe", f"{agent_row['sharpe'].iloc[0]:.2f}")
        c3.metric("Agent max drawdown", f"{agent_row['max_drawdown_pct'].iloc[0]:.2f}%")
        c4.metric("Buy & hold test return", f"{bh_row['total_return_pct'].iloc[0]:.2f}%")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=log["timestamp"], y=log["net_worth"], name="DRL agent"))
    fig.add_trace(go.Scatter(x=log["timestamp"], y=log["benchmark_net_worth"], name="Equal-weight buy & hold",
                             line=dict(dash="dot")))
    fig.update_layout(title="Test period: net worth", yaxis_title="Net worth ($)")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Training")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=ts_df["episode"], y=ts_df["portfolio_return_pct"], name="Train episode return %"))
    if "val_return_pct" in ts_df:
        v = ts_df.dropna(subset=["val_return_pct"])
        fig2.add_trace(go.Scatter(x=v["episode"], y=v["val_return_pct"], name="Validation return %", mode="lines+markers"))
    fig2.update_layout(xaxis_title="Episode", yaxis_title="Return (%)")
    st.plotly_chart(fig2, width="stretch")

# ------------------------------------------------------------------ Trade log
elif page == "Trade Log Simulation":
    need(has_agent, "python agents/train.py")
    log = data["trade_log"]
    step = st.slider("Scrub through the test period", 0, len(log) - 1, 0)
    row = log.iloc[step]
    c1, c2, c3 = st.columns(3)
    c1.metric("Timestamp", "N/A" if pd.isna(row["timestamp"]) else str(row["timestamp"]))
    c2.metric("Net worth", f"${row['net_worth']:,.2f}")
    c3.metric("Cash", f"${row['cash_balance']:,.2f}")
    value_cols = [c for c in log.columns if c.startswith("value_")]
    action_cols = [c for c in log.columns if c.startswith("action_")]
    c1, c2 = st.columns(2)
    with c1:
        labels = [c.replace("value_", "") for c in value_cols] + ["Cash"]
        vals = list(row[value_cols]) + [row["cash_balance"]]
        st.plotly_chart(go.Figure(go.Pie(labels=labels, values=vals, hole=.3)).update_layout(
            title="Current allocation"), width="stretch")
    with c2:
        st.plotly_chart(go.Figure(go.Bar(x=[c.replace("action_", "") for c in action_cols],
                                         y=list(row[action_cols]))).update_layout(
            title="Action (-1 = no position, +1 = max weight)", yaxis_range=[-1, 1]), width="stretch")
    fig = go.Figure(go.Scatter(x=log["step"], y=log["net_worth"], name="Agent"))
    fig.add_trace(go.Scatter(x=log["step"], y=log["benchmark_net_worth"], name="Buy & hold", line=dict(dash="dot")))
    fig.add_vline(x=step, line_dash="dash", line_color="red")
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ Sentiment vs price
elif page == "Sentiment & Price Analysis":
    need(has_sent, "python sentiment/generate_sentiment_csvs.py")
    if not selected_tickers:
        st.warning("Select at least one ticker in the sidebar.")
    else:
        df = data["merged_data"][data["merged_data"]["ticker"].isin(selected_tickers)]
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        for t in selected_tickers:
            d = df[df["ticker"] == t]
            if "Close" in d:
                fig.add_trace(go.Scatter(x=d["date"], y=d["Close"], name=f"{t} price"), secondary_y=False)
            fig.add_trace(go.Scatter(x=d["date"], y=d["score"], name=f"{t} sentiment", line=dict(dash="dot")),
                          secondary_y=True)
        fig.update_yaxes(title_text="Price ($)", secondary_y=False)
        fig.update_yaxes(title_text="Normalised sentiment", secondary_y=True)
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ Sentiment deep dive
elif page == "Sentiment Signal Analysis":
    need(has_sent and "agg_sentiment" in data and "raw_headlines" in data,
         "python sentiment/generate_sentiment_csvs.py")
    if not selected_tickers:
        st.warning("Select a ticker in the sidebar.")
    else:
        t = selected_tickers[0]
        agg = data["agg_sentiment"][data["agg_sentiment"]["ticker"] == t]
        if agg.empty:
            st.warning(f"No sentiment data for {t}")
        else:
            dates = sorted(agg["date"].unique())
            d = st.select_slider("Date", options=dates, value=dates[-1])
            day = agg[agg["date"] == d].iloc[0]
            c1, c2 = st.columns(2)
            c1.metric(f"Mean score on {d}", f"{day['score']:.3f}")
            c2.metric("Headlines", int(day["headline_count"]))
            raw = data["raw_headlines"]
            st.dataframe(raw[(raw["date"] == d) & (raw["ticker"] == t)][["headline", "score", "positive", "negative"]])
