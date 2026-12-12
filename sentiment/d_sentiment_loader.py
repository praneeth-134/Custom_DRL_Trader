# d_sentiment_loader.py
"""
BUG FIXED: the old version took load_sp500_ticker_list()[:N], i.e. the first N
S&P 500 companies alphabetically (MMM, AOS, ABT, ...), NOT the stocks the agent
trades. Tickers are now passed in explicitly.
"""
import pandas as pd
import yfinance as yf

from a_fetch_data import fetch_news_for_ticker
from c_aggregate import aggregate_sentiments


def build_sentiment_df(tickers, start_date, end_date):
    all_data = []
    for ticker in tickers:
        news = fetch_news_for_ticker(ticker, start_date, end_date)
        if not news:
            print(f"  [no news] {ticker}")
            continue
        agg = aggregate_sentiments(news)
        agg["ticker"] = ticker
        all_data.append(agg)
    if not all_data:
        return pd.DataFrame(columns=["date", "score", "positive", "negative", "headline_count", "ticker"])
    df = pd.concat(all_data, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def get_price_data(tickers, start_date, end_date):
    """Daily OHLCV in long format: one row per (date, ticker)."""
    records = []
    for ticker in tickers:
        df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=True)
        if df.empty:
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index().rename(columns={"Date": "date"})
        df["ticker"] = ticker
        records.append(df)
    return pd.concat(records, ignore_index=True) if records else pd.DataFrame()
