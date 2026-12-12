"""
Builds the sentiment CSVs used by the Streamlit dashboard.

    python sentiment/generate_sentiment_csvs.py                       # last 7 days, default tickers
    python sentiment/generate_sentiment_csvs.py --days 5 --tickers AAPL MSFT
"""
import argparse
import os
import sys
from datetime import date, timedelta

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from a_fetch_data import fetch_news_for_ticker  # noqa: E402
from b_sentimental_model import analyze_sentiment_batch  # noqa: E402
from d_sentiment_loader import get_price_data  # noqa: E402
from e_normalize import normalize_sentiment  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tickers", nargs="+", default=["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"])
    p.add_argument("--days", type=int, default=7, help="Google News RSS only covers recent news")
    p.add_argument("--out-dir", default=os.path.join(ROOT, "sentiment_dashboard_data"))
    args = p.parse_args()

    end = date.today()
    start = end - timedelta(days=args.days)
    os.makedirs(args.out_dir, exist_ok=True)
    out = lambda name: os.path.join(args.out_dir, name)

    print(f"[1/5] Fetching news {start} -> {end} for {args.tickers}")
    rows = []
    for t in args.tickers:
        items = fetch_news_for_ticker(t, start, end)
        print(f"  {t}: {len(items)} headlines")
        rows += [dict(it, ticker=t) for it in items]
    if not rows:
        sys.exit("No news found.")
    headlines = pd.DataFrame(rows)
    print("  scoring with FinBERT ...")
    raw = pd.concat([headlines, pd.DataFrame(analyze_sentiment_batch(headlines["headline"].tolist()))], axis=1)
    raw.to_csv(out("01_raw_headlines_with_sentiment.csv"), index=False)

    print("[2/5] Aggregating by day")
    daily = raw.groupby(["date", "ticker"]).agg(
        score=("score", "mean"), positive=("positive", "mean"),
        negative=("negative", "mean"), headline_count=("headline", "count")).reset_index()
    daily.to_csv(out("02_daily_aggregated_sentiment.csv"), index=False)

    print("[3/5] Normalising")
    norm = normalize_sentiment(daily.copy())
    norm.to_csv(out("03_normalized_daily_sentiment.csv"), index=False)

    print("[4/5] Fetching daily prices")
    prices = get_price_data(args.tickers, start.isoformat(), (end + timedelta(days=1)).isoformat())
    if not prices.empty:
        prices["date"] = pd.to_datetime(prices["date"]).dt.date.astype(str)
    prices.to_csv(out("04_stock_price_data.csv"), index=False)

    print("[5/5] Merging")
    norm["date"] = pd.to_datetime(norm["date"]).dt.date.astype(str)
    merged = norm.merge(prices, on=["date", "ticker"], how="left") if not prices.empty else norm
    merged.to_csv(out("05_final_merged_data.csv"), index=False)
    print(f"Done -> {args.out_dir}")


if __name__ == "__main__":
    main()
