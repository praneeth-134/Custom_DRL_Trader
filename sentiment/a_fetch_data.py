# a_fetch_data.py
"""Fetch recent news headlines per ticker from the Google News RSS feed.

Note: Google News RSS only returns roughly the most recent ~100 items, so it
cannot backfill months of history - use a short, recent date range.
"""
from datetime import datetime
from urllib.parse import quote_plus

import feedparser


def fetch_news_for_ticker(ticker, start_date, end_date):
    if isinstance(start_date, str):
        start_date = datetime.strptime(start_date, "%Y-%m-%d").date()
    if isinstance(end_date, str):
        end_date = datetime.strptime(end_date, "%Y-%m-%d").date()

    query = quote_plus(f"{ticker} stock")
    feed_url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
    feed = feedparser.parse(feed_url)

    news, seen = [], set()
    for entry in feed.entries:
        parsed = entry.get("published_parsed")
        if not parsed:
            continue
        pub_date = datetime(*parsed[:6]).date()
        title = entry.get("title", "").strip()
        if start_date <= pub_date <= end_date and title and title not in seen:
            seen.add(title)
            news.append({"date": pub_date.isoformat(), "headline": title})
    return news
