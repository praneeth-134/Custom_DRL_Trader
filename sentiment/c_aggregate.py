# c_aggregate.py
import pandas as pd

from b_sentimental_model import analyze_sentiment_batch


def aggregate_sentiments(news_list):
    """news_list = [{'date': ..., 'headline': ...}, ...] -> one row per date."""
    df = pd.DataFrame(news_list)
    scores = pd.DataFrame(analyze_sentiment_batch(df["headline"].tolist()))
    df = pd.concat([df.reset_index(drop=True), scores], axis=1)
    return df.groupby("date").agg(
        score=("score", "mean"),
        positive=("positive", "mean"),   # mean, not sum: sum just counts headlines
        negative=("negative", "mean"),
        headline_count=("headline", "count"),
    ).reset_index()
