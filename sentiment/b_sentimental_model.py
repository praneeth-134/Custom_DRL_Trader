# b_sentimental_model.py
"""FinBERT (yiyanghkust/finbert-tone) headline sentiment.

BUG FIXED: this model's label order is {0: Neutral, 1: Positive, 2: Negative}.
The old code assumed [negative, neutral, positive], so "score" was actually
P(Negative) - P(Neutral). Labels are now read from model.config.id2label.
"""
import torch
from transformers import BertForSequenceClassification, BertTokenizer

MODEL_NAME = "yiyanghkust/finbert-tone"
_tokenizer = None
_model = None
_label_idx = None


def _load():
    global _tokenizer, _model, _label_idx
    if _model is None:
        _tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
        _model = BertForSequenceClassification.from_pretrained(MODEL_NAME)
        _model.eval()
        _label_idx = {v.lower(): int(k) for k, v in _model.config.id2label.items()}
    return _tokenizer, _model, _label_idx


def analyze_sentiment_batch(texts, batch_size=32):
    tokenizer, model, li = _load()
    results = []
    for i in range(0, len(texts), batch_size):
        batch = list(texts[i:i + batch_size])
        inputs = tokenizer(batch, return_tensors="pt", truncation=True, max_length=128, padding=True)
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=1)
        for p in probs:
            pos, neg, neu = p[li["positive"]].item(), p[li["negative"]].item(), p[li["neutral"]].item()
            results.append({"negative": neg, "neutral": neu, "positive": pos, "score": pos - neg})
    return results


def analyze_sentiment(text):
    return analyze_sentiment_batch([text])[0]
