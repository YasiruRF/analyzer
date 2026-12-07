from __future__ import annotations

from dataclasses import dataclass

from text_analyzer.parser import ChatMessage


@dataclass(frozen=True)
class SentimentRow:
    message: ChatMessage
    polarity: float
    pos: float
    neg: float
    neu: float
    compound: float
    word_count: int


def _get_vader_analyzer():
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer

    try:
        return SentimentIntensityAnalyzer()
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
        return SentimentIntensityAnalyzer()


def score_text_polarity(text: str) -> float:
    """Compute TextBlob sentiment polarity in [-1.0, 1.0]."""
    from textblob import TextBlob

    return float(TextBlob(text).sentiment.polarity)


def analyze_messages(messages: list[ChatMessage]) -> list[SentimentRow]:
    """Compute TextBlob polarity and VADER emotion scores for each message."""
    sia = _get_vader_analyzer()
    rows: list[SentimentRow] = []
    for msg in messages:
        scores = sia.polarity_scores(msg.message)
        rows.append(
            SentimentRow(
                message=msg,
                polarity=score_text_polarity(msg.message),
                pos=float(scores["pos"]),
                neg=float(scores["neg"]),
                neu=float(scores["neu"]),
                compound=float(scores["compound"]),
                word_count=len(msg.message.split()),
            )
        )
    return rows


def predict_outcome(
    rows: list[SentimentRow],
    friend_name: str,
    your_message: str,
    polarity_fn=None,
) -> str:
    """Estimate message reception from sentiment difference against friend's baseline."""
    scorer = polarity_fn or score_text_polarity
    your_sentiment = float(scorer(your_message))

    friend_rows = [r for r in rows if r.message.sender == friend_name]
    friend_avg = (
        sum(r.polarity for r in friend_rows) / len(friend_rows)
        if friend_rows
        else 0.0
    )
    diff = your_sentiment - friend_avg

    if diff > 0.1:
        return "The outcome is likely positive!"
    if diff < -0.1:
        return "The outcome is likely negative."
    return "The outcome is uncertain, it could go either way."
