from __future__ import annotations

from text_analyzer.sentiment import SentimentRow


def train_predictive_model(
    rows: list[SentimentRow],
    response_times: list[float | None],
) -> tuple[object, str]:
    """Train a RandomForestClassifier on non-leaking VADER/latency/length features.

    Predicts whether a message has positive TextBlob polarity (> 0.05) without
    including polarity itself in the feature matrix.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report
    from sklearn.model_selection import train_test_split

    features: list[list[float]] = []
    labels: list[int] = []
    for row, rt in zip(rows, response_times):
        if rt is None:
            continue
        features.append([row.pos, row.neg, row.neu, float(row.word_count), float(rt)])
        labels.append(1 if row.polarity > 0.05 else 0)

    if len(features) < 10:
        raise ValueError(
            f"Need at least 10 reply samples with response times to train (got {len(features)})."
        )
    if len(set(labels)) < 2:
        raise ValueError("Training requires both positive and non-positive examples.")

    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, zero_division=0)
    return model, report
