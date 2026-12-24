from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from ticket_classifier.data import load_splits

MODELS = Path(__file__).resolve().parents[2] / "models"
TARGET = 0.95  # accuracy we want on automatically routed tickets


def predict(model, df):
    proba = model.predict_proba(df["text"])
    pred = model.classes_[proba.argmax(axis=1)]
    return pred, proba.max(axis=1), pred == df["category"].to_numpy()


def main() -> None:
    train, val, test = load_splits()
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(alpha=0.1, max_iter=2000),
    ).fit(train["text"], train["category"])

    # Threshold: the lowest one that reaches the target on VALIDATION
    _, conf, correct = predict(model, val)
    threshold = next(
        (t for t in np.arange(0, 1, 0.01)
         if (conf >= t).any() and correct[conf >= t].mean() >= TARGET),
        None,
    )
    if threshold is None:
        raise SystemExit("No threshold reaches the target")
    print(f"Threshold: {threshold:.2f}")

    # Test: report only, change nothing based on these numbers
    pred, conf, correct = predict(model, test)
    auto = conf >= threshold
    print(f"Test macro F1:        {f1_score(test['category'], pred, average='macro'):.3f}")
    print(f"Test accuracy:        {accuracy_score(test['category'], pred):.3f}")
    print(f"Auto-routed:          {auto.mean():.1%}")
    print(f"Accuracy when routed: {correct[auto].mean():.3f}")

    MODELS.mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": float(threshold)}, MODELS / "baseline.joblib")


if __name__ == "__main__":
    main()
