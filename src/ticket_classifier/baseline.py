import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import make_pipeline

from ticket_classifier.data import load_splits


def main() -> None:
    train, val, _ = load_splits()  # test stays untouched until the end

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(alpha=0.1, max_iter=2000),
    )
    model.fit(train["text"], train["category"])
    pred = model.predict(val["text"])

    print(f"train={len(train)} val={len(val)}")
    print(f"Train macro F1: {f1_score(train['category'], model.predict(train['text']), average='macro'):.3f}")
    print(f"Val macro F1:   {f1_score(val['category'], pred, average='macro'):.3f}")

    report = pd.DataFrame(classification_report(val["category"], pred, output_dict=True)).T
    print("\nWorst 5 classes:")
    print(report.iloc[:-3].sort_values("f1-score").head(5).round(2))

    errors = pd.DataFrame({"true": val["category"], "pred": pred})
    errors = errors[errors["true"] != errors["pred"]]
    print("\nMost common confusions:")
    print(errors.value_counts().head(5))


if __name__ == "__main__":
    main()
