# ticket-classifier

## Problem
Customer service workers handle tickets by category. The model predicts
each ticket's intent so it can be routed to the right people.

## Data
Banking77: about 13,000 short English banking messages, 77 intents.
Limitation: cleaner than real support tickets.

## Split and leakage risks
- Validation: 15% of train, stratified by label.
- Test: final evaluation only, never for tuning.
- Check for duplicate texts across splits.

## Metric and baseline
- Main metric: macro F1. Per-class precision and recall for error analysis.
- Baseline: TF-IDF + logistic regression.
- Low-confidence tickets go to a human (threshold chosen on validation).

## Results and error analysis
- Baseline (TF-IDF + logistic regression): val macro F1 0.888, train 0.999.
- Weakest classes are mostly transfer and top-up intents.
- DistilBERT (5 epochs): val macro F1 0.911, +0.023 over the baseline.
## Run
The model file is not in Git, so create it first:

```bash
uv run python -m ticket_classifier.evaluate
docker build -t ticket-classifier .
docker run --rm -p 8000:8000 ticket-classifier
```

API docs: http://127.0.0.1:8000/docs
