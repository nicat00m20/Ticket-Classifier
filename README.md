# Ticket Classifier
Predicts the intent of a bank customer's message so it can be routed.
Uncertain tickets go to a human.

## Data
Banking77 (PolyAI): about 13,000 English messages, 77 intents.
15% of train is a stratified validation set. Duplicate and overlapping rows are removed from train.

## Results
| Model | Val macro F1 | Test macro F1 |
|---|---|---|
| TF-IDF + logistic regression | 0.888 | 0.890 |
| DistilBERT (5 epochs) | 0.911 | not evaluated |

With a confidence threshold of 0.44, the baseline routes 80.5% of test tickets
automatically with 95.7% accuracy.

The baseline is served: it is smaller and simpler. Speed was not compared.

## Error analysis
Weakest baseline classes are mostly transfer and top-up intents with similar wording.

## Limitations
- Messages are cleaner than real support tickets, English only.
- Off-topic text is forced into one of 77 intents; the threshold catches only some.
- Masking does not remove names or addresses.

## Run
Create the `predictions` table with `schema.sql`, then:

```bash
uv run python -m ticket_classifier.evaluate
docker build -t ticket-classifier .
docker run --rm -p 8000:8000 -e PGPASSWORD \
  -e DATABASE_URL=postgresql://USER@host.docker.internal:5432/tickets ticket-classifier
```

API docs: http://127.0.0.1:8000/docs
