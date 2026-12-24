from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from ticket_classifier.data import load_splits
from ticket_classifier.utils import get_device, set_seed

MODEL = "distilbert-base-uncased"
OUT = Path(__file__).resolve().parents[2] / "models" / "distilbert"
EPOCHS, BATCH, LR = 5, 32, 5e-5


def main() -> None:
    set_seed()
    device = get_device()
    train, val, _ = load_splits()  # test stays untouched

    labels = sorted(train["category"].unique())
    label2id = {name: i for i, name in enumerate(labels)}
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=len(labels), label2id=label2id,
        id2label=dict(enumerate(labels)),
    ).to(device)

    def collate(rows):
        texts, cats = zip(*rows)
        batch = tokenizer(list(texts), padding=True, truncation=True,
                          max_length=128, return_tensors="pt")
        batch["labels"] = torch.tensor([label2id[c] for c in cats])
        return batch

    def loader(df, shuffle):
        rows = list(zip(df["text"], df["category"]))
        return DataLoader(rows, batch_size=BATCH, shuffle=shuffle, collate_fn=collate)

    train_dl, val_dl = loader(train, True), loader(val, False)
    steps = EPOCHS * len(train_dl)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)

    best = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for batch in train_dl:
            loss = model(**batch.to(device)).loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item()

        model.eval()
        true, pred = [], []
        with torch.no_grad():
            for batch in val_dl:
                batch = batch.to(device)
                pred += model(**batch).logits.argmax(dim=1).tolist()
                true += batch["labels"].tolist()

        score = f1_score(true, pred, average="macro")
        print(f"epoch {epoch}: train loss {total / len(train_dl):.3f} | val macro F1 {score:.3f}")
        if score > best:
            best = score
            model.save_pretrained(OUT)
            tokenizer.save_pretrained(OUT)

    print(f"Best val macro F1: {best:.3f} (saved to {OUT})")


if __name__ == "__main__":
    main()
