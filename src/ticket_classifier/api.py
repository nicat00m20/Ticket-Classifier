from pathlib import Path
from time import perf_counter

import joblib
from fastapi import BackgroundTasks, FastAPI
from pydantic import BaseModel, Field

from ticket_classifier.db import log_prediction

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "baseline.joblib"

# Loaded once at startup, not on every request
bundle = joblib.load(MODEL_PATH)
model, threshold = bundle["model"], bundle["threshold"]

app = FastAPI(title="Ticket Classifier")


class Ticket(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class Prediction(BaseModel):
    category: str
    confidence: float
    needs_human: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(ticket: Ticket, tasks: BackgroundTasks) -> Prediction:
    start = perf_counter()
    proba = model.predict_proba([ticket.text])[0]
    best = proba.argmax()
    result = Prediction(
        category=model.classes_[best],
        confidence=round(float(proba[best]), 3),
        needs_human=bool(proba[best] < threshold),
    )
    latency_ms = (perf_counter() - start) * 1000
    # Saved after the response is sent, so the caller does not wait
    tasks.add_task(log_prediction, ticket.text, result.category,
                   result.confidence, result.needs_human, latency_ms)
    return result
