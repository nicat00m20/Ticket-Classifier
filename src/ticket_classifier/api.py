from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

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
def predict(ticket: Ticket) -> Prediction:
    proba = model.predict_proba([ticket.text])[0]
    best = proba.argmax()
    return Prediction(
        category=model.classes_[best],
        confidence=round(float(proba[best]), 3),
        needs_human=bool(proba[best] < threshold),
    )
