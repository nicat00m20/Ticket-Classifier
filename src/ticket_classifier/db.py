import logging
import os

import psycopg

from ticket_classifier.privacy import mask

DATABASE_URL = os.getenv("DATABASE_URL")
MODEL_VERSION = "tfidf-logreg-v1"


def log_prediction(text, category, confidence, needs_human, latency_ms) -> None:
    if not DATABASE_URL:
        return
    try:
        with psycopg.connect(DATABASE_URL, connect_timeout=3) as conn:
            conn.execute(
                "INSERT INTO predictions (masked_text, category, confidence,"
                " needs_human, model_version, latency_ms)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                (mask(text), category, confidence, needs_human, MODEL_VERSION, latency_ms),
            )
    except psycopg.Error as error:
        # A logging problem must not break predictions
        logging.getLogger("uvicorn.error").warning("Could not log prediction: %s", error)
