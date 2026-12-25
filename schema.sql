CREATE TABLE predictions (
    id            BIGSERIAL PRIMARY KEY,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    masked_text   TEXT NOT NULL,
    category      TEXT NOT NULL,
    confidence    REAL NOT NULL,
    needs_human   BOOLEAN NOT NULL,
    model_version TEXT NOT NULL,
    latency_ms    REAL NOT NULL,
    true_category TEXT
);
