from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/{}.csv"
RAW = Path(__file__).resolve().parents[2] / "data" / "raw"


def _load(name: str) -> pd.DataFrame:
    path = RAW / f"{name}.csv"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        pd.read_csv(URL.format(name)).to_csv(path, index=False)
    return pd.read_csv(path)


def _key(df: pd.DataFrame) -> pd.Series:
    """Normalized text, so case and spacing differences count as duplicates."""
    return df["text"].str.lower().str.split().str.join(" ")


def load_splits(seed: int = 42):
    train, test = _load("train"), _load("test")

    # Remove duplicates inside train, and train rows that also appear in test
    before = len(train)
    train = train[~_key(train).duplicated() & ~_key(train).isin(_key(test))]
    print(f"Removed {before - len(train)} duplicate/leaking train rows")

    train, val = train_test_split(
        train, test_size=0.15, stratify=train["category"], random_state=seed
    )
    return train, val, test
