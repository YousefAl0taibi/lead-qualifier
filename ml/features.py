import pandas as pd
import numpy as np

NUMERIC_COLS = ["TotalVisits", "Total Time Spent on Website", "Page Views Per Visit"]
CATEGORICAL_COLS = [
    "Lead Origin", "Lead Source", "Last Activity",
    "Specialization", "What is your current occupation",
    "City",
]
TEXT_COLS = ["Last Notable Activity"] 
TARGET = "Converted"


def load_and_clean(df):
    keep = NUMERIC_COLS + CATEGORICAL_COLS + TEXT_COLS
    if TARGET in df.columns:
        keep = keep + [TARGET]
    df = df[[c for c in keep if c in df.columns]].copy()
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna("Unknown").astype(str)
    for col in TEXT_COLS:
        df[col] = df[col].fillna("").astype(str)
    df["notes_text"] = df[TEXT_COLS].agg(" ".join, axis=1).str.strip()
    return df


def build_features(df, embedder=None, feature_columns=None):
    numeric = df[NUMERIC_COLS].values

    cat = pd.get_dummies(df[CATEGORICAL_COLS], dummy_na=False)

    if feature_columns is not None:
        cat = cat.reindex(columns=feature_columns, fill_value=0)

    categorical = cat.values

    if embedder is not None:
        text_emb = embedder.encode(df["notes_text"].tolist(), show_progress_bar=True)
    else:
        text_emb = np.zeros((len(df), 0))

    X = np.hstack([numeric, categorical, text_emb])

    return X, list(cat.columns)