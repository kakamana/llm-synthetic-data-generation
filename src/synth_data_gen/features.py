"""Feature engineering and validators for the synthetic-data pipeline."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

PLACEHOLDER_RE = re.compile(r"\{\{[^}]+\}\}")


def build_text_pipeline(max_features: int = 20000) -> Pipeline:
    """Standard TF-IDF pipeline used by both teacher and student."""
    return Pipeline(steps=[
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_features,
            min_df=2,
            sublinear_tf=True,
        )),
    ])


def length_validator(text: str, lo: int = 3, hi: int = 60) -> bool:
    n = len(text.split())
    return lo <= n <= hi


def schema_validator(text: str) -> bool:
    if "\n" in text or "\r" in text:
        return False
    if PLACEHOLDER_RE.search(text):
        return False
    if any(ord(c) < 32 for c in text):
        return False
    return True


def language_validator(text: str) -> bool:
    """Cheap English heuristic: ratio of ascii-letters and presence of stop-ish words."""
    if not text:
        return False
    letters = sum(c.isalpha() and ord(c) < 128 for c in text)
    if letters / max(len(text), 1) < 0.5:
        return False
    common = {"the", "a", "is", "and", "to", "of", "for", "on", "with", "in"}
    toks = set(text.lower().split())
    return len(common & toks) >= 1


def label_consistency_validator(
    text: str,
    proposed_label: str,
    teacher,
    threshold: float = 0.6,
) -> tuple[bool, float]:
    """Re-classify with the seed-trained teacher; return (pass, max_proba)."""
    proba = teacher.predict_proba([text])[0]
    classes = teacher.classes_
    top_idx = int(np.argmax(proba))
    return (classes[top_idx] == proposed_label and proba[top_idx] >= threshold), float(proba[top_idx])


def validate_dataframe(
    df: pd.DataFrame,
    teacher,
    text_col: str = "text",
    label_col: str = "label",
) -> pd.DataFrame:
    """Apply all four validators row-wise; add `validator_score` and `accepted` columns."""
    out = df.copy()
    pass_len = out[text_col].apply(length_validator)
    pass_schema = out[text_col].apply(schema_validator)
    pass_lang = out[text_col].apply(language_validator)

    proba = teacher.predict_proba(out[text_col].tolist())
    classes = teacher.classes_
    top_idx = proba.argmax(axis=1)
    top_proba = proba.max(axis=1)
    pred_labels = classes[top_idx]
    pass_label = (pred_labels == out[label_col].values) & (top_proba >= 0.6)

    out["pass_length"] = pass_len.astype(int)
    out["pass_schema"] = pass_schema.astype(int)
    out["pass_language"] = pass_lang.astype(int)
    out["pass_label"] = pass_label.astype(int)
    out["validator_score"] = (
        out[["pass_length", "pass_schema", "pass_language", "pass_label"]]
        .mean(axis=1)
    )
    out["accepted"] = (out["validator_score"] == 1.0).astype(int)
    return out
