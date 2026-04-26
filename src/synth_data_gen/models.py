"""Teacher and student trainers for the synthetic-data pipeline.

The notebook fallback uses a sklearn `LogisticRegression` over TF-IDF features
for both teacher and student. In production the teacher is replaced by a hosted
endpoint, but the validator + student stack remain identical.

Run as:
    python -m synth_data_gen.models
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline

from .data import write_all, PROCESSED
from .features import validate_dataframe

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def make_text_clf(max_features: int = 20000, C: float = 1.0) -> Pipeline:
    return Pipeline(steps=[
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2), max_features=max_features,
            min_df=2, sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            C=C, class_weight="balanced", max_iter=1000, n_jobs=None,
        )),
    ])


def train_teacher(seeds: pd.DataFrame) -> Pipeline:
    """Train teacher on the full seed set."""
    teacher = make_text_clf(max_features=30000, C=1.5)
    teacher.fit(seeds["text"].tolist(), seeds["label"].tolist())
    return teacher


def train_student(train_df: pd.DataFrame) -> Pipeline:
    """Train student — smaller feature space than teacher."""
    student = make_text_clf(max_features=10000, C=1.0)
    student.fit(train_df["text"].tolist(), train_df["label"].tolist())
    return student


def evaluate(model: Pipeline, test: pd.DataFrame) -> dict:
    preds = model.predict(test["text"].tolist())
    return dict(
        macro_f1=float(f1_score(test["label"], preds, average="macro")),
        accuracy=float((preds == test["label"].values).mean()),
        report=classification_report(test["label"], preds, output_dict=True),
    )


def save(obj, name: str) -> Path:
    path = MODEL_DIR / name
    joblib.dump(obj, path)
    return path


def load(name: str):
    return joblib.load(MODEL_DIR / name)


def run_full_pipeline() -> dict:
    """Generate data → train teacher → validate candidates → train student → eval."""
    counts = write_all()
    seeds = pd.read_parquet(PROCESSED / "train_seeds.parquet")
    test = pd.read_parquet(PROCESSED / "test.parquet")
    candidates = pd.read_parquet(PROCESSED / "generated.parquet")

    teacher = train_teacher(seeds)
    save(teacher, "teacher.pkl")

    candidates_scored = validate_dataframe(candidates, teacher)
    candidates_scored.to_parquet(PROCESSED / "generated_scored.parquet", index=False)

    accepted = candidates_scored[candidates_scored["accepted"] == 1]
    pass_rate = float(candidates_scored["accepted"].mean())

    # Baseline: seeds-only
    baseline = train_student(seeds)
    base_eval = evaluate(baseline, test)
    save(baseline, "student_baseline.pkl")

    # Augmented: seeds + accepted
    augmented_train = pd.concat([
        seeds[["text", "label"]],
        accepted[["text", "label"]],
    ], ignore_index=True)
    student = train_student(augmented_train)
    aug_eval = evaluate(student, test)
    save(student, "student.pkl")

    summary = dict(
        counts=counts,
        validator_pass_rate=pass_rate,
        baseline=base_eval,
        augmented=aug_eval,
        macro_f1_uplift=aug_eval["macro_f1"] - base_eval["macro_f1"],
    )
    return summary


if __name__ == "__main__":
    summary = run_full_pipeline()
    print(
        f"pass_rate={summary['validator_pass_rate']:.3f} "
        f"baseline_F1={summary['baseline']['macro_f1']:.3f} "
        f"augmented_F1={summary['augmented']['macro_f1']:.3f} "
        f"uplift={summary['macro_f1_uplift']:.3f}"
    )
