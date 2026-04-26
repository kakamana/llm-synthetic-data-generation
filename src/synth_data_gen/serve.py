"""Inference + generation wrapper used by the FastAPI layer."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import models
from .data import LABELS, _augment_text
from .features import validate_dataframe


@lru_cache(maxsize=1)
def _load_artifacts() -> dict:
    return dict(
        teacher=models.load("teacher.pkl"),
        student=models.load("student.pkl"),
        baseline=models.load("student_baseline.pkl"),
    )


def generate_samples(n: int = 50, label: str | None = None, seed: int = 0) -> pd.DataFrame:
    """Produce candidate texts (vendor-neutral; uses local template generator)."""
    rng = np.random.default_rng(seed)
    rows = []
    labels = [label] * n if label in LABELS else [
        rng.choice(LABELS) for _ in range(n)
    ]
    for i, lab in enumerate(labels):
        rows.append(dict(
            gen_id=f"GEN{i:05d}",
            text=_augment_text(lab, rng),
            label=lab,
        ))
    return pd.DataFrame(rows)


def validate_and_score(candidates: pd.DataFrame) -> pd.DataFrame:
    art = _load_artifacts()
    return validate_dataframe(candidates, art["teacher"])


def downstream_uplift_estimate() -> float:
    """Static-cached estimate written by the training pipeline.

    In a real deployment we'd persist this in a sidecar; here we recompute
    on the fly from the held-out test set if the artifacts are present.
    """
    art = _load_artifacts()
    proc = Path(__file__).resolve().parents[2] / "data" / "processed"
    if not (proc / "test.parquet").exists():
        return 0.0
    test = pd.read_parquet(proc / "test.parquet")
    base = float((art["baseline"].predict(test["text"].tolist()) == test["label"]).mean())
    aug = float((art["student"].predict(test["text"].tolist()) == test["label"]).mean())
    return aug - base


def run_generation(n: int = 50, label: str | None = None) -> dict:
    candidates = generate_samples(n=n, label=label)
    scored = validate_and_score(candidates)
    pass_rate = float(scored["accepted"].mean())
    return dict(
        samples=scored.head(20).to_dict(orient="records"),
        n_generated=int(len(scored)),
        n_accepted=int(scored["accepted"].sum()),
        quality_pass_rate=pass_rate,
        downstream_uplift_estimate=downstream_uplift_estimate(),
    )
