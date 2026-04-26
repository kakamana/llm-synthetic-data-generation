"""Synthetic-data generators for the LLM teacher-student augmentation pipeline.

Outputs (under data/processed/):
    seeds.parquet      10,000 label-balanced examples
    generated.parquet  >= 50,000 candidates with validator decisions
    test.parquet       2,000 held-out test examples (label-balanced)

Run as a module:
    python -m synth_data_gen.data
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW = DATA_DIR / "raw"
PROCESSED = DATA_DIR / "processed"

LABELS = ["billing", "technical", "account", "other"]

# Vocabulary-controlled templates per class.
NOUNS = {
    "billing": [
        "invoice", "payment", "refund", "charge", "subscription",
        "credit card", "bill", "receipt", "discount code", "wire transfer",
        "VAT", "currency", "amount", "balance", "statement",
    ],
    "technical": [
        "login", "API", "crash", "error", "timeout",
        "bug", "endpoint", "response", "stack trace", "exception",
        "deployment", "build", "service", "module", "config",
    ],
    "account": [
        "profile", "password", "email address", "username", "settings",
        "two-factor", "permissions", "preferences", "phone number", "avatar",
        "consent", "notification", "subscription tier", "workspace", "role",
    ],
    "other": [
        "weather", "lunch", "holiday", "office", "lobby",
        "music", "coffee", "schedule", "anniversary", "birthday",
        "team event", "elevator", "parking", "gym", "festival",
    ],
}

VERBS = {
    "billing": [
        "could not be charged", "was refunded twice", "is missing on my statement",
        "shows the wrong amount", "bounced from my bank", "was double-billed",
        "needs a manual override", "was applied incorrectly",
    ],
    "technical": [
        "throws a 500 error", "times out after 30 seconds", "is failing intermittently",
        "returns the wrong payload", "crashes on submit", "blocks the deployment",
        "is broken on Safari", "stopped working this morning",
    ],
    "account": [
        "needs to be reset", "is showing yesterday's value", "cannot be saved",
        "rejects my new password", "lost my preferences", "won't accept the email",
        "is locked after three attempts", "did not receive the verification",
    ],
    "other": [
        "was lovely today", "is being moved", "smells suspicious",
        "needs decoration", "is fully booked", "ran out of cups",
        "ended early", "is around the corner",
    ],
}

CONNECTORS = ["please help", "any update", "very urgent",
              "thanks", "let me know", "appreciated", "see screenshot",
              "tried twice already"]

# Slight rephrasing variants used during candidate generation.
REPHRASE_PREFIX = ["", "hi team, ", "hello, ", "ticket: ", "fyi: "]
REPHRASE_SUFFIX = ["", " - thanks", " - regards", " (urgent)", " (low pri)"]


def _make_text(label: str, rng: np.random.Generator) -> str:
    """Build one labelled example by sampling vocab + connector."""
    noun = rng.choice(NOUNS[label])
    verb = rng.choice(VERBS[label])
    conn = rng.choice(CONNECTORS)
    return f"the {noun} {verb}, {conn}"


def make_seeds(n_per_class: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Build the label-balanced seed set."""
    rng = np.random.default_rng(seed)
    rows = []
    sid = 0
    for label in LABELS:
        for _ in range(n_per_class):
            rows.append(dict(
                seed_id=f"S{sid:06d}",
                text=_make_text(label, rng),
                label=label,
                source="template_v1",
            ))
            sid += 1
    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _augment_text(label: str, rng: np.random.Generator) -> str:
    """Create a candidate by template-mutation."""
    base = _make_text(label, rng)
    pre = rng.choice(REPHRASE_PREFIX)
    suf = rng.choice(REPHRASE_SUFFIX)
    # 30% chance to swap a single noun mid-sentence
    if rng.random() < 0.3:
        replacement = rng.choice(NOUNS[label])
        # naive word-level swap of the first noun
        toks = base.split()
        for i, t in enumerate(toks):
            if t in NOUNS[label]:
                toks[i] = replacement
                break
        base = " ".join(toks)
    return f"{pre}{base}{suf}".strip()


def make_candidates(n_per_class: int = 12500, seed: int = 43) -> pd.DataFrame:
    """Build the candidate pool (>= 50k rows total)."""
    rng = np.random.default_rng(seed)
    rows = []
    gid = 0
    for label in LABELS:
        for _ in range(n_per_class):
            rows.append(dict(
                gen_id=f"G{gid:07d}",
                text=_augment_text(label, rng),
                label=label,
                generator_pass=1,   # 1 = candidate produced; validators decide acceptance
            ))
            gid += 1
    return pd.DataFrame(rows)


def hold_out_test(seeds: pd.DataFrame, n_per_class: int = 500, seed: int = 44) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve a label-balanced 2,000-row test set from seeds; return (train_seeds, test)."""
    rng = np.random.default_rng(seed)
    test_idx = []
    for label in LABELS:
        idx = seeds.index[seeds["label"] == label].to_numpy()
        chosen = rng.choice(idx, size=n_per_class, replace=False)
        test_idx.extend(chosen.tolist())
    test = seeds.loc[test_idx].reset_index(drop=True)
    train_seeds = seeds.drop(index=test_idx).reset_index(drop=True)
    return train_seeds, test


def write_all(seeds_per_class: int = 2500, candidates_per_class: int = 12500) -> dict:
    """End-to-end generator. Writes parquet + CSV mirrors."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    seeds = make_seeds(n_per_class=seeds_per_class)
    train_seeds, test = hold_out_test(seeds, n_per_class=500)
    candidates = make_candidates(n_per_class=candidates_per_class)
    # Persist
    seeds.to_parquet(PROCESSED / "seeds.parquet", index=False)
    train_seeds.to_parquet(PROCESSED / "train_seeds.parquet", index=False)
    test.to_parquet(PROCESSED / "test.parquet", index=False)
    candidates.to_parquet(PROCESSED / "generated.parquet", index=False)
    seeds.to_csv(PROCESSED / "seeds.csv", index=False)
    test.to_csv(PROCESSED / "test.csv", index=False)
    return dict(
        seeds=len(seeds),
        train_seeds=len(train_seeds),
        test=len(test),
        candidates=len(candidates),
    )


if __name__ == "__main__":
    counts = write_all()
    print(f"wrote rows: {counts}")
