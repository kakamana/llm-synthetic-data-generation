# LLM Synthetic Training Data with Validators

> **Bootstrap a 60,000-row labelled training set from 10,000 seeds — with quality filters that actually move the downstream metric.** A teacher-student augmentation pipeline: a teacher model expands seed examples, programmatic validators filter junk, and a smaller student model trained on the filtered output beats the seed-only baseline.

![Python](https://img.shields.io/badge/python-3.11-blue) ![scikit-learn](https://img.shields.io/badge/sklearn-1.4-orange) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688) ![Made in Dubai](https://img.shields.io/badge/made%20in-Dubai-black)

## Why this project
- Most "use an LLM to make training data" demos skip the boring half: **validation**. Without quality filters, generated data poisons the student model. This project makes the validators the headline.
- Teacher = any hosted endpoint (e.g. GPT-4o-mini, Mistral-Large, Llama-3-Instruct) in production; **the notebook fallback uses a sklearn `LogisticRegression` teacher trained on seeds** so it runs in Dataiku DSS without an API key.
- Built around a 4-class text-classification target with a label-balanced 10k seed set + ≥ 50k generated rows.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — Teacher-student + validators](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) · [Data sources](./data/data_sources.md)
- [Notebooks](./notebooks/) · [Source](./src/synth_data_gen/) · [API](./api/main.py) · [UI](./ui/app/page.tsx)
- [CLAUDE.md](./CLAUDE.md) — paste prompt to resume in this folder

## Headline results (target)

| Metric | Seeds-only baseline | + Generated + filtered | Target |
|---|---|---|---|
| Student macro-F1 | 0.71 | **0.83** | +12 pts |
| Student accuracy | 0.74 | **0.85** | +11 pts |
| Validator pass rate | n/a | **62%** | ≥ 50% |
| Downstream uplift on rare class | 0.55 | **0.78** | +23 pts |

## Quickstart
```bash
pip install -e ".[dev]"
python -m synth_data_gen.data         # writes seeds + generated parquet to data/processed/
jupyter lab notebooks/
uvicorn api.main:app --reload
cd ui && npm install && npm run dev
```

## Stack
Python · pandas · scikit-learn · FastAPI · Next.js · Tailwind · joblib · matplotlib · seaborn

## Author
Asad — MADS @ University of Michigan · Dubai HR
