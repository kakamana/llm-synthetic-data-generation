# Model Card — Synthetic Data Generator + Validator + Student

## Intended use
Bootstrap a labelled training set for a 4-class text classifier from a small seed set + an unlabelled candidate pool. Decision-aid for ML engineers; the validator stack is the source of truth for what enters the augmented training set.

## Training data
10,000 synthetic seeds + ≥ 50,000 generated candidates (see `data/data_card.md`). No external scraping.

## Model family
- **Teacher (production):** any hosted endpoint (e.g. GPT-4o-mini, Mistral-Large, Llama-3-Instruct).
- **Teacher (notebook fallback):** sklearn `LogisticRegression` over TF-IDF features trained on seeds.
- **Validators:** length / schema / language / label-consistency.
- **Student:** sklearn `LogisticRegression` over TF-IDF features, smaller capacity than teacher.

## Metrics (held-out test, to be filled)
| Metric | Target |
|--------|--------|
| Student macro-F1 | ≥ 0.83 |
| Validator pass-rate | ≥ 50% |
| Rare-class F1 | ≥ 0.75 |
| p95 `/generate` latency (n=50) | < 2 s |

## Limitations
- Vocabulary-controlled seeds → narrower than real customer text.
- Notebook fallback teacher cannot produce truly novel phrasing; only template-mutations.
- Single-language (English).

## Ethical considerations
- No PII; entirely synthetic.
- Vendor-neutral teacher avoids lock-in.
- Validator decisions are auditable per row.

## Retraining
- Retrain student when seed count grows ≥ 10% or pass-rate drops > 10 pts.

## Ownership
- DS lead: Asad
- Runbook: `mlops/runbook.md`
