# Feasibility Study — LLM Synthetic Training Data with Validators

## 1. Data feasibility
- **Seeds:** 10,000 label-balanced examples drawn from a vocabulary-controlled template generator (`src/synth_data_gen/data.py`). Schema: `seed_id, text, label, source`.
- **Generated:** ≥ 50,000 augmented rows produced by the teacher (production: hosted endpoint; notebook: sklearn `LogisticRegression` over template variations). Schema: `gen_id, text, label, generator_pass, validator_score, accepted`.
- **No PII** — purely synthetic.
- **Reproducibility:** seeded RNG; running `python -m synth_data_gen.data` regenerates identical parquet.

## 2. Technical feasibility
- **Algorithmic shortlist (production):**
  - Teacher: any hosted endpoint (e.g. GPT-4o-mini, Mistral-Large, Llama-3-Instruct)
  - Student: TF-IDF + sklearn `LogisticRegression` / `LinearSVC`
  - Validators: programmatic Python rules — length, language detect, schema-match, label-consistency self-check
- **Algorithmic shortlist (notebook fallback):**
  - Teacher: sklearn `LogisticRegression` trained on seeds — used to label augmented `make_classification`-style template variations
  - Student: smaller sklearn model (e.g. `LogisticRegression` with reduced regularization / fewer features)
  - Validators: identical Python rules
- **Compute:** runs comfortably on a single CPU; full augmentation completes in under 60 seconds.

## 3. Economic feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1× small container (API + UI) | ~$8 |
| Generation calls (production) | bursty; capped by validator pass-rate |
| **Total minimum** | **~$8 / mo** |

Value: avoid 50k × $0.10 manual labels = **$5,000 saved per augmentation cycle**.

## 4. Operational feasibility
- **Retraining:** student retrained whenever seed count grows by ≥ 10% or validator pass-rate drops > 10 pts.
- **Monitoring:** validator pass-rate over time; per-class generation balance; downstream uplift on a fixed canary set.
- **Human-in-the-loop:** UI sample-preview lets data quality lead spot-check 20 random accepted + 20 rejected samples per batch.

## 5. Ethical / legal feasibility
- **Synthetic data only** — no scraped or proprietary text.
- **Vendor-neutral** — production teacher is configurable, not pinned to a single vendor.
- **Auditability:** every accepted sample stores its `validator_score` and the rules that passed/failed.

## 6. Recommendation
**Go.** Cost is trivial, downstream uplift is measurable, the validator stack is vendor-agnostic, and the notebook fallback keeps the pipeline portable into Dataiku DSS.
