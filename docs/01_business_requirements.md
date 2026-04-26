# Business Requirements — LLM Synthetic Training Data with Validators

## 1. Problem Statement
A product team building a 4-class text-classification system (e.g. ticket triage: `billing | technical | account | other`) has a **small labelled seed set** (~10k) and a **large pool of unlabelled traffic**. Manual labelling of 50k+ rows is too slow and too expensive. The team wants a **teacher-student augmentation pipeline** that uses a generative model to expand seeds into a large filtered training set — provably moving the downstream classifier metric — and that the data team can audit through a sample-preview + quality dashboard.

## 2. Stakeholders
| Role | Interest | Success criterion |
|------|----------|-------------------|
| ML Engineer | Higher student-model F1 | ≥ 10 pt macro-F1 lift over seeds-only |
| Data Quality Lead | Trustworthy augmented data | Validator pass-rate ≥ 50% with auditable rules |
| Product Manager | Faster iteration on new labels | New label class bootstrapped in < 1 day |
| Compliance | No unsafe / off-topic generations | 100% of accepted samples pass validator suite |

## 3. Business Objectives
1. **Bootstrap a 60k-row labelled training set** (10k seeds + ≥ 50k generated, filtered).
2. **Lift student macro-F1 by ≥ 10 points** over a seeds-only baseline.
3. **Validator pass-rate ≥ 50%** so the generation budget is not wasted.
4. **Per-class uplift transparency** so rare-class gains are visible (rare-class F1 ≥ 0.75).

## 4. KPIs
| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| Student macro-F1 | held-out test set | ≥ 0.83 | 0.71 |
| Validator pass-rate | accepted / generated | ≥ 50% | n/a |
| Rare-class F1 | minority class F1 | ≥ 0.75 | 0.55 |
| Generation throughput | samples / minute (notebook) | ≥ 2000 | n/a |

## 5. Scope
**In scope:** 4-class English text classification; programmatic validators (length, schema, language, label-consistency); teacher-student loop where the student is materially smaller than the teacher.
**Out of scope:** open-ended generation, multi-modal content, non-English text, RLHF / reward-model loops.

## 6. Constraints & Assumptions
- **Vendor-neutral teacher** in production (any hosted endpoint).
- **Notebook stand-in** must run in Dataiku DSS — no external API calls; sklearn-only stack.
- **Reproducibility:** seeds + RNG fixed; the same `python -m synth_data_gen.data` produces identical parquet hashes.
- **Latency:** API `/generate` endpoint returns within 2s for a small `n` (≤ 50).

## 7. Risks
| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Validator too lenient → student degrades | Medium | High | Hold-out the validators on a labelled audit set; monitor pass-rate vs uplift |
| Label drift between teacher and seeds | Medium | High | Label-consistency validator (re-classify generated text with seed model) |
| Class imbalance amplified by teacher | Medium | Medium | Per-class generation quotas; rebalance after filter |
| Vendor lock-in | Low | Medium | Validators + schema-match are vendor-agnostic |
