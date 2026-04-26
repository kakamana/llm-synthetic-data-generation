# Evaluation Plan — LLM Synthetic Training Data with Validators

## 1. Held-out test set
- 2,000 rows (label-balanced, 500 per class) carved from the seeds **before** augmentation.
- Never seen by the teacher, validators, or student.

## 2. Primary scorecard
| Configuration | macro-F1 | accuracy | rare-class F1 | data size |
|---|---|---|---|---|
| Seeds only | – | – | – | 8,000 train |
| Seeds + raw generated (no validator) | – | – | – | ≥ 58,000 |
| Seeds + accepted generated | – | – | – | ≥ 38,000 |

Targets: macro-F1 ≥ **0.83**, accuracy ≥ **0.85**, rare-class F1 ≥ **0.75**.

## 3. Validator pass-rate decomposition
For each validator (length / lang / schema / label) and per class, report:
- `pass_rate = accepted / candidates`
- a confusion matrix between `label_proposed` and `seed_teacher.predict(text)`

## 4. Ablation
- Drop length validator → measure pass-rate ↑ and student F1 change
- Drop label-consistency validator → measure noise injection
- Reduce per-class quota from 12,500 to 5,000 → confirm graceful degradation

## 5. Drift and stability
- Re-run `python -m synth_data_gen.data` with `seed=43` and `seed=44`; assert macro-F1 within ±0.005.

## 6. Operational metrics
- Generation throughput (rows / sec) on a single CPU
- p95 API latency for `POST /generate` with `n=50`

## 7. Deployment readiness checklist
- [ ] Notebooks 01–04 run end-to-end on `data/processed/`
- [ ] Student `student.pkl` saved; teacher `teacher.pkl` saved
- [ ] Validator pass-rate dashboard returned by API
- [ ] Downstream uplift estimate populated in `mlops/model_card.md`
