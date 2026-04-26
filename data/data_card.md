# Data Card — #22 LLM Synthetic Training Data

## Dataset composition
| Layer | Source | Rows | Schema |
|-------|--------|------|--------|
| Seeds | template generator (`src/synth_data_gen/data.py`) | 10,000 | `seed_id, text, label, source` |
| Generated | template-mutation augmentation | ≥ 50,000 | `gen_id, text, label, generator_pass, validator_score, accepted` |

## Labels
4 classes, balanced in the seed set:
- `billing` — invoice / payment / refund language
- `technical` — bug / crash / login / API errors
- `account` — profile / password / email / settings
- `other` — catch-all small talk / off-topic

## Field semantics
- `text` — single-line UTF-8, ≤ 60 tokens
- `label` — ground-truth class (seeds) or proposed class (generated)
- `validator_score` — mean of pass indicators across the four validators (0..1)
- `accepted` — boolean flag, true iff all four validators pass

## Known biases
- Vocabulary-controlled — the seed templates over-represent customer-service phrasing
- 4-class taxonomy is intentionally simple to make the uplift measurable
- No multilingual or code-switched data

## PII
None. Fully synthetic.

## Splits
- 8,000 train + 2,000 test (label-balanced) carved from seeds before augmentation
- Augmented rows added to train only; never to test

## Reproducing
```bash
python -m synth_data_gen.data    # writes to data/processed/{seeds.parquet, generated.parquet}
```
Deterministic with seed=42.

## Licensing
- All synthetic content is MIT (this repo).
