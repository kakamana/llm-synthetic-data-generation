# Data Sources — #22 LLM Synthetic Training Data

## Primary
| # | Source | URL | Use | License |
|---|--------|-----|-----|---------|
| 1 | Synthetic seed generator | `src/synth_data_gen/data.py` | 10,000 label-balanced seed examples | MIT |
| 2 | Synthetic augmentation generator | `src/synth_data_gen/data.py` | ≥ 50,000 generated candidates | MIT |

## Secondary / reference
| Source | URL | Use |
|--------|-----|-----|
| Snorkel programming model | https://www.snorkel.org/ | Weak-supervision validator design |
| ICLR self-training literature | – | Teacher-student loop intuition |

## Synthetic generation
The seed and generated datasets are produced entirely by `src/synth_data_gen/data.py` from vocabulary-controlled templates. No external scraping, no proprietary text, no PII.

## How to download
Nothing to download — run:
```bash
python -m synth_data_gen.data
```
This writes:
- `data/processed/seeds.parquet`   (10,000 rows)
- `data/processed/generated.parquet`  (≥ 50,000 rows)
- `data/processed/test.parquet`    (2,000 rows held out)

## Attribution
If you publish results using this pipeline, please cite the project repo.
