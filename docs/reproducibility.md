# Data and reproducibility

## What works from this repository

The repository includes the cleaned implementation, configs, labeled CSV files, public benchmark, tests, and historical tuning tables. On a normal Python environment you can validate the CPU-side code with:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
guardian-truth inspect-data
guardian-truth verify
```

## What requires the target model

Feature extraction and end-to-end scoring require:

- `ai-sage/GigaChat3-10B-A1.8B-bf16`;
- a compatible Transformers version;
- CUDA and enough GPU memory;
- trust of the checkpoint's remote code.

The forward-pass compatibility patches are isolated in `model_patches.py`.

## What is not included

Exact one-command reproduction of the reported `0.8541` is not possible from the public repository because the following artifacts are missing:

- the exact benchmark-matched synthetic corpus;
- the final synthetic labels;
- final hidden-state `.npz` caches;
- the private benchmark;
- an official scorer export.

The included `reproduction_without_synthetic.json` configuration supports a reduced experiment using only available data once feature caches are regenerated. It is **not** claimed to reproduce the final competition score.

## Artifact policy

Large caches and fitted `.joblib` bundles are excluded from Git through `.gitignore`. Their schemas are documented under `features/README.md` and `artifacts/README.md`.

## Evidence and limitations

See [Evidence map](evidence.md) for a claim-by-claim audit and [Experiment log](experiment_log.md) for leakage and development-set-overfitting caveats.
