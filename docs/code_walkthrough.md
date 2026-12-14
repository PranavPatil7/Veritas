# Code walkthrough

The public package is a cleaned reconstruction of the final research pipeline. The original hackathon implementation is preserved separately under `archive/original_submission/`.

## Core modules

| Module | Responsibility |
|---|---|
| `config.py` | Validates layer choices, PCA dimensions, direction sources, and the 174-feature contract |
| `data.py` | Loads CSV files, infers columns, validates binary labels, and summarizes datasets |
| `model_patches.py` | Applies compatibility patches required by the GigaChat/DeepSeek-V3 checkpoint |
| `extraction.py` | Runs the teacher-forced forward pass and collects boundary/mean hidden states |
| `uncertainty.py` | Computes the 18 aggregate logit-based uncertainty features |
| `cache.py` | Defines the `.npz` feature-cache schema and safe cache merging |
| `detector.py` | Fits PCA transforms, contrast directions, hidden-state norms, scaling, and logistic regression |
| `cli.py` | Exposes data inspection, verification, extraction, training, evaluation, and scoring commands |
| `verify.py` | Checks configs, data files, documentation, and optional feature artifacts |

## Training path

1. `guardian-truth extract` creates hidden-state caches from labeled CSV files.
2. `guardian-truth merge-caches` combines compatible training splits.
3. `guardian-truth train` fits PCA, contrast directions, the scaler, and logistic regression.
4. `guardian-truth evaluate` reports PR-AUC on a labeled cache.
5. `guardian-truth score` loads the target model and produces probabilities for new question/answer rows.

## Why the code is split this way

The hackathon version mixed architecture exploration, feature extraction, training, and inference in large scripts. The cleaned package separates them so that:

- CPU-only tests can validate the classifier without loading GigaChat;
- model-specific patches are isolated;
- feature-cache schemas are explicit;
- final and reduced-reproduction configs are versioned;
- missing competition artifacts cannot be silently substituted.

## Tests

The test suite checks configuration validation, uncertainty feature shape, data loading, cache compatibility, detector fit/save/load behavior, and repository verification. It intentionally avoids downloading the full GigaChat checkpoint.
