<p align="center">
  <img src="docs/assets/hero.png" alt="Guardian of Truth — white-box hallucination detection for GigaChat" width="100%">
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="License: MIT" src="https://img.shields.io/badge/code%20license-MIT-2563EB">
  <img alt="Purple Hack 2026" src="https://img.shields.io/badge/Purple%20Hack%202026-2nd%20place-7C3AED">
</p>

<p align="center">
  <a href="docs/research_report.md"><strong>Research report</strong></a> ·
  <a href="docs/experiment_log.md"><strong>Experiments</strong></a> ·
  <a href="docs/code_walkthrough.md"><strong>Code</strong></a> ·
  <a href="docs/evidence.md"><strong>Evidence</strong></a> ·
  <a href="docs/reproducibility.md"><strong>Reproducibility</strong></a> ·
  <a href="README_RU.md"><strong>Русская версия</strong></a>
</p>

---

**Guardian of Truth** is a white-box detector of factual hallucinations in `ai-sage/GigaChat3-10B-A1.8B-bf16`. It reuses one teacher-forced model pass, extracts output uncertainty and internal representations, and predicts hallucination probability with a compact linear classifier.

I developed the Sber-track solution independently for **Purple Hack 2026**, where it placed **2nd**.

| Research question | Final approach | Reported outcome |
|---|---|---|
| Can factual errors be detected without retrieval or a second LLM at runtime? | Probe logits and hidden states from layers `3`, `9`, and `15` | Public-development PR-AUC **0.8541** |
| Can the detector fit the `<500 ms` overhead constraint? | PCA, six contrast projections, six state norms, logistic regression | **174 features** after one permitted model pass |
| What mattered most under noisy supervision and distribution shift? | Label repair, domain-matched data, layer ablations, negative-result analysis | Simpler linear model generalized best |

> [!IMPORTANT]
> `0.8541` is a historical **public-development** score. The exact final synthetic corpus, feature caches, and official scorer export are not included, so the repository does not claim one-command reproduction of that number.

## Research ownership

I conducted the full Sber-track research and implementation independently. This included:

- diagnosing the original label-noise failure and changing the data strategy;
- building and analyzing the labeled training splits;
- designing hidden-state, uncertainty, contrast-direction, and layer-sweep experiments;
- implementing and evaluating linear probes, tree models, MLP probes, consistency variants, and ablations;
- identifying `L3/L9/L15` and hidden-state norms as the strongest final representation set;
- selecting the final compact architecture under the competition runtime constraint;
- documenting negative results, evaluation leakage, limitations, and reproducibility gaps.

## Core idea

A language model can be confidently wrong, so token confidence alone is insufficient. The central experiment asks whether factual correctness is **linearly accessible inside the model's hidden-state geometry**.

<p align="center">
  <img src="docs/assets/pipeline.png" alt="Guardian of Truth inference architecture" width="100%">
</p>

The final vector combines:

- **18 uncertainty statistics** from answer-token logits;
- boundary and mean-answer representations from **layers 3, 9, and 15**;
- PCA coordinates for six probe spaces;
- one supervised **contrast projection** and one raw-state **L2 norm** per probe;
- standardized logistic regression with `C = 0.07`.

See [Architecture](docs/architecture.md) and [Code walkthrough](docs/code_walkthrough.md).

## Research trajectory

<p align="center">
  <img src="docs/assets/progress.png" alt="Public PR-AUC progression from 0.707 to 0.8541" width="100%">
</p>

| Finding | Evidence | Decision |
|---|---|---|
| **Label quality came first** | String-match supervision marked detailed correct answers as hallucinations | Rebuilt a 7,646-example judge-labeled corpus |
| **The useful signal was mostly linear** | LightGBM and MLP probes overfit while logistic regression generalized | Kept a compact linear detector |
| **Earlier layers won** | `L3/L9/L15` outperformed the initial `L20/L25` assumption | Adopted early and middle probes |
| **Synthetic data improved geometry** | Domain-matched examples helped contrast directions more than raw row count | Selected direction sources per representation |
| **Negative results narrowed the system** | Self-consistency, router features, stacking, all-layer vectors, and token expansions did not win | Removed unsupported complexity |

The complete path—including discarded approaches and an invalid public-label experiment—is in the [experiment log](docs/experiment_log.md).

## Quick start

### CPU-side repository checks

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

pytest
guardian-truth inspect-data
guardian-truth verify
```

### Rebuild the reduced experiment with GigaChat

Extract each included training split and merge the compatible caches:

```bash
guardian-truth extract \
  --config configs/reproduction_without_synthetic.json \
  --input data/training/training_data_labeled.csv \
  --output features/training_base.npz

guardian-truth extract \
  --config configs/reproduction_without_synthetic.json \
  --input data/training/training_data_labeled_hot.csv \
  --output features/training_hot.npz

guardian-truth extract \
  --config configs/reproduction_without_synthetic.json \
  --input data/training/training_data_labeled_subtle.csv \
  --output features/training_subtle.npz

guardian-truth merge-caches \
  --inputs features/training_base.npz features/training_hot.npz features/training_subtle.npz \
  --output features/training.npz
```

Extract the public-development cache, fit the reduced detector, and evaluate it:

```bash
guardian-truth extract \
  --config configs/reproduction_without_synthetic.json \
  --input data/bench/knowledge_bench_public.csv \
  --output features/public.npz

guardian-truth train \
  --config configs/reproduction_without_synthetic.json \
  --training-cache features/training.npz \
  --output artifacts/detector.joblib

guardian-truth evaluate \
  --artifact artifacts/detector.joblib \
  --cache features/public.npz
```

The reduced config uses only included data and does **not** claim to reproduce `0.8541`. Full extraction requires the GigaChat checkpoint and a suitable GPU.

## Evidence in the repository

| Evidence type | Location |
|---|---|
| Clean implementation | [`src/guardian_of_truth/`](src/guardian_of_truth/) |
| Unit and integration tests | [`tests/`](tests/) |
| Final and reduced configs | [`configs/`](configs/) |
| Three labeled training splits + public benchmark | [`data/`](data/) |
| Historical tuning tables | [`experiments/results/`](experiments/results/) |
| Competition-era implementation | [`archive/original_submission/`](archive/original_submission/) |
| Claim-by-claim audit | [`docs/evidence.md`](docs/evidence.md) |

## Reproducibility status

| Level | Status |
|---|---|
| Config, data-schema, feature-contract, training, serialization, and CLI tests | **Included and testable** |
| Regenerating features from included CSVs | **Requires GigaChat + GPU** |
| Reduced experiment without missing synthetic data | **Supported after cache extraction** |
| Exact final competition score | **Not self-contained** |

Read [Data and reproducibility](docs/reproducibility.md) before interpreting the benchmark claims.

<details>
<summary><strong>Repository map</strong></summary>

```text
.
├── src/guardian_of_truth/       # Clean extraction, training, evaluation, inference package
├── configs/                     # Final historical and reduced-reproduction configs
├── data/                        # Included labeled splits and public benchmark
├── experiments/results/         # Saved tuning tables
├── tests/                       # CPU-only tests
├── docs/                        # Research report, evidence, architecture, reproducibility
├── archive/original_submission/ # Competition-era code and notes
├── features/                    # Cache schema; large caches are not committed
├── artifacts/                   # Trained-artifact schema; binaries are not committed
└── pyproject.toml
```

</details>

## Documentation

- [Research report](docs/research_report.md) — full investigation from failed baseline to final probe
- [Experiment log](docs/experiment_log.md) — hypotheses, scores, decisions, and negative results
- [Architecture](docs/architecture.md) — exact 174-feature pipeline
- [Code walkthrough](docs/code_walkthrough.md) — what each module does
- [Evidence map](docs/evidence.md) — which claims are directly inspectable
- [Data and reproducibility](docs/reproducibility.md) — included and missing artifacts
- [Competition task](docs/competition_task.md) — constraints and evaluation setting

## Scope and limitations

- White-box access to the target model is required.
- Learned directions are model- and distribution-specific.
- Repeated public-set model selection creates development-set overfitting.
- Layer interpretations are empirical hypotheses, not mechanistic proofs.
- The system has not been validated as a domain-independent production monitor.

---

<p align="center"><sub>Research principle: measure, falsify, simplify, and document.</sub></p>
