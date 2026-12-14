# Experiment log

This page reconstructs the main experimental path from saved tuning tables, project files, and the development transcript. Values marked `~` were reported during the workflow but are not backed by a complete scorer artifact in this repository.

## At a glance

| Start | Final | Main turning points |
|---:|---:|---|
| ~0.707 | **0.8541** | Label repair → contrast directions → domain matching → `L3/L9/L15` → hidden-state norms |

<p align="center">
  <img src="assets/progress.png" alt="Public PR-AUC experiment progression" width="100%">
</p>

## Main progression

| ID | Hypothesis / change | Public PR-AUC | Evidence status | Decision |
|---|---|---:|---|---|
| E00 | Heuristic string-match labels + simple classifier | ~0.707 | Transcript | Rejected: target captured formatting and verbosity |
| E01 | 4,001 judge-labeled examples + uncertainty/probe features | ~0.77–0.80 | Transcript | Useful foundation; supervision improved substantially |
| E02 | Logistic regression over scalars, PCA probes, and contrast features | 0.7989 | Saved tuning table | Kept: linear model generalized better than trees |
| E03 | Late-layer probe search around `L20/L25` | 0.8202 | Transcript/config history | Kept temporarily; later superseded |
| E04 | Domain-matched generated data for contrast directions | 0.8346 | Transcript | Kept: reduced train/benchmark geometry mismatch |
| E05 | Broader early/middle layer sweep | 0.8493 | Transcript/final config history | Kept: `L3/L9/L15` became best layer set |
| E06 | Add L2 norms; PCA `32+16`, weight `1`, `C=.07` | **0.8541** | Transcript/final config | Final reported public configuration |

## Included tuning evidence

The repository preserves three historical result tables under [`experiments/results/`](../experiments/results/):

| File | What it contains |
|---|---|
| `tune_v2_results.csv` | Classifier and feature-family sweep |
| `tune_v3_stacking_results.csv` | Stacking and standalone probe experiments |
| `tune_final_results.csv` | Late-layer, PCA, and ablation sweep |

For example, `tune_v2_results.csv` records `0.7988626` public PR-AUC for logistic regression with scalars, PCA `32+16`, and contrast features. `tune_final_results.csv` records late-layer variants around `0.815`. The later `0.8493/0.8541` sweeps survive in the transcript and final configuration edits rather than a complete scorer export.

## Negative-result matrix

| Experiment | Expected | Observed | Interpretation |
|---|---|---|---|
| Uncertainty only | Cheap standalone detector | Plateau near ~0.79–0.80 | Confident hallucinations limit output probabilities |
| LightGBM | Nonlinear feature interactions | High train score, weaker public score | Learned corpus artifacts |
| MLP probe | Better latent decision surface | No robust gain | Dataset noise/size did not support capacity |
| Self-consistency | Detect unstable facts | No improvement worth runtime | Multiple generations were inefficient |
| Hidden-state consistency | Find unstable internal states | Weak | Added variance rather than separation |
| MoE router features | Expose expert-routing uncertainty | Weaker than probes | No clean standalone signal |
| Logit lens | Read intermediate beliefs | Limited gain | Intermediate distributions were noisy |
| All-layer concatenation | Use all information | Worse than selected layers | Redundancy and domain-specific variance |
| Stacking / blends | Combine complementary errors | No robust gain | Base models were too correlated |
| Cross-layer interactions | Capture dynamics | Regressed | Hand-built interactions added noise |
| Per-token expansion | Preserve local patterns | Matched, did not exceed `0.8541` | Aggregates were sufficient |
| Multiple SVD directions | Capture multi-axis separation | No stable gain | Leading centroid direction dominated |
| Complete relabeling | Improve logical correctness | Worse benchmark alignment | Judge-policy mismatch mattered |

## Invalid or discarded path

A public-label contrast direction reached approximately `0.85` during development. Because it used labels from the development benchmark to construct predictive features, it was removed from the legitimate solution. It remains documented to preserve the research history, not as a valid result.

## Final configuration

```json
{
  "probe_layers": [3, 9, 15],
  "n_uncertainty_scalars": 18,
  "pca_first_token": 32,
  "pca_mean_token": 16,
  "logistic_regression_C": 0.07,
  "synthetic_weight": 1,
  "add_hidden_state_norms": true,
  "reported_public_pr_auc": 0.8541
}
```

The exact feature dimension is **174**, not 198. The earlier 198-feature count corresponds to a `32+24` PCA variant with norms.
