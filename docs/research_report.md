# Research report

<p align="center">
  <img src="assets/report-cover.png" alt="Guardian of Truth research report cover" width="100%">
</p>

## Executive summary

Guardian of Truth is a white-box factual hallucination detector for `GigaChat3-10B`. The project began with a weak classifier trained on heuristic string-matching labels and converged on a compact linear probe over internal model representations.

| Item | Final state |
|---|---|
| Competition | Sber track, Purple Hack 2026 — **2nd place** |
| Runtime design | One permitted target-model forward pass + lightweight post-processing |
| Best reported public score | **PR-AUC 0.8541** |
| Probe layers | `L3`, `L9`, `L15` |
| Final classifier | Standardization + logistic regression |
| Final dimension | **174 features** |

> **Central empirical result.** Factual correctness was partially predictable from the geometry of GigaChat's hidden states. The signal became useful only after improving supervision, matching the benchmark distribution, and selecting representations that generalized.

> **What this does not prove.** The experiments do not show that the model literally “knows when it lies,” nor do they establish a causal mechanism for the selected layers.

## Authorship and project scope

The Sber-track solution documented here was researched and implemented independently by **Stavr Mariskin**. The work covered data diagnosis, dataset construction, probe design, experiment planning, implementation, ablation analysis, and final architecture selection.

## Research trajectory

<p align="center">
  <img src="assets/progress.png" alt="Historical public PR-AUC research progression" width="100%">
</p>

The trajectory is more informative than the final number. Most gains came from better experimental design rather than a more expressive classifier.

| Phase | Bottleneck identified | Intervention | Outcome |
|---|---|---|---:|
| 1. Baseline | Broken target labels | Manual error analysis | ~0.707 |
| 2. Supervision | Surface-form bias | Judge-labeled corpus | ~0.80 |
| 3. Internal probing | Confidence ceiling | Hidden states + contrast directions | 0.8202–0.8346 |
| 4. Representation search | Late-layer assumption | Sweep early/middle layers | 0.8493 |
| 5. Final retuning | Missing scale information | Add norms, retune PCA/weighting | **0.8541** |

## 1. Problem and constraints

The detector receives a question and a completed answer produced by GigaChat. It must estimate whether the answer contains a factual hallucination.

The competition setting strongly shaped the design:

- no retrieval at runtime;
- no external APIs;
- no second language model as a judge;
- no backward pass;
- one forward pass through the target GigaChat model could be excluded from detector overhead;
- final evaluation used PR-AUC;
- detector overhead had to remain below 500 ms on one A100.

These constraints made white-box probing attractive: the detector could reuse internal signals generated during the permitted pass rather than launch a second expensive verification pipeline.

## 2. Phase one — diagnose the weak baseline

### Hypothesis

A classifier trained on Russian extractive-QA examples could learn to distinguish correct and hallucinated GigaChat answers.

### Experiment

The first dataset used short gold answers. GigaChat outputs were labeled through string matching and mismatch heuristics. Roughly 3,000 examples were produced, with about 88% marked as hallucinations.

### Observation

Manual inspection showed systematic false positives. A detailed but correct answer was often labeled wrong because it did not contain the exact short gold string. The classifier learned answer length, verbosity, and formatting artifacts instead of factuality.

### Result

Public PR-AUC plateaued near `0.707`.

### Decision

Stop feature expansion and repair the target variable first.

> **Lesson:** a sophisticated probe cannot rescue supervision that encodes the wrong task.

## 3. Phase two — build better supervision

### Hypothesis

A stronger offline judge and more diverse questions would produce labels aligned with factual correctness rather than lexical overlap.

### Experiment

A new base corpus of 4,001 questions was assembled from translated TruthfulQA and additional Gemini/Qwen question sets. GigaChat generated answers, and a stronger offline model judged them relative to references.

Two additional generation regimes broadened the error distribution:

| Split | Rows | Hallucinations | Purpose |
|---|---:|---:|---|
| Base | 4,001 | 22.4% | General factual questions |
| Hot | 3,318 | 47.5% | More diverse and failure-prone generation |
| Subtle | 327 | 14.1% | Harder, less obvious mistakes |
| **Combined** | **7,646** | **32.9%** | Final included training corpus |

### Observation

The new labels removed the extreme surface-form bias and made internal model features meaningfully predictive.

### Result

Uncertainty and early probing models reached roughly `0.77–0.80` public PR-AUC.

### Decision

Use the new corpus as the foundation and move from output-only confidence toward internal representations.

## 4. Feature families explored

### 4.1 Output uncertainty

The project tested token log-probabilities, entropy, top-k mass, probability margin, sequence length, and low-confidence token counts.

**Result:** cheap and useful, but insufficient. Confidently wrong answers limited the ceiling of output-only signals.

### 4.2 Internal representations

Forward hooks collected hidden states from multiple transformer layers. Experiments compared:

- answer-boundary vectors;
- mean answer vectors;
- residual norms;
- layer combinations;
- logit-lens statistics;
- MoE router behavior.

**Result:** hidden-state geometry added signal that was not captured by logits alone.

### 4.3 Consistency and auxiliary generation

Several variants generated multiple answers or compared hidden states across generations.

**Result:** more latency and complexity without a robust improvement over the single-pass probe.

## 5. Contrast directions

The strongest compact feature was a supervised direction in each hidden-state space:

```text
mean(hidden | hallucination) - mean(hidden | correct)
```

After normalization, a hidden state is projected onto this axis. The projection summarizes whether the representation lies closer to the hallucination or correct centroid along one supervised direction.

<p align="center">
  <img src="assets/contrast-direction.png" alt="Conceptual contrast direction in hidden-state space" width="100%">
</p>

### Hypothesis

If correctness information is linearly accessible, centroid differences should produce a stable scalar signal and logistic regression should exploit it without a high-capacity probe.

### Observation

Contrast projections improved public performance, while LightGBM and MLP variants tended to overfit the noisy and shifted training distributions.

### Decision

Keep PCA, contrast projections, and a linear classifier. Treat the simplicity as an empirical advantage rather than a limitation.

## 6. Distribution shift and synthetic data

### Hypothesis

The original training corpus and public benchmark differed in question style, factual difficulty, and annotation policy. Domain-matched examples could improve the geometry of probe directions.

### Experiment

Approximately 4.7K benchmark-like factual questions were generated offline. GigaChat answered them, and a stronger judge model verified the answers.

### Observation

The synthetic corpus helped most when used to estimate selected contrast directions. Simply adding more rows mattered less than matching the target distribution.

### Result

The public score increased to approximately `0.8346` before the final layer sweep.

### Decision

Choose the direction source independently for each representation rather than force one dataset to define every probe.

> The synthetic source rows and final caches are not included in this repository. Their absence is why exact `0.8541` reproduction is not claimed.

## 7. Layer selection

### Initial assumption

Late layers such as `L20` and `L25` seemed likely to contain the strongest signal because they are closer to final token prediction.

### Experiment

A broader sweep compared early, middle, and late layers while holding the classifier family compact.

### Observation

The combination `L3/L9/L15` generalized better than the original late-layer choices.

### Result

Public PR-AUC reached `0.8493` before adding raw-state norms and final PCA/weight retuning.

### Cautious interpretation

- early layers may preserve broad lexical and factual associations;
- middle layers may encode answer formation and compatibility;
- later-middle layers may reflect commitment to the generated claim.

These interpretations are plausible descriptions of the measurements, not causal proofs.

## 8. Final architecture

<p align="center">
  <img src="assets/pipeline.png" alt="Final Guardian of Truth architecture" width="100%">
</p>

The final reported public configuration used:

- layers `3`, `9`, `15`;
- 18 uncertainty scalars;
- boundary and mean-answer states;
- PCA dimensions `32` and `16`;
- one contrast projection per probe space;
- one L2 norm per raw probe representation;
- synthetic weighting `1`;
- logistic regression with `C = 0.07`.

The final vector has exactly **174 dimensions**.

## 9. Negative results

Negative experiments were preserved because they explain why the final system is compact.

| Experiment | Expected benefit | Observed outcome | Decision |
|---|---|---|---|
| LightGBM | Capture nonlinear interactions | Strong train fit, weaker public generalization | Drop |
| MLP probe | Learn richer latent boundaries | No stable gain at available data quality/size | Drop |
| Self-consistency | Expose unstable factual answers | Extra generation cost without useful gain | Drop |
| Hidden-state consistency | Detect representation instability | Added variance, weak separation | Drop |
| MoE router statistics | Use expert-selection uncertainty | Weaker than hidden-state geometry | Drop |
| Logit lens | Read intermediate token beliefs | Noisy and comparatively expensive | Drop |
| All-layer concatenation | Maximize available information | Redundant, domain-specific variance | Drop |
| Stacking and blends | Combine complementary models | Base models were too correlated | Drop |
| Cross-layer interactions | Capture representation dynamics | Regressed from compact baseline | Drop |
| Expanded per-token features | Preserve local uncertainty patterns | Matched but did not beat final model | Drop |
| Multiple SVD directions | Capture multi-axis class structure | No stable gain beyond leading direction | Drop |
| Full relabeling by another judge | Improve logical label quality | Worse benchmark-policy alignment | Drop |

## 10. Validity decisions

One early experiment constructed contrast directions using public benchmark labels and produced a higher-looking score. After reviewing the rules, it was classified as training on the public test and removed from the legitimate solution path.

The final reported path did **not** use public labels as training rows or direction labels. However, repeated public-set architecture and hyperparameter selection still creates development-set overfitting. The report therefore treats `0.8541` as a competition development metric, not an unbiased deployment estimate.

## 11. Engineering outcome

The final system satisfies the intended production shape:

- no retrieval;
- no external API at runtime;
- no second LLM;
- no gradient computation;
- one permitted GigaChat pass;
- small CPU-side transforms and a linear classifier.

The public repository separates feature extraction, cache validation, training, evaluation, artifact serialization, and scoring. CPU tests cover the feature contract and training path without requiring the full model.

## 12. Conclusions

The project demonstrates four transferable research practices:

1. **Diagnose labels before scaling model complexity.**
2. **Use ablations and negative results to simplify the system.**
3. **Treat distribution matching as part of representation learning.**
4. **Separate an attractive interpretation from what the data actually proves.**

Guardian of Truth is a strong competition system and a credible starting point for research on internal factuality signals. It is not yet a model-independent, causally understood, or deployment-validated hallucination detector.
