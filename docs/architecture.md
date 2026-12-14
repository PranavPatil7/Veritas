# Architecture

## Final inference pipeline

<p align="center">
  <img src="assets/pipeline.png" alt="Final Guardian of Truth pipeline" width="100%">
</p>

Guardian of Truth uses one permitted teacher-forced forward pass through GigaChat and then builds a compact feature vector for a linear classifier.

## Feature groups

### 1. Output uncertainty — 18 features

The detector extracts statistics from answer-token logits, including:

- entropy;
- top-1 / top-k confidence;
- logit margins;
- low-confidence counts;
- answer length and related summary signals.

### 2. Hidden-state probes

The final system probes **layers 3, 9, and 15**. For each layer, two representations are used:

- **boundary state** — the hidden state around the answer boundary;
- **mean answer state** — the average hidden representation across answer tokens.

### 3. Dimensionality reduction and compact summaries

For each probe space, the system computes:

- PCA coordinates;
- one supervised contrast projection;
- one L2 norm of the raw state.

### 4. Classifier

All features are standardized and passed to a **logistic regression** model with `C = 0.07`.

## Final dimensionality

The final vector has **174 dimensions**:

- 18 uncertainty features;
- PCA coordinates across six probe spaces;
- six contrast projections;
- six L2 norms.

## Why this design

This architecture won because it was simple enough to generalize under noisy supervision and distribution shift, while still using richer information than output confidence alone.
