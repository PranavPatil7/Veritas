# Competition task

The Purple Hack 2026 Sber-track task was to determine whether a completed GigaChat answer contained a **factual hallucination**.

## Important constraints

- No retrieval at runtime
- No external APIs
- No second LLM judge during inference
- One target-model forward pass was permitted
- Detector overhead had to stay below 500 ms
- Main metric: **PR-AUC**

## Design implication

These constraints favored a **white-box** approach: extract internal signals during the permitted GigaChat pass and make a lightweight downstream decision.
