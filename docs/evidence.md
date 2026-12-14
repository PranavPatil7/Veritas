# Evidence map

This page separates claims that can be checked directly in the repository from historical claims that depend on missing competition artifacts.

## Directly inspectable evidence

| Claim | Repository evidence |
|---|---|
| The project used a real multi-stage dataset | [`data/training/`](../data/training/) and [`data/bench/`](../data/bench/) |
| Multiple classifier and feature variants were tested | [`experiments/results/`](../experiments/results/) |
| The final documented architecture uses `L3/L9/L15`, PCA `32+16`, norms, and `C=0.07` | [`configs/final_competition.json`](../configs/final_competition.json) |
| The cleaned pipeline is implemented, not only described | [`src/guardian_of_truth/`](../src/guardian_of_truth/) |
| Feature dimensions and training behavior are unit-tested | [`tests/`](../tests/) |
| The original competition-era implementation existed | [`archive/original_submission/`](../archive/original_submission/) |
| The research path includes negative and invalidated experiments | [`experiment_log.md`](experiment_log.md) |

## Historical claims with incomplete artifacts

### Public PR-AUC `0.8541`

This value was recorded during the competition workflow and is preserved in the final configuration. The development transcript used to reconstruct the final configuration is not included in the public repository. The exact final synthetic corpus, feature caches, and official scorer export are not included, so the repository labels it **reported public-development PR-AUC**, not an independently reproduced result.

### Second place at Purple Hack 2026 and solo track ownership

The Sber-track research and implementation were completed independently by Stavr Mariskin. The repository records the solution's second-place result, but does not currently include an official leaderboard screenshot or organizer certificate. Add one under `docs/evidence/` later if available; the absence is disclosed rather than hidden.

## Evaluation integrity

An experiment that used public benchmark labels to construct a contrast direction was explicitly discarded as invalid. It remains documented because recognizing and removing evaluation leakage is part of the research record.
