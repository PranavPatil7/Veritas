# Competition-era implementation snapshots

This directory preserves the original fast-moving code, task statement, and configuration snapshots from the hackathon.

The files are intentionally **not** the default entry point:

- the scripts mix extraction, training, evaluation, and inference;
- `configs/best_config.json` records an earlier `0.8493` public-development configuration;
- the cleaned package under `src/guardian_of_truth/` reconstructs the later `L3/L9/L15`, PCA `32+16`, norms, `C=0.07` pipeline reported at `0.8541`.

Use the main package for readable code and tests. Use this archive only as historical implementation evidence.
