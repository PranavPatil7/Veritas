#!/usr/bin/env python3
"""Compatibility entry point for the Guardian of Truth CLI.

Examples:
    python run.py verify
    python run.py score --config configs/final_competition.json \
        --artifact artifacts/detector.joblib --input input.csv --output predictions.csv
"""

from guardian_of_truth.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
