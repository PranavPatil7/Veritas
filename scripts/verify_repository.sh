#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pytest
guardian-truth inspect-data
guardian-truth verify
