#!/bin/bash
# Full pipeline from raw data to plots, run from the repository root. Getting the data is a separate
# step (scripts/download_data.py), see README.md.
set -e
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export AFRR_CONFIG="${AFRR_CONFIG:-configs/default.yaml}"

echo "Running pipeline..."
.venv/bin/python -m afrr_shap.cli pipeline
echo "PIPELINE COMPLETE."
