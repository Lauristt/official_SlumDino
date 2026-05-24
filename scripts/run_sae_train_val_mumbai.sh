#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
FEATURE_DIR="${FEATURE_DIR:-Code_RAs/Yuting/Output/features}"
OUTPUT_DIR="${OUTPUT_DIR:-Rounds/outputs/sae_mumbai_train_val}"
DEVICE="${DEVICE:-cuda}"
LAYERS="${LAYERS:-final}"
CONFIG="${CONFIG:-Rounds/configs/sae_mumbai.yaml}"

cd "$PROJECT_ROOT"

MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl}" PYTHONPATH="$PWD:$PWD/src" "$PYTHON_BIN" -m Rounds.run_sae \
  --config "$CONFIG" \
  --project-root "$PWD" \
  --feature-dir "$FEATURE_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --layers "$LAYERS" \
  --device "$DEVICE" \
  --set sae.train_splits=train \
  --set analysis.eval_splits=val
