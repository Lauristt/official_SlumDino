#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
FEATURE_DIR="${FEATURE_DIR:-$PROJECT_ROOT/Code_RAs/Yuting/Output/features}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/Rounds/outputs/sae_mumbai}"
DEVICE="${DEVICE:-cuda}"
LAYERS="${LAYERS:-final}"
PYTHON_BIN="${PYTHON_BIN:-python}"

PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src" "$PYTHON_BIN" -m Rounds.run_sae \
  --config "$PROJECT_ROOT/Rounds/configs/sae_mumbai.yaml" \
  --project-root "$PROJECT_ROOT" \
  --feature-dir "$FEATURE_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --layers "$LAYERS" \
  --device "$DEVICE"
