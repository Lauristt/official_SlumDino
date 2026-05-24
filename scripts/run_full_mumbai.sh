#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"

cd "$PROJECT_ROOT"

PYTHONPATH="$PWD:$PWD/src" "$PYTHON_BIN" -m dino_slum_analysis.features \
  --project-root "$PWD" \
  --dataset-name Mumbai_MD_2001 \
  --output-dir "$PWD/Code_RAs/Yuting/Output" \
  --device "$DEVICE" \
  --batch-size "${BATCH_SIZE:-32}" \
  --num-workers "${NUM_WORKERS:-4}" \
  --limit "${LIMIT:-all}" \
  --selection "${SELECTION:-all}" \
  --methods "${METHODS:-pca3_rgb}" \
  --save-features

PYTHONPATH="$PWD:$PWD/src" "$PYTHON_BIN" -m dino_slum_analysis.channel_analysis \
  --project-root "$PWD" \
  --dataset-name Mumbai_MD_2001 \
  --feature-dir "$PWD/Code_RAs/Yuting/Output/features" \
  --output-dir "$PWD/Code_RAs/Yuting/ChannelWise" \
  --limit "${LIMIT:-all}" \
  --selection "${SELECTION:-all}" \
  --max-patches-per-tile "${MAX_PATCHES_PER_TILE:-256}" \
  --visualize-top-k "${VISUALIZE_TOP_K:-12}" \
  --max-visualizations "${MAX_VISUALIZATIONS:-8}"
