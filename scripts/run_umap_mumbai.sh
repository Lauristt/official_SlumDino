#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
FEATURE_DIR="${FEATURE_DIR:-Code_RAs/Yuting/Output/features}"
OUTPUT_DIR="${OUTPUT_DIR:-Code_RAs/Yuting/Output_UMAP/umap}"
LIMIT="${LIMIT:-all}"
SELECTION="${SELECTION:-all}"
MAX_PATCHES_PER_TILE="${MAX_PATCHES_PER_TILE:-64}"
MAX_TOTAL_PATCHES="${MAX_TOTAL_PATCHES:-30000}"
N_NEIGHBORS="${N_NEIGHBORS:-15}"
MIN_DIST="${MIN_DIST:-0.1}"
NORMALIZE="${NORMALIZE:-l2}"

cd "$PROJECT_ROOT"

MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl}" PYTHONPATH="$PWD:$PWD/src" "$PYTHON_BIN" -m dino_slum_analysis.umap_analysis \
  --project-root "$PWD" \
  --dataset-name Mumbai_MD_2001 \
  --feature-dir "$FEATURE_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --limit "$LIMIT" \
  --selection "$SELECTION" \
  --normalize "$NORMALIZE" \
  --max-patches-per-tile "$MAX_PATCHES_PER_TILE" \
  --max-total-patches "$MAX_TOTAL_PATCHES" \
  --n-neighbors "$N_NEIGHBORS" \
  --min-dist "$MIN_DIST"
