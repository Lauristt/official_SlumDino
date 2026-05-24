#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG="${CONFIG:-Rounds/configs/weak_supervision_mumbai.yaml}"
FEATURE_DIR="${FEATURE_DIR:-Code_RAs/Yuting/Output/features}"
OUTPUT_DIR="${OUTPUT_DIR:-Rounds/outputs/weak_supervision_mumbai}"
FILTER_BACKEND="${FILTER_BACKEND:-cpu}"
PROBE_BACKEND="${PROBE_BACKEND:-cpu}"
LIMIT="${LIMIT:-all}"
LAYERS="${LAYERS:-}"
DRY_RUN="${DRY_RUN:-0}"

cd "$PROJECT_ROOT"

ARGS=(
  -m Rounds.run_weak_supervision
  --config "$CONFIG"
  --feature-dir "$FEATURE_DIR"
  --output-dir "$OUTPUT_DIR"
  --filter-backend "$FILTER_BACKEND"
  --probe-backend "$PROBE_BACKEND"
  --limit "$LIMIT"
)

if [[ -n "$LAYERS" ]]; then
  ARGS+=(--layers "$LAYERS")
fi

if [[ "$DRY_RUN" == "1" ]]; then
  ARGS+=(--dry-run)
fi

PYTHONPATH="$PWD:$PWD/src" "$PYTHON_BIN" "${ARGS[@]}"
