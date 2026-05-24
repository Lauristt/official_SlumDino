#!/usr/bin/env bash
set -euo pipefail

SAE_DIR="${SAE_DIR:-Rounds/outputs/sae_mumbai_train_val/final}"
PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-auto}"
SPLITS="${SPLITS:-val}"
METRIC="${METRIC:-roc_auc}"
TOP_LATENTS="${TOP_LATENTS:-12}"
EXAMPLES_PER_LATENT="${EXAMPLES_PER_LATENT:-20}"
BATCH_SIZE="${BATCH_SIZE:-8192}"
LATENTS="${LATENTS:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"

ARGS=(
  -m dino_slum_analysis.sae_tile_balanced_examples
  --sae-dir "$SAE_DIR"
  --device "$DEVICE"
  --splits "$SPLITS"
  --metric "$METRIC"
  --top-latents "$TOP_LATENTS"
  --examples-per-latent "$EXAMPLES_PER_LATENT"
  --batch-size "$BATCH_SIZE"
)

if [[ -n "$LATENTS" ]]; then
  ARGS+=(--latents "$LATENTS")
fi

if [[ -n "$OUTPUT_DIR" ]]; then
  ARGS+=(--output-dir "$OUTPUT_DIR")
fi

cd "$PROJECT_ROOT"

MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl}" PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" "${ARGS[@]}"
