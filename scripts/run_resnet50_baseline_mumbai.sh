#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
FEATURE_OUTPUT_DIR="${FEATURE_OUTPUT_DIR:-Code_RAs/Yuting/Output_resnet50_imagenet}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LIMIT="${LIMIT:-all}"

cd "$PROJECT_ROOT"

echo "[1/2] Extracting ImageNet ResNet50 feature maps to ${FEATURE_OUTPUT_DIR}/features"
PYTHONPATH="$PWD:$PWD/src" "$PYTHON_BIN" -m dino_slum_analysis.resnet50_features \
  --project-root "$PWD" \
  --dataset-name Mumbai_MD_2001 \
  --output-dir "$FEATURE_OUTPUT_DIR" \
  --device "$DEVICE" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --limit "$LIMIT" \
  --skip-existing

echo "[2/2] Running original weak-supervision probe on ResNet50 features"
PYTHONPATH="$PWD:$PWD/src" "$PYTHON_BIN" -m Rounds.run_weak_supervision \
  --config Rounds/configs/weak_supervision_mumbai.yaml \
  --feature-dir "${FEATURE_OUTPUT_DIR}/features" \
  --output-dir Rounds/outputs/baselines/resnet50_imagenet/original \
  --filter-backend cpu \
  --probe-backend cpu

echo "Done. Baseline outputs:"
echo "  Features: ${FEATURE_OUTPUT_DIR}/features"
echo "  Probe:    Rounds/outputs/baselines/resnet50_imagenet/original"
