#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
FEATURE_DIR="${FEATURE_DIR:-Code_RAs/Yuting/Output_resnet50_imagenet/features}"
OUT_ROOT="${OUT_ROOT:-Rounds/outputs/baselines/resnet50_imagenet/hard_negatives}"

cd "$PROJECT_ROOT"

run_contrast() {
  local name="$1"
  local csv_path="Dataset/Mumbai_MD_2001/hard_negative_annotation/analysis/contrast_datasets/${name}/dataset.csv"
  local output_dir="${OUT_ROOT}/${name}"

  echo "Running ResNet50 hard-negative contrast: ${name}"
  PYTHONPATH="$PWD:$PWD/src" "$PYTHON_BIN" -m Rounds.run_weak_supervision \
    --config Rounds/configs/weak_supervision_mumbai.yaml \
    --feature-dir "$FEATURE_DIR" \
    --output-dir "$output_dir" \
    --set dataset.csv_path="$csv_path" \
    --filter-backend cpu \
    --probe-backend cpu
}

run_contrast "slum_vs_non_urban"
run_contrast "slum_vs_all_built_up"
run_contrast "slum_vs_dense_formal"
run_contrast "slum_vs_built_up_other"

echo "Done. ResNet50 hard-negative outputs saved under: ${OUT_ROOT}"
