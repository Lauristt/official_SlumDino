#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG="${CONFIG:-Rounds/configs/weak_supervision_mumbai.yaml}"
FEATURE_DIR="${FEATURE_DIR:-Code_RAs/Yuting/Output/features}"
OUT_ROOT="${OUT_ROOT:-Rounds/outputs/hard_negatives}"
FILTER_BACKEND="${FILTER_BACKEND:-cpu}"
PROBE_BACKEND="${PROBE_BACKEND:-cpu}"

cd "$PROJECT_ROOT"

run_contrast() {
  local name="$1"
  local csv_path="Dataset/Mumbai_MD_2001/hard_negative_annotation/analysis/contrast_datasets/${name}/dataset.csv"
  local output_dir="${OUT_ROOT}/${name}"

  echo "Running DINOv3 hard-negative contrast: ${name}"
  PYTHONPATH="$PWD:$PWD/src" "$PYTHON_BIN" -m Rounds.run_weak_supervision \
    --config "$CONFIG" \
    --feature-dir "$FEATURE_DIR" \
    --output-dir "$output_dir" \
    --set dataset.csv_path="$csv_path" \
    --filter-backend "$FILTER_BACKEND" \
    --probe-backend "$PROBE_BACKEND"
}

run_contrast "slum_vs_non_urban"
run_contrast "slum_vs_all_built_up"
run_contrast "slum_vs_dense_formal"
run_contrast "slum_vs_built_up_other"

echo "Done. DINOv3 hard-negative outputs saved under: ${OUT_ROOT}"
