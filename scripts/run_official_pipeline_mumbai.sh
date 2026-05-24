#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"

RUN_FEATURE_EXTRACTION="${RUN_FEATURE_EXTRACTION:-0}"
RUN_DINO_WEAK="${RUN_DINO_WEAK:-1}"
RUN_DINO_HARDNEG="${RUN_DINO_HARDNEG:-1}"
RUN_UMAP="${RUN_UMAP:-1}"
RUN_SAE="${RUN_SAE:-1}"
RUN_SAE_TILE_BALANCED="${RUN_SAE_TILE_BALANCED:-1}"
RUN_RESNET="${RUN_RESNET:-1}"
RUN_RESNET_HARDNEG="${RUN_RESNET_HARDNEG:-1}"
RUN_SUMMARY="${RUN_SUMMARY:-1}"
RUN_BOOTSTRAP="${RUN_BOOTSTRAP:-1}"

cd "$PROJECT_ROOT"

if [[ "$RUN_FEATURE_EXTRACTION" == "1" ]]; then
  echo "[official] Extracting DINOv3 features"
  PROJECT_ROOT="$PWD" PYTHON_BIN="$PYTHON_BIN" ./scripts/run_full_mumbai.sh
fi

if [[ "$RUN_DINO_WEAK" == "1" ]]; then
  echo "[official] Running DINOv3 weak-supervision probe"
  PROJECT_ROOT="$PWD" PYTHON_BIN="$PYTHON_BIN" ./scripts/run_dino_weak_supervision_mumbai.sh
fi

if [[ "$RUN_DINO_HARDNEG" == "1" ]]; then
  echo "[official] Running DINOv3 hard-negative probes"
  PROJECT_ROOT="$PWD" PYTHON_BIN="$PYTHON_BIN" ./scripts/run_dino_hardnegatives.sh
fi

if [[ "$RUN_UMAP" == "1" ]]; then
  echo "[official] Running UMAP diagnostics"
  PROJECT_ROOT="$PWD" PYTHON_BIN="$PYTHON_BIN" ./scripts/run_umap_mumbai.sh
fi

if [[ "$RUN_SAE" == "1" ]]; then
  echo "[official] Running train/val SAE experiment"
  PROJECT_ROOT="$PWD" PYTHON_BIN="$PYTHON_BIN" ./scripts/run_sae_train_val_mumbai.sh
fi

if [[ "$RUN_SAE_TILE_BALANCED" == "1" ]]; then
  echo "[official] Running SAE tile-balanced visual audit"
  PROJECT_ROOT="$PWD" PYTHON_BIN="$PYTHON_BIN" ./scripts/run_sae_tile_balanced_examples.sh
fi

if [[ "$RUN_RESNET" == "1" ]]; then
  echo "[official] Running ResNet50 ImageNet baseline"
  PROJECT_ROOT="$PWD" PYTHON_BIN="$PYTHON_BIN" ./scripts/run_resnet50_baseline_mumbai.sh
fi

if [[ "$RUN_RESNET_HARDNEG" == "1" ]]; then
  echo "[official] Running ResNet50 hard-negative probes"
  PROJECT_ROOT="$PWD" PYTHON_BIN="$PYTHON_BIN" ./scripts/run_resnet50_hardnegatives.sh
fi

if [[ "$RUN_SUMMARY" == "1" ]]; then
  echo "[official] Summarizing DINOv3 vs ResNet50"
  PYTHONPATH="$PWD:$PWD/src" "$PYTHON_BIN" scripts/summarize_baseline_comparison.py
fi

if [[ "$RUN_BOOTSTRAP" == "1" ]]; then
  echo "[official] Computing bootstrap confidence intervals"
  PROJECT_ROOT="$PWD" PYTHON_BIN="$PYTHON_BIN" ./scripts/run_bootstrap_ci.sh
fi

echo "[official] Done."
