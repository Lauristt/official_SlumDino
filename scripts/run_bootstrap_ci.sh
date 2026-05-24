#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
N_BOOT="${N_BOOT:-2000}"
STRICT="${STRICT:-0}"

cd "$PROJECT_ROOT"

ARGS=(scripts/bootstrap_probe_ci.py --n-boot "$N_BOOT")

if [[ "$STRICT" == "1" ]]; then
  ARGS+=(--strict)
fi

PYTHONPATH="$PWD:$PWD/src" "$PYTHON_BIN" "${ARGS[@]}"
