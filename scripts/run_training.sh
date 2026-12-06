#!/usr/bin/env bash
# Run from the repository root, inside DataHub or a compatible compute container.
set -euo pipefail
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "${1:-}" in
  sweep) exec python -u -m scripts.sweep ;;
  final) exec python -u -m scripts.train_all --lr "${2:?Supply the validation-selected learning rate}" ;;
  *) echo 'Usage: bash scripts/run_training.sh sweep | final LEARNING_RATE' >&2; exit 2 ;;
esac
