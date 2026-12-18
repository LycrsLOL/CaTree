#!/usr/bin/env bash
set -euo pipefail

# Train CLEAN-Contact sequentially across all three CaTree seeds (seed41, seed42, seed43).
#
# Usage:
#   bash baseline/clean_contact/scripts/train_all_seeds.sh [GPU_LIST] [VARIANT] [EXTRA_ARGS...]
# Examples:
#   bash baseline/clean_contact/scripts/train_all_seeds.sh 0,1,2,3 esm3
#   bash baseline/clean_contact/scripts/train_all_seeds.sh 0,1,2,3 esm2
#   bash baseline/clean_contact/scripts/train_all_seeds.sh 0 esm3 --dry-run

GPU_LIST="${1:-0,1,2,3}"
if [[ $# -ge 1 ]]; then
  shift
fi

VARIANT="${1:-esm3}"
if [[ $# -ge 1 && "${VARIANT}" != -* ]]; then
  shift
else
  VARIANT="esm3"
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SEEDS_LIST="${SEEDS:-seed41 seed42 seed43}"

for SEED in ${SEEDS_LIST}; do
  echo "============================================================"
  echo "[CLEAN-Contact] Training variant=${VARIANT} seed=${SEED} (GPUs=${GPU_LIST})"
  echo "============================================================"
  bash "${SCRIPT_DIR}/train_clean_contact.sh" "${GPU_LIST}" "${VARIANT}" "${SEED}" "$@"
done
