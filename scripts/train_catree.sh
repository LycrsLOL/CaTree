#!/usr/bin/env bash
set -euo pipefail
# Train finalized CaTree (7.18M) across Seeds 41, 42, and 43.
# Usage: bash scripts/train_catree.sh [DEVICE] [SEEDS...]
# Example: bash scripts/train_catree.sh cuda seed41 seed42 seed43

DEVICE="${1:-cuda}"
shift || true
SEEDS=("${@:-seed41 seed42 seed43}")
if [[ "${#SEEDS[@]}" -eq 1 && "${SEEDS[0]}" == *" "* ]]; then
  read -r -a SEEDS <<< "${SEEDS[0]}"
fi

for SEED in "${SEEDS[@]}"; do
  echo "=== Training CaTree (${SEED}) on ${DEVICE} ==="
  python -m catree.cli train --config configs/catree.yaml --profile "${SEED}" --device "${DEVICE}"
done
