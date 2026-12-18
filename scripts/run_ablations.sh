#!/usr/bin/env bash
set -euo pipefail
# Run all 7 controlled single-factor retrained ablations (a01..a07) for a given seed.
# Usage: bash scripts/run_ablations.sh [SEED] [DEVICE]

SEED="${1:-seed42}"
DEVICE="${2:-cuda}"

for CFG in configs/ablations/a0*.yaml; do
  echo "=== Running ablation ${CFG} (${SEED}) ==="
  python -m catree.cli train --config "${CFG}" --profile "${SEED}" --device "${DEVICE}"
done
