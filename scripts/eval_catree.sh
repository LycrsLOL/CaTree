#!/usr/bin/env bash
set -euo pipefail
# Evaluate a trained CaTree checkpoint across Test, ext2025, and ext2026 under any decoding protocol.
# Usage: bash scripts/eval_catree.sh <SEED> [EVAL_CONFIG] [DEVICE]
# Example: bash scripts/eval_catree.sh seed42 configs/eval/eval_primary_scaled_fallback.yaml cuda

SEED="${1:-seed42}"
EVAL_CFG="${2:-configs/eval/eval_primary_scaled_fallback.yaml}"
DEVICE="${3:-cuda}"
CKPT="outputs/catree/full/${SEED}/checkpoints/best.pt"

for SPLIT in test ext2025 ext2026; do
  echo "=== Evaluating CaTree (${SEED}, ${SPLIT}) with ${EVAL_CFG} ==="
  python -m catree.cli evaluate     --config "${EVAL_CFG}"     --profile "${SPLIT}"     --checkpoint "${CKPT}"     --device "${DEVICE}"
done
