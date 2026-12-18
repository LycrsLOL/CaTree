#!/usr/bin/env bash
set -euo pipefail

# Evaluate a CLEAN-Contact checkpoint on test, ext2025, and ext2026 in a single pass
# (reporting BOTH native maximum-separation AND CaTree-matched val-calibrated Micro P/R/F1).
#
# Usage:
#   bash baseline/clean_contact/scripts/eval_clean_contact.sh [GPU_ID] [VARIANT] [SEED] [EXTRA_ARGS...]
# Examples:
#   bash baseline/clean_contact/scripts/eval_clean_contact.sh 0 esm3 seed41
#   bash baseline/clean_contact/scripts/eval_clean_contact.sh 0 esm2 seed42
#   bash baseline/clean_contact/scripts/eval_clean_contact.sh 0 esm3 seed41 --dry-run

GPU_ID="${1:-0}"
if [[ $# -ge 1 ]]; then
  shift
fi

VARIANT="${1:-esm3}"
if [[ $# -ge 1 && "${VARIANT}" != -* ]]; then
  shift
else
  VARIANT="esm3"
fi

SEED_ARG="${1:-seed42}"
if [[ $# -ge 1 && "${SEED_ARG}" != -* ]]; then
  shift
else
  SEED_ARG="seed42"
fi

case "${SEED_ARG}" in
  seed41|41) SEED="seed41" ;;
  seed42|42) SEED="seed42" ;;
  seed43|43) SEED="seed43" ;;
  *)
    echo "Unsupported seed: ${SEED_ARG} (expected seed41, seed42, or seed43)" >&2
    exit 1
    ;;
esac

case "${VARIANT}" in
  esm3|clean_contact_esm3)
    CONFIG_PATH="baseline/clean_contact/configs/train_esm3_${SEED}.yaml"
    ;;
  esm2|clean_contact_esm2)
    CONFIG_PATH="baseline/clean_contact/configs/train_esm2_${SEED}.yaml"
    ;;
  *.yaml|*.yml)
    CONFIG_PATH="${VARIANT}"
    ;;
  *)
    echo "Unsupported variant: ${VARIANT} (expected esm3, esm2, or a .yaml path)" >&2
    exit 1
    ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
if [[ -d "/opt/conda/bin" ]]; then
  export PATH="/opt/conda/bin:${PATH}"
fi
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "python" ]]; then
    PYTHON_BIN="python"
  else
    PYTHON_BIN="$(command -v python3 || command -v python)"
  fi
fi
if [[ -z "${DATA_ROOT:-}" ]]; then
  if [[ -d "data" ]]; then
    DATA_ROOT="data"
  else
    DATA_ROOT="data"
  fi
fi

cd "${REPO_ROOT}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export TORCH_HOME="${DATA_ROOT}/baselines/clean_contact/pretrained/torch_home"
export HF_HOME="${DATA_ROOT}/hf_cache"
ulimit -n 65536 2>/dev/null || true

exec "${PYTHON_BIN}" -m baseline.clean_contact.cli evaluate \
  --config "${CONFIG_PATH}" \
  --benchmarks test ext2025 ext2026 \
  --device cuda \
  "$@"
