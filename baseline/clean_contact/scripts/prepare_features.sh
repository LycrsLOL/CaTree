#!/usr/bin/env bash
set -euo pipefail

# Pre-extract and cache frozen CLEAN-Contact features (ESM-3 or ESM-2 + ResNet-50 8A Contact Maps)
# across all 3 seeds (Seed41, Seed42, Seed43) + ext2025 + ext2026 under outputs/baselines/clean_contact.
#
# Usage:
#   bash baseline/clean_contact/scripts/prepare_features.sh [GPU_LIST] [VARIANT] [EXTRA_ARGS...]
# Examples:
#   bash baseline/clean_contact/scripts/prepare_features.sh 0,1,2,3 esm3
#   bash baseline/clean_contact/scripts/prepare_features.sh 0,1,2,3 esm2
#   bash baseline/clean_contact/scripts/prepare_features.sh 0 esm3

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

case "${VARIANT}" in
  esm3|clean_contact_esm3)
    CONFIG_BASE="baseline/clean_contact/configs/train_esm3.yaml"
    ;;
  esm2|clean_contact_esm2)
    CONFIG_BASE="baseline/clean_contact/configs/train_esm2.yaml"
    ;;
  *.yaml|*.yml)
    CONFIG_BASE="${VARIANT}"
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
if [[ -z "${TORCHRUN_BIN:-}" ]]; then
  if [[ -x "python" ]]; then
    TORCHRUN_BIN="python"
  else
    TORCHRUN_BIN="$(command -v torchrun)"
  fi
fi
if [[ -z "${DATA_ROOT:-}" ]]; then
  if [[ -d "data" ]]; then
    DATA_ROOT="data"
  else
    DATA_ROOT="data"
  fi
fi
WORLD_SIZE="$(awk -F, '{print NF}' <<<"${GPU_LIST}")"
SEEDS_LIST="${SEEDS:-seed41 seed42 seed43}"

cd "${REPO_ROOT}"
export CUDA_VISIBLE_DEVICES="${GPU_LIST}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export TORCH_HOME="${DATA_ROOT}/baselines/clean_contact/pretrained/torch_home"
export HF_HOME="${DATA_ROOT}/hf_cache"
ulimit -n 65536 2>/dev/null || true

for SEED in ${SEEDS_LIST}; do
  echo "============================================================"
  echo "[CLEAN-Contact] Preparing features: variant=${VARIANT} seed=${SEED} GPUs=${GPU_LIST}"
  echo "============================================================"
  if [[ "${WORLD_SIZE}" -gt 1 ]]; then
    "${TORCHRUN_BIN}" \
      --standalone \
      --nnodes=1 \
      --nproc_per_node="${WORLD_SIZE}" \
      -m baseline.clean_contact.cli prepare-features \
      --config "${CONFIG_BASE}" \
      --profile "${SEED}" \
      --distributed \
      "$@"
  else
    "${PYTHON_BIN}" \
      -m baseline.clean_contact.cli prepare-features \
      --config "${CONFIG_BASE}" \
      --profile "${SEED}" \
      --device cuda \
      "$@"
  fi
done
