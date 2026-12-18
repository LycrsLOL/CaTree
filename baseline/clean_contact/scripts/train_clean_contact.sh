#!/usr/bin/env bash
set -euo pipefail

# Train CLEAN-Contact baseline for a single seed (seed41 / seed42 / seed43)
# matching CaTree's exact 3-seed split & validation protocol.
#
# Usage:
#   bash baseline/clean_contact/scripts/train_clean_contact.sh [GPU_LIST] [VARIANT] [SEED] [EXTRA_ARGS...]
# Examples:
#   bash baseline/clean_contact/scripts/train_clean_contact.sh 0,1,2,3 esm3 seed41
#   bash baseline/clean_contact/scripts/train_clean_contact.sh 0,1,2,3 esm2 seed42
#   bash baseline/clean_contact/scripts/train_clean_contact.sh 0 esm3 seed41 --dry-run
#   bash baseline/clean_contact/scripts/train_clean_contact.sh 4,5 esm3 seed42 --resume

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

cd "${REPO_ROOT}"
export CUDA_VISIBLE_DEVICES="${GPU_LIST}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export TORCH_HOME="${DATA_ROOT}/baselines/clean_contact/pretrained/torch_home"
export HF_HOME="${DATA_ROOT}/hf_cache"
ulimit -n 65536 2>/dev/null || true

# Dry-run executes cleanly on a single process without spawning DDP
IS_DRY_RUN=false
for arg in "$@"; do
  if [[ "${arg}" == "--dry-run" ]]; then
    IS_DRY_RUN=true
    break
  fi
done

if [[ "${WORLD_SIZE}" -gt 1 && "${IS_DRY_RUN}" == "false" ]]; then
  exec "${TORCHRUN_BIN}" \
    --standalone \
    --nnodes=1 \
    --nproc_per_node="${WORLD_SIZE}" \
    -m baseline.clean_contact.cli train \
    --config "${CONFIG_PATH}" \
    --distributed \
    "$@"
else
  exec "${PYTHON_BIN}" \
    -m baseline.clean_contact.cli train \
    --config "${CONFIG_PATH}" \
    --device cuda \
    "$@"
fi
