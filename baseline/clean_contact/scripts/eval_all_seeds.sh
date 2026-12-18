#!/usr/bin/env bash
set -euo pipefail

# Evaluate all three CLEAN-Contact seeds (seed41, seed42, seed43) on test, ext2025, ext2026
# and generate CaTree-compatible 3-seed mean +/- std summaries (native max-sep & val-calibrated).
#
# Usage:
#   bash baseline/clean_contact/scripts/eval_all_seeds.sh [GPU_ID] [VARIANT] [EXTRA_ARGS...]
# Examples:
#   bash baseline/clean_contact/scripts/eval_all_seeds.sh 0 esm3
#   bash baseline/clean_contact/scripts/eval_all_seeds.sh 0 esm2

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

if [[ -z "${DATA_ROOT:-}" ]]; then
  if [[ -d "data" ]]; then
    DATA_ROOT="data"
  else
    DATA_ROOT="data"
  fi
fi

case "${VARIANT}" in
  esm3|clean_contact_esm3)
    OUTPUT_ROOT="${DATA_ROOT}/outputs/clean_contact_esm3"
    ;;
  esm2|clean_contact_esm2)
    OUTPUT_ROOT="${DATA_ROOT}/outputs/clean_contact_esm2"
    ;;
  /*)
    OUTPUT_ROOT="${VARIANT}"
    ;;
  *)
    echo "Unsupported variant: ${VARIANT} (expected esm3, esm2, or an absolute output_root)" >&2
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
SEEDS_LIST="${SEEDS:-seed41 seed42 seed43}"

cd "${REPO_ROOT}"

for SEED in ${SEEDS_LIST}; do
  echo "============================================================"
  echo "[CLEAN-Contact] Evaluating variant=${VARIANT} seed=${SEED} on test, ext2025, ext2026"
  echo "============================================================"
  bash "${SCRIPT_DIR}/eval_clean_contact.sh" "${GPU_ID}" "${VARIANT}" "${SEED}" "$@"
done

echo "============================================================"
echo "[CLEAN-Contact] Aggregating 3-seed summary -> ${OUTPUT_ROOT}"
echo "============================================================"
exec "${PYTHON_BIN}" -m baseline.clean_contact.cli summarize-seeds \
  --output-root "${OUTPUT_ROOT}" \
  --seeds ${SEEDS_LIST} \
  --benchmarks test ext2025 ext2026
