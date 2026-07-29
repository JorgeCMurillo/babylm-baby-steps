#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 2 ]]; then
  echo "Usage: $0 GPU DOSE:SEED [DOSE:SEED ...]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUNS_DIR="${BABYSTEPS_RUNS_DIR:-$HOME/babylm-baby-steps-runs}"
WORKER="scripts/sweeps/run_adamuon_linguistic_repair_1pct_curriculum_worker.sh"
GPU="$1"
shift
SPECS=("$@")
QUEUE_ROOT="${BABYSTEPS_QUEUE_ROOT:-${RUNS_DIR}/experiments/adamuon_linguistic_repair_curriculum_full_eval_queue}"
QUEUE_LOG="${QUEUE_ROOT}/logs/gpu${GPU}/queue.log"

if [[ ! "$GPU" =~ ^[0-9]+$ ]]; then
  echo "GPU must be a non-negative physical index; got ${GPU}." >&2
  exit 2
fi
if [[ ! -f "${ROOT}/${WORKER}" ]]; then
  echo "Missing worker: ${ROOT}/${WORKER}" >&2
  exit 1
fi

mkdir -p "$(dirname "$QUEUE_LOG")"
cd "$ROOT"

echo "AdamMuon linguistic-repair full-eval queue"
echo "  GPU: ${GPU}"
echo "  arms: ${SPECS[*]}"
echo "  SuperGLUE LR: ${BABYSTEPS_SUPERGLUE_LRS:-8e-5}"

for spec in "${SPECS[@]}"; do
  dose="${spec%%:*}"
  seed="${spec#*:}"
  if [[ "$dose" == "$seed" || ( "$dose" != "1pct" && "$dose" != "1p5pct" ) || ! "$seed" =~ ^[0-9]+$ ]]; then
    echo "Invalid arm '${spec}'; expected 1pct:SEED or 1p5pct:SEED." >&2
    exit 2
  fi

  echo
  echo "=== Queue arm ${dose}, seed ${seed} ==="
  env \
    "BABYSTEPS_GPU=${GPU}" \
    "BABYSTEPS_RUNS_DIR=${RUNS_DIR}" \
    "BABYSTEPS_LINGUISTIC_REPAIR_DOSE=${dose}" \
    "BABYSTEPS_SUPERGLUE_LRS=${BABYSTEPS_SUPERGLUE_LRS:-8e-5}" \
    bash "$WORKER" "$seed" 2>&1 | tee -a "$QUEUE_LOG"
done

echo "GPU ${GPU} full-eval queue complete."
