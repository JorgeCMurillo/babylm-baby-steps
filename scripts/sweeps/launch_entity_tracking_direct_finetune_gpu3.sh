#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$ROOT"

EXPERIMENT_ID="${1:-${BABYSTEPS_EXPERIMENT_ID:-$(date +%Y%m%d_%H%M%S)}}"
GPU=3
RUNS_DIR="${BABYSTEPS_RUNS_DIR:-/home/jorge/babylm-baby-steps-runs}"
EXPERIMENT_ROOT="${BABYSTEPS_ET_DIRECT_FT_ROOT:-${RUNS_DIR}/experiments/entity_tracking_direct_finetune_v1/${EXPERIMENT_ID}}"
REFERENCE_ROOT="${BABYSTEPS_ET_V3_REFERENCE_ROOT:-${RUNS_DIR}/experiments/entity_tracking_multidomain_v3/20260716_092451}"
WORKER="scripts/sweeps/run_entity_tracking_direct_finetune_worker.sh"
SESSION="${BABYSTEPS_TMUX_SESSION:-et_direct_ft_${EXPERIMENT_ID}_gpu3}"
MIN_FREE_MIB="${BABYSTEPS_MIN_FREE_MIB:-30000}"
DRY_RUN="${BABYSTEPS_DRY_RUN:-0}"
SEEDS=(42 43 44)

if ! command -v tmux >/dev/null; then
  echo "tmux is not installed." >&2
  exit 1
fi
for path in \
  "$WORKER" \
  configs/train/gpt_bert_entity_tracking_sequential_common_muon.yaml \
  /home/jorge/babylm-baby-steps-cache/token_shards/container_state_multidomain_v3_gpt_bert_mixed/meta.json; do
  if [[ ! -e "$path" ]]; then
    echo "Missing required direct-finetune input: $path" >&2
    exit 1
  fi
done
for seed in "${SEEDS[@]}"; do
  checkpoint="${REFERENCE_ROOT}/training/seed${seed}_baseline_matched_local_baseline/final/pytorch_model.bin"
  if [[ ! -f "$checkpoint" ]]; then
    echo "Missing matched seed-${seed} baseline: $checkpoint" >&2
    exit 1
  fi
done
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: ${SESSION}" >&2
  exit 1
fi

if [[ "$DRY_RUN" != "1" ]]; then
  free_mib="$(nvidia-smi --id="$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
  processes="$(nvidia-smi --id="$GPU" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null || true)"
  if [[ "$free_mib" -lt "$MIN_FREE_MIB" || -n "${processes//[[:space:]]/}" ]]; then
    echo "GPU ${GPU} is not launch-safe (free=${free_mib} MiB, processes=${processes:-none})." >&2
    exit 1
  fi
fi

mkdir -p "${EXPERIMENT_ROOT}/logs/gpu${GPU}"
queue_log="${EXPERIMENT_ROOT}/logs/gpu${GPU}/queue.log"
printf -v command \
  'exec env BABYSTEPS_GPU=3 BABYSTEPS_EXPERIMENT_ID=%q BABYSTEPS_ET_DIRECT_FT_ROOT=%q bash %q 42 43 44 2>&1 | tee -a %q' \
  "$EXPERIMENT_ID" "$EXPERIMENT_ROOT" "$WORKER" "$queue_log"

echo "Entity-tracking direct late-fine-tuning control"
echo "  design: matched BabyLM baseline -> one synthetic-only epoch"
echo "  seeds: ${SEEDS[*]}"
echo "  physical GPU: ${GPU}"
echo "  evaluation: current official entity-tracking set"
echo "  experiment root: ${EXPERIMENT_ROOT}"
echo "  session: ${SESSION}"

if [[ "$DRY_RUN" == "1" ]]; then
  printf 'tmux new-session -d -s %q -c %q %q\n' "$SESSION" "$ROOT" "$command"
  exit 0
fi

tmux new-session -d -s "$SESSION" -c "$ROOT" "$command"
echo "Attach with: tmux attach -t ${SESSION}"
