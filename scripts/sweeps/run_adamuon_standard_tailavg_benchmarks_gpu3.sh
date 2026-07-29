#!/usr/bin/env bash
set -euo pipefail

# Evaluate the standard-data AdamMuon sequence-curriculum tail averages. These
# checkpoints were saved after training, so the scheduled in-training benchmark
# passes did not evaluate them.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$ROOT"

CONDA_ENV="${BABYSTEPS_CONDA_ENV:-babylm}"
GPU="${BABYSTEPS_GPU:-3}"
RUNS_DIR="${BABYSTEPS_RUNS_DIR:-$HOME/babylm-baby-steps-runs}"
OUTPUT_ROOT="${BABYSTEPS_OUTPUT_ROOT:-${RUNS_DIR}/evaluation/adamuon_standard_curriculum_tailavg_zero_shot}"
if [[ "$#" -gt 0 ]]; then
  SEEDS=("$@")
else
  SEEDS=(42 43)
fi

if [[ "$GPU" != "3" ]]; then
  echo "This queue is assigned to physical GPU 3; got GPU=${GPU}." >&2
  exit 2
fi
for seed in "${SEEDS[@]}"; do
  if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
    echo "Invalid seed: ${seed}" >&2
    exit 2
  fi
done

mkdir -p "${OUTPUT_ROOT}/logs" "${OUTPUT_ROOT}/status"

resolve_checkpoint() {
  local seed="$1"
  local base="${RUNS_DIR}/training/adamuon-10m-mixed-lr0.02-aux0.006-s${seed}-curriculum-tailavg"
  local run_dir

  run_dir="$({
    find "$base" -mindepth 1 -maxdepth 1 -type d -print 2>/dev/null || true
  } | sort | tail -n 1)"
  if [[ -z "$run_dir" || ! -f "${run_dir}/model_tail_avg/pytorch_model.bin" ]]; then
    echo "Missing tail-averaged checkpoint for standard seed ${seed} under ${base}." >&2
    return 1
  fi
  printf '%s\n' "${run_dir}/model_tail_avg"
}

run_seed() {
  local seed="$1"
  local checkpoint
  local seed_root="${OUTPUT_ROOT}/seed_${seed}_tailavg"
  local status_base="${OUTPUT_ROOT}/status/seed_${seed}"

  if [[ -f "${status_base}.complete" ]]; then
    echo "[skip] standard tail-average benchmarks already complete for seed ${seed}."
    return 0
  fi

  checkpoint="$(resolve_checkpoint "$seed")"
  rm -f "${status_base}.failed"
  touch "${status_base}.running"
  mkdir -p "$seed_root"

  echo "=== Standard AdamMuon curriculum tail average: seed ${seed} ==="
  echo "checkpoint: ${checkpoint}"
  echo "output: ${seed_root}"

  env \
    "CUDA_VISIBLE_DEVICES=${GPU}" \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    conda run --no-capture-output -n "$CONDA_ENV" \
    python -u scripts/eval/eval_mntp_likelihood_hf.py \
      --model "$checkpoint" \
      --tasks blimp blimp_supplement entity_tracking comps \
      --eval-root external/babylm-eval/strict/evaluation_data/full_eval \
      --batch-size 64 \
      --score-reduction sum \
      --trust-remote-code \
      --local-files-only \
      --no-items \
      --output-dir "${seed_root}/mntp_likelihood"

  env \
    "CUDA_VISIBLE_DEVICES=${GPU}" \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    conda run --no-capture-output -n "$CONDA_ENV" \
    python -u scripts/eval/eval_ewok_context_sensitivity.py \
      --checkpoint "$checkpoint" \
      --ewok-data-dir external/babylm-eval/strict/evaluation_data/full_eval/ewok_filtered \
      --batch-size 64 \
      --score-reduction sum \
      --device cuda \
      --output-dir "${seed_root}/ewok_context"

  env \
    "CUDA_VISIBLE_DEVICES=${GPU}" \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    conda run --no-capture-output -n "$CONDA_ENV" \
    python -u scripts/eval/eval_ewok_context_sensitivity.py \
      --checkpoint "$checkpoint" \
      --ewok-data-dir external/babylm-eval/strict/evaluation_data/full_eval/ewok_filtered \
      --batch-size 64 \
      --score-reduction mean \
      --device cuda \
      --append \
      --output-dir "${seed_root}/ewok_context"

  rm -f "${status_base}.running"
  touch "${status_base}.complete"
  echo "[complete] standard tail-average benchmarks for seed ${seed}."
}

mark_failure() {
  local status="$?"
  local path
  if [[ "$status" -ne 0 ]]; then
    for path in "${OUTPUT_ROOT}/status/"*.running; do
      [[ -e "$path" ]] || continue
      mv "$path" "${path%.running}.failed"
    done
  fi
  exit "$status"
}
trap mark_failure EXIT

echo "Standard AdamMuon sequence-curriculum tail-average benchmark queue"
echo "  GPU: ${GPU}"
echo "  seeds: ${SEEDS[*]}"
echo "  output: ${OUTPUT_ROOT}"
for seed in "${SEEDS[@]}"; do
  run_seed "$seed"
done
echo "Standard tail-average benchmark queue complete."
