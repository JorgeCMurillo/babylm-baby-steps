#!/usr/bin/env bash
set -euo pipefail

# Direct late synthetic-only fine-tuning control:
# matched BabyLM baseline -> one synthetic-only epoch -> official evaluation.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$ROOT"

CONDA_ENV="${BABYSTEPS_CONDA_ENV:-babylm}"
GPU="${BABYSTEPS_GPU:?Set BABYSTEPS_GPU to the physical GPU index.}"
EXPERIMENT_ID="${BABYSTEPS_EXPERIMENT_ID:?Set BABYSTEPS_EXPERIMENT_ID.}"
RUNS_DIR="${BABYSTEPS_RUNS_DIR:-/home/jorge/babylm-baby-steps-runs}"
EXPERIMENT_ROOT="${BABYSTEPS_ET_DIRECT_FT_ROOT:-${RUNS_DIR}/experiments/entity_tracking_direct_finetune_v1/${EXPERIMENT_ID}}"
REFERENCE_ROOT="${BABYSTEPS_ET_V3_REFERENCE_ROOT:-${RUNS_DIR}/experiments/entity_tracking_multidomain_v3/20260716_092451}"
TRAIN_CONFIG="configs/train/gpt_bert_entity_tracking_sequential_common_muon.yaml"
CACHE_DIR="${BABYSTEPS_CACHE_DIR:-/home/jorge/babylm-baby-steps-cache}"
SYNTHETIC_SHARDS="${CACHE_DIR}/token_shards/container_state_multidomain_v3_gpt_bert_mixed"
OFFICIAL_EVAL_ROOT="external/babylm-eval/strict/evaluation_data/full_eval"

if [[ "$#" -eq 0 ]]; then
  echo "Usage: $0 SEED [SEED ...]" >&2
  exit 2
fi
for path in "$TRAIN_CONFIG" "$SYNTHETIC_SHARDS/meta.json" "$OFFICIAL_EVAL_ROOT"; do
  if [[ ! -e "$path" ]]; then
    echo "Missing required direct-finetune input: $path" >&2
    exit 1
  fi
done

mkdir -p "${EXPERIMENT_ROOT}/logs/gpu${GPU}" "${EXPERIMENT_ROOT}/status"
CURRENT_STATUS=""
mark_failure() {
  local status="$?"
  if [[ "$status" -ne 0 && -n "$CURRENT_STATUS" ]]; then
    rm -f "${CURRENT_STATUS}.running"
    touch "${CURRENT_STATUS}.failed"
  fi
  exit "$status"
}
trap mark_failure EXIT

for seed in "$@"; do
  if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
    echo "Invalid seed: $seed" >&2
    exit 2
  fi

  run_key="seed${seed}_direct_synthetic_finetune"
  baseline="${REFERENCE_ROOT}/training/seed${seed}_baseline_matched_local_baseline/final"
  run_dir="${EXPERIMENT_ROOT}/training/${run_key}"
  checkpoint="${run_dir}/final"
  train_log="${EXPERIMENT_ROOT}/logs/gpu${GPU}/${run_key}_train.log"
  eval_output="${EXPERIMENT_ROOT}/evaluation_6780/${run_key}"
  CURRENT_STATUS="${EXPERIMENT_ROOT}/status/${run_key}"

  if [[ ! -f "${baseline}/pytorch_model.bin" ]]; then
    echo "Missing matched baseline for seed ${seed}: ${baseline}" >&2
    exit 1
  fi

  rm -f "${CURRENT_STATUS}.failed"
  touch "${CURRENT_STATUS}.running"
  echo "=== seed ${seed} | direct synthetic-only fine-tune | GPU ${GPU} ==="
  echo "init: ${baseline}"

  if [[ -f "${checkpoint}/pytorch_model.bin" ]]; then
    echo "[skip] final checkpoint exists: ${checkpoint}"
  else
    if [[ -d "$run_dir" && -n "$(find "$run_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
      echo "Refusing to overwrite incomplete run: ${run_dir}" >&2
      exit 1
    fi
    mkdir -p "$run_dir"
    env \
      "CUDA_VISIBLE_DEVICES=${GPU}" \
      "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
      "HF_HUB_OFFLINE=1" \
      "TRANSFORMERS_OFFLINE=1" \
      conda run --no-capture-output -n "$CONDA_ENV" \
      python -u scripts/train/train_hybrid_lm.py \
      --config "$TRAIN_CONFIG" \
      --set "run.name=et_direct_ft_${EXPERIMENT_ID}_seed${seed}" \
      --set "run.seed=${seed}" \
      --set "run.output_dir=${run_dir}" \
      --set "run.append_timestamp=false" \
      --set "model.init_from=${baseline}" \
      --set "data.data_dir=${SYNTHETIC_SHARDS}" \
      --set "training.learning_rate=0.0001" \
      --set "training.muon_lr=0.001" \
      --set "logging.eval_every_steps=25" \
      2>&1 | tee "$train_log"
  fi

  if [[ ! -f "${checkpoint}/pytorch_model.bin" ]]; then
    echo "Training finished without a final checkpoint: ${checkpoint}" >&2
    exit 1
  fi
  touch "${CURRENT_STATUS}.trained"

  if find "$eval_output" -name likelihood_summary.csv -print -quit 2>/dev/null | grep -q .; then
    echo "[skip] official evaluation exists: ${eval_output}"
  else
    env \
      "CUDA_VISIBLE_DEVICES=${GPU}" \
      "HF_HUB_OFFLINE=1" \
      "TRANSFORMERS_OFFLINE=1" \
      conda run --no-capture-output -n "$CONDA_ENV" \
      python -u scripts/eval/eval_mntp_likelihood_hf.py \
      --model "$checkpoint" \
      --tasks entity_tracking \
      --eval-root "$OFFICIAL_EVAL_ROOT" \
      --batch-size 64 \
      --score-reduction sum \
      --trust-remote-code \
      --local-files-only \
      --no-items \
      --output-dir "$eval_output"
  fi

  rm -f "${CURRENT_STATUS}.running"
  touch "${CURRENT_STATUS}.complete"
  echo "[complete] seed ${seed} direct synthetic-only fine-tune"
  CURRENT_STATUS=""
done

echo "GPU ${GPU} direct synthetic-only fine-tuning queue complete."
