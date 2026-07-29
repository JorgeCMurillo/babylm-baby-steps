#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$ROOT"

RUN_NAME="llama_12l896_bpe16384_babylm2026_strict_muon_liger_submission_auxlr1e4_bos_bs128_seed42"
RUNS_DIR="${BABYSTEPS_RUNS_DIR:-$HOME/babylm-baby-steps-runs}"
RUN_DIR="${RUNS_DIR}/training/${RUN_NAME}"
CAMPAIGN_DIR="${RUNS_DIR}/experiments/${RUN_NAME}"
STATUS_DIR="${CAMPAIGN_DIR}/status"
TOKEN_FILE="${BABYSTEPS_HF_TOKEN_FILE:-${ROOT}/HF_TOKEN.txt}"
REPO_ID="${BABYSTEPS_HF_REPO_ID:-Jorgeis1/babylm-2026-strict-llama-12l896-muon-auxlr1e4-bos-bs128-seed42-20260720}"
FINETUNE_LR="${BABYSTEPS_SUPERGLUE_LR:-3e-5}"
TRAIN_PID="${BABYSTEPS_TRAIN_PID:-2439350}"
SOURCE_TOKENIZER_DIR="${BABYSTEPS_CACHE_DIR:-$HOME/babylm-baby-steps-cache}/tokenizers/babylm2026_strict_byte_bpe_16384"
BOS_TOKENIZER_DIR="${BABYSTEPS_BABYLM2026_BOS_TOKENIZER_DIR:-${BABYSTEPS_CACHE_DIR:-$HOME/babylm-baby-steps-cache}/tokenizers/babylm2026_strict_byte_bpe_16384_bos_default}"

mkdir -p "${CAMPAIGN_DIR}/logs" "$STATUS_DIR"
LOG_PATH="${CAMPAIGN_DIR}/logs/post_training_queue.log"
exec > >(tee -a "$LOG_PATH") 2>&1

on_exit() {
  local status="$?"
  if [[ "$status" -ne 0 ]]; then
    echo "Post-training queue failed with exit code ${status} at $(date --iso-8601=seconds)."
    echo "Inspect: ${LOG_PATH}"
  fi
}
trap on_exit EXIT

available_gib() {
  local available_kib
  available_kib="$(df -Pk "$RUNS_DIR" | awk 'NR == 2 {print $4}')"
  awk -v kib="$available_kib" 'BEGIN {printf "%.1f", kib / 1024 / 1024}'
}

require_free_gib() {
  local required="$1"
  local available
  available="$(available_gib)"
  if ! awk -v available="$available" -v required="$required" 'BEGIN {exit !(available >= required)}'; then
    echo "Insufficient free disk: ${available} GiB available; ${required} GiB required." >&2
    exit 1
  fi
  echo "Disk preflight: ${available} GiB free (minimum ${required} GiB)"
}

validate_local_submission() {
  local milestone
  local milestones=(1 2 3 4 5 6 7 8 9 10 20 30 40 50 60 70 80 90 100 200 300 400 500 600 700 800 900 1000)

  for milestone in "${milestones[@]}"; do
    if [[ ! -s "${RUN_DIR}/chck_${milestone}M/config.json" ]]; then
      echo "Missing completed checkpoint: ${RUN_DIR}/chck_${milestone}M" >&2
      return 1
    fi
  done
  if [[ ! -s "${RUN_DIR}/final/config.json" ]]; then
    echo "Missing completed final model: ${RUN_DIR}/final" >&2
    return 1
  fi

  python -u scripts/tokenization/validate_submission_bos_tokenizer.py \
    --reference "$SOURCE_TOKENIZER_DIR" \
    --tokenizer "$RUN_DIR"/chck_* "$RUN_DIR/final"
}

echo "BabyLM Strict LLaMA effective-batch-128 post-training queue"
echo "  existing run: ${RUN_DIR}"
echo "  watched training PID: ${TRAIN_PID}"
echo "  private Hub repo: ${REPO_ID}"
echo "  finetuning LR: ${FINETUNE_LR}"
echo "  physical GPU after training: ${CUDA_VISIBLE_DEVICES:-3}"
echo "  log: ${LOG_PATH}"

for path in "$TOKEN_FILE" \
  "${SOURCE_TOKENIZER_DIR}/tokenizer.json" \
  "${BOS_TOKENIZER_DIR}/tokenizer.json" \
  "scripts/tokenization/validate_submission_bos_tokenizer.py" \
  "scripts/hf/upload_babylm_submission.py" \
  "scripts/eval/eval_babylm_strict_submission.sh"; do
  if [[ ! -s "$path" ]]; then
    echo "Missing or empty required input: $path" >&2
    exit 1
  fi
done

if [[ ! -d "$RUN_DIR" ]]; then
  echo "Existing training directory was not found: ${RUN_DIR}" >&2
  exit 1
fi

if kill -0 "$TRAIN_PID" 2>/dev/null; then
  train_command="$(ps -ww -p "$TRAIN_PID" -o args=)"
  if [[ "$train_command" != *"train_causal_lm.py"* || "$train_command" != *"${RUN_NAME}"* ]]; then
    echo "PID ${TRAIN_PID} is not the expected LLaMA batch-128 training process:" >&2
    echo "$train_command" >&2
    exit 1
  fi
  echo "[wait] Training is still active; post-training work will begin automatically when PID ${TRAIN_PID} exits."
  while kill -0 "$TRAIN_PID" 2>/dev/null; do
    sleep 30
  done
fi

echo "[1/4] Training process ended; validating all 28 Strict revisions and final model"
validate_local_submission
touch "${STATUS_DIR}/training.complete"
require_free_gib 18

HF_TOKEN=""
IFS= read -r HF_TOKEN < "$TOKEN_FILE" || true
HF_TOKEN="${HF_TOKEN//$'\r'/}"
if [[ -z "$HF_TOKEN" ]]; then
  echo "Hugging Face token file is empty: $TOKEN_FILE" >&2
  exit 1
fi
export HF_TOKEN
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HF_HOME="${BABYSTEPS_SUBMISSION_HF_HOME:-${CAMPAIGN_DIR}/hf_cache}"

if [[ -f "${STATUS_DIR}/upload.complete" ]]; then
  echo "[2/4] Hub upload already complete; validating remote BOS tokenizer"
else
  echo "[2/4] Uploading main plus all 28 revisions to a private Hub repository"
  python -u scripts/hf/upload_babylm_submission.py \
    --run-dir "$RUN_DIR" \
    --repo-id "$REPO_ID" \
    --track strict \
    --token-file "$TOKEN_FILE" \
    --private \
    --dry-run

  upload_attempt=1
  until python -u scripts/hf/upload_babylm_submission.py \
    --run-dir "$RUN_DIR" \
    --repo-id "$REPO_ID" \
    --track strict \
    --token-file "$TOKEN_FILE" \
    --private; do
    if (( upload_attempt >= 3 )); then
      echo "Hub upload failed after ${upload_attempt} attempts." >&2
      exit 1
    fi
    upload_attempt=$((upload_attempt + 1))
    echo "Hub upload failed; retrying attempt ${upload_attempt}/3 in 30 seconds." >&2
    sleep 30
  done
  touch "${STATUS_DIR}/upload.complete"
fi

python -u scripts/tokenization/validate_submission_bos_tokenizer.py \
  --reference "$SOURCE_TOKENIZER_DIR" \
  --tokenizer "$REPO_ID"

RESULT_PATH="external/babylm-eval/strict/results/${REPO_ID##*/}/all_full_preds_and_fast_scores_causal.json"
if [[ -f "${STATUS_DIR}/evaluation.complete" && -s "$RESULT_PATH" ]]; then
  echo "[3/4] Evaluation already complete"
else
  echo "[3/4] Running BOS-aware full zero-shot, LR=${FINETUNE_LR} SuperGLUE, fast revisions, GlobalPIQA, AoA, and collation"
  bash scripts/eval/eval_babylm_strict_submission.sh "$REPO_ID" "$FINETUNE_LR"
  if [[ ! -s "$RESULT_PATH" ]]; then
    echo "Submission result was not produced: $RESULT_PATH" >&2
    exit 1
  fi
  touch "${STATUS_DIR}/evaluation.complete"
fi

echo "[4/4] Submission queue complete"
echo "  private Hub repo: https://huggingface.co/${REPO_ID}"
echo "  collated results: ${ROOT}/${RESULT_PATH}"
