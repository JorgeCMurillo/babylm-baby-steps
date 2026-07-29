#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$ROOT"

CONFIG="configs/train/llama_12l896_bpe16384_babylm2026_strict_muon_liger_submission_auxlr1e4_bos_seed42.yaml"
RUN_NAME="llama_12l896_bpe16384_babylm2026_strict_muon_liger_submission_auxlr1e4_bos_seed42"
RUNS_DIR="${BABYSTEPS_RUNS_DIR:-$HOME/babylm-baby-steps-runs}"
RUN_DIR="${RUNS_DIR}/training/${RUN_NAME}"
CAMPAIGN_DIR="${RUNS_DIR}/experiments/${RUN_NAME}"
STATUS_DIR="${CAMPAIGN_DIR}/status"
TOKEN_FILE="${BABYSTEPS_HF_TOKEN_FILE:-${ROOT}/HF_TOKEN.txt}"
REPO_ID="${BABYSTEPS_HF_REPO_ID:-Jorgeis1/babylm-2026-strict-llama-12l896-muon-auxlr1e4-bos-seed42-20260720}"
FINETUNE_LR="${BABYSTEPS_SUPERGLUE_LR:-3e-5}"
SHARDS_DIR="${BABYSTEPS_BABYLM2026_SHARDS_DIR:-${BABYSTEPS_CACHE_DIR:-$HOME/babylm-baby-steps-cache}/token_shards/babylm2026_strict_byte_bpe_16384_bos_eos}"
SOURCE_TOKENIZER_DIR="${BABYSTEPS_CACHE_DIR:-$HOME/babylm-baby-steps-cache}/tokenizers/babylm2026_strict_byte_bpe_16384"
BOS_TOKENIZER_DIR="${BABYSTEPS_BABYLM2026_BOS_TOKENIZER_DIR:-${BABYSTEPS_CACHE_DIR:-$HOME/babylm-baby-steps-cache}/tokenizers/babylm2026_strict_byte_bpe_16384_bos_default}"
PROTECTED_RUN_DIR="${RUNS_DIR}/training/llama_12l896_bpe16384_strict_muon_auxlr0p0001_seed42/20260711_081550"
PROTECTED_EVAL_DIR="${RUNS_DIR}/evaluation_full_zero_shot_llama_auxlr1e4_with_bos"

mkdir -p "${CAMPAIGN_DIR}/logs" "$STATUS_DIR"
LOG_PATH="${CAMPAIGN_DIR}/logs/queue.log"
exec > >(tee -a "$LOG_PATH") 2>&1

on_exit() {
  local status="$?"
  if [[ "$status" -ne 0 ]]; then
    echo "Queue failed with exit code ${status} at $(date --iso-8601=seconds)."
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

echo "BabyLM Strict LLaMA aux-LR 1e-4 + BOS submission queue"
echo "  config: ${CONFIG}"
echo "  run: ${RUN_DIR}"
echo "  protected 56% run: ${PROTECTED_RUN_DIR}"
echo "  protected 56% eval: ${PROTECTED_EVAL_DIR}"
echo "  BOS tokenizer: ${BOS_TOKENIZER_DIR}"
echo "  Hub repo: ${REPO_ID}"
echo "  Hub visibility on create: private"
echo "  finetuning LR: ${FINETUNE_LR}"
echo "  physical GPU: ${CUDA_VISIBLE_DEVICES:-4}"
echo "  isolated HF cache: ${BABYSTEPS_SUBMISSION_HF_HOME:-${CAMPAIGN_DIR}/hf_cache}"
echo "  log: ${LOG_PATH}"

for path in "$CONFIG" \
  "$TOKEN_FILE" \
  "${SHARDS_DIR}/meta.json" \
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

if [[ "$RUN_DIR" == "$PROTECTED_RUN_DIR" || "$RUN_DIR" == "$PROTECTED_EVAL_DIR" ]]; then
  echo "Refusing to use a protected 56% output path: ${RUN_DIR}" >&2
  exit 1
fi

if [[ ! -f "${STATUS_DIR}/training.complete" && -e "$RUN_DIR" ]]; then
  echo "Refusing to overwrite or guess how to resume partial training: $RUN_DIR" >&2
  exit 1
fi

require_free_gib 35

python -u scripts/tokenization/validate_submission_bos_tokenizer.py \
  --reference "$SOURCE_TOKENIZER_DIR" \
  --tokenizer "$BOS_TOKENIZER_DIR"

HF_TOKEN=""
IFS= read -r HF_TOKEN < "$TOKEN_FILE" || true
HF_TOKEN="${HF_TOKEN//$'\r'/}"
if [[ -z "$HF_TOKEN" ]]; then
  echo "Hugging Face token file is empty: $TOKEN_FILE" >&2
  exit 1
fi
export HF_TOKEN
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HF_HOME="${BABYSTEPS_SUBMISSION_HF_HOME:-${CAMPAIGN_DIR}/hf_cache}"

if [[ -f "${STATUS_DIR}/training.complete" ]]; then
  echo "[1/4] Training already complete; validating saved revisions"
else
  echo "[1/4] Training on GPU ${CUDA_VISIBLE_DEVICES} and saving all 28 Strict revisions"
  python -u scripts/train/train_causal_lm.py --config "$CONFIG"
  touch "${STATUS_DIR}/training.complete"
fi

python -u scripts/tokenization/validate_submission_bos_tokenizer.py \
  --reference "$SOURCE_TOKENIZER_DIR" \
  --tokenizer "$RUN_DIR"/chck_* "$RUN_DIR/final"

require_free_gib 18

if [[ -f "${STATUS_DIR}/upload.complete" ]]; then
  echo "[2/4] Hub upload already complete; validating remote BOS tokenizer"
else
  echo "[2/4] Validating and uploading main plus all 28 revisions"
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

echo "[3/4] Running BOS-aware full, LR=${FINETUNE_LR} finetuning, fast-revision, GlobalPIQA, and AoA evaluations"
bash scripts/eval/eval_babylm_strict_submission.sh "$REPO_ID" "$FINETUNE_LR"

RESULT_PATH="external/babylm-eval/strict/results/${REPO_ID##*/}/all_full_preds_and_fast_scores_causal.json"
if [[ ! -s "$RESULT_PATH" ]]; then
  echo "Submission result was not produced: $RESULT_PATH" >&2
  exit 1
fi
touch "${STATUS_DIR}/evaluation.complete"

echo "[4/4] Submission queue complete"
echo "  private Hub repo: https://huggingface.co/${REPO_ID}"
echo "  collated results: ${ROOT}/${RESULT_PATH}"
