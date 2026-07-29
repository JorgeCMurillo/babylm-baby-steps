#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$ROOT"

CONFIG="configs/train/gpt_bert_mixed_sid_style_adamuon_babylm2026_strict_small_submission_seed42.yaml"
RUN_NAME="gpt_bert_mixed_sid_style_adamuon_strict_small_submission_seed42"
RUNS_DIR="${BABYSTEPS_RUNS_DIR:-$HOME/babylm-baby-steps-runs}"
RUN_DIR="${RUNS_DIR}/training/${RUN_NAME}"
CAMPAIGN_DIR="${RUNS_DIR}/experiments/${RUN_NAME}"
CONDA_ENV="${BABYSTEPS_CONDA_ENV:-babylm}"
GPU="${GPU:-0}"
TOKEN_FILE="${BABYSTEPS_HF_TOKEN_FILE:-${ROOT}/HF_TOKEN.txt}"
REPO_ID="${BABYSTEPS_HF_REPO_ID:-Jorgeis1/babylm-2026-strict-small-gpt-bert-sid-style-adamuon-seed42}"
FINETUNE_LR="${BABYSTEPS_SUPERGLUE_LR:-8e-5}"
BACKEND="${BABYSTEPS_EVAL_BACKEND:-mntp}"
SID_SHARDS_DIR="${BABYSTEPS_BABYLM2026_STRICT_SMALL_GPT_BERT_MIXED_SID_SHARDS_DIR:-${BABYSTEPS_CACHE_DIR:-$HOME/babylm-baby-steps-cache}/token_shards/babylm2026_strict_small_gpt_bert_mixed_sid_eos_only}"
TOKENIZER_DIR="${BABYSTEPS_GPT_BERT_BASELINE_MIXED_TOKENIZER_DIR:-${BABYSTEPS_CACHE_DIR:-$HOME/babylm-baby-steps-cache}/tokenizers/gpt_bert_baseline_mixed}"
STAGE="${1:-train}"

usage() {
  echo "Usage: $0 {train|validate|publish|evaluate}"
}

require_file() {
  local path="$1"
  if [[ ! -s "$path" ]]; then
    echo "Missing or empty required input: $path" >&2
    exit 1
  fi
}

mkdir -p "${CAMPAIGN_DIR}/logs"
LOG_PATH="${CAMPAIGN_DIR}/logs/${STAGE}.log"
exec > >(tee -a "$LOG_PATH") 2>&1

echo "BabyLM Strict-Small GPT-BERT Sid-style submission"
echo "  stage: ${STAGE}"
echo "  config: ${CONFIG}"
echo "  run: ${RUN_DIR}"
echo "  Hub repo: ${REPO_ID}"
echo "  zero-shot backend: ${BACKEND}"
echo "  finetuning LR: ${FINETUNE_LR}"
echo "  GPU: ${GPU}"
echo "  log: ${LOG_PATH}"

case "$STAGE" in
  train)
    require_file "$CONFIG"
    require_file "${SID_SHARDS_DIR}/meta.json"
    require_file "${TOKENIZER_DIR}/tokenizer.json"
    if [[ -e "$RUN_DIR" ]]; then
      echo "Refusing to overwrite existing run directory: $RUN_DIR" >&2
      exit 1
    fi

    export CUDA_VISIBLE_DEVICES="$GPU"
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

    echo "[1/2] Training and saving all 19 official revisions"
    conda run --no-capture-output -n "$CONDA_ENV" \
      python -u scripts/train/train_hybrid_lm.py --config "$CONFIG"

    echo "[2/2] Validating local submission artifacts"
    conda run --no-capture-output -n "$CONDA_ENV" \
      python -u scripts/hf/upload_babylm_submission.py \
        --run-dir "$RUN_DIR" \
        --repo-id "$REPO_ID" \
        --track strict-small \
        --dry-run
    ;;
  validate)
    conda run --no-capture-output -n "$CONDA_ENV" \
      python -u scripts/hf/upload_babylm_submission.py \
        --run-dir "$RUN_DIR" \
        --repo-id "$REPO_ID" \
        --track strict-small \
        --dry-run
    ;;
  publish)
    require_file "$TOKEN_FILE"
    conda run --no-capture-output -n "$CONDA_ENV" \
      python -u scripts/hf/upload_babylm_submission.py \
        --run-dir "$RUN_DIR" \
        --repo-id "$REPO_ID" \
        --track strict-small \
        --token-file "$TOKEN_FILE" \
        --private
    ;;
  evaluate)
    CUDA_VISIBLE_DEVICES="$GPU" bash \
      scripts/eval/eval_babylm_strict_small_submission.sh \
      "$REPO_ID" "$FINETUNE_LR" "$BACKEND"
    ;;
  *)
    usage
    exit 2
    ;;
esac
