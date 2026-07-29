#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$ROOT"

CONFIG="configs/train/llama_12l896_bpe16384_babylm2026_strict_muon_liger_submission_seed42.yaml"
RUN_NAME="llama_12l896_bpe16384_babylm2026_strict_muon_liger_submission_seed42"
RUNS_DIR="${BABYSTEPS_RUNS_DIR:-$HOME/babylm-baby-steps-runs}"
RUN_DIR="${RUNS_DIR}/training/${RUN_NAME}"
CAMPAIGN_DIR="${RUNS_DIR}/experiments/${RUN_NAME}"
TOKEN_FILE="${BABYSTEPS_HF_TOKEN_FILE:-${ROOT}/HF_TOKEN.txt}"
REPO_ID="${BABYSTEPS_HF_REPO_ID:-Jorgeis1/babylm-2026-strict-llama-12l896-muon-seed42}"
FINETUNE_LR="${BABYSTEPS_SUPERGLUE_LR:-8e-5}"

mkdir -p "${CAMPAIGN_DIR}/logs"
LOG_PATH="${CAMPAIGN_DIR}/logs/queue.log"
exec > >(tee -a "$LOG_PATH") 2>&1

echo "BabyLM Strict LLaMA submission queue"
echo "  config: ${CONFIG}"
echo "  run: ${RUN_DIR}"
echo "  Hub repo: ${REPO_ID}"
echo "  Hub visibility on create: private"
echo "  finetuning LR: ${FINETUNE_LR}"
echo "  physical GPU: ${CUDA_VISIBLE_DEVICES:-3}"
echo "  log: ${LOG_PATH}"

for path in "$CONFIG" \
  "$TOKEN_FILE" \
  "${BABYSTEPS_BABYLM2026_SHARDS_DIR:-${BABYSTEPS_CACHE_DIR:-$HOME/babylm-baby-steps-cache}/token_shards/babylm2026_strict_byte_bpe_16384_bos_eos}/meta.json" \
  "${BABYSTEPS_BABYLM2026_TOKENIZER_DIR:-${BABYSTEPS_CACHE_DIR:-$HOME/babylm-baby-steps-cache}/tokenizers/babylm2026_strict_byte_bpe_16384}/tokenizer.json" \
  "scripts/hf/upload_babylm_submission.py" \
  "scripts/eval/eval_babylm_strict_submission.sh"; do
  if [[ ! -s "$path" ]]; then
    echo "Missing or empty required input: $path" >&2
    exit 1
  fi
done

if [[ -e "$RUN_DIR" ]]; then
  echo "Refusing to overwrite existing run directory: $RUN_DIR" >&2
  exit 1
fi

# Keep the local upstream EWoK collation correction in force until it lands
# upstream. Without it, every fast EWoK score would be collated as zero.
if ! rg -Fq 'target = " ".join((data["Context1"], data["Target1"])).strip()' \
  external/babylm-eval/strict/evaluation_pipeline/collate_preds.py; then
  echo "Missing the required local fast-EWoK collation correction." >&2
  exit 1
fi

# Make the private repository readable by every evaluation subprocess without
# printing or placing the token on the command line.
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

echo "[1/4] Training and saving all 28 official Strict revisions"
python -u scripts/train/train_causal_lm.py --config "$CONFIG"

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

echo "[3/4] Running full, finetuning, fast-revision, GlobalPIQA, and AoA evaluations"
bash scripts/eval/eval_babylm_strict_submission.sh "$REPO_ID" "$FINETUNE_LR"

RESULT_PATH="external/babylm-eval/strict/results/${REPO_ID##*/}/all_full_preds_and_fast_scores_causal.json"
if [[ ! -s "$RESULT_PATH" ]]; then
  echo "Submission result was not produced: $RESULT_PATH" >&2
  exit 1
fi

echo "[4/4] Submission queue complete"
echo "  private Hub repo: https://huggingface.co/${REPO_ID}"
echo "  collated results: ${ROOT}/${RESULT_PATH}"
