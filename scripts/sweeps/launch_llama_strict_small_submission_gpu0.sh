#!/usr/bin/env bash
set -euo pipefail

# Start the reproducible BabyLM Strict-Small (100M-track) LLaMA submission run
# on physical GPU 0.  Hub upload/evaluation is deliberately separate so no
# credentials are retained in this repository or tmux command line.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$ROOT"

CONFIG="configs/train/llama_12l896_bpe16384_babylm2026_strict_small_muon_liger_submission_seed42.yaml"
RUNS_DIR="${BABYSTEPS_RUNS_DIR:-$HOME/babylm-baby-steps-runs}"
RUN_NAME="llama_12l896_bpe16384_babylm2026_strict_small_muon_liger_submission_seed42"
RUN_DIR="${RUNS_DIR}/training/${RUN_NAME}"
CAMPAIGN_DIR="${RUNS_DIR}/experiments/${RUN_NAME}"
SESSION="${BABYSTEPS_TMUX_SESSION:-llama_strictsmall_submission_g0}"

for path in "$CONFIG" \
  "${BABYSTEPS_BABYLM2026_STRICT_SMALL_SHARDS_DIR:-${BABYSTEPS_CACHE_DIR:-$HOME/babylm-baby-steps-cache}/token_shards/babylm2026_strict_small_byte_bpe_16384_bos_eos}/meta.json" \
  "${BABYSTEPS_BABYLM2026_STRICT_SMALL_TOKENIZER_DIR:-${BABYSTEPS_CACHE_DIR:-$HOME/babylm-baby-steps-cache}/tokenizers/babylm2026_strict_small_byte_bpe_16384}/tokenizer.json"; do
  if [[ ! -f "$path" ]]; then
    echo "Missing required input: $path" >&2
    exit 1
  fi
done
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION" >&2
  exit 1
fi
if [[ -e "$RUN_DIR" ]]; then
  echo "Refusing to reuse existing run directory: $RUN_DIR" >&2
  exit 1
fi

mkdir -p "$CAMPAIGN_DIR/logs"
LOG_PATH="$CAMPAIGN_DIR/logs/training.log"
printf -v COMMAND \
  'exec env CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True BABYSTEPS_RUNS_DIR=%q conda run --no-capture-output -n babylm python -u scripts/train/train_causal_lm.py --config %q 2>&1 | tee -a %q' \
  "$RUNS_DIR" "$CONFIG" "$LOG_PATH"

echo "Launching ${RUN_NAME} on GPU 0"
echo "  checkpoints: chck_1M..chck_10M, chck_20M..chck_100M, final"
echo "  tmux: ${SESSION}"
echo "  log: ${LOG_PATH}"
tmux new-session -d -s "$SESSION" -c "$ROOT" "$COMMAND"
echo "Attach with: tmux attach -t ${SESSION}"
