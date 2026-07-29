#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 2 ]]; then
  echo "Usage: $0 MODEL_PATH OUTPUT_DIR" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONDA_ENV="${BABYSTEPS_CONDA_ENV:-babylm}"
GPU="${BABYSTEPS_GLOBAL_PIQA_GPU:-${BABYSTEPS_GPU:-0}}"
PIPELINE_DIR="${BABYSTEPS_EVAL_PIPELINE_DIR:-${ROOT}/external/babylm-eval/strict}"
DATA_DIR="${BABYSTEPS_FULL_EVAL_DATA_DIR:-${PIPELINE_DIR}/evaluation_data/full_eval}"
BATCH_SIZE="${BABYSTEPS_GLOBAL_PIQA_BATCH_SIZE:-64}"
MODEL_PATH="$1"
OUTPUT_DIR="$2"

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "Missing model checkpoint: ${MODEL_PATH}" >&2
  exit 1
fi
for task in global_piqa_parallel global_piqa_nonparallel; do
  if [[ ! -f "${DATA_DIR}/${task}/eng_latn.jsonl" ]]; then
    echo "Missing GlobalPIQA data: ${DATA_DIR}/${task}/eng_latn.jsonl" >&2
    exit 1
  fi
done

mkdir -p "$OUTPUT_DIR"
cd "$PIPELINE_DIR"

for task in global_piqa_parallel global_piqa_nonparallel; do
  echo "[GlobalPIQA] ${task}"
  env \
    "CUDA_VISIBLE_DEVICES=${GPU}" \
    "TOKENIZERS_PARALLELISM=false" \
    conda run --no-capture-output -n "$CONDA_ENV" \
    python -m evaluation_pipeline.sentence_zero_shot.run \
      --model_path_or_name "$MODEL_PATH" \
      --backend causal \
      --task "$task" \
      --data_path "${DATA_DIR}/${task}" \
      --output_dir "$OUTPUT_DIR" \
      --batch_size "$BATCH_SIZE" \
      --save_predictions
done

cd "$ROOT"
conda run --no-capture-output -n "$CONDA_ENV" \
  python scripts/eval/summarize_global_piqa.py \
    --results-dir "$OUTPUT_DIR" \
    --model-path "$MODEL_PATH" \
    --data-dir "$DATA_DIR"
