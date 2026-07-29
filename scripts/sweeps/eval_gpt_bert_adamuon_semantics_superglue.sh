#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GPU="${GPU:-0}"
RUNS_DIR="${BABYSTEPS_RUNS_DIR:-${HOME}/babylm-baby-steps-runs}"
LR="${BABYSTEPS_SUPERGLUE_LR:-8e-5}"
FINETUNE_SEED="${BABYSTEPS_FINETUNE_SEED:-42}"
OUTPUT_ROOT="${BABYSTEPS_SUPERGLUE_OUTPUT_ROOT:-${RUNS_DIR}/evaluation/gpt_bert_adamuon_semantics_pilot/superglue_lr${LR}_ftseed${FINETUNE_SEED}}"
LOG_DIR="${BABYSTEPS_SUPERGLUE_LOG_DIR:-${OUTPUT_ROOT}/logs}"

usage() {
  echo "Usage: $0 VARIANT:SEED [VARIANT:SEED ...]"
}

if [[ "$#" -eq 0 ]]; then
  usage
  exit 2
fi

checkpoint_specs=()
for item in "$@"; do
  variant="${item%%:*}"
  seed="${item#*:}"
  if [[ "${variant}:${seed}" != "${item}" ]]; then
    usage
    exit 2
  fi
  case "${variant}" in
    local_reference|objective_only|packing_only|sid_style) ;;
    *)
      echo "Unsupported pilot variant: ${variant}" >&2
      exit 2
      ;;
  esac
  if [[ ! "${seed}" =~ ^[0-9]+$ ]]; then
    echo "Invalid seed: ${seed}" >&2
    exit 2
  fi

  run_base="${RUNS_DIR}/training/gpt_bert_mixed_adamuon_semantics_${variant}_s${seed}"
  run_dir="$({
    find "${run_base}" -mindepth 1 -maxdepth 1 -type d -print 2>/dev/null || true
  } | sort | tail -n 1)"
  checkpoint="${run_dir}/model_tail_avg"
  if [[ -z "${run_dir}" || ! -f "${checkpoint}/pytorch_model.bin" ]]; then
    echo "Missing tail-average checkpoint under ${run_base}." >&2
    exit 1
  fi
  checkpoint_specs+=("${variant}_s${seed}=${checkpoint}")
done

echo "GPT-BERT semantics-pilot SuperGLUE queue"
echo "  GPU: ${GPU}"
echo "  learning rate: ${LR}"
echo "  fine-tuning seed: ${FINETUNE_SEED}"
echo "  output root: ${OUTPUT_ROOT}"

env \
  "BABYSTEPS_SUPERGLUE_GPU=${GPU}" \
  "BABYSTEPS_SUPERGLUE_LR=${LR}" \
  "BABYSTEPS_FINETUNE_SEED=${FINETUNE_SEED}" \
  "BABYSTEPS_SUPERGLUE_OUTPUT_ROOT=${OUTPUT_ROOT}" \
  "BABYSTEPS_SUPERGLUE_LOG_DIR=${LOG_DIR}" \
  bash "${ROOT}/scripts/eval/eval_superglue_llama_nextlat_gpu3.sh" \
    "${checkpoint_specs[@]}"
