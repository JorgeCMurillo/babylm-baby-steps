#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONDA_ENV="${BABYSTEPS_CONDA_ENV:-babylm}"
GPU="${GPU:-0}"
SEED="${SEED:-42}"
RUNS_DIR="${BABYSTEPS_RUNS_DIR:-${HOME}/babylm-baby-steps-runs}"
OUTPUT_ROOT="${BABYSTEPS_OUTPUT_ROOT:-${RUNS_DIR}/evaluation/gpt_bert_adamuon_semantics_pilot}"

usage() {
  echo "Usage: $0 {local_reference|objective_only|packing_only|sid_style}"
}

variant="${1:-}"
case "${variant}" in
  local_reference|objective_only|packing_only|sid_style) ;;
  *)
    usage
    exit 2
    ;;
esac

run_base="${RUNS_DIR}/training/gpt_bert_mixed_adamuon_semantics_${variant}_s${SEED}"
run_dir="$({
  find "${run_base}" -mindepth 1 -maxdepth 1 -type d -print 2>/dev/null || true
} | sort | tail -n 1)"
checkpoint="${run_dir}/model_tail_avg"
if [[ -z "${run_dir}" || ! -f "${checkpoint}/pytorch_model.bin" ]]; then
  echo "Missing tail-average checkpoint under ${run_base}." >&2
  exit 1
fi

variant_root="${OUTPUT_ROOT}/seed_${SEED}/${variant}"
mntp_root="${variant_root}/mntp_likelihood"
ewok_root="${variant_root}/ewok_context"
global_piqa_root="${variant_root}/global_piqa"

echo "Evaluating ${variant}, seed ${SEED}, on GPU ${GPU}"
echo "Checkpoint: ${checkpoint}"
echo "Output: ${variant_root}"

if ! find "${mntp_root}" -name likelihood_summary.csv -print -quit 2>/dev/null | grep -q .; then
  env \
    "CUDA_VISIBLE_DEVICES=${GPU}" \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    conda run --no-capture-output -n "${CONDA_ENV}" \
    python -u "${ROOT}/scripts/eval/eval_mntp_likelihood_hf.py" \
      --model "${checkpoint}" \
      --tasks blimp blimp_supplement entity_tracking comps \
      --eval-root "${ROOT}/external/babylm-eval/strict/evaluation_data/full_eval" \
      --batch-size 64 \
      --score-reduction sum \
      --trust-remote-code \
      --local-files-only \
      --no-items \
      --output-dir "${mntp_root}"
else
  echo "[skip] likelihood benchmarks already complete."
fi

if [[ ! -f "${ewok_root}/ewok_context_summary.csv" ]]; then
  env \
    "CUDA_VISIBLE_DEVICES=${GPU}" \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    conda run --no-capture-output -n "${CONDA_ENV}" \
    python -u "${ROOT}/scripts/eval/eval_ewok_context_sensitivity.py" \
      --checkpoint "${checkpoint}" \
      --ewok-data-dir "${ROOT}/external/babylm-eval/strict/evaluation_data/full_eval/ewok_filtered" \
      --batch-size 64 \
      --score-reduction sum \
      --device cuda \
      --output-dir "${ewok_root}"
else
  echo "[skip] EWoK benchmark already complete."
fi

if [[ ! -f "${global_piqa_root}/global_piqa_summary.json" ]]; then
  env \
    "BABYSTEPS_CONDA_ENV=${CONDA_ENV}" \
    "BABYSTEPS_GLOBAL_PIQA_GPU=${GPU}" \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    bash "${ROOT}/scripts/eval/eval_global_piqa_local_checkpoint.sh" \
      "${checkpoint}" \
      "${global_piqa_root}"
else
  echo "[skip] GlobalPIQA benchmark already complete."
fi

echo "Completed ${variant}, seed ${SEED}."
