#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="${CONFIG:-${ROOT}/configs/train/prototypes/gpt_bert_mixed_adamuon_semantics_pilot_seed42.yaml}"
CONDA_ENV="${CONDA_ENV:-babylm}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SEED="${SEED:-42}"
GPU="${GPU:-0}"
LOCAL_SHARDS_DIR="${BABYSTEPS_BABYLM2026_STRICT_SMALL_GPT_BERT_BASELINE_MIXED_SHARDS_DIR:-${BABYSTEPS_CACHE_DIR:-${HOME}/babylm-baby-steps-cache}/token_shards/babylm2026_strict_small_gpt_bert_baseline_mixed}"
SID_SHARDS_DIR="${BABYSTEPS_BABYLM2026_STRICT_SMALL_GPT_BERT_MIXED_SID_SHARDS_DIR:-${BABYSTEPS_CACHE_DIR:-${HOME}/babylm-baby-steps-cache}/token_shards/babylm2026_strict_small_gpt_bert_mixed_sid_eos_only}"

usage() {
  echo "Usage: $0 {local_reference|objective_only|packing_only|sid_style|all}"
}

run_variant() {
  local variant="$1"
  local packing_mode objective_granularity objective_cycle_start shards_dir

  case "${variant}" in
    local_reference)
      packing_mode="continuous"
      objective_granularity="update"
      objective_cycle_start="causal"
      shards_dir="${LOCAL_SHARDS_DIR}"
      ;;
    objective_only)
      packing_mode="continuous"
      objective_granularity="microbatch"
      objective_cycle_start="masked"
      shards_dir="${LOCAL_SHARDS_DIR}"
      ;;
    packing_only)
      packing_mode="sid_wrapped"
      objective_granularity="update"
      objective_cycle_start="causal"
      shards_dir="${SID_SHARDS_DIR}"
      ;;
    sid_style)
      packing_mode="sid_wrapped"
      objective_granularity="microbatch"
      objective_cycle_start="masked"
      shards_dir="${SID_SHARDS_DIR}"
      ;;
    *)
      usage
      return 2
      ;;
  esac

  if [[ ! -f "${shards_dir}/meta.json" ]]; then
    echo "Missing token shards for ${variant}: ${shards_dir}/meta.json" >&2
    return 1
  fi

  local run_name="gpt_bert_mixed_adamuon_semantics_${variant}_s${SEED}"
  echo "Launching ${run_name} on GPU ${GPU}"
  CUDA_VISIBLE_DEVICES="${GPU}" conda run --no-capture-output -n "${CONDA_ENV}" \
    "${PYTHON_BIN}" -u "${ROOT}/scripts/train/train_hybrid_lm.py" \
    --config "${CONFIG}" \
    --set "run.name=${run_name}" \
    --set "run.seed=${SEED}" \
    --set "data.data_dir=${shards_dir}" \
    --set "data.packing_mode=${packing_mode}" \
    --set "hybrid.objective_granularity=${objective_granularity}" \
    --set "hybrid.objective_cycle_start=${objective_cycle_start}"
}

variant="${1:-}"
if [[ -z "${variant}" ]]; then
  usage
  exit 2
fi

if [[ "${variant}" == "all" ]]; then
  for item in local_reference objective_only packing_only sid_style; do
    run_variant "${item}"
  done
else
  run_variant "${variant}"
fi
