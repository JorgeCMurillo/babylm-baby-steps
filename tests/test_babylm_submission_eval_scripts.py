from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STRICT_SCRIPT = ROOT / "scripts" / "eval" / "eval_babylm_strict_submission.sh"
STRICT_SMALL_SCRIPT = ROOT / "scripts" / "eval" / "eval_babylm_strict_small_submission.sh"
STRICT_QUEUE = ROOT / "scripts" / "sweeps" / "run_llama_strict_submission_gpu3.sh"
SID_STYLE_STRICT_SMALL_QUEUE = (
    ROOT / "scripts" / "sweeps" / "run_gpt_bert_sid_style_strict_small_submission.sh"
)


def test_strict_submission_eval_script_has_valid_shell_syntax() -> None:
    subprocess.run(["bash", "-n", str(STRICT_SCRIPT)], check=True)


def test_strict_submission_eval_script_rejects_missing_repo() -> None:
    result = subprocess.run(
        ["bash", str(STRICT_SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "HUB_REPO_ID [FINETUNE_LR]" in result.stderr


def test_strict_submission_eval_script_runs_complete_official_sequence() -> None:
    script = STRICT_SCRIPT.read_text(encoding="utf-8")
    expected_commands = [
        'bash -e scripts/eval_zero_shot.sh "$MODEL_REPO" causal',
        (
            'bash -e scripts/eval_finetuning.sh --model_path "$MODEL_REPO" '
            '--lr "$FINETUNE_LR" --seed 42'
        ),
        (
            'bash -e scripts/eval_zero_shot_fast_all_revisions.sh '
            '"$MODEL_REPO" causal strict'
        ),
        'bash -e scripts/eval_zero_shot_global_piqa.sh "$MODEL_REPO" causal strict',
        'bash -e scripts/eval_aoa.sh "$MODEL_REPO" causal non-strict-small',
        'bash -e scripts/collate_preds.sh "${MODEL_REPO##*/}" causal strict',
    ]

    positions = [script.index(command) for command in expected_commands]
    assert positions == sorted(positions)
    assert "all_full_preds_and_fast_scores_causal.json" in script
    assert "[[ ! -s \"$COLLATED_PATH\" ]]" in script


def test_llama_strict_submission_queue_has_valid_shell_syntax() -> None:
    subprocess.run(["bash", "-n", str(STRICT_QUEUE)], check=True)


def test_llama_strict_submission_queue_is_end_to_end_and_private() -> None:
    script = STRICT_QUEUE.read_text(encoding="utf-8")

    assert "CUDA_VISIBLE_DEVICES:-3" in script
    assert "Training and saving all 28 official Strict revisions" in script
    assert script.count("--track strict") == 2
    assert script.count("--private") == 2
    assert "--dry-run" in script
    assert 'bash scripts/eval/eval_babylm_strict_submission.sh' in script
    assert "all_full_preds_and_fast_scores_causal.json" in script
    assert "export HF_TOKEN" in script
    assert "set -x" not in script


def test_strict_small_submission_eval_accepts_mntp_backend() -> None:
    subprocess.run(["bash", "-n", str(STRICT_SMALL_SCRIPT)], check=True)
    script = STRICT_SMALL_SCRIPT.read_text(encoding="utf-8")

    assert 'BACKEND="${3:-${BABYSTEPS_EVAL_BACKEND:-causal}}"' in script
    assert 'scripts/eval_zero_shot.sh "$MODEL_REPO" "$BACKEND"' in script
    assert 'all_full_preds_and_fast_scores_${BACKEND}.json' in script


def test_sid_style_strict_small_queue_separates_local_and_external_stages() -> None:
    subprocess.run(["bash", "-n", str(SID_STYLE_STRICT_SMALL_QUEUE)], check=True)
    script = SID_STYLE_STRICT_SMALL_QUEUE.read_text(encoding="utf-8")

    assert 'STAGE="${1:-train}"' in script
    assert "train|validate|publish|evaluate" in script
    assert "--track strict-small" in script
    assert "--dry-run" in script
    assert 'BACKEND="${BABYSTEPS_EVAL_BACKEND:-mntp}"' in script
    assert "--private" in script
