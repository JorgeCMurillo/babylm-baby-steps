from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_superglue_eval_summarizes_checkpoint_basename() -> None:
    script = (
        ROOT / "scripts" / "eval" / "eval_superglue_llama_nextlat_gpu3.sh"
    ).read_text(encoding="utf-8")

    assert 'model_name="$(basename "$checkpoint")"' in script
    assert '--model-name "$model_name"' in script
    assert 'summarize_model "$name" "$checkpoint" "$results_dir"' in script
