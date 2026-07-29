#!/usr/bin/env python3
"""Summarize the two English GlobalPIQA splits from strict-eval predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


TASKS = ("global_piqa_parallel", "global_piqa_nonparallel")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--backend", default="causal")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def score_split(
    predictions_path: Path, data_path: Path
) -> dict[str, int | float]:
    predictions = json.loads(predictions_path.read_text())
    correct = 0
    total = 0

    with data_path.open() as handle:
        for line in handle:
            row = json.loads(line)
            example_id = row["example_id"]
            prediction = predictions[example_id]["predictions"][0]["pred"]
            target = row[f"solution{row['label']}"]
            correct += int(prediction.strip() == target.strip())
            total += 1

    accuracy = correct / total
    return {
        "correct": correct,
        "total": total,
        "accuracy": accuracy,
        "accuracy_percent": 100.0 * accuracy,
    }


def main() -> None:
    args = parse_args()
    model_name = args.model_path.name
    split_results = {}

    for task in TASKS:
        predictions_path = (
            args.results_dir
            / model_name
            / args.revision
            / "zero_shot"
            / args.backend
            / task
            / task
            / "predictions.json"
        )
        data_path = args.data_dir / task / "eng_latn.jsonl"
        split_results[task] = score_split(predictions_path, data_path)

    macro_accuracy = sum(
        result["accuracy"] for result in split_results.values()
    ) / len(split_results)
    summary = {
        "model_path": str(args.model_path),
        "model_name": model_name,
        "backend": args.backend,
        "revision": args.revision,
        "splits": split_results,
        "macro_accuracy": macro_accuracy,
        "macro_accuracy_percent": 100.0 * macro_accuracy,
    }

    output_json = args.output_json or args.results_dir / "global_piqa_summary.json"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    for task in TASKS:
        result = split_results[task]
        print(
            f"{task}={result['accuracy_percent']:.2f}% "
            f"({result['correct']}/{result['total']})"
        )
    print(f"macro_accuracy={summary['macro_accuracy_percent']:.2f}%")
    print(f"summary_json={output_json}")


if __name__ == "__main__":
    main()
