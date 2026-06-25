#!/usr/bin/env python3
"""Generate synthetic spatial-relation rows from symbolic scenes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

from babysteps.paths import expand_env_vars, resolve_path
from babysteps.spatial_synth.generate import (
    DEFAULT_FAMILIES,
    DEFAULT_RANK_OBJECTIVE,
    RankObjective,
    generate_examples,
    write_items,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "data" / "spatial_relations_synth.yaml"


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return expand_env_vars(yaml.safe_load(f) or {})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="YAML config with generator/output settings.",
    )
    parser.add_argument("--output", help="Output path. Suffix chooses JSONL or CSV.")
    parser.add_argument("--format", choices=("jsonl", "csv"), help="Override output format.")
    parser.add_argument("--n", type=int, help="Number of synthetic items to generate.")
    parser.add_argument("--seed", type=int, help="Random seed.")
    parser.add_argument(
        "--objective",
        choices=("completion_rank", "context_rank"),
        help="Rank objective/output schema to generate.",
    )
    parser.add_argument(
        "--families",
        nargs="+",
        choices=DEFAULT_FAMILIES,
        help="Template families to include, round-robin balanced.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = resolve_path(args.config, base_dir=Path.cwd())
    config = load_yaml_config(config_path)
    generator_config = config.get("generator", {})
    output_config = config.get("output", {})

    count = int(args.n if args.n is not None else generator_config.get("n", 1000))
    seed = int(args.seed if args.seed is not None else generator_config.get("seed", 0))
    families = tuple(args.families or generator_config.get("families", DEFAULT_FAMILIES))
    objective: RankObjective = (
        args.objective
        or generator_config.get("objective", DEFAULT_RANK_OBJECTIVE)
    )

    output_value = args.output or output_config.get("path")
    if not output_value:
        raise ValueError("Set output.path in the config or pass --output.")
    output_path = resolve_path(
        output_value,
        base_dir=Path.cwd() if args.output else ROOT,
    )
    output_format = args.format or output_config.get("format")

    items = generate_examples(count, seed=seed, families=families, objective=objective)
    write_items(items, output_path, output_format=output_format)

    family_counts = {family: 0 for family in families}
    for item in items:
        family_counts[item.template_family] = family_counts.get(item.template_family, 0) + 1

    unit = "pairs" if objective == "context_rank" else "items"
    print(f"Wrote {len(items):,} spatial-relation {unit} to {output_path}")
    print(f"Objective: {objective}")
    print("Families: " + ", ".join(f"{k}={v}" for k, v in family_counts.items()))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
