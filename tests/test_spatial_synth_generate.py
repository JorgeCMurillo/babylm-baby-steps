from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from babysteps.spatial_synth.generate import (
    DEFAULT_FAMILIES,
    DISTANCE_TEMPLATE_MODES,
    VERTICAL_PARAPHRASE_PAIRS,
    VERTICAL_TEMPLATE_MODES,
    generate_context_pairs,
    generate_examples,
    generate_items,
    render_relative_relation,
    render_world_relation,
    write_items,
)
from babysteps.spatial_synth.world import OPPOSITE
from babysteps.evaluation.ewok_context_sensitivity import read_ewok_items


def test_generate_items_balances_families_and_writes_hard_negatives() -> None:
    items = generate_items(len(DEFAULT_FAMILIES) * 2, seed=7)

    assert [item.template_family for item in items] == list(DEFAULT_FAMILIES) * 2
    for item in items:
        row = item.to_row()
        assert row["rank_objective"] == "completion_rank"
        assert row["context"]
        assert row["completion"]
        assert row["hard_negative"]
        assert row["completion"] != row["hard_negative"]
        assert row["text"] == f"{row['context']} {row['completion']}"
        assert row["negative_text"] == f"{row['context']} {row['hard_negative']}"
        assert item.negative_relation == OPPOSITE[item.true_relation]


def test_generate_examples_can_emit_context_rank_pairs() -> None:
    examples = generate_examples(
        len(DEFAULT_FAMILIES),
        seed=7,
        objective="context_rank",
    )

    assert [item.template_family for item in examples] == list(DEFAULT_FAMILIES)
    for item in examples:
        row = item.to_row()
        assert row["rank_objective"] == "context_rank"
        assert row["Domain"] == "synthetic-spatial-relations"
        assert row["Context1"]
        assert row["Context2"]
        assert row["Target1"]
        assert row["Target2"]
        assert row["Target1"] != row["Target2"]
        assert row["text11"] == f"{row['Context1']} {row['Target1']}"
        assert row["text21"] == f"{row['Context2']} {row['Target1']}"
        assert row["text22"] == f"{row['Context2']} {row['Target2']}"
        assert row["text12"] == f"{row['Context1']} {row['Target2']}"


def test_static_context_rank_pair_flips_world_and_relative_relations() -> None:
    pair = generate_context_pairs(1, seed=3, families=("static_egocentric",))[0]

    assert pair.template_family == "static_egocentric"
    assert pair.context2_world_relation == OPPOSITE[pair.context1_world_relation]
    assert pair.target2_relation == OPPOSITE[pair.target1_relation]
    assert pair.observer_facing in pair.context1
    assert pair.observer_facing in pair.context2


def test_absolute_role_swap_pair_inverts_world_relation() -> None:
    pair = generate_context_pairs(1, seed=5, families=("absolute_role_swap",))[0]

    assert pair.template_family == "absolute_role_swap"
    assert pair.relation_type == "world"
    assert pair.context2_world_relation == OPPOSITE[pair.context1_world_relation]
    assert pair.target1_relation == OPPOSITE[pair.context1_world_relation]
    assert pair.target2_relation == OPPOSITE[pair.context2_world_relation]
    assert pair.target2_relation == OPPOSITE[pair.target1_relation]


def test_legacy_reciprocal_inversion_family_still_works() -> None:
    pair = generate_context_pairs(1, seed=5, families=("reciprocal_inversion",))[0]

    assert pair.template_family == "reciprocal_inversion"
    assert pair.item_id.startswith("reciprocal_inversion:")
    assert pair.target1_relation == OPPOSITE[pair.context1_world_relation]


def test_vertical_paraphrase_role_swap_pair_covers_modes_and_phrases() -> None:
    pairs = generate_context_pairs(
        len(VERTICAL_TEMPLATE_MODES) * 2 * len(VERTICAL_PARAPHRASE_PAIRS),
        seed=8,
        families=("vertical_paraphrase_role_swap",),
    )

    assert {pair.template_family for pair in pairs} == {
        "vertical_paraphrase_role_swap"
    }
    assert {pair.context_diff for pair in pairs} == set(VERTICAL_TEMPLATE_MODES)
    assert {pair.target1_relation for pair in pairs} == {"above", "below"}
    assert {pair.target2_relation for pair in pairs} == {"above", "below"}
    assert all(pair.target1_relation == OPPOSITE[pair.target2_relation] for pair in pairs)
    assert all(pair.concept_a in {"above", "below"} for pair in pairs)
    assert all(pair.concept_b in {"above", "below"} for pair in pairs)

    contexts = " ".join(
        f"{pair.context1} {pair.context2}"
        for pair in pairs
    )
    assert "over" in contexts
    assert "under" in contexts
    assert "on top of" in contexts
    assert "beneath" in contexts
    assert "higher than" in contexts
    assert "lower than" in contexts


def test_vertical_paraphrase_role_swap_completion_rows_use_literal_targets() -> None:
    items = generate_items(
        len(VERTICAL_TEMPLATE_MODES) * 2,
        seed=9,
        families=("vertical_paraphrase_role_swap",),
    )

    assert {item.template_family for item in items} == {"vertical_paraphrase_role_swap"}
    assert {item.true_relation for item in items} == {"above", "below"}
    for item in items:
        assert item.relation_type == "vertical"
        assert item.negative_relation == OPPOSITE[item.true_relation]
        assert item.true_relation in item.completion
        assert item.negative_relation in item.hard_negative


def test_close_far_distance_pair_covers_minimal_subtypes() -> None:
    pairs = generate_context_pairs(
        len(DISTANCE_TEMPLATE_MODES) * 2,
        seed=10,
        families=("close_far_distance",),
    )

    assert {pair.template_family for pair in pairs} == {"close_far_distance"}
    assert {pair.context_diff for pair in pairs} == set(DISTANCE_TEMPLATE_MODES)
    assert {pair.target1_relation for pair in pairs} == {"close", "far"}
    assert {pair.target2_relation for pair in pairs} == {"close", "far"}
    assert all(pair.target1_relation == OPPOSITE[pair.target2_relation] for pair in pairs)

    contexts = " ".join(f"{pair.context1} {pair.context2}" for pair in pairs)
    assert "1 step" in contexts
    assert "8 steps" in contexts
    assert "walks toward" in contexts
    assert "walks away" in contexts


def test_close_far_symmetric_role_swap_preserves_distance_relation() -> None:
    # The third local index is the first symmetric-role-swap item.
    pair = generate_context_pairs(
        3,
        seed=11,
        families=("close_far_distance",),
    )[2]

    assert pair.context_diff == "symmetric_role_swap"
    assert pair.target1_relation in pair.context1
    assert pair.target1_relation in pair.target1
    assert pair.target2_relation in pair.context2
    assert pair.target2_relation in pair.target2


def test_close_far_distance_completion_rows_use_distance_targets() -> None:
    items = generate_items(
        len(DISTANCE_TEMPLATE_MODES) * 2,
        seed=12,
        families=("close_far_distance",),
    )

    assert {item.template_family for item in items} == {"close_far_distance"}
    assert {item.true_relation for item in items} == {"close", "far"}
    for item in items:
        assert item.relation_type == "distance"
        assert item.negative_relation == OPPOSITE[item.true_relation]
        assert item.true_relation in item.completion
        assert item.negative_relation in item.hard_negative


def test_egocentric_same_facing_role_swap_pair_inverts_relative_relation() -> None:
    pair = generate_context_pairs(
        1,
        seed=6,
        families=("egocentric_same_facing_role_swap",),
    )[0]

    assert pair.template_family == "egocentric_same_facing_role_swap"
    assert pair.relation_type == "egocentric"
    assert pair.context_type == "egocentric_same_facing_role_swap"
    assert pair.before_facing1 == pair.after_facing1
    assert pair.before_facing2 == pair.after_facing2
    assert pair.before_facing1 == pair.before_facing2
    assert pair.target1_relation == OPPOSITE[pair.target2_relation]
    assert pair.target1_relation in pair.target1
    assert pair.target2_relation in pair.target2
    assert pair.before_facing1 in pair.context1
    assert pair.before_facing1 in pair.context2


def test_egocentric_same_facing_role_swap_does_not_oversample_left_right() -> None:
    pairs = generate_context_pairs(
        16,
        seed=6,
        families=("egocentric_same_facing_role_swap",),
    )

    inverse_pair_counts = Counter(
        tuple(sorted((pair.target1_relation, pair.target2_relation)))
        for pair in pairs
    )
    assert inverse_pair_counts[("behind", "front")] == 8
    assert inverse_pair_counts[("left", "right")] == 8


def test_turn_context_rank_pair_uses_context_turn_as_the_contrast() -> None:
    pair = generate_context_pairs(1, seed=4, families=("turn_update_basic",))[0]

    assert pair.template_family == "turn_update_basic"
    assert pair.turn1 != pair.turn2
    assert pair.before_facing1 == pair.before_facing2
    assert pair.after_facing1 != pair.after_facing2
    assert pair.target1_relation != pair.target2_relation


def test_static_egocentric_rows_ground_facing_to_relative_relation() -> None:
    item = generate_items(1, seed=3, families=("static_egocentric",))[0]

    assert item.template_family == "static_egocentric"
    assert item.relation_type == "egocentric"
    assert item.observer in item.context
    assert item.observer_facing in item.context
    assert item.completion == render_relative_relation(
        item.figure,
        item.observer,
        item.true_relation,
    )


def test_world_renderer_handles_cardinal_and_vertical_phrases() -> None:
    assert render_world_relation("the cup", "the box", "east") == "The cup is east of the box."
    assert render_world_relation("the cup", "the box", "above") == "The cup is above the box."


def test_turn_update_rows_change_facing_and_keep_world_offset() -> None:
    item = generate_items(1, seed=4, families=("turn_update_basic",))[0]

    assert item.template_family == "turn_update_basic"
    assert item.before_facing
    assert item.after_facing
    assert item.turn in {"left", "right", "around"}
    assert item.before_facing != item.after_facing
    assert item.world_relation in {"north", "east", "south", "west"}


def test_write_items_jsonl_and_csv(tmp_path: Path) -> None:
    items = generate_items(len(DEFAULT_FAMILIES), seed=11)
    jsonl_path = tmp_path / "spatial.jsonl"
    csv_path = tmp_path / "spatial.csv"

    write_items(items, jsonl_path)
    write_items(items, csv_path)

    json_rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(json_rows) == len(DEFAULT_FAMILIES)
    assert json_rows[0]["item_id"].startswith("static_egocentric:")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == len(DEFAULT_FAMILIES)
    assert csv_rows[1]["item_id"].startswith(f"{DEFAULT_FAMILIES[1]}:")


def test_context_rank_jsonl_is_ewok_readable(tmp_path: Path) -> None:
    pairs = generate_context_pairs(3, seed=13)
    jsonl_path = tmp_path / "spatial_context_rank.jsonl"

    write_items(pairs, jsonl_path)

    ewok_items = read_ewok_items(jsonl_path)
    assert len(ewok_items) == 3
    assert ewok_items[0].domain == "synthetic-spatial-relations"
    assert ewok_items[0].context1 == pairs[0].context1
    assert ewok_items[0].target2 == pairs[0].target2
