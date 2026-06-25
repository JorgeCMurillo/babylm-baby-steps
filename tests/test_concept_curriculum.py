from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

from babysteps.concept_curriculum.audit import audit_document
from babysteps.concept_curriculum.pipeline import (
    DeterministicConceptCurriculumMockGenerator,
    build_material_class_render_prompt,
    build_render_prompt,
    build_scenario_specs,
    load_pipeline_config,
    run_concept_curriculum_pipeline,
)
from babysteps.cli.audit_concept_curriculum import main as audit_main


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "concept_curriculum" / "stir_pilot_20.json"
POUR_CONFIG_PATH = ROOT / "configs" / "concept_curriculum" / "pour_pilot_20.json"
SQUEEZE_CONFIG_PATH = ROOT / "configs" / "concept_curriculum" / "squeeze_pilot_20.json"
MATERIAL_AFFORDANCE_EWOK_CONFIG_PATH = (
    ROOT / "configs" / "concept_curriculum" / "material_affordance_ewok_20.json"
)
EXPECTED_SIGNAL_ORDER_COUNTS_20 = {
    "positive_then_boundary": 4,
    "boundary_then_positive": 4,
    "neighbor_then_target": 4,
    "target_then_neighbor": 4,
    "material_choice_pair": 4,
}


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def test_stir_pilot_planner_balances_document_types():
    config = load_pipeline_config(CONFIG_PATH)

    specs = build_scenario_specs(config)

    assert len(specs) == 20
    assert Counter(spec["document_type"] for spec in specs) == {
        "direct_positive": 5,
        "subtype_explanation": 5,
        "state_contrast": 5,
        "neighbor_contrast": 5,
    }
    assert {spec["concept_id"] for spec in specs} == {"stir"}
    assert {spec["coverage_pack_id"] for spec in specs} == {"general_affordance"}
    assert all(spec["lexical_forms"] == ["stir", "stirs", "stirred", "stirring"] for spec in specs)
    assert Counter(spec["style_id"] for spec in specs) == {
        "concept_map_paragraph": 5,
        "observation_log": 5,
        "child_science_explanation": 5,
        "everyday_narrative": 5,
    }
    assert Counter(spec["signal_order_id"] for spec in specs) == EXPECTED_SIGNAL_ORDER_COUNTS_20


def test_stir_pilot_planner_covers_general_buckets():
    config = load_pipeline_config(CONFIG_PATH)
    specs = build_scenario_specs(config)

    positive_subtypes = {
        spec.get("positive_subtype_id")
        for spec in specs
        if spec["document_type"] in {"direct_positive", "subtype_explanation", "neighbor_contrast"}
    }
    state_cases = {spec.get("state_case_id") for spec in specs if spec["document_type"] == "state_contrast"}
    neighbors = {spec.get("neighbor") for spec in specs if spec["document_type"] == "neighbor_contrast"}

    assert "soft_unset_gels_foams" in positive_subtypes
    assert "gases_vapors" in positive_subtypes
    assert "loose_chunks_aggregates" in positive_subtypes
    assert state_cases == {
        "cement_sets",
        "chocolate_solidifies",
        "gelatin_firms",
        "clay_dries_hard",
        "grains_pack",
    }
    assert neighbors == {"mix", "swirl", "shake", "pour", "knead"}


def test_pour_pilot_planner_and_prompt_are_concept_specific():
    config = load_pipeline_config(POUR_CONFIG_PATH)

    specs = build_scenario_specs(config)
    prompt = build_render_prompt(
        specs=specs[:6],
        concept_profile=config["concept_profile"],
        constraints=config["document_constraints"],
    )

    assert len(specs) == 20
    assert Counter(spec["document_type"] for spec in specs) == {
        "direct_positive": 5,
        "subtype_explanation": 5,
        "state_contrast": 5,
        "neighbor_contrast": 5,
    }
    assert {spec["concept_id"] for spec in specs} == {"pour"}
    assert all(spec["lexical_forms"] == ["pour", "pours", "poured", "pouring"] for spec in specs)
    assert Counter(spec["style_id"] for spec in specs) == {
        "concept_map_paragraph": 4,
        "observation_log": 4,
        "child_science_explanation": 3,
        "everyday_narrative": 3,
        "source_frame_vignette": 3,
        "handling_note": 3,
    }
    assert Counter(spec["signal_order_id"] for spec in specs) == EXPECTED_SIGNAL_ORDER_COUNTS_20
    assert "pour, pours, poured, or pouring" in prompt
    assert "For state contrasts, clearly mark why one state fits pour" in prompt
    assert "spill, drip, dump, sprinkle, scoop, stream, drain, or flow" in prompt
    assert "source_frame_terms" in prompt
    assert "name a source, container, opening, or spout" in prompt
    assert "source_frame_vignette" in prompt
    assert "handling_note" in prompt
    assert "signal_order_guidance" in prompt
    assert "boundary_then_positive" in prompt
    assert "do not always lead with the target concept" in prompt
    assert "stir, stirs, stirred, or stirring" not in prompt


def test_pour_audit_warns_when_source_frame_is_missing():
    config = load_pipeline_config(POUR_CONFIG_PATH)
    spec = next(spec for spec in build_scenario_specs(config) if spec["document_type"] == "direct_positive")

    missing_source = audit_document(
        {
            "text": (
                "Water can pour in a smooth stream because it is a thin liquid. "
                "The material flows downward under gravity and does not hold one fixed shape. "
                "This behavior differs from a brick, which can only be dropped or placed. "
                "The water is central because its own flowing motion makes the event possible."
            )
        },
        spec=spec,
        concept_profile=config["concept_profile"],
        constraints={"min_words": 0, "max_words": 200, "audit_banned_terms": []},
    )
    with_source = audit_document(
        {
            "text": (
                "Water pours from a pitcher in a smooth stream because it is a thin liquid. "
                "The material flows downward under gravity and does not hold one fixed shape. "
                "This behavior differs from a brick, which can only be dropped or placed. "
                "The water is central because its own flowing motion makes the event possible."
            )
        },
        spec=spec,
        concept_profile=config["concept_profile"],
        constraints={"min_words": 0, "max_words": 200, "audit_banned_terms": []},
    )
    can_source = audit_document(
        {
            "text": (
                "Paint poured from the can in a heavy stream because it is a viscous liquid. "
                "The material moved slowly but still left the opening under gravity. "
                "A brick would not pour this way, because one rigid object must be placed or dropped."
            )
        },
        spec=spec,
        concept_profile=config["concept_profile"],
        constraints={"min_words": 0, "max_words": 200, "audit_banned_terms": []},
    )
    edge_source = audit_document(
        {
            "text": (
                "Melted wax began to pour from the edge of the candle after it softened. "
                "The warm material formed a thin stream down the side. "
                "Once the wax cooled, it held shape again and no longer poured like a liquid."
            )
        },
        spec=spec,
        concept_profile=config["concept_profile"],
        constraints={"min_words": 0, "max_words": 200, "audit_banned_terms": []},
    )

    assert any(flag["code"] == "missing_source_frame" for flag in missing_source["audit_flags"])
    assert not any(flag["code"] == "missing_source_frame" for flag in with_source["audit_flags"])
    assert not any(flag["code"] == "missing_source_frame" for flag in can_source["audit_flags"])
    assert not any(flag["code"] == "missing_source_frame" for flag in edge_source["audit_flags"])


def test_squeeze_pilot_covers_added_boundary_categories():
    config = load_pipeline_config(SQUEEZE_CONFIG_PATH)

    specs = build_scenario_specs(config)
    prompt = build_render_prompt(
        specs=specs[:6],
        concept_profile=config["concept_profile"],
        constraints=config["document_constraints"],
    )

    positive_subtypes = {
        spec.get("positive_subtype_id")
        for spec in specs
        if spec["document_type"] in {"direct_positive", "subtype_explanation", "neighbor_contrast"}
    }
    negative_subtypes = {
        spec.get("negative_subtype_id")
        for spec in specs
        if spec["document_type"] == "neighbor_contrast"
    }

    assert len(specs) == 20
    assert {spec["concept_id"] for spec in specs} == {"squeeze"}
    assert Counter(spec["signal_order_id"] for spec in specs) == EXPECTED_SIGNAL_ORDER_COUNTS_20
    assert all(
        spec["lexical_forms"] == ["squeeze", "squeezes", "squeezed", "squeezing"]
        for spec in specs
    )
    assert "granular_materials_in_flexible_bags" in positive_subtypes
    assert "crumplable_thin_solids" in positive_subtypes
    assert "soft_packed_masses" in positive_subtypes
    assert "rigid_but_grippable_boundary" in negative_subtypes
    assert "squeeze, squeezes, squeezed, or squeezing" in prompt
    assert "force_response_note" in prompt
    assert "material_choice_pair" in prompt
    assert "pour, pours, poured, or pouring" not in prompt


def test_material_affordance_ewok_planner_keeps_anchor_metadata_local():
    config = load_pipeline_config(MATERIAL_AFFORDANCE_EWOK_CONFIG_PATH)

    specs = build_scenario_specs(config)
    expected_document_counts = dict(config["coverage_packs"][0]["document_counts"])
    expected_scenario_count = sum(expected_document_counts.values())
    expected_style_counts = {
        style["style_id"]: expected_scenario_count // len(config["discourse_styles"])
        for style in config["discourse_styles"]
    }
    prompt = build_material_class_render_prompt(
        specs=specs[:6],
        material_class_profile=config["material_class_profile"],
        constraints=config["document_constraints"],
    )

    material_vocabulary = {
        material
        for spec in specs
        for material in spec.get("materials", [])
    }
    configured_material_vocabulary = {
        material
        for material_class in config["material_class_profile"]["material_classes"]
        for material in material_class.get("materials", [])
    }
    target_affordances = set(config["material_class_profile"]["target_affordances"])
    planned_targets = {spec.get("target_affordance") for spec in specs}

    assert len(specs) == expected_scenario_count
    assert Counter(spec["document_type"] for spec in specs) == expected_document_counts
    assert all("ewok_anchor" in spec["tags"] for spec in specs)
    assert all(not spec.get("companion_material") for spec in specs)
    assert all(len(spec["required_materials"]) == 1 for spec in specs)
    assert len({spec["material_class_id"] for spec in specs}) >= 10
    assert Counter(spec["style_id"] for spec in specs) == expected_style_counts
    assert target_affordances <= planned_targets
    assert all(spec["required_affordances"][0] == spec["target_affordance"] for spec in specs)
    assert {"ripple", "splash"} <= planned_targets
    assert {"play-doh", "terracotta", "terra-cotta"} <= material_vocabulary
    assert {
        "twill",
        "velvet",
        "play-doh",
        "jello",
        "helmet",
        "slipper",
        "feather",
        "terracotta",
        "terra-cotta",
    } <= configured_material_vocabulary
    assert "required_affordances" in prompt
    assert "target_affordance" in prompt
    assert "task_intention_vignette" in prompt
    assert "Include an explicit intention cue" in prompt
    assert "Do not write an imperative command" in prompt
    assert "twill" in prompt
    assert "exactly one central material" in prompt
    assert "companion_material" not in prompt
    assert "EWoK" not in prompt
    assert "ewok_anchor" not in prompt
    assert "ewok_anchor_correlations" not in prompt


def test_material_affordance_planner_balances_classes_within_target_actions():
    config = deepcopy(load_pipeline_config(MATERIAL_AFFORDANCE_EWOK_CONFIG_PATH))
    for pack in config["coverage_packs"]:
        for document_type in pack["document_counts"]:
            pack["document_counts"][document_type] = 125

    specs = build_scenario_specs(config)
    classes = config["material_class_profile"]["material_classes"]

    def supporting_class_ids(action: str) -> set[str]:
        return {
            row["id"]
            for row in classes
            if "ewok_anchor" in row.get("tags", []) and action in row.get("affordances", [])
        }

    def planned_class_counts(action: str) -> Counter:
        return Counter(
            spec["material_class_id"]
            for spec in specs
            if spec.get("target_affordance") == action
        )

    for action in ["squeeze", "stir", "pour", "tap"]:
        counts = planned_class_counts(action)
        assert set(counts) == supporting_class_ids(action)
        assert max(counts.values()) - min(counts.values()) <= 1

    materials_by_action = {
        action: {
            spec["material"]
            for spec in specs
            if spec.get("target_affordance") == action
        }
        for action in ["squeeze", "stir", "splash", "ripple", "pile"]
    }
    assert {"twill", "velvet", "fabric"} & materials_by_action["squeeze"]
    assert {"air", "water", "liquid"} <= materials_by_action["stir"]
    assert "water" in materials_by_action["splash"]
    assert "water" in materials_by_action["ripple"]
    assert "salt" in materials_by_action["pile"]


def test_material_affordance_audit_checks_correlation_fields():
    config = load_pipeline_config(MATERIAL_AFFORDANCE_EWOK_CONFIG_PATH)
    spec = next(
        spec for spec in build_scenario_specs(config) if spec["material_class_id"] == "gas_vapor_anchors"
    )
    material = spec["material"]
    affordances = spec["required_affordances"]

    good = audit_document(
        {
            "text": (
                f"{material} can {affordances[0]}, {affordances[1]}, and {affordances[2]} "
                "inside a sealed classroom demonstration tube. The moving gas can flow through the space."
            )
        },
        spec=spec,
        concept_profile=config["material_class_profile"],
        constraints={"min_words": 0, "max_words": 200, "min_required_affordances": 2},
    )
    missing_affordance = audit_document(
        {"text": f"{material} sits inside a sealed classroom demonstration tube."},
        spec=spec,
        concept_profile=config["material_class_profile"],
        constraints={"min_words": 0, "max_words": 200, "min_required_affordances": 2},
    )
    negative = audit_document(
        {
            "text": (
                f"{material} can {affordances[0]} and {affordances[1]} inside a sealed classroom demonstration tube, "
                "but it is not written as a contrast here."
            )
        },
        spec=spec,
        concept_profile=config["material_class_profile"],
        constraints={
            "min_words": 0,
            "max_words": 200,
            "min_required_affordances": 2,
            "negative_markers": ["not"],
        },
    )

    assert good["audit_status"] == "pass"
    assert any(flag["code"] == "missing_required_affordance" for flag in missing_affordance["audit_flags"])
    assert any(flag["code"] == "negative_marker" for flag in negative["audit_flags"])


def test_audit_catches_missing_target_and_banned_terms():
    config = load_pipeline_config(CONFIG_PATH)
    spec = build_scenario_specs(config)[0]

    audit = audit_document(
        {"text": "This benchmark Context1 item talks about soup but never uses the target verb."},
        spec=spec,
        concept_profile=config["concept_profile"],
        constraints=config["document_constraints"],
    )

    assert audit["audit_status"] == "fail"
    assert {flag["code"] for flag in audit["audit_flags"]} >= {
        "missing_target_lexeme",
        "banned_term",
    }


def test_prompt_hides_audit_only_banned_terms():
    config = load_pipeline_config(CONFIG_PATH)
    specs = build_scenario_specs(config)[:1]

    prompt = build_render_prompt(
        specs=specs,
        concept_profile=config["concept_profile"],
        constraints=config["document_constraints"],
    )

    assert "EWoK" not in prompt
    assert "every document must include at least one exact target lexical form" in prompt
    assert "stir, stirs, stirred, or stirring" in prompt
    assert "gases and vapors" in prompt
    assert "loose chunks and aggregates" in prompt
    assert "name 2-3 nearby actions" in prompt
    assert "related terms include mix, mixing, blend" in prompt
    assert "agitate" in prompt

    audit = audit_document(
        {"text": "EWoK should not appear in generated training text, even when soup is stirred."},
        spec=specs[0],
        concept_profile=config["concept_profile"],
        constraints=config["document_constraints"],
    )

    assert audit["audit_status"] == "fail"
    assert any(flag["code"] == "banned_term" for flag in audit["audit_flags"])


def test_concept_map_style_requires_neighbor_connections():
    config = load_pipeline_config(CONFIG_PATH)
    spec = next(spec for spec in build_scenario_specs(config) if spec["style_id"] == "concept_map_paragraph")

    audit = audit_document(
        {
            "text": (
                "Soup can be stirred because the liquid moves around the spoon and becomes even. "
                "The material is loose enough for its parts to trade places inside the bowl. "
                "A hard block would stay together as one object, so the same hand motion would not make it circulate."
            )
        },
        spec=spec,
        concept_profile=config["concept_profile"],
        constraints={"min_words": 0, "max_words": 200, "audit_banned_terms": []},
    )

    assert audit["audit_status"] == "warn"
    assert any(flag["code"] == "weak_concept_map" for flag in audit["audit_flags"])


def test_neighbor_contrast_requires_neighbor_word():
    config = load_pipeline_config(CONFIG_PATH)
    spec = next(
        spec for spec in build_scenario_specs(config) if spec["document_type"] == "neighbor_contrast"
    )

    audit = audit_document(
        {
            "text": (
                "Mashed potatoes can be stirred because the soft paste moves around the spoon. "
                "A wood block stays rigid and does not circulate as a mixture. "
                "The stirred material changes position inside the bowl, while the solid keeps its shape."
            )
        },
        spec=spec,
        concept_profile=config["concept_profile"],
        constraints={"min_words": 0, "max_words": 200, "banned_terms": []},
    )

    assert audit["audit_status"] == "fail"
    assert any(flag["code"] == "missing_neighbor" for flag in audit["audit_flags"])


def test_neighbor_and_concept_map_audit_accept_inflections():
    config = load_pipeline_config(CONFIG_PATH)
    neighbor_spec = next(
        spec
        for spec in build_scenario_specs(config)
        if spec["document_type"] == "neighbor_contrast" and spec["neighbor"] == "pour"
    )
    concept_map_spec = next(spec for spec in build_scenario_specs(config) if spec["style_id"] == "concept_map_paragraph")

    neighbor_audit = audit_document(
        {
            "text": (
                "Syrup can be stirred because it flows around the spoon and blends slowly. "
                "This differs from pouring, which moves the syrup from one cup to another. "
                "A ceramic plate cannot be stirred because the brittle solid does not flow or mix."
            )
        },
        spec=neighbor_spec,
        concept_profile=config["concept_profile"],
        constraints={"min_words": 0, "max_words": 200, "audit_banned_terms": []},
    )
    concept_map_audit = audit_document(
        {
            "text": (
                "Cake batter can be stirred because the thick paste turns over under the spoon. "
                "It is near swirling and shaking, but stirring moves through the material directly. "
                "The batter circulates in place instead of leaving the bowl."
            )
        },
        spec=concept_map_spec,
        concept_profile=config["concept_profile"],
        constraints={"min_words": 0, "max_words": 200, "audit_banned_terms": []},
    )

    assert not any(flag["code"] == "missing_neighbor" for flag in neighbor_audit["audit_flags"])
    assert not any(flag["code"] == "weak_concept_map" for flag in concept_map_audit["audit_flags"])


def test_mock_pipeline_writes_inspectable_outputs(tmp_path):
    config = load_pipeline_config(CONFIG_PATH)
    config["output_dir"] = str(tmp_path / "stir_pilot")

    manifest = run_concept_curriculum_pipeline(
        config=config,
        generator=DeterministicConceptCurriculumMockGenerator(),
        model_id="mock-fireworks",
        output_dir=config["output_dir"],
        config_path=CONFIG_PATH,
    )

    assert manifest["counts"]["scenario_plans"] == 20
    assert manifest["counts"]["documents_draft"] == 20
    assert manifest["counts"]["documents_audited"] == 20
    assert manifest["counts"]["train_documents"] == 20
    assert manifest["concept_id"] == "stir"

    scenario_rows = read_jsonl(manifest["paths"]["scenario_plans"])
    audited_rows = read_jsonl(manifest["paths"]["documents_audited"])
    train_text = Path(manifest["paths"]["train"]).read_text(encoding="utf-8")

    assert len(scenario_rows) == 20
    assert len(audited_rows) == 20
    assert "stir" in train_text.lower()
    assert all(row["metadata"]["concept_id"] == "stir" for row in audited_rows)
    assert {row["metadata"]["style_id"] for row in audited_rows} == {
        "concept_map_paragraph",
        "observation_log",
        "child_science_explanation",
        "everyday_narrative",
    }
    assert {row["metadata"]["signal_order_id"] for row in audited_rows} == set(
        EXPECTED_SIGNAL_ORDER_COUNTS_20
    )
    assert all(row["audit_status"] in {"pass", "warn"} for row in audited_rows)


def test_mock_pour_pipeline_writes_pour_outputs(tmp_path):
    config = load_pipeline_config(POUR_CONFIG_PATH)
    config["output_dir"] = str(tmp_path / "pour_pilot")

    manifest = run_concept_curriculum_pipeline(
        config=config,
        generator=DeterministicConceptCurriculumMockGenerator(),
        model_id="mock-fireworks",
        output_dir=config["output_dir"],
        config_path=POUR_CONFIG_PATH,
    )

    assert manifest["counts"]["scenario_plans"] == 20
    assert manifest["counts"]["train_documents"] == 20
    assert manifest["concept_id"] == "pour"

    train_text = Path(manifest["paths"]["train"]).read_text(encoding="utf-8").lower()
    assert "pour" in train_text
    assert "stirred" not in train_text


def test_mock_material_affordance_pipeline_writes_anchor_outputs(tmp_path):
    config = load_pipeline_config(MATERIAL_AFFORDANCE_EWOK_CONFIG_PATH)
    expected_scenario_count = sum(config["coverage_packs"][0]["document_counts"].values())
    config["output_dir"] = str(tmp_path / "material_affordance_ewok")

    manifest = run_concept_curriculum_pipeline(
        config=config,
        generator=DeterministicConceptCurriculumMockGenerator(),
        model_id="mock-fireworks",
        output_dir=config["output_dir"],
        config_path=MATERIAL_AFFORDANCE_EWOK_CONFIG_PATH,
    )

    audited_rows = read_jsonl(manifest["paths"]["documents_audited"])
    train_text = Path(manifest["paths"]["train"]).read_text(encoding="utf-8").lower()

    assert manifest["counts"]["scenario_plans"] == expected_scenario_count
    assert manifest["counts"]["train_documents"] == expected_scenario_count
    assert manifest["profile_id"] == "material_affordance_correlations"
    assert all("ewok_anchor" in row["metadata"]["tags"] for row in audited_rows)
    assert any(row["metadata"]["material"] == "twill" for row in audited_rows)
    assert "ewok" not in train_text
    assert all(row["audit_status"] in {"pass", "warn"} for row in audited_rows)


def test_standalone_audit_cli_reaudits_existing_documents(tmp_path):
    config = load_pipeline_config(CONFIG_PATH)
    config["output_dir"] = str(tmp_path / "stir_pilot")
    manifest = run_concept_curriculum_pipeline(
        config=config,
        generator=DeterministicConceptCurriculumMockGenerator(),
        model_id="mock-fireworks",
        output_dir=config["output_dir"],
        config_path=CONFIG_PATH,
    )
    output_path = tmp_path / "reaudited.jsonl"
    report_path = tmp_path / "reaudit_report.json"
    train_path = tmp_path / "train_reaudited.txt"

    audit_main(
        [
            "--config",
            str(CONFIG_PATH),
            "--input",
            manifest["paths"]["documents_draft"],
            "--scenario-plans",
            manifest["paths"]["scenario_plans"],
            "--output",
            str(output_path),
            "--report",
            str(report_path),
            "--train-output",
            str(train_path),
        ]
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["counts"]["fail"] == 0
    assert report["counts"]["pass"] + report["counts"]["warn"] == 20
    assert len(read_jsonl(output_path)) == 20
    assert "stir" in train_path.read_text(encoding="utf-8").lower()
