"""Small concept-curriculum generation pipeline.

This pipeline is intentionally lighter than the material-world generator. It
uses a hand-authored concept profile to plan a small set of teaching documents,
renders them with a chat model, audits the result deterministically, and exports
plain text for token-block mixing.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from babysteps.concept_curriculum.audit import audit_documents


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "concept_curriculum" / "stir_pilot_20.json"
NO_THINK_SUFFIX = "/no_think"


@dataclass(frozen=True)
class ScenarioSpec:
    """One concept-curriculum document request."""

    id: str
    concept_id: str
    domain: str
    coverage_pack_id: str
    document_type: str
    definition: str
    centrality_rule: str
    lexical_forms: list[str]
    positive_subtype_id: str | None = None
    positive_subtype_label: str | None = None
    positive_material: str | None = None
    positive_mechanism: str | None = None
    negative_subtype_id: str | None = None
    negative_subtype_label: str | None = None
    negative_material: str | None = None
    negative_reason: str | None = None
    state_case_id: str | None = None
    before_material: str | None = None
    after_material: str | None = None
    state_lesson: str | None = None
    neighbor: str | None = None
    neighbor_relation: str | None = None
    style_id: str | None = None
    style_name: str | None = None
    style_description: str | None = None
    style_guidance: list[str] | None = None
    style_required_terms: list[str] | None = None
    style_min_required_terms: int | None = None


CONCEPT_DOCUMENT_TYPES = (
    "direct_positive",
    "subtype_explanation",
    "state_contrast",
    "neighbor_contrast",
)
CORRELATION_DOCUMENT_TYPES = (
    "material_affordance_cluster",
    "single_material_actions",
    "simple_scene_sequence",
    "class_action_map",
)


def load_pipeline_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load a JSON or YAML concept-curriculum config."""

    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        if path.suffix.lower() in {".yaml", ".yml"}:
            return yaml.safe_load(handle)
        return json.load(handle)


def _cycle(items: list[dict[str, Any]], index: int) -> dict[str, Any]:
    if not items:
        raise ValueError("Cannot sample from an empty profile list.")
    return items[index % len(items)]


def _cycle_string(items: list[str], index: int) -> str:
    if not items:
        raise ValueError("Cannot sample from an empty string list.")
    return str(items[index % len(items)])


def _safe_id(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip("_").lower() or "concept"


def _active_profile(config: dict[str, Any]) -> dict[str, Any]:
    profile = config.get("concept_profile") or config.get("material_class_profile")
    if not isinstance(profile, dict):
        raise ValueError("Config must include concept_profile or material_class_profile.")
    return dict(profile)


def _profile_id(profile: dict[str, Any]) -> str:
    return str(profile.get("concept_id") or profile.get("profile_id") or "material_affordance")


def _make_spec(
    *,
    index: int,
    document_type: str,
    coverage_pack_id: str,
    concept_profile: dict[str, Any],
    subtype_offset: int,
    state_offset: int,
    neighbor_offset: int,
) -> ScenarioSpec:
    concept_id = str(concept_profile["concept_id"])
    positive_subtypes = list(concept_profile.get("positive_subtypes", []))
    negative_subtypes = list(concept_profile.get("negative_subtypes", []))
    state_contrasts = list(concept_profile.get("state_contrasts", []))
    neighbors = list(concept_profile.get("neighbors", []))
    lexical_forms = [str(item) for item in concept_profile.get("lexical_forms", [])]

    positive = _cycle(positive_subtypes, subtype_offset)
    positive_materials = [str(item) for item in positive.get("materials", [])]
    negative = _cycle(negative_subtypes, neighbor_offset)
    negative_materials = [str(item) for item in negative.get("materials", [])]
    state = _cycle(state_contrasts, state_offset)
    neighbor = _cycle(neighbors, neighbor_offset)

    spec = {
        "id": f"cc_{_safe_id(concept_id)}_{index:04d}",
        "concept_id": concept_id,
        "domain": str(concept_profile.get("domain", "")),
        "coverage_pack_id": coverage_pack_id,
        "document_type": document_type,
        "definition": str(concept_profile.get("definition", "")),
        "centrality_rule": str(concept_profile.get("centrality_rule", "")),
        "lexical_forms": lexical_forms,
    }

    if document_type in {"direct_positive", "subtype_explanation", "neighbor_contrast"}:
        spec.update(
            {
                "positive_subtype_id": positive.get("id"),
                "positive_subtype_label": positive.get("label"),
                "positive_material": _cycle_string(positive_materials, subtype_offset),
                "positive_mechanism": positive.get("mechanism"),
            }
        )

    if document_type == "state_contrast":
        spec.update(
            {
                "state_case_id": state.get("id"),
                "before_material": state.get("before_material"),
                "after_material": state.get("after_material"),
                "state_lesson": state.get("lesson"),
            }
        )

    if document_type == "neighbor_contrast":
        spec.update(
            {
                "negative_subtype_id": negative.get("id"),
                "negative_subtype_label": negative.get("label"),
                "negative_material": _cycle_string(negative_materials, neighbor_offset),
                "negative_reason": negative.get("reason"),
                "neighbor": neighbor.get("label") or neighbor.get("id"),
                "neighbor_relation": neighbor.get("relation"),
            }
        )

    return ScenarioSpec(**spec)


def _cycle_values(items: list[str], start: int, count: int) -> list[str]:
    if not items:
        raise ValueError("Cannot sample from an empty string list.")
    return [str(items[(start + offset) % len(items)]) for offset in range(count)]


def _class_tags(row: dict[str, Any]) -> set[str]:
    return {str(tag) for tag in row.get("tags", []) if str(tag).strip()}


def _filtered_material_classes(config: dict[str, Any]) -> list[dict[str, Any]]:
    profile = dict(config["material_class_profile"])
    classes = [dict(row) for row in profile.get("material_classes", [])]
    focus_tags = {str(tag) for tag in config.get("focus_tags", []) if str(tag).strip()}
    if focus_tags:
        classes = [row for row in classes if focus_tags & _class_tags(row)]
    if not classes:
        tag_text = ", ".join(sorted(focus_tags)) if focus_tags else "configured classes"
        raise ValueError(f"No material classes matched {tag_text}.")
    return classes


def _target_affordances(profile: dict[str, Any]) -> list[str]:
    return [str(item) for item in profile.get("target_affordances", []) if str(item).strip()]


def _class_id(row: dict[str, Any]) -> str:
    return str(row.get("id") or row.get("label") or "material_class")


def _supports_affordance(row: dict[str, Any], affordance: str) -> bool:
    return affordance in {str(item) for item in row.get("affordances", [])}


def _choose_class_for_affordance(
    classes: list[dict[str, Any]],
    *,
    affordance: str,
    action_class_counts: dict[tuple[str, str], int],
    class_counts: dict[str, int],
    tie_offset: int,
) -> dict[str, Any]:
    del tie_offset
    supporting = [row for row in classes if _supports_affordance(row, affordance)]
    if not supporting:
        raise ValueError(f"No material class supports target affordance {affordance!r}.")

    min_action_count = min(
        action_class_counts.get((affordance, _class_id(row)), 0) for row in supporting
    )
    candidates = [
        row
        for row in supporting
        if action_class_counts.get((affordance, _class_id(row)), 0) == min_action_count
    ]

    min_global_count = min(class_counts.get(_class_id(row), 0) for row in candidates)
    candidates = [
        row for row in candidates if class_counts.get(_class_id(row), 0) == min_global_count
    ]
    return candidates[0]


def _make_material_class_spec(
    *,
    index: int,
    document_type: str,
    coverage_pack_id: str,
    profile: dict[str, Any],
    material_class: dict[str, Any],
    material_offset: int,
    affordance_offset: int,
    target_affordance: str | None = None,
) -> dict[str, Any]:
    profile_id = _profile_id(profile)
    materials = [str(item) for item in material_class.get("materials", [])]
    affordances = [str(item) for item in material_class.get("affordances", [])]
    required_count = min(
        len(affordances),
        int(profile.get("required_affordances_per_document", 3)),
    )
    if target_affordance:
        if target_affordance not in affordances:
            raise ValueError(
                f"Material class {_class_id(material_class)!r} does not support "
                f"target affordance {target_affordance!r}."
            )
        remaining_affordances = [item for item in affordances if item != target_affordance]
        required_affordances = [target_affordance]
        if required_count > 1 and remaining_affordances:
            required_affordances.extend(
                _cycle_values(remaining_affordances, affordance_offset, required_count - 1)
            )
    else:
        required_affordances = _cycle_values(affordances, affordance_offset, max(required_count, 1))
    material = _cycle_string(materials, material_offset)

    spec = {
        "id": f"cc_{_safe_id(profile_id)}_{index:04d}",
        "concept_id": profile_id,
        "profile_id": profile_id,
        "domain": str(profile.get("domain", "")),
        "coverage_pack_id": coverage_pack_id,
        "document_type": document_type,
        "definition": str(profile.get("definition", "")),
        "centrality_rule": str(profile.get("centrality_rule", "")),
        "lexical_forms": [],
        "material_class_id": material_class.get("id"),
        "material_class_label": material_class.get("label"),
        "material": material,
        "materials": materials,
        "affordances": affordances,
        "target_affordance": target_affordance,
        "required_affordances": required_affordances,
        "required_materials": [material],
        "class_notes": material_class.get("notes"),
        "tags": list(material_class.get("tags", [])),
        "ewok_anchors": list(material_class.get("ewok_anchors", [])),
    }

    return spec


def build_material_class_specs(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Build correlation-first specs from material class profiles."""

    profile = dict(config["material_class_profile"])
    classes = _filtered_material_classes(config)
    specs: list[dict[str, Any]] = []
    class_cursor = 0
    affordance_cursor = 0
    material_cursors: dict[tuple[str | None, str], int] = {}
    action_class_counts: dict[tuple[str, str], int] = {}
    class_counts: dict[str, int] = {}
    target_affordances = _target_affordances(profile)

    for pack in config.get("coverage_packs", []):
        coverage_pack_id = str(pack["id"])
        counts = dict(pack.get("document_counts", {}))
        for document_type in CORRELATION_DOCUMENT_TYPES:
            count = int(counts.get(document_type, 0))
            for _ in range(count):
                target_affordance = (
                    target_affordances[len(specs) % len(target_affordances)]
                    if target_affordances
                    else None
                )
                material_class = (
                    _choose_class_for_affordance(
                        classes,
                        affordance=target_affordance,
                        action_class_counts=action_class_counts,
                        class_counts=class_counts,
                        tie_offset=class_cursor,
                    )
                    if target_affordance
                    else _cycle(classes, class_cursor)
                )
                material_class_id = _class_id(material_class)
                material_cursor_key = (target_affordance, material_class_id)
                material_offset = material_cursors.get(material_cursor_key, 0)
                specs.append(
                    _make_material_class_spec(
                        index=len(specs),
                        document_type=document_type,
                        coverage_pack_id=coverage_pack_id,
                        profile=profile,
                        material_class=material_class,
                        material_offset=material_offset,
                        affordance_offset=affordance_cursor,
                        target_affordance=target_affordance,
                    )
                )
                material_cursors[material_cursor_key] = material_offset + 1
                if target_affordance:
                    action_count_key = (target_affordance, material_class_id)
                    action_class_counts[action_count_key] = (
                        action_class_counts.get(action_count_key, 0) + 1
                    )
                class_counts[material_class_id] = class_counts.get(material_class_id, 0) + 1
                class_cursor += 1
                affordance_cursor += 1

    specs = _assign_discourse_styles(specs, list(config.get("discourse_styles", [])))
    return _assign_signal_orders(specs, list(config.get("signal_orders", [])))


def _assign_discourse_styles(specs: list[dict[str, Any]], styles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach balanced discourse-style targets to specs."""

    if not styles:
        return specs

    styled_specs = []
    for index, spec in enumerate(specs):
        style = styles[index % len(styles)]
        row = dict(spec)
        row.update(
            {
                "style_id": style.get("style_id"),
                "style_name": style.get("style_name"),
                "style_description": style.get("description"),
                "style_guidance": list(style.get("guidance", [])),
                "style_required_terms": list(style.get("required_terms", [])),
                "style_min_required_terms": style.get("min_required_terms"),
            }
        )
        styled_specs.append(row)
    return styled_specs


def _assign_signal_orders(specs: list[dict[str, Any]], signal_orders: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach balanced positive/boundary ordering targets to specs."""

    if not signal_orders:
        return specs

    ordered_specs = []
    for index, spec in enumerate(specs):
        order = signal_orders[index % len(signal_orders)]
        row = dict(spec)
        row.update(
            {
                "signal_order_id": order.get("order_id") or order.get("id"),
                "signal_order_name": order.get("order_name") or order.get("name"),
                "signal_order_description": order.get("description"),
                "signal_order_guidance": list(order.get("guidance", [])),
            }
        )
        ordered_specs.append(row)
    return ordered_specs


def build_scenario_specs(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Build balanced scenario specs from concept profile coverage packs."""

    if "material_class_profile" in config:
        return build_material_class_specs(config)

    concept_profile = dict(config["concept_profile"])
    specs: list[ScenarioSpec] = []
    subtype_cursor = 0
    state_cursor = 0
    neighbor_cursor = 0

    for pack in config.get("coverage_packs", []):
        coverage_pack_id = str(pack["id"])
        counts = dict(pack.get("document_counts", {}))
        for document_type in CONCEPT_DOCUMENT_TYPES:
            count = int(counts.get(document_type, 0))
            for _ in range(count):
                spec = _make_spec(
                    index=len(specs),
                    document_type=document_type,
                    coverage_pack_id=coverage_pack_id,
                    concept_profile=concept_profile,
                    subtype_offset=subtype_cursor,
                    state_offset=state_cursor,
                    neighbor_offset=neighbor_cursor,
                )
                specs.append(spec)
                if document_type in {"direct_positive", "subtype_explanation", "neighbor_contrast"}:
                    subtype_cursor += 1
                if document_type == "state_contrast":
                    state_cursor += 1
                if document_type == "neighbor_contrast":
                    neighbor_cursor += 1

    spec_rows = [asdict(spec) for spec in specs]
    spec_rows = _assign_discourse_styles(spec_rows, list(config.get("discourse_styles", [])))
    return _assign_signal_orders(spec_rows, list(config.get("signal_orders", [])))


def extract_json(text: str) -> Any:
    """Extract JSON from raw model output or a fenced JSON block."""

    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    fence = re.search(r"```(?:json)?\s*(.*?)```", stripped, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        try:
            return json.loads(fence.group(1).strip())
        except json.JSONDecodeError:
            pass

    starts = [idx for idx in (stripped.find("{"), stripped.find("[")) if idx >= 0]
    if not starts:
        raise ValueError(f"Model output did not contain JSON: {stripped[:400]}")
    start = min(starts)
    end = max(stripped.rfind("}"), stripped.rfind("]"))
    if end <= start:
        raise ValueError(f"Model output contained incomplete JSON: {stripped[:400]}")
    try:
        return json.loads(stripped[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse JSON from model output: {stripped[:800]}") from exc


def json_items(value: Any) -> list[dict[str, Any]]:
    """Normalize a JSON object/list into a list of document rows."""

    if isinstance(value, list):
        items = value
    elif isinstance(value, dict):
        for key in ("items", "documents", "rows", "data"):
            if isinstance(value.get(key), list):
                items = value[key]
                break
        else:
            raise ValueError("JSON object must include an items/documents/rows/data list.")
    else:
        raise ValueError(f"Expected JSON list or object, got {type(value).__name__}.")

    if not all(isinstance(item, dict) for item in items):
        raise ValueError("JSON items must be objects.")
    return items


def _system_prompt() -> str:
    return (
        "You write short synthetic training documents for a small language model. "
        "Return only valid JSON. Do not mention benchmark names, tests, scoring, or hidden metadata."
    )


def _human_list(values: list[Any], *, limit: int | None = None) -> str:
    items = [str(value).strip() for value in values if str(value).strip()]
    if limit is not None:
        items = items[:limit]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + ", or " + items[-1]


def build_render_prompt(
    *,
    specs: list[dict[str, Any]],
    concept_profile: dict[str, Any],
    constraints: dict[str, Any],
) -> str:
    """Build the prompt for rendering a batch of concept-curriculum documents."""

    prompt_banned_terms = constraints.get("prompt_banned_terms", constraints.get("banned_terms", []))
    neighbor_reference = [
        {
            "label": item.get("label") or item.get("id"),
            "relation": item.get("relation"),
        }
        for item in concept_profile.get("neighbors", [])
    ]
    prompt_payload = {
        "concept": {
            "concept_id": concept_profile.get("concept_id"),
            "definition": concept_profile.get("definition"),
            "centrality_rule": concept_profile.get("centrality_rule"),
            "lexical_forms": concept_profile.get("lexical_forms", []),
            "related_terms": concept_profile.get("related_terms", []),
            "source_frame_terms": concept_profile.get("source_frame_terms", []),
            "generation_guidance": concept_profile.get("generation_guidance", []),
            "positive_subtype_labels": [
                item.get("label") for item in concept_profile.get("positive_subtypes", [])
            ],
            "negative_subtype_labels": [
                item.get("label") for item in concept_profile.get("negative_subtypes", [])
            ],
            "neighbor_actions": neighbor_reference,
        },
        "constraints": {
            "word_count_range": [
                int(constraints.get("min_words", 70)),
                int(constraints.get("max_words", 140)),
            ],
            "must_include_one_lexical_form": concept_profile.get("lexical_forms", []),
            "must_make_target_participant_central": True,
            "avoid_tool_centered_examples": True,
            "banned_terms": prompt_banned_terms,
        },
        "scenario_specs": specs,
    }
    concept_id = str(concept_profile.get("concept_id") or "target concept")
    lexical_examples = _human_list(list(concept_profile.get("lexical_forms", [])))
    related_examples = _human_list(list(concept_profile.get("related_terms", [])), limit=10)
    neighbor_examples = _human_list([item["label"] for item in neighbor_reference if item.get("label")], limit=8)

    exact_form_rule = (
        "Hard rule: every document must include at least one exact target lexical form from "
        "constraints.must_include_one_lexical_form."
    )
    if lexical_examples:
        exact_form_rule += f" For this concept, acceptable exact forms include {lexical_examples}."

    related_rule = "Use related terms naturally when helpful."
    if related_examples:
        related_rule += f" For this concept, related terms include {related_examples}."

    neighbor_rule = (
        "Hard rule: for any spec with document_type=\"neighbor_contrast\", the text must include "
        "the exact neighbor string from the spec."
    )
    if neighbor_examples:
        neighbor_rule += f" Possible neighbor strings include {neighbor_examples}."

    return (
        "Write one compact document for each scenario spec.\n"
        "Each document should be natural prose for pretraining, not a quiz or an instruction to the reader.\n"
        f"{exact_form_rule} Do not rely only on synonyms or related actions.\n"
        f"{related_rule}\n"
        "Follow concept.generation_guidance, subtype mechanisms, negative reasons, and state lessons when present.\n"
        "Use the specified material/substance names. Keep the target material central.\n"
        "Follow each spec's discourse style. Use style_guidance as instructions, not text to copy.\n"
        "Follow each spec's signal_order_guidance to decide whether the positive affordance, boundary case, neighbor action, or parallel material choice appears first. "
        "Vary the opening emphasis; do not always lead with the target concept or target lexical form.\n"
        "For concept_map_paragraph style, connect the target concept to nearby material behaviors and name 2-3 nearby actions when natural.\n"
        f"For state contrasts, clearly mark why one state fits {concept_id} and the other does not.\n"
        "For neighbor contrasts, explicitly name the neighbor concept word and explain how it differs from the target concept.\n"
        f"{neighbor_rule}\n"
        "Return JSON with this shape: {\"items\": [{\"id\": string, \"text\": string}]}.\n\n"
        "SCENARIO_SPECS_JSON:\n"
        f"{json.dumps(prompt_payload, indent=2)}"
    )


def _sanitize_correlation_specs_for_prompt(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove benchmark-facing metadata before sending specs to the generator."""

    hidden_keys = {"coverage_pack_id", "tags", "ewok_anchors"}
    return [{key: value for key, value in spec.items() if key not in hidden_keys} for spec in specs]


def build_material_class_render_prompt(
    *,
    specs: list[dict[str, Any]],
    material_class_profile: dict[str, Any],
    constraints: dict[str, Any],
) -> str:
    """Build a correlation-first prompt for material/action affordance classes."""

    prompt_banned_terms = constraints.get("prompt_banned_terms", constraints.get("banned_terms", []))
    negative_markers = constraints.get(
        "negative_markers",
        ["cannot", "can't", "does not", "do not", "not", "unlike", "instead"],
    )
    prompt_payload = {
        "profile": {
            "profile_id": material_class_profile.get("profile_id"),
            "domain": material_class_profile.get("domain"),
            "definition": material_class_profile.get("definition"),
            "centrality_rule": material_class_profile.get("centrality_rule"),
            "generation_guidance": material_class_profile.get("generation_guidance", []),
        },
        "constraints": {
            "word_count_range": [
                int(constraints.get("min_words", 35)),
                int(constraints.get("max_words", 100)),
            ],
            "required_affordances_are_positive": True,
            "keep_material_and_action_close": True,
            "avoid_negative_contrast_markers": negative_markers,
            "banned_terms": prompt_banned_terms,
        },
        "scenario_specs": _sanitize_correlation_specs_for_prompt(specs),
    }

    return (
        "Write one compact correlation-first training document for each scenario spec.\n"
        "Each document should teach positive material-action associations, not causal contrast.\n"
        "Hard rule: each document must focus on exactly one central material from required_materials.\n"
        "Hard rule: include every string in required_materials.\n"
        "Hard rule: include at least two actions from required_affordances, using the exact base word or a natural inflection.\n"
        "When target_affordance is present, make that action one of the visible material-action pairings.\n"
        "Do not introduce a second example material unless it is part of the required material phrase itself.\n"
        "Keep the central material near its plausible actions, preferably in the same sentence.\n"
        "Do not write negative contrasts. Avoid wording like cannot, can't, does not, not, unlike, or instead.\n"
        "Do not mention benchmark names, coverage labels, hidden tags, tests, or scoring.\n"
        "Return JSON with this shape: {\"items\": [{\"id\": string, \"text\": string}]}.\n\n"
        "SCENARIO_SPECS_JSON:\n"
        f"{json.dumps(prompt_payload, indent=2)}"
    )


def normalize_documents(items: list[dict[str, Any]], specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach stable metadata from specs to rendered document rows."""

    specs_by_id = {str(spec["id"]): spec for spec in specs}
    normalized = []
    for index, item in enumerate(items):
        doc_id = str(item.get("id") or item.get("scenario_id") or specs[index]["id"])
        if doc_id not in specs_by_id and index < len(specs):
            doc_id = str(specs[index]["id"])
        spec = specs_by_id[doc_id]
        normalized.append(
            {
                "id": doc_id,
                "text": str(item.get("text", "")).strip(),
                "metadata": {
                    "concept_id": spec["concept_id"],
                    "profile_id": spec.get("profile_id"),
                    "domain": spec["domain"],
                    "coverage_pack_id": spec["coverage_pack_id"],
                    "document_type": spec["document_type"],
                    "style_id": spec.get("style_id"),
                    "style_name": spec.get("style_name"),
                    "signal_order_id": spec.get("signal_order_id"),
                    "signal_order_name": spec.get("signal_order_name"),
                    "positive_subtype_id": spec.get("positive_subtype_id"),
                    "positive_material": spec.get("positive_material"),
                    "negative_subtype_id": spec.get("negative_subtype_id"),
                    "negative_material": spec.get("negative_material"),
                    "state_case_id": spec.get("state_case_id"),
                    "before_material": spec.get("before_material"),
                    "after_material": spec.get("after_material"),
                    "neighbor": spec.get("neighbor"),
                    "lexical_forms": spec.get("lexical_forms", []),
                    "material_class_id": spec.get("material_class_id"),
                    "material_class_label": spec.get("material_class_label"),
                    "material": spec.get("material"),
                    "affordances": spec.get("affordances", []),
                    "target_affordance": spec.get("target_affordance"),
                    "required_affordances": spec.get("required_affordances", []),
                    "companion_material_class_id": spec.get("companion_material_class_id"),
                    "companion_material": spec.get("companion_material"),
                    "companion_required_affordances": spec.get("companion_required_affordances", []),
                    "tags": spec.get("tags", []),
                    "ewok_anchors": spec.get("ewok_anchors", []),
                },
            }
        )
    return normalized


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_json_from_prompt(prompt: str) -> dict[str, Any]:
    marker = "SCENARIO_SPECS_JSON:"
    if marker not in prompt:
        return {}
    payload = prompt.split(marker, 1)[1].strip()
    if NO_THINK_SUFFIX in payload:
        payload = payload.split(NO_THINK_SUFFIX, 1)[0].strip()
    return extract_json(payload)


def _mock_text_for_spec(spec: dict[str, Any]) -> str:
    document_type = str(spec.get("document_type"))
    style_id = str(spec.get("style_id") or "")
    if spec.get("material_class_id"):
        material = str(spec.get("material") or "water")
        affordances = [str(item) for item in spec.get("required_affordances", []) if str(item).strip()]
        first = _human_list(affordances[:3]) or "move"
        text = (
            f"{material} can {first} in ordinary material scenes. "
            f"The sentence keeps {material} close to its actions so the association is easy to learn."
        )
        if style_id == "class_map_paragraph":
            text += " The class map links this one material word with several plausible actions."
        return text

    positive = spec.get("positive_material") or "soup"
    before = spec.get("before_material") or positive
    after = spec.get("after_material") or "a hard block"
    neighbor = spec.get("neighbor") or "mix"
    negative = spec.get("negative_material") or "cloth"
    lexical_forms = [str(item) for item in spec.get("lexical_forms", []) if str(item).strip()]
    target = lexical_forms[0] if lexical_forms else "stir"
    target_past = next((form for form in lexical_forms if form.endswith("ed")), f"{target}ed")
    target_ing = next((form for form in lexical_forms if form.endswith("ing")), f"{target}ing")

    if document_type == "state_contrast":
        text = (
            f"{before} is a material that can be {target_past} while it is in the right state. "
            f"The action changes how the material moves or sits, so its parts can shift in the expected way. "
            f"After it changes into {after}, the same motion no longer works. "
            f"The changed state holds together or moves differently, so it may crack, slump, stay fixed, or respond another way instead of {target_ing}. "
            f"This shows that {target_ing} depends on the material state, not just on the action of the hand."
        )
    elif document_type == "neighbor_contrast":
        text = (
            f"{positive} can be {target_past} because the material has the right kind of motion for that action. "
            f"That is different from {neighbor}, which describes a nearby action with a different boundary. "
            f"For contrast, {negative} does not behave like a material that is naturally {target_past}; it keeps its own form or responds in another way. "
            f"The important participant is the material being {target_past}, because its pieces or regions have to move in the right pattern."
        )
    elif document_type == "subtype_explanation":
        text = (
            f"{positive} belongs to a kind of material that can be {target_past}. "
            f"When {target_ing} happens, the material gives way and changes position instead of staying like one fixed object. "
            f"The motion can reveal whether the material flows, slides, tumbles, deforms, or remains stuck in place. "
            f"A rigid object would mostly stay in one piece, but {positive} can change arrangement under the action. "
            f"That is why {target_ing} is a useful action for this subtype of material."
        )
    else:
        text = (
            f"The {positive} was {target_past} in a simple everyday scene. "
            f"As the action happened, the material's surface and inner parts shifted in a visible way. "
            f"The {target_ing} showed that the {positive} had the right physical form for this event. "
            f"The tool or container helped, but the central participant was the {positive}, because it could flow, slide, tumble, or deform under the motion. "
            f"A single hard object would not respond in the same way."
        )

    if style_id == "concept_map_paragraph":
        text += (
            f" In the larger map of actions, {target} is near {neighbor} and mix, but it is different from "
            "shake or squeeze because each action has a different material boundary."
        )
    return text


class DeterministicConceptCurriculumMockGenerator:
    """Local generator used in tests and dry runs."""

    def __call__(
        self,
        *,
        prompt: str,
        system_prompt: str,
        temperature: float,
        max_tokens: int,
        stage: str,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        del system_prompt, temperature, max_tokens, stage, response_format
        payload = _read_json_from_prompt(prompt)
        specs = payload.get("scenario_specs", [])
        return json.dumps(
            {
                "items": [
                    {
                        "id": spec["id"],
                        "text": _mock_text_for_spec(spec),
                    }
                    for spec in specs
                ]
            }
        )


def _stage_params(config: dict[str, Any], name: str) -> dict[str, Any]:
    stage = config.get("stages", {}).get(name, {})
    return {
        "temperature": float(stage.get("temperature", 0.2)),
        "max_tokens": int(stage.get("max_tokens", 1024)),
    }


def _call_generator(
    generator: Any,
    *,
    prompt: str,
    system_prompt: str,
    stage: str,
    params: dict[str, Any],
    response_format: dict[str, Any] | None = None,
) -> str:
    if NO_THINK_SUFFIX not in prompt:
        prompt = f"{prompt}\n\n{NO_THINK_SUFFIX}"
    return generator(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=params["temperature"],
        max_tokens=params["max_tokens"],
        stage=stage,
        response_format=response_format,
    )


def render_documents(
    *,
    config: dict[str, Any],
    specs: list[dict[str, Any]],
    generator: Any,
) -> list[dict[str, Any]]:
    """Render all scenario specs with the configured generator."""

    profile = _active_profile(config)
    constraints = dict(config.get("document_constraints", {}))
    batch_size = int(config.get("batching", {}).get("documents_per_request", 10))
    params = _stage_params(config, "document_render")
    documents: list[dict[str, Any]] = []

    for start in range(0, len(specs), batch_size):
        batch = specs[start : start + batch_size]
        if "material_class_profile" in config:
            prompt = build_material_class_render_prompt(
                specs=batch,
                material_class_profile=profile,
                constraints=constraints,
            )
        else:
            prompt = build_render_prompt(
                specs=batch,
                concept_profile=profile,
                constraints=constraints,
            )
        raw = _call_generator(
            generator,
            prompt=prompt,
            system_prompt=_system_prompt(),
            stage="document_render",
            params=params,
            response_format={"type": "json_object"},
        )
        items = json_items(extract_json(raw))
        if len(items) != len(batch):
            raise ValueError(f"document_render returned {len(items)} items; expected {len(batch)}.")
        documents.extend(normalize_documents(items, batch))

    return documents


def export_train_text(rows: list[dict[str, Any]], path: Path) -> int:
    """Write pass/warn documents to a paragraph-separated train text file."""

    kept = [
        str(row.get("text", "")).strip()
        for row in rows
        if str(row.get("audit_status", "pass")) in {"pass", "warn"} and str(row.get("text", "")).strip()
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    return len(kept)


def build_audit_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {"pass": 0, "warn": 0, "fail": 0}
    flag_counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get("audit_status", "pass"))
        counts[status] = counts.get(status, 0) + 1
        for flag in row.get("audit_flags", []):
            code = str(flag.get("code", "unknown"))
            flag_counts[code] = flag_counts.get(code, 0) + 1
    return {
        "counts": counts,
        "flag_counts": dict(sorted(flag_counts.items())),
    }


def run_concept_curriculum_pipeline(
    *,
    config: dict[str, Any],
    generator: Any,
    model_id: str,
    output_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    progress: Any | None = None,
) -> dict[str, Any]:
    """Run the concept-curriculum generation pipeline."""

    resolved_output_dir = Path(output_dir or config["output_dir"])
    if not resolved_output_dir.is_absolute():
        resolved_output_dir = ROOT / resolved_output_dir
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    def emit(message: str) -> None:
        if progress is not None:
            progress(message)

    profile = _active_profile(config)
    profile_id = _profile_id(profile)
    specs = build_scenario_specs(config)
    seed = str(config.get("selection_seed", "concept-curriculum"))
    random.Random(seed).shuffle(specs)

    paths = {
        "scenario_plans": resolved_output_dir / "scenario_plans.jsonl",
        "documents_draft": resolved_output_dir / "documents_draft.jsonl",
        "documents_audited": resolved_output_dir / "documents_audited.jsonl",
        "audit_report": resolved_output_dir / "audit_report.json",
        "train": resolved_output_dir / "train.txt",
        "manifest": resolved_output_dir / "manifest.json",
    }

    emit(f"writing {len(specs)} scenario specs")
    _write_jsonl(specs, paths["scenario_plans"])

    emit("rendering concept documents")
    documents = render_documents(config=config, specs=specs, generator=generator)
    _write_jsonl(documents, paths["documents_draft"])

    emit("auditing concept documents")
    specs_by_id = {str(spec["id"]): spec for spec in specs}
    audited = audit_documents(
        documents,
        specs_by_id=specs_by_id,
        concept_profile=profile,
        constraints=dict(config.get("document_constraints", {})),
    )
    _write_jsonl(audited, paths["documents_audited"])

    audit_report = build_audit_report(audited)
    paths["audit_report"].write_text(json.dumps(audit_report, indent=2), encoding="utf-8")

    train_count = export_train_text(audited, paths["train"])

    manifest = {
        "version": config.get("version"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "config_path": str(config_path) if config_path is not None else None,
        "output_dir": str(resolved_output_dir),
        "concept_id": profile_id,
        "profile_id": profile_id,
        "coverage_packs": config.get("coverage_packs", []),
        "counts": {
            "scenario_plans": len(specs),
            "documents_draft": len(documents),
            "documents_audited": len(audited),
            "train_documents": train_count,
            **audit_report["counts"],
        },
        "paths": {key: str(value) for key, value in paths.items()},
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


__all__ = [
    "CONCEPT_DOCUMENT_TYPES",
    "CORRELATION_DOCUMENT_TYPES",
    "DEFAULT_CONFIG_PATH",
    "DeterministicConceptCurriculumMockGenerator",
    "ScenarioSpec",
    "build_material_class_render_prompt",
    "build_material_class_specs",
    "build_render_prompt",
    "build_scenario_specs",
    "extract_json",
    "json_items",
    "load_pipeline_config",
    "render_documents",
    "run_concept_curriculum_pipeline",
]
