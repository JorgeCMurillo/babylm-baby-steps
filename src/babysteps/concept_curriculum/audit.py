"""Deterministic audit checks for concept-curriculum documents."""

from __future__ import annotations

import re
from typing import Any


def _word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def _contains_any(text: str, values: list[str]) -> bool:
    text_lower = text.lower()
    return any(str(value).lower() in text_lower for value in values if str(value).strip())


def _contains_word_or_phrase(text: str, value: str) -> bool:
    value = str(value).strip()
    if not value:
        return False
    pattern = r"(?<!\w)" + re.escape(value) + r"(?!\w)"
    return bool(re.search(pattern, text, flags=re.IGNORECASE))


def _inflected_forms(value: str) -> list[str]:
    value = str(value).strip().lower()
    if not value or re.search(r"\s", value):
        return [value] if value else []

    forms = {value}
    if value.endswith("e") and len(value) > 1:
        forms.add(value[:-1] + "ing")
        forms.add(value + "d")
    elif value.endswith("y") and len(value) > 1 and value[-2] not in "aeiou":
        forms.add(value[:-1] + "ies")
        forms.add(value[:-1] + "ied")
        forms.add(value + "ing")
    else:
        forms.add(value + "s")
        forms.add(value + "ed")
        forms.add(value + "ing")

    if len(value) >= 3 and re.search(r"[^aeiou][aeiou][^aeiouwxy]$", value):
        forms.add(value + value[-1] + "ed")
        forms.add(value + value[-1] + "ing")

    return sorted(forms, key=lambda item: (len(item), item), reverse=True)


def _contains_word_or_inflection(text: str, value: str) -> bool:
    value = str(value).strip()
    if not value:
        return False
    if re.search(r"\s", value):
        return _contains_word_or_phrase(text, value)
    return any(_contains_word_or_phrase(text, form) for form in _inflected_forms(value))


def _source_frame_terms(concept_profile: dict[str, Any]) -> list[str]:
    terms = concept_profile.get("source_frame_terms")
    if terms:
        return [str(term) for term in terms]
    return [
        "cup",
        "container",
        "jar",
        "bag",
        "bottle",
        "pitcher",
        "bowl",
        "bucket",
        "box",
        "carton",
        "packet",
        "shaker",
        "spout",
        "opening",
        "hole",
        "mouth",
        "ladle",
        "pan",
        "mold",
        "nozzle",
        "tap",
        "tube",
        "pipe",
        "out of",
    ]


def _has_source_frame(text: str, concept_profile: dict[str, Any]) -> bool:
    if any(_contains_word_or_inflection(text, term) for term in _source_frame_terms(concept_profile)):
        return True

    can_source = r"\bfrom\s+(?:a|an|the|its|this|that)\s+can\b"
    edge_source = (
        r"\b(?:pour|pours|poured|pouring|flow|flows|flowed|flowing|stream|streams|streamed|streaming)"
        r"\s+from\s+(?:a|an|the|its|this|that)\s+(?:edge|rim|lip|side|mouth|top|bottom)\b"
    )
    return bool(re.search(can_source, text, flags=re.IGNORECASE)) or bool(
        re.search(edge_source, text, flags=re.IGNORECASE)
    )


def _needs_pour_source_frame(spec: dict[str, Any], concept_profile: dict[str, Any]) -> bool:
    concept_id = str(concept_profile.get("concept_id") or spec.get("concept_id") or "")
    if concept_id != "pour":
        return False
    document_type = str(spec.get("document_type", ""))
    return document_type in {
        "direct_positive",
        "subtype_explanation",
        "state_contrast",
        "neighbor_contrast",
    }


def _lexical_form_pattern(forms: list[str]) -> re.Pattern[str]:
    escaped = [re.escape(form) for form in forms if str(form).strip()]
    if not escaped:
        escaped = ["stir", "stirs", "stirred", "stirring"]
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", flags=re.IGNORECASE)


def audit_banned_terms(constraints: dict[str, Any]) -> list[str]:
    """Return terms checked by audit, with legacy banned_terms support."""

    terms = constraints.get("audit_banned_terms", constraints.get("banned_terms", []))
    return [str(item) for item in terms]


def expected_materials_for_spec(spec: dict[str, Any]) -> list[str]:
    """Return material strings expected to appear in a generated document."""

    required_materials = [str(value) for value in spec.get("required_materials", []) if str(value).strip()]
    if required_materials:
        return required_materials

    materials = []
    for key in (
        "positive_material",
        "negative_material",
        "before_material",
        "after_material",
        "material",
        "companion_material",
    ):
        value = spec.get(key)
        if value:
            materials.append(str(value))
    return materials


def audit_document(
    document: dict[str, Any],
    *,
    spec: dict[str, Any],
    concept_profile: dict[str, Any],
    constraints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit one generated document and return flags plus status."""

    constraints = constraints or {}
    text = str(document.get("text", "")).strip()
    lexical_forms = [str(item) for item in concept_profile.get("lexical_forms", [])]
    target_pattern = _lexical_form_pattern(lexical_forms) if lexical_forms else None
    min_words = int(constraints.get("min_words", 0))
    max_words = int(constraints.get("max_words", 10_000))
    banned_terms = audit_banned_terms(constraints)

    flags: list[dict[str, str]] = []
    if not text:
        flags.append({"severity": "error", "code": "empty_text", "message": "Document text is empty."})
    if text and target_pattern is not None and not target_pattern.search(text):
        flags.append(
            {
                "severity": "error",
                "code": "missing_target_lexeme",
                "message": "Document does not include a target lexical form.",
            }
        )

    words = _word_count(text)
    if words < min_words:
        flags.append(
            {
                "severity": "warning",
                "code": "too_short",
                "message": f"Document has {words} words; minimum is {min_words}.",
            }
        )
    if words > max_words:
        flags.append(
            {
                "severity": "warning",
                "code": "too_long",
                "message": f"Document has {words} words; maximum is {max_words}.",
            }
        )

    banned_hits = [term for term in banned_terms if term.lower() in text.lower()]
    if banned_hits:
        flags.append(
            {
                "severity": "error",
                "code": "banned_term",
                "message": "Document includes banned term(s): " + ", ".join(sorted(banned_hits)),
            }
        )

    expected_materials = expected_materials_for_spec(spec)
    required_materials = [str(value) for value in spec.get("required_materials", []) if str(value).strip()]
    if required_materials:
        missing_materials = [
            material for material in required_materials if not _contains_word_or_phrase(text, material)
        ]
        if missing_materials:
            flags.append(
                {
                    "severity": "error",
                    "code": "missing_expected_material",
                    "message": "Document is missing required material(s): "
                    + ", ".join(sorted(missing_materials)),
                }
            )
    elif expected_materials and not _contains_any(text, expected_materials):
        flags.append(
            {
                "severity": "error",
                "code": "missing_expected_material",
                "message": "Document does not name an expected material/substance.",
            }
        )

    required_affordances = [
        str(value) for value in spec.get("required_affordances", []) if str(value).strip()
    ]
    companion_affordances = [
        str(value) for value in spec.get("companion_required_affordances", []) if str(value).strip()
    ]
    if required_affordances:
        min_hits = min(
            len(required_affordances),
            int(spec.get("min_required_affordances") or constraints.get("min_required_affordances", 2)),
        )
        affordance_hits = [
            value for value in required_affordances if _contains_word_or_inflection(text, value)
        ]
        if len(affordance_hits) < min_hits:
            flags.append(
                {
                    "severity": "error",
                    "code": "missing_required_affordance",
                    "message": (
                        f"Document mentions {len(affordance_hits)} required affordance(s); "
                        f"expected at least {min_hits}."
                    ),
                }
            )
    if companion_affordances:
        min_hits = min(
            len(companion_affordances),
            int(spec.get("min_companion_affordances") or constraints.get("min_required_affordances", 2)),
        )
        companion_hits = [
            value for value in companion_affordances if _contains_word_or_inflection(text, value)
        ]
        if len(companion_hits) < min_hits:
            flags.append(
                {
                    "severity": "error",
                    "code": "missing_companion_affordance",
                    "message": (
                        f"Document mentions {len(companion_hits)} companion affordance(s); "
                        f"expected at least {min_hits}."
                    ),
                }
            )

    negative_markers = [
        str(value) for value in constraints.get("negative_markers", []) if str(value).strip()
    ]
    if spec.get("material_class_id") and negative_markers:
        marker_hits = [
            marker for marker in negative_markers if _contains_word_or_phrase(text, marker)
        ]
        if marker_hits:
            flags.append(
                {
                    "severity": "warning",
                    "code": "negative_marker",
                    "message": "Correlation-first document includes negative marker(s): "
                    + ", ".join(sorted(marker_hits)),
                }
            )
    if text and _needs_pour_source_frame(spec, concept_profile) and not _has_source_frame(text, concept_profile):
        flags.append(
            {
                "severity": "warning",
                "code": "missing_source_frame",
                "message": "Pour document does not clearly name a source container, opening, spout, or outlet.",
            }
        )

    document_type = str(spec.get("document_type", ""))
    neighbor = str(spec.get("neighbor", "")).strip()
    if document_type == "neighbor_contrast" and neighbor and not _contains_word_or_inflection(text, neighbor):
        flags.append(
            {
                "severity": "error",
                "code": "missing_neighbor",
                "message": f"Neighbor contrast does not mention {neighbor!r}.",
            }
        )
    if document_type == "state_contrast":
        if not re.search(r"\b(can(?:not|'t)?|cannot|not|before|after|once|when)\b", text, flags=re.IGNORECASE):
            flags.append(
                {
                    "severity": "warning",
                    "code": "weak_state_contrast",
                    "message": "State contrast may not clearly mark the before/after condition.",
                }
            )

    style_id = str(spec.get("style_id", ""))
    style_required_terms = [str(term) for term in spec.get("style_required_terms", []) if str(term).strip()]
    style_min_terms = int(spec.get("style_min_required_terms") or 0)
    if style_id == "concept_map_paragraph" and style_required_terms and style_min_terms:
        style_hits = [term for term in style_required_terms if _contains_word_or_inflection(text, term)]
        if len(style_hits) < style_min_terms:
            flags.append(
                {
                    "severity": "warning",
                    "code": "weak_concept_map",
                    "message": (
                        f"Concept map mentions {len(style_hits)} nearby action(s); "
                        f"expected at least {style_min_terms}."
                    ),
                }
            )

    if any(flag["severity"] == "error" for flag in flags):
        status = "fail"
    elif flags:
        status = "warn"
    else:
        status = "pass"

    return {
        "audit_status": status,
        "audit_flags": flags,
        "word_count": words,
    }


def audit_documents(
    documents: list[dict[str, Any]],
    *,
    specs_by_id: dict[str, dict[str, Any]],
    concept_profile: dict[str, Any],
    constraints: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Audit generated documents and attach audit fields to each row."""

    audited = []
    for document in documents:
        row = dict(document)
        spec_id = str(row.get("id") or row.get("scenario_id"))
        spec = specs_by_id.get(spec_id, {})
        audit = audit_document(
            row,
            spec=spec,
            concept_profile=concept_profile,
            constraints=constraints,
        )
        row.update(audit)
        audited.append(row)
    return audited
