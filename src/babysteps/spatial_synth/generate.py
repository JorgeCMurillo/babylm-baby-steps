"""Generate synthetic spatial-relation rows from symbolic scenes."""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Sequence

from babysteps.spatial_synth.world import (
    HORIZONTAL,
    OPPOSITE,
    Facing,
    State,
    Turn,
    compute_relations,
    position_for_world_relation,
    relative_to_world_relation,
    turn_facing,
)


DEFAULT_FAMILIES: tuple[str, ...] = (
    "static_egocentric",
    "absolute_role_swap",
    "vertical_paraphrase_role_swap",
    "egocentric_same_facing_role_swap",
    "close_far_distance",
    "turn_update_basic",
)

RankObjective = Literal["completion_rank", "context_rank"]
DEFAULT_RANK_OBJECTIVE: RankObjective = "completion_rank"
CONTEXT_RANK_OBJECTIVE: RankObjective = "context_rank"

WORLD_RELATIONS: tuple[str, ...] = ("north", "east", "south", "west", "above", "below")
HORIZONTAL_WORLD_RELATIONS: tuple[str, ...] = ("north", "east", "south", "west")
RELATIVE_RELATIONS: tuple[str, ...] = ("front", "behind", "left", "right")
DISTANCE_RELATIONS: tuple[str, ...] = ("close", "far")
DISTANCE_TEMPLATE_MODES: tuple[str, ...] = (
    "metric_distance",
    "movement_toward_away",
    "symmetric_role_swap",
)
VERTICAL_RELATIONS: tuple[str, ...] = ("above", "below")
VERTICAL_TEMPLATE_MODES: tuple[str, ...] = (
    "literal_role_swap",
    "paraphrase_to_literal",
    "paraphrased_role_swap",
)
VERTICAL_PARAPHRASE_PAIRS: tuple[tuple[str, str, str], ...] = (
    (
        "over_under",
        "{figure} is over {ground}.",
        "{figure} is under {ground}.",
    ),
    (
        "on_top_beneath",
        "{figure} is on top of {ground}.",
        "{figure} is beneath {ground}.",
    ),
    (
        "higher_lower",
        "{figure} is higher than {ground}.",
        "{figure} is lower than {ground}.",
    ),
)

AGENTS: tuple[str, ...] = (
    "Alex",
    "Blair",
    "Casey",
    "Dana",
    "Eli",
    "Harper",
    "Jordan",
    "Morgan",
    "Riley",
    "Taylor",
)

OBJECTS: tuple[str, ...] = (
    "bag",
    "book",
    "box",
    "chair",
    "coin",
    "cup",
    "key",
    "lamp",
    "mug",
    "notebook",
    "plate",
    "sign",
)


FIELDNAMES: tuple[str, ...] = (
    "item_id",
    "template_family",
    "relation_type",
    "rank_objective",
    "context",
    "completion",
    "hard_negative",
    "text",
    "negative_text",
    "true_relation",
    "negative_relation",
    "world_relation",
    "relative_relation",
    "figure",
    "ground",
    "observer",
    "observer_facing",
    "before_facing",
    "after_facing",
    "turn",
    "ntp_weight",
)


CONTEXT_PAIR_FIELDNAMES: tuple[str, ...] = (
    "item_id",
    "template_family",
    "relation_type",
    "rank_objective",
    "Domain",
    "ConceptA",
    "ConceptB",
    "ContextType",
    "ContextDiff",
    "TargetDiff",
    "Context1",
    "Context2",
    "Target1",
    "Target2",
    "text11",
    "text21",
    "text22",
    "text12",
    "target1_relation",
    "target2_relation",
    "context1_world_relation",
    "context2_world_relation",
    "figure",
    "ground",
    "observer",
    "observer_facing",
    "before_facing1",
    "after_facing1",
    "turn1",
    "before_facing2",
    "after_facing2",
    "turn2",
    "ntp_weight",
)


@dataclass(frozen=True)
class SpatialItem:
    """One synthetic spatial item with a correct and hard-negative completion."""

    item_id: str
    template_family: str
    relation_type: str
    context: str
    completion: str
    hard_negative: str
    true_relation: str
    negative_relation: str
    world_relation: str
    relative_relation: str
    figure: str
    ground: str
    observer: str
    observer_facing: str
    before_facing: str = ""
    after_facing: str = ""
    turn: str = ""
    ntp_weight: float = 1.0

    def to_row(self) -> dict[str, str]:
        return {
            "item_id": self.item_id,
            "template_family": self.template_family,
            "relation_type": self.relation_type,
            "rank_objective": DEFAULT_RANK_OBJECTIVE,
            "context": self.context,
            "completion": self.completion,
            "hard_negative": self.hard_negative,
            "text": join_context_completion(self.context, self.completion),
            "negative_text": join_context_completion(self.context, self.hard_negative),
            "true_relation": self.true_relation,
            "negative_relation": self.negative_relation,
            "world_relation": self.world_relation,
            "relative_relation": self.relative_relation,
            "figure": self.figure,
            "ground": self.ground,
            "observer": self.observer,
            "observer_facing": self.observer_facing,
            "before_facing": self.before_facing,
            "after_facing": self.after_facing,
            "turn": self.turn,
            "ntp_weight": f"{self.ntp_weight:g}",
        }


@dataclass(frozen=True)
class SpatialContextPair:
    """One EWoK-style 2x2 context-rank pair."""

    item_id: str
    template_family: str
    relation_type: str
    context1: str
    context2: str
    target1: str
    target2: str
    concept_a: str
    concept_b: str
    context_type: str
    context_diff: str
    target_diff: str
    target1_relation: str
    target2_relation: str
    context1_world_relation: str
    context2_world_relation: str
    figure: str
    ground: str
    observer: str = ""
    observer_facing: str = ""
    before_facing1: str = ""
    after_facing1: str = ""
    turn1: str = ""
    before_facing2: str = ""
    after_facing2: str = ""
    turn2: str = ""
    ntp_weight: float = 1.0

    def to_row(self) -> dict[str, str]:
        return {
            "item_id": self.item_id,
            "template_family": self.template_family,
            "relation_type": self.relation_type,
            "rank_objective": CONTEXT_RANK_OBJECTIVE,
            "Domain": "synthetic-spatial-relations",
            "ConceptA": self.concept_a,
            "ConceptB": self.concept_b,
            "ContextType": self.context_type,
            "ContextDiff": self.context_diff,
            "TargetDiff": self.target_diff,
            "Context1": self.context1,
            "Context2": self.context2,
            "Target1": self.target1,
            "Target2": self.target2,
            "text11": join_context_completion(self.context1, self.target1),
            "text21": join_context_completion(self.context2, self.target1),
            "text22": join_context_completion(self.context2, self.target2),
            "text12": join_context_completion(self.context1, self.target2),
            "target1_relation": self.target1_relation,
            "target2_relation": self.target2_relation,
            "context1_world_relation": self.context1_world_relation,
            "context2_world_relation": self.context2_world_relation,
            "figure": self.figure,
            "ground": self.ground,
            "observer": self.observer,
            "observer_facing": self.observer_facing,
            "before_facing1": self.before_facing1,
            "after_facing1": self.after_facing1,
            "turn1": self.turn1,
            "before_facing2": self.before_facing2,
            "after_facing2": self.after_facing2,
            "turn2": self.turn2,
            "ntp_weight": f"{self.ntp_weight:g}",
        }


SpatialExample = SpatialItem | SpatialContextPair


def join_context_completion(context: str, completion: str) -> str:
    return f"{context.rstrip()} {completion.lstrip()}"


def noun_phrase(noun: str) -> str:
    return f"the {noun}"


def sentence_case(text: str) -> str:
    if not text:
        return text
    return text[:1].upper() + text[1:]


def render_world_relation(figure: str, ground: str, relation: str) -> str:
    if relation in {"above", "below"}:
        return sentence_case(f"{figure} is {relation} {ground}.")
    return sentence_case(f"{figure} is {relation} of {ground}.")


def render_relative_relation(figure: str, observer: str, relation: str) -> str:
    if relation == "front":
        return sentence_case(f"{figure} is in front of {observer}.")
    if relation == "behind":
        return sentence_case(f"{figure} is behind {observer}.")
    if relation in {"left", "right"}:
        return sentence_case(f"{figure} is to {observer}'s {relation}.")
    if relation in {"above", "below"}:
        return sentence_case(f"{figure} is {relation} {observer}.")
    raise ValueError(f"Unsupported relative relation {relation!r}.")


def render_distance_relation(figure: str, ground: str, relation: str) -> str:
    if relation == "close":
        return sentence_case(f"{figure} is close to {ground}.")
    if relation == "far":
        return sentence_case(f"{figure} is far from {ground}.")
    raise ValueError(f"Unsupported distance relation {relation!r}.")


def _sample_object_pair(rng: random.Random) -> tuple[str, str]:
    first, second = rng.sample(OBJECTS, 2)
    return noun_phrase(first), noun_phrase(second)


def _sample_agent_pair(rng: random.Random) -> tuple[str, str]:
    return rng.sample(AGENTS, 2)


def _render_static_egocentric_context(
    *,
    observer: str,
    figure: str,
    facing: str,
    world_relation_name: str,
    rng: random.Random,
) -> str:
    context_templates = (
        "{observer} is facing {facing}. {world_sentence}",
        "{observer} faces {facing}. {world_sentence}",
    )
    world_sentence = render_world_relation(figure, observer, world_relation_name)
    return rng.choice(context_templates).format(
        observer=observer,
        facing=facing,
        world_sentence=world_sentence,
    )


def generate_static_egocentric_item(index: int, rng: random.Random) -> SpatialItem:
    observer = rng.choice(AGENTS)
    figure = noun_phrase(rng.choice(OBJECTS))
    facing: Facing = rng.choice(HORIZONTAL)
    world = rng.choice(HORIZONTAL_WORLD_RELATIONS)

    state = State(
        a_pos=(0, 0, 0),
        b_pos=position_for_world_relation(world),
        a_facing=facing,
        b_facing="north",
    )
    relations = compute_relations(state, "a")
    negative = OPPOSITE[relations.relative]

    context = _render_static_egocentric_context(
        observer=observer,
        figure=figure,
        facing=facing,
        world_relation_name=relations.world,
        rng=rng,
    )

    return SpatialItem(
        item_id=f"static_egocentric:{index:06d}",
        template_family="static_egocentric",
        relation_type="egocentric",
        context=context,
        completion=render_relative_relation(figure, observer, relations.relative),
        hard_negative=render_relative_relation(figure, observer, negative),
        true_relation=relations.relative,
        negative_relation=negative,
        world_relation=relations.world,
        relative_relation=relations.relative,
        figure=figure,
        ground=observer,
        observer=observer,
        observer_facing=facing,
        before_facing=facing,
        after_facing=facing,
    )


def generate_static_egocentric_pair(index: int, rng: random.Random) -> SpatialContextPair:
    observer = rng.choice(AGENTS)
    figure = noun_phrase(rng.choice(OBJECTS))
    facing: Facing = rng.choice(HORIZONTAL)
    world1 = rng.choice(HORIZONTAL_WORLD_RELATIONS)
    world2 = OPPOSITE[world1]

    state1 = State(
        a_pos=(0, 0, 0),
        b_pos=position_for_world_relation(world1),
        a_facing=facing,
        b_facing="north",
    )
    state2 = State(
        a_pos=(0, 0, 0),
        b_pos=position_for_world_relation(world2),
        a_facing=facing,
        b_facing="north",
    )
    relations1 = compute_relations(state1, "a")
    relations2 = compute_relations(state2, "a")

    return SpatialContextPair(
        item_id=f"static_egocentric:{index:06d}",
        template_family="static_egocentric",
        relation_type="egocentric",
        context1=_render_static_egocentric_context(
            observer=observer,
            figure=figure,
            facing=facing,
            world_relation_name=relations1.world,
            rng=rng,
        ),
        context2=_render_static_egocentric_context(
            observer=observer,
            figure=figure,
            facing=facing,
            world_relation_name=relations2.world,
            rng=rng,
        ),
        target1=render_relative_relation(figure, observer, relations1.relative),
        target2=render_relative_relation(figure, observer, relations2.relative),
        concept_a=relations1.relative,
        concept_b=relations2.relative,
        context_type="static_egocentric",
        context_diff="world_offset",
        target_diff="relative_relation",
        target1_relation=relations1.relative,
        target2_relation=relations2.relative,
        context1_world_relation=relations1.world,
        context2_world_relation=relations2.world,
        figure=figure,
        ground=observer,
        observer=observer,
        observer_facing=facing,
        before_facing1=facing,
        after_facing1=facing,
        before_facing2=facing,
        after_facing2=facing,
    )


def generate_absolute_role_swap_item(
    index: int,
    rng: random.Random,
    *,
    family_name: str = "absolute_role_swap",
) -> SpatialItem:
    ground, figure = _sample_object_pair(rng)
    world = WORLD_RELATIONS[index % len(WORLD_RELATIONS)]
    inverse = OPPOSITE[world]

    context = render_world_relation(figure, ground, world)
    completion = render_world_relation(ground, figure, inverse)
    hard_negative = render_world_relation(ground, figure, world)

    return SpatialItem(
        item_id=f"{family_name}:{index:06d}",
        template_family=family_name,
        relation_type="world",
        context=context,
        completion=completion,
        hard_negative=hard_negative,
        true_relation=inverse,
        negative_relation=world,
        world_relation=world,
        relative_relation="",
        figure=figure,
        ground=ground,
        observer="",
        observer_facing="",
    )


def generate_absolute_role_swap_pair(
    index: int,
    rng: random.Random,
    *,
    family_name: str = "absolute_role_swap",
) -> SpatialContextPair:
    ground, figure = _sample_object_pair(rng)
    world1 = WORLD_RELATIONS[index % len(WORLD_RELATIONS)]
    world2 = OPPOSITE[world1]
    target1_relation = OPPOSITE[world1]
    target2_relation = OPPOSITE[world2]

    return SpatialContextPair(
        item_id=f"{family_name}:{index:06d}",
        template_family=family_name,
        relation_type="world",
        context1=render_world_relation(figure, ground, world1),
        context2=render_world_relation(figure, ground, world2),
        target1=render_world_relation(ground, figure, target1_relation),
        target2=render_world_relation(ground, figure, target2_relation),
        concept_a=target1_relation,
        concept_b=target2_relation,
        context_type=family_name,
        context_diff="world_relation",
        target_diff="inverse_world_relation",
        target1_relation=target1_relation,
        target2_relation=target2_relation,
        context1_world_relation=world1,
        context2_world_relation=world2,
        figure=figure,
        ground=ground,
    )


def generate_reciprocal_inversion_item(index: int, rng: random.Random) -> SpatialItem:
    return generate_absolute_role_swap_item(
        index,
        rng,
        family_name="reciprocal_inversion",
    )


def generate_reciprocal_inversion_pair(
    index: int,
    rng: random.Random,
) -> SpatialContextPair:
    return generate_absolute_role_swap_pair(
        index,
        rng,
        family_name="reciprocal_inversion",
    )


def _vertical_mode(index: int) -> str:
    return VERTICAL_TEMPLATE_MODES[index % len(VERTICAL_TEMPLATE_MODES)]


def _vertical_relation(index: int) -> str:
    relation_index = (index // len(VERTICAL_TEMPLATE_MODES)) % len(VERTICAL_RELATIONS)
    return VERTICAL_RELATIONS[relation_index]


def _vertical_paraphrase_index(index: int) -> int:
    cycle = len(VERTICAL_TEMPLATE_MODES) * len(VERTICAL_RELATIONS)
    return (index // cycle) % len(VERTICAL_PARAPHRASE_PAIRS)


def render_vertical_paraphrase(
    figure: str,
    ground: str,
    relation: str,
    paraphrase_index: int,
) -> str:
    """Render a vertical relation with a balanced paraphrase pair."""

    if relation not in {"above", "below"}:
        raise ValueError("vertical paraphrases only support above/below.")
    _, above_template, below_template = VERTICAL_PARAPHRASE_PAIRS[
        paraphrase_index % len(VERTICAL_PARAPHRASE_PAIRS)
    ]
    template = above_template if relation == "above" else below_template
    return sentence_case(template.format(figure=figure, ground=ground))


def _vertical_context_target(
    *,
    figure: str,
    ground: str,
    relation: str,
    mode: str,
    paraphrase_index: int,
) -> tuple[str, str, str, str, str]:
    if mode == "literal_role_swap":
        target_figure = ground
        target_ground = figure
        target_relation = OPPOSITE[relation]
        return (
            render_world_relation(figure, ground, relation),
            render_world_relation(target_figure, target_ground, target_relation),
            target_relation,
            target_figure,
            target_ground,
        )
    if mode == "paraphrase_to_literal":
        return (
            render_vertical_paraphrase(figure, ground, relation, paraphrase_index),
            render_world_relation(figure, ground, relation),
            relation,
            figure,
            ground,
        )
    if mode == "paraphrased_role_swap":
        target_figure = ground
        target_ground = figure
        target_relation = OPPOSITE[relation]
        return (
            render_vertical_paraphrase(figure, ground, relation, paraphrase_index),
            render_world_relation(target_figure, target_ground, target_relation),
            target_relation,
            target_figure,
            target_ground,
        )
    raise ValueError(f"Unsupported vertical template mode: {mode!r}.")


def generate_vertical_paraphrase_role_swap_item(
    index: int,
    rng: random.Random,
) -> SpatialItem:
    ground, figure = _sample_object_pair(rng)
    mode = _vertical_mode(index)
    relation = _vertical_relation(index)
    paraphrase_index = _vertical_paraphrase_index(index)
    context, completion, target_relation, target_figure, target_ground = (
        _vertical_context_target(
            figure=figure,
            ground=ground,
            relation=relation,
            mode=mode,
            paraphrase_index=paraphrase_index,
        )
    )
    negative_relation = OPPOSITE[target_relation]

    return SpatialItem(
        item_id=f"vertical_paraphrase_role_swap:{index:06d}",
        template_family="vertical_paraphrase_role_swap",
        relation_type="vertical",
        context=context,
        completion=completion,
        hard_negative=render_world_relation(
            target_figure,
            target_ground,
            negative_relation,
        ),
        true_relation=target_relation,
        negative_relation=negative_relation,
        world_relation=relation,
        relative_relation="",
        figure=figure,
        ground=ground,
        observer="",
        observer_facing="",
    )


def generate_vertical_paraphrase_role_swap_pair(
    index: int,
    rng: random.Random,
) -> SpatialContextPair:
    ground, figure = _sample_object_pair(rng)
    mode = _vertical_mode(index)
    relation1 = _vertical_relation(index)
    relation2 = OPPOSITE[relation1]
    paraphrase_index = _vertical_paraphrase_index(index)
    context1, target1, target1_relation, _, _ = _vertical_context_target(
        figure=figure,
        ground=ground,
        relation=relation1,
        mode=mode,
        paraphrase_index=paraphrase_index,
    )
    context2, target2, target2_relation, _, _ = _vertical_context_target(
        figure=figure,
        ground=ground,
        relation=relation2,
        mode=mode,
        paraphrase_index=paraphrase_index,
    )

    return SpatialContextPair(
        item_id=f"vertical_paraphrase_role_swap:{index:06d}",
        template_family="vertical_paraphrase_role_swap",
        relation_type="vertical",
        context1=context1,
        context2=context2,
        target1=target1,
        target2=target2,
        concept_a=target1_relation,
        concept_b=target2_relation,
        context_type="vertical_paraphrase_role_swap",
        context_diff=mode,
        target_diff="vertical_relation",
        target1_relation=target1_relation,
        target2_relation=target2_relation,
        context1_world_relation=relation1,
        context2_world_relation=relation2,
        figure=figure,
        ground=ground,
    )


def _distance_mode(index: int) -> str:
    return DISTANCE_TEMPLATE_MODES[index % len(DISTANCE_TEMPLATE_MODES)]


def _distance_relation(index: int) -> str:
    relation_index = (index // len(DISTANCE_TEMPLATE_MODES)) % len(DISTANCE_RELATIONS)
    return DISTANCE_RELATIONS[relation_index]


def _distance_steps(relation: str) -> int:
    if relation == "close":
        return 1
    if relation == "far":
        return 8
    raise ValueError(f"Unsupported distance relation {relation!r}.")


def _distance_context_target(
    *,
    figure: str,
    ground: str,
    relation: str,
    mode: str,
) -> tuple[str, str, str, str, str]:
    if mode == "metric_distance":
        steps = _distance_steps(relation)
        return (
            f"{ground} stands at the marker. "
            f"{sentence_case(figure)} is {steps} step"
            f"{'' if steps == 1 else 's'} from {ground}.",
            render_distance_relation(figure, ground, relation),
            relation,
            figure,
            ground,
        )
    if mode == "movement_toward_away":
        if relation == "close":
            context = (
                f"{render_distance_relation(figure, ground, 'far')} "
                f"{ground} walks toward {figure} until it is 1 step away."
            )
        elif relation == "far":
            context = (
                f"{render_distance_relation(figure, ground, 'close')} "
                f"{ground} walks away from {figure} until it is 8 steps away."
            )
        else:
            raise ValueError(f"Unsupported distance relation {relation!r}.")
        return (
            context,
            render_distance_relation(figure, ground, relation),
            relation,
            figure,
            ground,
        )
    if mode == "symmetric_role_swap":
        return (
            render_distance_relation(figure, ground, relation),
            render_distance_relation(ground, figure, relation),
            relation,
            ground,
            figure,
        )
    raise ValueError(f"Unsupported distance template mode: {mode!r}.")


def generate_close_far_distance_item(index: int, rng: random.Random) -> SpatialItem:
    ground = rng.choice(AGENTS)
    figure = noun_phrase(rng.choice(OBJECTS))
    mode = _distance_mode(index)
    relation = _distance_relation(index)
    context, completion, target_relation, target_figure, target_ground = (
        _distance_context_target(
            figure=figure,
            ground=ground,
            relation=relation,
            mode=mode,
        )
    )
    negative_relation = OPPOSITE[target_relation]

    return SpatialItem(
        item_id=f"close_far_distance:{index:06d}",
        template_family="close_far_distance",
        relation_type="distance",
        context=context,
        completion=completion,
        hard_negative=render_distance_relation(
            target_figure,
            target_ground,
            negative_relation,
        ),
        true_relation=target_relation,
        negative_relation=negative_relation,
        world_relation=relation,
        relative_relation="",
        figure=figure,
        ground=ground,
        observer=ground,
        observer_facing="",
    )


def generate_close_far_distance_pair(
    index: int,
    rng: random.Random,
) -> SpatialContextPair:
    ground = rng.choice(AGENTS)
    figure = noun_phrase(rng.choice(OBJECTS))
    mode = _distance_mode(index)
    relation1 = _distance_relation(index)
    relation2 = OPPOSITE[relation1]
    context1, target1, target1_relation, _, _ = _distance_context_target(
        figure=figure,
        ground=ground,
        relation=relation1,
        mode=mode,
    )
    context2, target2, target2_relation, _, _ = _distance_context_target(
        figure=figure,
        ground=ground,
        relation=relation2,
        mode=mode,
    )

    return SpatialContextPair(
        item_id=f"close_far_distance:{index:06d}",
        template_family="close_far_distance",
        relation_type="distance",
        context1=context1,
        context2=context2,
        target1=target1,
        target2=target2,
        concept_a=target1_relation,
        concept_b=target2_relation,
        context_type="close_far_distance",
        context_diff=mode,
        target_diff="distance_relation",
        target1_relation=target1_relation,
        target2_relation=target2_relation,
        context1_world_relation=relation1,
        context2_world_relation=relation2,
        figure=figure,
        ground=ground,
        observer=ground,
    )


def _render_same_facing_role_swap_context(
    *,
    figure: str,
    observer: str,
    facing: str,
    relation: str,
    rng: random.Random,
) -> str:
    context_templates = (
        "{observer} and {figure} both face {facing}. {relation_sentence}",
        "{observer} faces {facing}, and {figure} faces {facing}. {relation_sentence}",
    )
    return rng.choice(context_templates).format(
        observer=observer,
        figure=figure,
        facing=facing,
        relation_sentence=render_relative_relation(figure, observer, relation),
    )


def _egocentric_same_facing_state(
    relation: str,
    facing: Facing,
) -> State:
    world = relative_to_world_relation(relation, facing)
    return State(
        a_pos=(0, 0, 0),
        b_pos=position_for_world_relation(world),
        a_facing=facing,
        b_facing=facing,
    )


def generate_egocentric_same_facing_role_swap_item(
    index: int,
    rng: random.Random,
) -> SpatialItem:
    observer, figure = _sample_agent_pair(rng)
    facing: Facing = HORIZONTAL[(index // len(RELATIVE_RELATIONS)) % len(HORIZONTAL)]
    relation = RELATIVE_RELATIONS[index % len(RELATIVE_RELATIONS)]
    state = _egocentric_same_facing_state(relation, facing)
    context_relations = compute_relations(state, "a")
    target_relations = compute_relations(state, "b")
    negative = OPPOSITE[target_relations.relative]

    return SpatialItem(
        item_id=f"egocentric_same_facing_role_swap:{index:06d}",
        template_family="egocentric_same_facing_role_swap",
        relation_type="egocentric",
        context=_render_same_facing_role_swap_context(
            figure=figure,
            observer=observer,
            facing=facing,
            relation=context_relations.relative,
            rng=rng,
        ),
        completion=render_relative_relation(observer, figure, target_relations.relative),
        hard_negative=render_relative_relation(observer, figure, negative),
        true_relation=target_relations.relative,
        negative_relation=negative,
        world_relation=target_relations.world,
        relative_relation=target_relations.relative,
        figure=figure,
        ground=observer,
        observer=observer,
        observer_facing=facing,
        before_facing=facing,
        after_facing=facing,
    )


def generate_egocentric_same_facing_role_swap_pair(
    index: int,
    rng: random.Random,
) -> SpatialContextPair:
    observer, figure = _sample_agent_pair(rng)
    facing: Facing = HORIZONTAL[(index // len(RELATIVE_RELATIONS)) % len(HORIZONTAL)]
    relation1 = RELATIVE_RELATIONS[index % len(RELATIVE_RELATIONS)]
    relation2 = OPPOSITE[relation1]
    state1 = _egocentric_same_facing_state(relation1, facing)
    state2 = _egocentric_same_facing_state(relation2, facing)
    context_relations1 = compute_relations(state1, "a")
    context_relations2 = compute_relations(state2, "a")
    target_relations1 = compute_relations(state1, "b")
    target_relations2 = compute_relations(state2, "b")

    return SpatialContextPair(
        item_id=f"egocentric_same_facing_role_swap:{index:06d}",
        template_family="egocentric_same_facing_role_swap",
        relation_type="egocentric",
        context1=_render_same_facing_role_swap_context(
            figure=figure,
            observer=observer,
            facing=facing,
            relation=context_relations1.relative,
            rng=rng,
        ),
        context2=_render_same_facing_role_swap_context(
            figure=figure,
            observer=observer,
            facing=facing,
            relation=context_relations2.relative,
            rng=rng,
        ),
        target1=render_relative_relation(
            observer,
            figure,
            target_relations1.relative,
        ),
        target2=render_relative_relation(
            observer,
            figure,
            target_relations2.relative,
        ),
        concept_a=target_relations1.relative,
        concept_b=target_relations2.relative,
        context_type="egocentric_same_facing_role_swap",
        context_diff="relative_relation",
        target_diff="inverse_relative_relation",
        target1_relation=target_relations1.relative,
        target2_relation=target_relations2.relative,
        context1_world_relation=context_relations1.world,
        context2_world_relation=context_relations2.world,
        figure=figure,
        ground=observer,
        observer=observer,
        observer_facing=facing,
        before_facing1=facing,
        after_facing1=facing,
        before_facing2=facing,
        after_facing2=facing,
    )


def _render_turn_update_context(
    *,
    figure: str,
    observer: str,
    before_relative: str,
    turn: str,
) -> str:
    turn_phrase = "turns around" if turn == "around" else f"turns {turn}"
    return (
        f"{render_relative_relation(figure, observer, before_relative)} "
        f"{observer} {turn_phrase}."
    )


def generate_turn_update_basic_item(index: int, rng: random.Random) -> SpatialItem:
    observer = rng.choice(AGENTS)
    figure = noun_phrase(rng.choice(OBJECTS))
    before_facing: Facing = rng.choice(HORIZONTAL)
    before_relative = rng.choice(RELATIVE_RELATIONS)
    turn: Turn = rng.choice(("left", "right", "around"))
    after_facing = turn_facing(before_facing, turn)
    world = relative_to_world_relation(before_relative, before_facing)

    state = State(
        a_pos=(0, 0, 0),
        b_pos=position_for_world_relation(world),
        a_facing=after_facing,
        b_facing="north",
    )
    after_relations = compute_relations(state, "a")
    negative = OPPOSITE[after_relations.relative]

    context = _render_turn_update_context(
        figure=figure,
        observer=observer,
        before_relative=before_relative,
        turn=turn,
    )

    return SpatialItem(
        item_id=f"turn_update_basic:{index:06d}",
        template_family="turn_update_basic",
        relation_type="egocentric",
        context=context,
        completion=render_relative_relation(figure, observer, after_relations.relative),
        hard_negative=render_relative_relation(figure, observer, negative),
        true_relation=after_relations.relative,
        negative_relation=negative,
        world_relation=after_relations.world,
        relative_relation=after_relations.relative,
        figure=figure,
        ground=observer,
        observer=observer,
        observer_facing=after_facing,
        before_facing=before_facing,
        after_facing=after_facing,
        turn=turn,
    )


def generate_turn_update_basic_pair(index: int, rng: random.Random) -> SpatialContextPair:
    observer = rng.choice(AGENTS)
    figure = noun_phrase(rng.choice(OBJECTS))
    before_facing: Facing = rng.choice(HORIZONTAL)
    before_relative = rng.choice(RELATIVE_RELATIONS)
    turn1, turn2 = rng.sample(("left", "right", "around"), 2)
    after_facing1 = turn_facing(before_facing, turn1)
    after_facing2 = turn_facing(before_facing, turn2)
    world = relative_to_world_relation(before_relative, before_facing)

    state1 = State(
        a_pos=(0, 0, 0),
        b_pos=position_for_world_relation(world),
        a_facing=after_facing1,
        b_facing="north",
    )
    state2 = State(
        a_pos=(0, 0, 0),
        b_pos=position_for_world_relation(world),
        a_facing=after_facing2,
        b_facing="north",
    )
    after_relations1 = compute_relations(state1, "a")
    after_relations2 = compute_relations(state2, "a")

    return SpatialContextPair(
        item_id=f"turn_update_basic:{index:06d}",
        template_family="turn_update_basic",
        relation_type="egocentric",
        context1=_render_turn_update_context(
            figure=figure,
            observer=observer,
            before_relative=before_relative,
            turn=turn1,
        ),
        context2=_render_turn_update_context(
            figure=figure,
            observer=observer,
            before_relative=before_relative,
            turn=turn2,
        ),
        target1=render_relative_relation(figure, observer, after_relations1.relative),
        target2=render_relative_relation(figure, observer, after_relations2.relative),
        concept_a=after_relations1.relative,
        concept_b=after_relations2.relative,
        context_type="turn_update_basic",
        context_diff="turn",
        target_diff="updated_relative_relation",
        target1_relation=after_relations1.relative,
        target2_relation=after_relations2.relative,
        context1_world_relation=after_relations1.world,
        context2_world_relation=after_relations2.world,
        figure=figure,
        ground=observer,
        observer=observer,
        observer_facing=after_facing1,
        before_facing1=before_facing,
        after_facing1=after_facing1,
        turn1=turn1,
        before_facing2=before_facing,
        after_facing2=after_facing2,
        turn2=turn2,
    )


def generate_item(index: int, family: str, rng: random.Random) -> SpatialItem:
    if family == "static_egocentric":
        return generate_static_egocentric_item(index, rng)
    if family == "absolute_role_swap":
        return generate_absolute_role_swap_item(index, rng)
    if family == "vertical_paraphrase_role_swap":
        return generate_vertical_paraphrase_role_swap_item(index, rng)
    if family == "egocentric_same_facing_role_swap":
        return generate_egocentric_same_facing_role_swap_item(index, rng)
    if family == "close_far_distance":
        return generate_close_far_distance_item(index, rng)
    if family == "reciprocal_inversion":
        return generate_reciprocal_inversion_item(index, rng)
    if family == "turn_update_basic":
        return generate_turn_update_basic_item(index, rng)
    raise ValueError(f"Unsupported spatial template family: {family!r}.")


def generate_context_pair(index: int, family: str, rng: random.Random) -> SpatialContextPair:
    if family == "static_egocentric":
        return generate_static_egocentric_pair(index, rng)
    if family == "absolute_role_swap":
        return generate_absolute_role_swap_pair(index, rng)
    if family == "vertical_paraphrase_role_swap":
        return generate_vertical_paraphrase_role_swap_pair(index, rng)
    if family == "egocentric_same_facing_role_swap":
        return generate_egocentric_same_facing_role_swap_pair(index, rng)
    if family == "close_far_distance":
        return generate_close_far_distance_pair(index, rng)
    if family == "reciprocal_inversion":
        return generate_reciprocal_inversion_pair(index, rng)
    if family == "turn_update_basic":
        return generate_turn_update_basic_pair(index, rng)
    raise ValueError(f"Unsupported spatial template family: {family!r}.")


def generate_items(
    count: int,
    *,
    seed: int = 0,
    families: Sequence[str] = DEFAULT_FAMILIES,
) -> list[SpatialItem]:
    """Generate a balanced list of synthetic spatial items."""

    if count < 0:
        raise ValueError("count must be non-negative.")
    if not families:
        raise ValueError("families must contain at least one family.")

    rng = random.Random(seed)
    family_list = tuple(families)
    family_counts = dict.fromkeys(family_list, 0)
    items: list[SpatialItem] = []
    for index in range(count):
        family = family_list[index % len(family_list)]
        family_index = family_counts[family]
        family_counts[family] += 1
        items.append(generate_item(family_index, family, rng))
    return items


def generate_context_pairs(
    count: int,
    *,
    seed: int = 0,
    families: Sequence[str] = DEFAULT_FAMILIES,
) -> list[SpatialContextPair]:
    """Generate balanced EWoK-style context-rank pairs."""

    if count < 0:
        raise ValueError("count must be non-negative.")
    if not families:
        raise ValueError("families must contain at least one family.")

    rng = random.Random(seed)
    family_list = tuple(families)
    family_counts = dict.fromkeys(family_list, 0)
    pairs: list[SpatialContextPair] = []
    for index in range(count):
        family = family_list[index % len(family_list)]
        family_index = family_counts[family]
        family_counts[family] += 1
        pairs.append(generate_context_pair(family_index, family, rng))
    return pairs


def generate_examples(
    count: int,
    *,
    seed: int = 0,
    families: Sequence[str] = DEFAULT_FAMILIES,
    objective: RankObjective = DEFAULT_RANK_OBJECTIVE,
) -> list[SpatialExample]:
    """Generate spatial examples for the requested rank objective."""

    if objective == "completion_rank":
        return generate_items(count, seed=seed, families=families)
    if objective == "context_rank":
        return generate_context_pairs(count, seed=seed, families=families)
    raise ValueError("objective must be 'completion_rank' or 'context_rank'.")


def write_jsonl(items: Iterable[SpatialExample], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item.to_row(), ensure_ascii=True) + "\n")


def fieldnames_for_items(items: Sequence[SpatialExample]) -> tuple[str, ...]:
    if items and isinstance(items[0], SpatialContextPair):
        return CONTEXT_PAIR_FIELDNAMES
    return FIELDNAMES


def write_csv(items: Iterable[SpatialExample], path: str | Path) -> None:
    materialized_items = list(items)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames_for_items(materialized_items)))
        writer.writeheader()
        for item in materialized_items:
            writer.writerow(item.to_row())


def infer_format(path: str | Path, output_format: str | None = None) -> str:
    if output_format:
        output_format = output_format.lower()
        if output_format not in {"jsonl", "csv"}:
            raise ValueError("output_format must be 'jsonl' or 'csv'.")
        return output_format
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        return "csv"
    return "jsonl"


def write_items(
    items: Iterable[SpatialExample],
    path: str | Path,
    *,
    output_format: str | None = None,
) -> None:
    fmt = infer_format(path, output_format)
    if fmt == "csv":
        write_csv(items, path)
    else:
        write_jsonl(items, path)


__all__ = [
    "AGENTS",
    "CONTEXT_PAIR_FIELDNAMES",
    "CONTEXT_RANK_OBJECTIVE",
    "DEFAULT_RANK_OBJECTIVE",
    "DEFAULT_FAMILIES",
    "DISTANCE_RELATIONS",
    "DISTANCE_TEMPLATE_MODES",
    "FIELDNAMES",
    "HORIZONTAL_WORLD_RELATIONS",
    "OBJECTS",
    "RELATIVE_RELATIONS",
    "RankObjective",
    "SpatialContextPair",
    "SpatialExample",
    "VERTICAL_PARAPHRASE_PAIRS",
    "VERTICAL_RELATIONS",
    "VERTICAL_TEMPLATE_MODES",
    "WORLD_RELATIONS",
    "SpatialItem",
    "fieldnames_for_items",
    "generate_absolute_role_swap_pair",
    "generate_absolute_role_swap_item",
    "generate_close_far_distance_pair",
    "generate_close_far_distance_item",
    "generate_context_pair",
    "generate_context_pairs",
    "generate_egocentric_same_facing_role_swap_pair",
    "generate_egocentric_same_facing_role_swap_item",
    "generate_examples",
    "generate_item",
    "generate_items",
    "generate_reciprocal_inversion_pair",
    "generate_reciprocal_inversion_item",
    "generate_static_egocentric_pair",
    "generate_static_egocentric_item",
    "generate_turn_update_basic_pair",
    "generate_turn_update_basic_item",
    "generate_vertical_paraphrase_role_swap_pair",
    "generate_vertical_paraphrase_role_swap_item",
    "infer_format",
    "join_context_completion",
    "noun_phrase",
    "render_distance_relation",
    "render_relative_relation",
    "render_vertical_paraphrase",
    "render_world_relation",
    "sentence_case",
    "write_csv",
    "write_items",
    "write_jsonl",
]
