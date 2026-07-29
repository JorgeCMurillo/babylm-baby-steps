from __future__ import annotations

import pytest
import torch

from babysteps.data.hybrid_packing import (
    ContinuousBatchPacker,
    SidWrappedBatchPacker,
    build_training_batch_packer,
)
from babysteps.training.objective_batching import plan_objective_microbatches


def test_continuous_packer_preserves_the_complete_token_stream() -> None:
    input_ids = torch.arange(16).reshape(2, 8)
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)

    packed = ContinuousBatchPacker().pack(input_ids, attention_mask, seq_len=4)

    assert packed.input_ids.shape == (4, 4)
    assert packed.input_ids.flatten().tolist() == list(range(16))
    assert packed.source_tokens == 16


def test_sid_wrapped_packer_reserves_cls_and_sep_per_sequence() -> None:
    input_ids = torch.arange(16).reshape(2, 8)
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)

    packed = SidWrappedBatchPacker(cls_token_id=101, sep_token_id=102).pack(
        input_ids,
        attention_mask,
        seq_len=4,
    )

    assert packed.input_ids.tolist() == [
        [101, 0, 1, 102],
        [101, 2, 3, 102],
        [101, 4, 5, 102],
        [101, 6, 7, 102],
    ]
    assert packed.source_tokens == 8
    assert packed.attention_mask.all()


def test_sid_wrapped_packer_factory_requires_boundary_tokens() -> None:
    with pytest.raises(ValueError, match="CLS and SEP"):
        build_training_batch_packer("sid_wrapped")


def test_update_objective_plan_preserves_local_alternation() -> None:
    first = plan_objective_microbatches(
        batch_size=32,
        cursor=0,
        causal_steps=1,
        masked_steps=1,
    )
    second = plan_objective_microbatches(
        batch_size=32,
        cursor=1,
        causal_steps=1,
        masked_steps=1,
    )

    assert [(item.start, item.stop, item.objective) for item in first] == [
        (0, 32, "causal")
    ]
    assert second[0].objective == "masked"


def test_microbatch_objective_plan_matches_sid_masked_first_cycle() -> None:
    plan = plan_objective_microbatches(
        batch_size=8,
        cursor=0,
        causal_steps=1,
        masked_steps=1,
        granularity="microbatch",
        micro_batch_size=2,
        cycle_start="masked",
    )

    assert [(item.start, item.stop, item.objective) for item in plan] == [
        (0, 2, "masked"),
        (2, 4, "causal"),
        (4, 6, "masked"),
        (6, 8, "causal"),
    ]


def test_microbatch_objective_plan_rejects_partial_microbatches() -> None:
    with pytest.raises(ValueError, match="not divisible"):
        plan_objective_microbatches(
            batch_size=7,
            cursor=0,
            causal_steps=1,
            masked_steps=1,
            granularity="microbatch",
            micro_batch_size=2,
        )
