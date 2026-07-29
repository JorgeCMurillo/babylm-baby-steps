# Auxiliary-objective experiments

## Research question

Can a small language model acquire a missing relation or transition more
reliably when ordinary language-model loss is supplemented with a direct
training signal?

Two auxiliary-objective families were implemented:

1. context-ranking losses for spatial and state-tracking relations; and
2. NextLat, which asks the model to predict future hidden states.

These experiments are ablations. Neither objective is enabled in the
recommended baseline recipes.

## Spatial context ranking

### Idea

The spatial loss presents two contexts and two targets. A target should score
higher under its matching context than under the mismatched context. This is
closer to the structure of EWoK than ordinary next-token prediction, while
still using generated examples rather than evaluation items.

The synthetic families cover absolute and egocentric directions, role swaps,
motion updates, rotation invariance, vertical paraphrases, and close/far
relations. The implemented objective uses mean continuation log-likelihood to
reduce direct answer-length effects.

See the [spatial-relation design notes](../spatial_relations_notes.md) and the
[active generator config](../../configs/data/spatial_relations_synth_context_rank.yaml).

### What we tried

- short GPT-BERT continuations from an epoch-five checkpoint;
- 400- and 1,100-update probes;
- loss weights of 0.02 and 0.03 in the longer probes;
- a broader corpus and a cardinal-rotation-invariance variant; and
- reusable support in both the causal and hybrid trainers.

### Result

**Provisional local result:** these single-seed probes established that the
direct objective was learnable. In the 1,100-update runs, held-out auxiliary
accuracy rose from about 0.37--0.38 to 0.84--0.92. Full-EWoK context
sensitivity rose concurrently from 0.505 to roughly 0.517--0.527.

That is not yet a clean estimate of transfer. The probes continued training a
partially trained model, and there was no matched continuation with the same
language-model updates but zero auxiliary weight. The EWoK change therefore
mixes ordinary continued training with any effect of the ranking loss.

### Interpretation

The result is evidence that a small model can fit the intended contextual
relation signal. It is not yet evidence that spatial ranking improves broad
language understanding or survives a full matched pretraining run. That is why
the objective remains disabled by default in the
[documented auxiliary recipe](../../README.md#spatial-auxiliary-ranking-loss).

## Entity-tracking ranking objectives

The counterfactual entity-tracking pilot generalized the same idea. Completion
ranking prefers the correct state description over the paired world's answer;
symmetric ranking additionally asks a fixed answer to prefer the context that
actually produced it.

A single-seed v2 pilot did test both objectives. **Provisional local result:**
on the custom v1 benchmark, using length-normalized mean likelihood, the
matched baseline, LM-only, completion-ranking, and symmetric-ranking arms
scored 20.05%, 19.63%, 18.05%, and 16.28%. Held-out auxiliary accuracy was
49.75% for completion ranking and 46.05% for symmetric ranking, with chance at
50%. Thus, v2 did not show held-out ranking or custom-benchmark transfer.

In the later matched multi-domain v3 campaign, ranking was deliberately placed
behind a data-transfer gate. The LM-only treatment failed that gate, so the v3
ranking stages were stopped. This was a scientific stop decision rather than
proof that the ranking formulas can never work. See the
[entity-tracking design](../entity_tracking_experiment_report.md#counterfactual-v2-pilot-launched-on-2026-07-15)
and [local v2 outcome](03_entity_tracking_and_evaluation.md#local-unpublished-v2-outcome).

## NextLat

### Idea

NextLat adds a training-only dynamics module that predicts a future hidden
state. The hypothesis is that explicit latent prediction may encourage the
model to represent how a sequence evolves instead of relying only on the next
token. Saved Hugging Face checkpoints retain the ordinary language-model
architecture; the dynamics module is used only during training.

For GPT-BERT, NextLat is applied only on causal microsteps. Applying it to a
bidirectional masked input would make the notion of a future target ambiguous.

### What we tried

- GPT-BERT experiments on the 5% reference and 8.5% COMPS mixtures;
- LLaMA experiments with one- and two-step horizons;
- detached latent targets and document-boundary masking;
- residual rather than absolute state dynamics;
- optional top-k KL regularization through the language-model head;
- separate learning rates for newly initialized dynamics parameters;
- rollout diagnostics at horizons 1, 2, 4, and 8; and
- additional seeds for the paper-fixed LLaMA recipe.

The main configuration is
[the paper-fixed LLaMA recipe](../../configs/train/llama_12l896_babylm100m_nextlat_paperfixed.yaml).

### Result

**Provisional local screening results:** the completed single-seed LLaMA
downstream comparisons were mixed. In one paper-fixed SuperGLUE sweep at
fine-tuning learning rate `1e-5`, the seven-task macro-primary score (accuracy
for five tasks and F1 for MRPC and QQP) was 69.92 for the non-latent baseline,
70.43 for horizon 1, and 71.36 for horizon 2. In a later
auxiliary-learning-rate-matched pilot at the same fine-tuning rate, the baseline
scored 71.04 and horizon 2 scored 70.56. Results at larger fine-tuning rates
also changed the ordering.

GPT-BERT NextLat arms were run as development experiments, but no consolidated
matched comparison was found. They are therefore included under what we tried,
not treated here as evidence of a gain.

Multi-seed NextLat pretraining runs were completed, but the current repository
does not contain a consolidated matched multi-seed downstream analysis. The
numbers above should therefore be treated as screening results, not a stable
effect estimate.

### Interpretation

NextLat can be optimized and sometimes produces promising downstream
checkpoints, but its apparent benefit is sensitive to the surrounding
optimization and fine-tuning recipe. The correct conclusion is currently
"inconclusive," not positive or negative. A decisive experiment needs matched
non-latent and NextLat runs across several pretraining seeds, followed by a
fixed downstream learning-rate selection rule.

## Bottom line

Some direct auxiliary signals were learnable in the development probes, but
the entity-state rankers remained at or below chance on their held-out
auxiliary test. What has not yet been demonstrated is robust transfer from any
of these signals to the full BabyLM evaluation suite. The objectives remain
useful experimental infrastructure, but none should be presented as an
established improvement.
