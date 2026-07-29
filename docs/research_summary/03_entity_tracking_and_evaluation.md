# Entity tracking and evaluation

## Core idea

Entity tracking asks whether a language model can maintain a small, changing
world model while it reads. A prompt introduces objects in locations, describes
operations such as adding, removing, or moving objects, and then asks what is in
one location. Solving the task requires more than recognizing the right nouns:
the model must initialize a state, update it after each relevant event, ignore
irrelevant events, and retrieve the final state.

The central result of this research line is a qualified negative. Ordinary
language-model exposure to small amounts of synthetic state-tracking text did
not produce a robust, cross-template entity-tracking capability. Early data
designs taught answer phrases; stronger designs removed those shortcuts but
still failed matched transfer tests. Later, more concentrated training taught
some behavior on the synthetic generator's own distribution, but did not
transfer cleanly to the filtered official benchmark. At the same time, this
work produced one of the repository's most important methodological results:
the historical Entity Tracking score was strongly confounded by continuation
length and the answer `nothing.`

The committed source of record for the measurement audit, v1 diagnostics, v2
design, and matched v3 result is the
[full Entity Tracking experiment report](../entity_tracking_experiment_report.md).
Later sections explicitly label outcomes that currently exist only in local
run artifacts.

## Research questions

We asked six progressively sharper questions:

1. **Does broad semantic enrichment transfer automatically?** Would curricula
   for physical concepts, QA, dialogue, COMPS properties, or related semantic
   skills also improve online state tracking?
2. **Can a small naturalized curriculum teach the operation?** If 1% or 2% of a
   fixed 10-million-word budget describes containers and their contents, will a
   model learn to update state?
3. **What computation is failing?** Is the problem vocabulary exposure,
   retrieving the initial inventory, noticing relevant events, or composing
   several state changes?
4. **Can paired counterfactual data remove shortcuts?** If two nearly identical
   contexts end in different states, will ordinary LM training or an explicit
   ranking objective make the model condition on the changed event?
5. **Does diversity create generalization?** Will many domains, vocabularies,
   and discourse styles turn a narrow synthetic lesson into a reusable update
   procedure?
6. **Do dose and timing matter?** Is the signal too sparse when distributed
   through pretraining, and can concentrated late exposure or synthetic-only
   continuation rescue it?

## Experimental progression

| Stage | What changed | Main lesson |
|---|---|---|
| Historical audit | Recomputed archived runs after removing `nothing` items; added random-model, context, and length controls | Much of the old headline score was an answer-length prior |
| Container-state v1 | Replaced 1% or 2% of the 10M-word corpus with naturalized zero/one-operation stories | The model learned `no items.`, not state tracking |
| Mechanistic diagnostics | Last-touch analysis, paired counterfactuals, and query-touch ladders | The model was anchored to the initial state and only weakly composed updates |
| Counterfactual v2 | Non-empty paired worlds plus completion and symmetric context-ranking objectives | Removing the obvious phrase shortcut was not enough; the single-seed pilot did not transfer |
| Multidomain v3 | Twelve training domains, held-out domains and styles, controlled OOD splits, three matched seeds | A clean 1% LM-only intervention reduced IID accuracy and showed no stable OOD gain |
| Timing and direct continuation | Concentrated late mixed data, then synthetic-only continuation; a separate direct synthetic-only control | The generator distribution was learnable at high late dose, but general transfer was not established |

## 1. The measurement audit changed the scientific conclusion

Each Entity Tracking example offers five continuations, so nominal chance is
20%. The historical training-time diagnostic scored all 9,483 examples using
the **sum** of continuation log-likelihoods. Of those examples, 2,703 include a
`nothing` option. The current official reader instead discards an example if
any candidate contains `nothing`; see the official
[`read_files.py`](../../external/babylm-eval/strict/evaluation_pipeline/sentence_zero_shot/read_files.py)
and [`collate_preds.py`](../../external/babylm-eval/strict/evaluation_pipeline/collate_preds.py).

### Continuation length was a powerful shortcut

Seven randomly initialized models scored between **40.75% and 41.94%** on the
legacy summed score, despite five-way chance being 20%. Removing useful context
hardly changed the result:

| Input given to random models | Legacy summed macro |
|---|---:|
| Full context | 41.43% |
| Query only | 41.23% |
| Scrambled context | 41.32% |
| No context | 41.18% |

Once candidate token counts were equalized, all four conditions fell to about
16.8--17.3%. Gold answers averaged 5.213 tokens, compared with 5.502 for
distractors. The gold was longer in only 0.90% of gold/distractor comparisons.
Summed likelihood therefore favored the shorter continuation, especially the
very short `nothing.` answer. The controls are implemented by
[`eval_random_entity_tracking_seeds.py`](../../scripts/eval/eval_random_entity_tracking_seeds.py)
and
[`diagnose_entity_tracking_context_priors.py`](../../scripts/eval/diagnose_entity_tracking_context_priors.py).

This was not a small technicality. Among 36 substantially completed non-leaky
runs, the legacy macro ranged from **15.28% to 39.41%**, yet correlated only
**r = 0.16** with the score after filtering `nothing` examples. Runs with
85--86% empty-example accuracy appeared strongest under the old score while
remaining around 20% on the filtered task. Across those same runs, the filtered
official-style macro had mean **20.35%**, standard deviation **0.97 points**,
and range **18.33--23.25%**.

### Small single-run deltas were not trustworthy

The best non-leaky archived result was a nominal baseline reproduction at
23.25% filtered macro. An older run with the same saved configuration scored
21.85%. Because code revision and deterministic execution were not pinned, the
1.40-point difference is evidence for matched reruns and multiple seeds, not
for a curriculum effect. The archive as a whole also showed that physical,
material, QA, dialogue, COMPS, alias-binding, linguistic-repair, and NextLat
interventions did not automatically induce the specific online update
procedure required here.

## 2. Container-state v1 learned an answer phrase

The first targeted curriculum generated ordinary prose about three to five
containers. Documents described an initial inventory, optionally applied one
add/remove/move operation, and ended with a recap of a target container. The
1% and 2% treatments replaced 100,000 or 200,000 words of the same 10M-word
budget while holding the model, tokenizer, training schedule, optimizer, and
seed fixed. Training vocabulary and templates were separated from held-out
lexical and template evaluations, and a two-operation slice tested limited
length extrapolation. The full data design is documented in the
[container-state README](../../scripts/synthetic_data_generation/container_state/README.md).

The overall custom result looked bad, but the target decomposition explained
why:

| Custom v1 subset | Older baseline | 1% v1 | 2% v1 |
|---|---:|---:|---:|
| Overall | 33.75% | 22.10% | 21.95% |
| `no items.` is the target | 0.00% | 79.01% | 93.37% |
| Non-empty target | 35.35% | 19.40% | 18.57% |
| No empty option anywhere | 34.10% | 20.22% | 20.28% |

The literal phrase `no items.` occurred only 53 times in the 1% mix and 112
times in the 2% mix. Nevertheless, accuracy on exactly that answer rose sharply
with dose while non-empty accuracy stayed at chance. The model had acquired a
high-confidence surface completion, not the intended transition algorithm.

There is one causal caveat: the older baseline came from an earlier checkout,
so its absolute regression cannot be attributed entirely to replacement data.
The same-date 1%-versus-2% contrast is still informative. More exposure made
the fixed empty phrase stronger without improving non-empty states. That is the
opposite of the desired dose response.

## 3. Counterfactual diagnostics located the bottleneck

The next step was to ask what evidence the model actually used. The diagnostic
model's original non-empty micro accuracy was 28.66%, but accuracy declined as
the last operation touching the queried box moved farther into the past:

| Position of last query-box operation | Accuracy |
|---|---:|
| Last instruction | 28.27% |
| One instruction back | 23.92% |
| Two instructions back | 23.13% |
| Three to five back | 20.19% |
| Six or more back | 17.22% |

Recency alone is structurally confounded, so we generated paired prompts that
changed one controlled aspect while excluding `nothing` and balancing option
object counts. The relevant generators and evaluators are
[`generate_entity_tracking_last_touch_pairs.py`](../../scripts/eval/generate_entity_tracking_last_touch_pairs.py)
and
[`eval_entity_tracking_last_touch.py`](../../scripts/eval/eval_entity_tracking_last_touch.py).

| Paired intervention | Both-world pair accuracy | Prediction unchanged | Diagnostic signal |
|---|---:|---:|---|
| Earlier removal | 3.33% | 93.00% | Initial state selected 90.50% |
| Earlier inbound move | 6.50% | 89.67% | Initial state selected 75.33% |
| Irrelevant reordering | 13.00% | 81.33% | Near reorder 6.33%; far reorder 19.67% |
| Whole-box transfer | 33.00% | 56.67% | Margin shifted correctly in 99.00% |

The whole-box result is especially revealing. The likelihood margin almost
always moved in the correct direction, but the argmax often did not change.
The model noticed the event without using it strongly enough to overturn its
initial-inventory preference.

A second query-touch ladder separated operations involving the queried box
from mere repetition of the target objects and matched irrelevant controls.
One relevant operation yielded 50.67% accuracy, but accuracy fell to 43.00%
with three and 39.33% with five relevant operations. Query-relevant conditions
had better margins than matched controls (`q3-c3 = +0.764`, 95% CI
0.338--1.177; `q5-c5 = +0.590`, CI 0.090--1.113), and beat target-object
repetition. Repetition alone did not beat controls. See the
[`query-touch evaluator`](../../scripts/eval/eval_entity_tracking_query_touch_ladder.py)
and its [data notes](../../data/analysis/entity_tracking_query_touch_ladder/README.md).

The clean interpretation is not that the model ignored the context. It detected
some relevant lexical and relational evidence, but remained anchored to the
initial state and could not reliably maintain and compose several updates.

## 4. Counterfactual v2 removed the obvious shortcut

V2 changed the curriculum from independent stories to **paired worlds**. Each
pair shared an initial inventory and zero to two prefix operations; one final
operation differed so that the queried location ended in two distinct,
non-empty states. Add, move, and remove interventions were balanced, as were
one-, two-, and three-operation traces. Held-out pairs used disjoint validation
vocabulary and two unseen renderer styles, with no overlap in initial-world
signatures.

The pilot compared four single-seed arms:

| Arm | Pretraining text | Extra objective |
|---:|---|---|
| 1 | Matched local BabyLM control | None |
| 2 | 99% base + 1% counterfactual v2 | None |
| 3 | Same 1% v2 mix | Correct-versus-paired-completion ranking |
| 4 | Same 1% v2 mix | Completion ranking plus reverse context ranking |

The intended contrasts isolated the text intervention, completion ranking, and
the extra requirement that a fixed answer prefer the context that actually
produced it. Mean target-token likelihood reduced direct answer-length bias.
The exact design, loss equations, and execution order are in the
[v2 pilot section of the experiment report](../entity_tracking_experiment_report.md#counterfactual-v2-pilot-launched-on-2026-07-15),
with its [generator configuration](../../configs/container_state/container_state_counterfactual_v2_seed42.yaml)
and [worker](../../scripts/sweeps/run_entity_tracking_counterfactual_pilot_worker.sh).

### Local unpublished v2 outcome

The exact pilot outputs remain in the local runs directory rather than in Git,
so the following numbers should be treated as an unpublished single-seed
screen. On the custom v1 benchmark, using its length-normalized mean score, the
matched baseline reached 20.05%, LM-only v2 reached 19.63%, completion ranking
18.05%, and symmetric ranking 16.28%. Final held-out auxiliary accuracy was
49.75% for completion ranking and 46.05% for symmetric ranking, where 50% is
chance. Thus, explicit ranking pressure could fit aspects of its training
signal but did not produce held-out ranking or custom-benchmark transfer. This
negative outcome motivated the data-first v3 experiment rather than still more
ranking pressure, as noted in the
[multidomain README](../../scripts/synthetic_data_generation/entity_tracking_multidomain/README.md).

## 5. Multidomain v3 tested whether diversity was the missing ingredient

V3 substantially broadened the intervention. It used 12 training domains,
three held-out domains, six training discourse families, two held-out styles,
and separate IID, lexical-OOD, template-OOD, domain-OOD, and
compositional-OOD splits. Half of the counterfactual pairs changed item identity
while preserving answer cardinality; the rest balanced add, move, and remove
events. Distractors preserved answer cardinality as well.

The generator itself was treated as an experimental object. An initial audit
found that always putting the target-changing operation on branch 1 allowed a
bag-of-words classifier to predict the branch with ROC AUC 0.5786. Exactly
balancing branch side reduced AUC to 0.5000. The final
[audit report](../../data/container_state/container_state_multidomain_v3_seed42/audit_report.json)
also found no normalized train/evaluation collisions. Full corpus and split
details are in the
[v3 dataset README](../../scripts/synthetic_data_generation/entity_tracking_multidomain/README.md).

The initial experiment was a matched three-seed comparison. It replaced 1% of
the 10M-word corpus with exactly 100,000 words from v3, used ordinary LM
training only, and held architecture, tokenizer, objective schedule, optimizer,
and training length fixed.

| Evaluation (summed likelihood) | Baseline | 1% v3 LM-only | Delta |
|---|---:|---:|---:|
| Custom v1 | 18.88% | 18.49% | -0.39 pp |
| Legacy all-9,483 official set | 21.52% | 25.74% | +4.22 pp |
| V3 IID | 29.21% | 24.21% | -5.00 pp |
| Lexical OOD | 22.72% | 22.49% | -0.24 pp |
| Template OOD | 29.85% | 23.49% | -6.36 pp |
| Domain OOD | 40.01% | 28.42% | -11.60 pp |
| Compositional OOD | 16.13% | 22.47% | +6.35 pp |

IID accuracy fell in every seed (-7.33, -6.50, and -1.17 points). The
compositional-OOD increase appeared in seeds 42 and 43 but slightly reversed in
seed 44, so it was not a stable general improvement. Paired completion and
both-sides-correct behavior were mostly flat or worse. The +4.22-point legacy
official gain is not a valid rescue: it uses the confounded all-example summed
metric and varied substantially by seed. A later local rescore of only the
6,780 retained official examples reduced that contrast to +0.64 points
(19.69% to 20.33%), while the clean custom and IID endpoints remained negative.

The experiment had a predefined gate: ranking could proceed only if mean IID
transfer was positive, at least two seeds were non-negative, and neither
co-primary benchmark regressed by more than one point. V3 failed the IID gate,
so completion and symmetric ranking were stopped. The gate is encoded in the
[`v3 launcher`](../../scripts/sweeps/launch_entity_tracking_multidomain_v3.sh)
and
[`summarizer`](../../scripts/analysis/summarize_entity_tracking_multidomain_v3.py).

## 6. Timing and concentrated exposure

### Local unpublished sequential follow-up

The later timing study is complete in local run artifacts but does not yet have
a committed result report. It should therefore be treated as an unpublished
follow-up, not as part of the stable v3 result. Starting from each matched
baseline for seeds 42--44, it added one 5M-word continuation epoch containing
about 17% v3 text, then one synthetic-only epoch. The implementation is in the
[`sequential worker`](../../scripts/sweeps/run_entity_tracking_sequential_worker.sh),
the [17% mix](../../configs/data_mixes/babylm2026_strict_small_midtrain17pct_container_state_multidomain_v3_seed42.yaml),
and the
[`sequential summarizer`](../../scripts/analysis/summarize_entity_tracking_sequential.py).

Three-seed means from local experiment `20260716_174739` were:

All likelihood-based columns in this table use summed continuation likelihood;
the last column averages the pair-level both-sides-correct rate across v3's
five equal-sized splits.

| Stage | Filtered official | Custom v1 | V3 IID | V3 domain OOD | V3 compositional OOD | V3 both-world correct |
|---|---:|---:|---:|---:|---:|---:|
| Matched baseline | 19.69% | 18.88% | 29.21% | 40.01% | 16.13% | 16.49% |
| 1% mixed throughout pretraining | 20.33% | 18.49% | 24.21% | 28.42% | 22.47% | 14.67% |
| Baseline + late 17% mixed epoch | 19.61% | 19.85% | 38.89% | 35.11% | 23.47% | 24.68% |
| Then one synthetic-only epoch | 19.11% | 20.08% | 38.07% | 35.57% | 21.89% | 27.21% |

Concentrated late exposure clearly taught behavior on v3's own distributions:
IID and paired both-world accuracy increased, and lexical and template OOD also
improved. But this is not a clean timing-only contrast. The late condition used
a much larger synthetic dose, added training tokens, and changed the learning
rate. It still failed to improve the filtered official task, remained below the
baseline on held-out-domain accuracy, and gained only about one point on the
older custom benchmark. The result is best interpreted as **within-generator
learnability without demonstrated general algorithm transfer**.

### Local unpublished direct-finetuning control

A separate control initialized directly from each matched baseline and ran one
synthetic-only epoch, without the preceding 17% mixed continuation. Its worker
is
[`run_entity_tracking_direct_finetune_worker.sh`](../../scripts/sweeps/run_entity_tracking_direct_finetune_worker.sh).
In local experiment `20260718_125358`, mean filtered official accuracy fell from
19.69% to **16.88%** across seeds 42--44, a -2.81-point change. Direct
synthetic-only continuation therefore did not rescue general entity tracking;
it instead increased specialization at the expense of the target benchmark.

## 7. Leakage oracles: a useful positive control, not a result

Two deliberate leakage runs inserted one or two copies of the evaluation
material into training. They reached **33.27%** and **58.36%** filtered macro,
with 99.89% and 99.70% accuracy on empty examples. The dose response shows that
the model and evaluation pipeline can memorize the exact distribution when it
is exposed during training. The corresponding one-copy and two-copy
[data-mix configurations](../../configs/data_mixes/archive/babylm2026_strict_small_eval_copy1_seed42.yaml)
and
[`eval_copy2` configuration](../../configs/data_mixes/archive/babylm2026_strict_small_eval_copy2_seed42.yaml)
are explicitly archived as leakage oracles.

These are positive controls for learnability and contamination detection. They
are not evidence of generalization and must never be compared with candidate
curricula as though they were valid models.

## Interpretation

### Exposure and computation are different bottlenecks

The model was not simply missing the words for boxes, locations, or movement.
It could notice relevant operations and move likelihood margins in the right
direction. The harder problem was repeatedly overwriting an initial state and
composing several updates. Broad semantic enrichment did not supply that
procedure automatically.

### Synthetic data readily teaches the easiest stable correlation

V1's strong dose response on `no items.` is a warning: a curriculum can produce
a large, reproducible gain on one subset while making the intended capability
worse. Answer strings, answer length, object count, renderer, and latent state
must vary independently. A generator is part of the model specification and
needs the same adversarial audit as an evaluator.

### Removing shortcuts is necessary but not sufficient

V2 and v3 fixed the obvious empty-answer shortcut, balanced counterfactual
branches, and introduced held-out vocabulary, styles, and domains. Their
negative results therefore say more than v1's failure: even cleaner ordinary
LM exposure at a 1% dose did not induce robust online tracking.

### High-dose training can teach a distribution without teaching a general rule

The local timing follow-up shows that the v3 task is not inherently unlearnable.
With concentrated late exposure, models improved IID, lexical/template OOD,
and paired completion measures. Failure to transfer to the filtered official
set, together with held-out-domain regression, means that these improvements
should not yet be called a general state-update algorithm.

### Evaluation design was a research result in its own right

The random-model controls, context ablations, filtered rescoring, paired
counterfactuals, and leakage oracles changed which runs appeared successful.
Without them, the project would have selected models for preferring short empty
answers and mistaken memorization for reasoning.

## Measurement contract for future experiments

Future entity-tracking claims should satisfy the following contract.

1. **Primary official endpoint:** report official-style macro over examples for
   which no option contains `nothing`, using the repository's
   [`entity_tracking_likelihood.py`](../../src/babysteps/evaluation/entity_tracking_likelihood.py)
   aggregation. Report the corresponding micro score as well.
2. **Empty states are separate:** keep empty-state reasoning as a diagnostic,
   but never combine it into the model-selection headline.
3. **Declare score reduction:** report both summed and mean token likelihood.
   For custom sets with unequal answer lengths, use mean likelihood as the
   predeclared primary measure; do not choose the reduction after seeing which
   one is favorable.
4. **Balance candidate form:** match or independently vary token length, object
   count, punctuation, renderer, and grammatical form across correct and
   incorrect options. No answer string may be invariant for a target class.
5. **Use paired state changes:** construct prompt pairs differing in exactly one
   state-changing event. A successful model should change its prediction in the
   correct direction on both worlds, not merely increase an average margin.
6. **Test distance and distraction:** include long-distance query touches,
   irrelevant reorderings, target-object repetition controls, and multiple
   operations.
7. **Audit the generator:** require zero train/evaluation collisions, disjoint
   held-out surfaces and domains, balanced counterfactual sides, and chance
   performance from a surface-only branch classifier.
8. **Run matched controls:** train fresh 0%, treatment, and dose variants from
   the same commit with the same tokenizer, source ordering, training code, and
   evaluation code. Use at least three seeds or deterministic kernels where
   feasible.
9. **Predeclare gates:** require improvement on non-empty paired IID cases and
   no material co-primary regression before advancing to more complex losses or
   a full sweep.
10. **Keep controls in their category:** label initialization checks and
    evaluation-leakage oracles explicitly; never include contaminated runs in a
    candidate ranking.

## Bottom line

The entity-tracking line did not yet demonstrate that a BabyLM-scale model can
acquire a reusable online state-update algorithm from a small synthetic patch.
What it did establish is more precise: fixed phrases are learned extremely
quickly; models notice some relevant events but remain anchored to initial
states; clean 1% multidomain exposure does not transfer reliably; and high-dose
late training mainly specializes the model to the synthetic family. Just as
importantly, the work established an evaluation discipline capable of telling
those outcomes apart.
