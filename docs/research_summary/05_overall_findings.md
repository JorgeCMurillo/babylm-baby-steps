# Overall findings and interpretation

## The central result

Small, targeted corpus interventions can repair narrow linguistic or conceptual
weaknesses in a BabyLM-scale model. They have not, so far, taught a robust new
online algorithm such as compositional entity-state tracking.

That distinction organizes most of the repository's results:

- **targeted association and form:** several positive results;
- **broad semantic enrichment:** modest gains with tradeoffs;
- **state maintenance and composition:** no demonstrated improvement; and
- **direct auxiliary objectives:** learnable, but transfer remains unproven.

## Headline results

| Finding | Result | Confidence |
| --- | --- | --- |
| Targeted BLIMP Supplement repair | 5.5% targeted mix raised BLIMP Supplement from 0.6780 to 0.7049 and the four-benchmark mean from 0.6145 to 0.6219 | Strong single-run screening result with neighboring benchmarks reported |
| COMPS-containing curriculum | Relative to the compositionally closer 5.5% mix, the 8.5% mix raised COMPS from 0.5282 to 0.5421 and the four-benchmark mean from 0.6219 to 0.6274; BLIMP Supplement moved from 0.7049 to 0.7011 | Best completed local synthetic mix, but still primarily one pretraining seed |
| Linguistic-repair dose response | **Provisional local result:** at downstream LR `8e-5`, SuperGLUE macro-primary means across three pretraining seeds were 69.03, 69.34, and 69.75 for 0%, 1%, and 1.5% repair | Promising controlled result; effect is fine-tuning-LR-dependent and the final summary is not yet checked in |
| Physical lexical bridges | Best mixed Word2Vec physical score was 0.400, driven by sink/float at 0.969 | Strong evidence for a narrow lexical effect, not broad physical reasoning |
| Entity tracking v1 | Empty-answer accuracy rose to 79.01% at 1% and 93.37% at 2%, while non-empty accuracy was 19.40% and 18.57%, near chance | Strong shortcut diagnosis from the within-treatment dose response; the older baseline is not a clean causal comparator |
| Multi-domain entity tracking v3 | Custom score -0.39 points; IID -5.00 points; no stable OOD improvement | Strong matched three-seed negative-transfer result |
| Sid-style GPT-BERT semantics | Local recipe led full Sid style by 0.40 points on the combined seven-category mean | Controlled two-seed pilot; no evidence for a useful wholesale switch |
| NextLat and spatial ranking | The spatial auxiliary signal was learnable but its EWoK transfer was uncontrolled; NextLat ordering changed across recipes | Provisional and inconclusive; requires matched multi-seed evaluation |

The synthetic-mix comparison is documented in the
[project README](../../README.md#local-comparison). The entity-tracking numbers
and metric audit are in the
[entity-tracking report](../entity_tracking_experiment_report.md). The
Word2Vec finding is recorded in the
[physical-dynamics archive notes](../../configs/concept_curriculum/physical_dynamics/archive/README.md#object-agnostic-w2v-shortcuts).

## What the positive results mean

### Targeted exposure can repair targeted behavior

The strongest interventions were designed after inspecting a concrete failure
mode. Turn-taking examples varied speaker perspective and pronouns. QA examples
varied compatible `where`, `who`, and `what` answers. COMPS paragraphs placed a
concept near diagnostic properties. Physical bridge text placed process words
near local evidence.

These interventions changed the corresponding measurements. The most cautious
interpretation is not that synthetic text generally makes a model smarter. It
is that carefully chosen exposure can move a known decision boundary when the
training text expresses approximately the distinction used by the evaluation.

### A mixture can improve more than its primary target

The 8.5% mix improved all four of EWoK, BLIMP, BLIMP Supplement, and COMPS
relative to the 5% reference. This matters because it shows that a targeted
patch need not merely trade one benchmark for another. However, that contrast
changes several corpus components, so it is a mixture result rather than an
isolated COMPS effect. Relative to the compositionally closer 5.5% mix, COMPS
and the four-way mean rose, while BLIMP Supplement slipped slightly. In
provisional single-seed local diagnostics, later alias-binding additions did
not continue the COMPS gain. Together, these results do not support a simple
"more synthetic data is better" rule.

### Dose and optimization interact

The nested linguistic-repair comparison holds untreated blocks and model
training fixed, making it the cleanest corpus-dose experiment in the project.
In the provisional local archive, its downstream advantage appears at `8e-5`
but not `3e-5`. A pretraining result should therefore be reported together with
the downstream selection rule rather than as though fine-tuning were a neutral
readout.

## What the negative results mean

### Surface learning is easier than latent-state updating

Container-state v1 made one answer phrase highly predictable. Multi-domain v3
removed that shortcut, balanced counterfactual branches, varied domains and
renderers, and prevented train/evaluation collisions. Even then, 1% ordinary
LM exposure did not teach robust state tracking.

Counterfactual probes explain the failure more precisely. The model notices
some relevant evidence: likelihood margins often shift in the correct
direction. But its selected answer remains anchored to the initial inventory,
especially when several operations must be composed. The likely bottleneck is
maintaining and updating a latent state, not lack of container vocabulary.

### A failed gate is informative

Completion and symmetric ranking were not promoted after multi-domain LM-only
training failed its predefined transfer gate. This prevents a common research
mistake: continuing to tune a complex intervention after its prerequisite has
failed, then selecting a favorable result post hoc.

### Replication noise is large enough to matter

Two nominally equivalent historical entity-tracking baselines differed by 1.40
points. Several other interventions changed ordering across seeds. Deltas of
roughly one point should not be described as improvements unless they come from
matched runs in the same checkout with several seeds.

## Measurement lessons

### Candidate scoring can dominate the apparent capability

The historical Entity Tracking result rewarded short gold continuations and
the unusually easy `nothing.` answer. Randomly initialized models scored around
41% on that legacy five-choice metric even though chance is 20%. After examples
with a `nothing` option were removed, most trained histories clustered near
chance.

This is not a minor reporting detail. It reverses the interpretation of several
apparently strong runs.

### Memorization oracles are controls, not candidate models

One and two copies of evaluation material raised filtered Entity Tracking to
33.27% and 58.36%. These runs prove that the pipeline can learn exact examples
and that the score responds to exposure. They do not show generalization and
must remain explicitly labeled as leakage oracles.

### Cheap probes are gates, not final endpoints

Lexical coverage reports and Word2Vec are useful for deciding whether a corpus
contains a learnable local signal. Auxiliary held-out accuracy checks whether a
ranking loss is implemented correctly. Neither establishes that a pretrained
language model gained the intended broad capability.

## Evidence standard used in this summary

Results are described at four levels:

1. **Established local result:** matched multi-seed comparison or an especially
   decisive decomposition, such as the entity-tracking phrase shortcut.
2. **Strong screening result:** clear target movement with surrounding
   benchmarks reported, but only one pretraining seed.
3. **Provisional local result:** completed artifacts exist outside git, but the
   repository has not yet consolidated them into a checked-in report.
4. **Prototype:** implementation or generated data exists without a decisive
   matched model comparison.

This terminology prevents a successful probe, a promising single seed, and a
replicated intervention from being presented as equivalent evidence.

## Bottom line

The most credible contribution of Baby Steps is a paired scientific and
methodological lesson:

1. small, audited synthetic curricula can produce useful, targeted changes in
   low-data language models; and
2. those changes must be separated from surface shortcuts, scoring artifacts,
   seed variation, and benchmark leakage before they are interpreted as new
   reasoning capabilities.
