# Baby Steps research summary

This directory summarizes the main research questions explored in the BabyLM
Baby Steps repository, the experiments used to test them, and the resulting
interpretations. It is written as a research narrative rather than a runbook:
configuration and launch details remain in the main [project README](../../README.md).

## One-paragraph summary

The project tested whether BabyLM-scale models could be improved through model
and optimizer choices, small targeted synthetic-data interventions, and direct
auxiliary objectives. The strongest positive results came from targeted
linguistic repair and COMPS concept-property text. A 5.5% targeted mix improved
BLIMP Supplement by 2.69 points over the earlier 5% reference, and the 8.5%
COMPS-containing mixture improved the four-benchmark local mean by 1.29 points.
Physical lexical bridges produced narrower gains, often concentrated in one
concept pair. Entity-tracking interventions did not teach robust online state
updates: early data learned a fixed answer phrase, while a cleaner three-seed
multi-domain treatment caused negative transfer. Spatial ranking and NextLat
remain experimental and inconclusive auxiliary-objective ablations. Across all
of these experiments, metric audits, matched controls, and leakage checks
changed the scientific interpretation as much as several training interventions
did.

## Reading guide

1. [Models and training](01_models_and_training.md) covers GPT-2, LLaMA,
   GPT-BERT hybrid objectives, Muon/AdamMuon, sequence curricula, checkpoint
   averaging, and controlled packing/batching experiments.
2. [Targeted synthetic curricula](02_targeted_curricula.md) covers physical and
   material concepts, linguistic repair, the nested dose-response experiment,
   COMPS concept properties, and alias binding.
3. [Entity tracking and evaluation](03_entity_tracking_and_evaluation.md)
   follows the progression from container-state v1 through counterfactual and
   multi-domain experiments, including the score audit.
4. [Auxiliary objectives](04_auxiliary_objectives.md) covers spatial context
   ranking, entity-state ranking, and NextLat.
5. [Overall findings](05_overall_findings.md) gives the cross-cutting
   interpretation, evidence levels, and headline result table.

## Core research questions

The work can be understood as five questions:

1. Which architecture and optimization recipe is most useful at 10M and 100M
   words?
2. Can a small amount of targeted text repair a known linguistic or conceptual
   weakness without causing broad regressions?
3. Can ordinary language-model training induce a general online state-update
   algorithm?
4. Do direct ranking or latent-dynamics objectives transfer beyond the
   auxiliary task?
5. Which benchmark changes reflect a capability, and which reflect candidate
   length, invariant answers, memorization, or seed variation?

## Scope and provenance

This is a snapshot of the repository and local run archive as inspected on
2026-07-21. It intentionally summarizes research ideas rather than every smoke
test, learning-rate arm, or archived generator configuration.

The evidence comes from two places:

- checked-in reports, configs, manifests, and README result tables; and
- completed artifacts under `~/babylm-baby-steps-runs`.

When a result exists only in the local run archive and has not yet been
consolidated into a checked-in report, the thematic files label it as
**provisional**. Contaminated evaluation-copy runs are described only as
leakage oracles, never as model improvements.

## Recommended short description

For a paper, presentation, or project overview, the following wording captures
the main result without overclaiming:

> Baby Steps investigated targeted data and objective interventions for
> language modeling under BabyLM-scale data constraints. Small audited
> curricula improved specific linguistic and conceptual evaluations, with the
> strongest combined result coming from targeted QA, physical/material, and
> COMPS property text. In contrast, increasingly controlled entity-tracking
> curricula did not yield robust online state maintenance and exposed strong
> answer-form and evaluation-length shortcuts. Auxiliary spatial-ranking and
> next-latent objectives were learnable but did not yet show stable multi-seed
> downstream gains.
