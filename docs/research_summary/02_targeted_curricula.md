# Targeted synthetic curricula

## Research question

Can a small, inspectable amount of synthetic text repair a specific weakness
in a BabyLM-scale model without replacing the underlying corpus or causing
larger regressions elsewhere?

The common strategy was to begin with a diagnosed failure, write controlled
examples that express the missing distinction, replace a fixed fraction of the
10-million-word corpus, and evaluate both the target and neighboring
benchmarks. The interventions were deliberately small enough to audit. The
main lesson is that this works best for a local linguistic or conceptual
association; it is not evidence that synthetic text produces a general
reasoning improvement.

## Physical dynamics and material affordances

### Idea

The physical-dynamics work asked whether ordinary prose could connect evidence
about a changing situation to the right process: support removal to falling,
friction to slowing, rotation to rolling, depth cues to sinking, and so on.
The material work asked a related but more static question: can a model learn
which actions different material classes support, such as pouring a liquid,
folding fabric, squeezing a soft object, or tapping a rigid one?

The data generator represented each situation as structured metadata and then
rendered it as natural prose. Audits checked lexical coverage, physical
plausibility, repetition, contrast balance, and shortcut correlations. The
[physical-dynamics design notes](../../configs/concept_curriculum/physical_dynamics/archive/README.md)
and the archived [material-affordance pilot](../../configs/concept_curriculum/archive/material_affordance_ewok_20.json)
describe this progression.

### What we tried

The physical curriculum developed through several increasingly diagnostic
forms:

- broad cause-process-outcome scenes covering support, forces, collisions,
  containment and flow, vertical motion, speed, and rolling versus sliding;
- balanced landmark and before/after relation descriptions;
- short lexical bridges that put the process word in the same sentence as
  evidence such as `underwater`, `higher`, `faster`, or `same face stayed
  down`;
- object-agnostic examples in which the same kinds of objects could fall,
  rise, sink, float, roll, slide, accelerate, or slow, reducing object-name
  shortcuts; and
- a compact EWoK-oriented micro curriculum for five contrast pairs. The
  current blessed physical artifact is the 1,000-document generation derived
  from that micro design, as recorded in the
  [active curriculum README](../../configs/concept_curriculum/physical_dynamics/README.md).

The material curriculum emphasized positive, local material-action
correlations rather than benchmark-shaped contrasts. Its full generated run
planned 4,000 documents and retained 3,897 passing or warning documents for
training. It covered liquids, grains, gases, textiles, paper, soft foods and
gels, brittle ceramics, moldable masses, rigid objects, and flexible objects.
The generated-run counts are in its
[manifest](../../data/concept_curriculum/material_affordance_ewok_4000_action_local_v3_1_soft_tap/manifest.json).

Word2Vec was used as a cheap gate before spending a language-model run. This
was intentional: a static-vector probe can show whether nearby words contain a
learnable distributional signal, but it cannot establish contextual physical
reasoning. Physical and material text then entered the GPT-BERT mixtures at
2% each.

### Result

The clearest physical result was narrow. The strongest BabyLM-plus-synthetic
Word2Vec run scored **0.400** overall on the EWoK physical-dynamics slice:

| Contrast family | Accuracy |
| --- | ---: |
| sink / float | 0.969 |
| fall / rise | 0.500 |
| roll / slide | 0.000 |
| accelerate / slow down | 0.000 |
| grow / shrink | 0.000 |

This result came from roughly 1% object-agnostic shortcut text and is recorded
in the [physical-dynamics archive](../../configs/concept_curriculum/physical_dynamics/archive/README.md#object-agnostic-w2v-shortcuts).
It shows that concentrated local bridges can move a static lexical probe, but
almost all of the gain came from `sink/float`.

The physical and material slices also appeared in the later successful GPT-BERT
mixtures, but those runs changed QA and, later, COMPS data at the same time.
For example, the 5% reference mix scored 0.5277 on EWoK and the 8.5% mix scored
0.5334, but that comparison does **not** isolate the physical or material
component. There is therefore no defensible single number for their causal LM
effect in the recorded mixture table.

### Interpretation

The curricula succeeded at constructing an auditable lexical signal. They did
not demonstrate broad physical reasoning. The Word2Vec decomposition is the
important warning: an acceptable macro can hide a single solved contrast and
several untouched ones. Cheap probes should be used to decide whether a corpus
is worth testing, while contextual LM evaluation and component ablations remain
the actual evidence standard.

## Linguistic repair: QA congruence and turn-taking

### Idea and interventions

The linguistic-repair branch targeted known BLIMP Supplement errors rather
than world knowledge. It generated examples for:

- congruent question and answer types;
- `where` questions with destinations and local prepositions;
- `who` questions with people, roles, and common names;
- `what` questions with objects; and
- dialogue turn-taking, pronoun perspective, and speaker changes.

Some examples were Qwen-rendered; the narrower answer-type and dialogue frames
were deterministic so that their balance could be inspected exactly. The
[linguistic-repair notes](../../scripts/synthetic_data_generation/linguistic_repair/README.md)
document the generators and the category-level results.

### Result

The first useful QA treatment used 0.5% original QA repair together with 2%
physical and 2% material text. Its best observed QA-congruence accuracies were
0.7656 on the easy split and 0.5515 on the tricky split. A later deterministic
mix added 0.5% easy answer-type frames and 0.5% turn-taking frames. Its final
turn-taking accuracy reached **0.8821**, the clearest targeted linguistic
repair in this line, while easy QA was 0.6875 and tricky QA was 0.4606.

The next 5.5% mixture replaced the generic easy-QA slice with the original-role
QA treatment plus focused `where` and `who/name` examples. Against the earlier
5% reference, the final-epoch in-training diagnostics were:

| Mix | EWoK | BLIMP | BLIMP Supplement | COMPS | Four-way mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5% reference | 0.5277 | 0.7254 | 0.6780 | 0.5269 | 0.6145 |
| 5.5% targeted QA | 0.5284 | 0.7261 | **0.7049** | 0.5282 | 0.6219 |

Thus BLIMP Supplement improved by **2.69 points** and the four-benchmark mean
by 0.74 points. These are recorded single-run diagnostics, not a multi-seed
effect estimate; see the [checked-in comparison](../../README.md#local-comparison).

### Interpretation

This is the strongest example of diagnosis-driven repair in the repository.
Examples that explicitly varied speaker perspective or answer type moved the
corresponding evaluation. It also illustrates the limits of the method. The
tricky QA split remained unresolved, and its preferred answers are often longer
under summed likelihood, so part of the residual error may come from the
scoring rule rather than absent QA knowledge. The mixed design also prevents
assigning the full macro gain to any single QA subfamily.

## Controlled 0% / 1% / 1.5% dose response

The follow-up experiment made the comparison substantially cleaner. Starting
from the canonical GPT-BERT shards, 1% repair replaced 10 of 1,038 loader
blocks; 1.5% contained those same 10 blocks plus 6 more. Untreated blocks,
validation data, tokenizer, loader shape, token count, and pretraining
configuration were held fixed. The treatment preserved the proportions of
congruence, turn-taking, destination, local-preposition, and who/name data. It
used pretraining seeds 42, 43, and 44, followed by the seven repository
SuperGLUE tasks at fine-tuning learning rates `3e-5` and `8e-5`. See the
[experiment design](../../configs/experiments/linguistic_repair_dose_response_v1/README.md)
and [exact condition config](../../configs/experiments/linguistic_repair_dose_response_v1/experiment.yaml).

**Provisional local-run result -- not yet consolidated into a checked-in
experiment report:** all 18 downstream arms in the inspected local run archive
were complete. Their condition-level SuperGLUE macro-primary means across the
three pretraining seeds (accuracy for five tasks and F1 for MRPC and QQP) were:

| Fine-tuning LR | 0% repair | 1% repair | 1.5% repair |
| --- | ---: | ---: | ---: |
| `3e-5` | 68.63 | 68.44 | 68.45 |
| `8e-5` | 69.03 | 69.34 | 69.75 |

At `8e-5`, the result is monotonic with dose: +0.31 points for 1% and +0.72
points for 1.5% relative to the matched 0% control. At `3e-5`, neither repair
condition improves the control. The controlled data construction makes this a
promising corpus-dose result, but the learning-rate interaction means it is not
an optimizer-independent gain. Until the summary and task-level paired
analysis are checked in, these numbers should be presented as provisional
local evidence rather than an established headline result.

## COMPS concept properties and alias binding

### Concept-property enrichment

The COMPS intervention tested whether broad descriptive text could strengthen
concept-property associations. Qwen generated clean, multi-document
descriptions for 521 concepts without naming contrast neighbors. The generated
artifact contains 3,343 documents and about 321,000 words; the final mixture
used 297,572 words, or 2.976% of the 10-million-word budget. Counts and
generation details are in the
[COMPS manifest](../../data/concept_curriculum/comps_concept_properties_clean_no_neighbors_full521_qwen/manifest.json),
and the exact allocation is in the
[8.5% mix config](../../configs/data_mixes/babylm2026_strict_small_replace8p5pct_qaorig_roles0p5_turntaking0p5_qawhere60dest40local0p25_whonames0p25_phys2_mat2_compscp297k_seed42.yaml).

Adding this slice to the targeted QA plus physical/material mixture produced
the strongest recorded overall synthetic mixture:

| Mix | EWoK | BLIMP | BLIMP Supplement | COMPS | Four-way mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5% reference | 0.5277 | 0.7254 | 0.6780 | 0.5269 | 0.6145 |
| 8.5% COMPS + targeted QA | **0.5334** | **0.7331** | 0.7011 | **0.5421** | **0.6274** |

COMPS improved by **1.52 points**, and all four included benchmarks improved;
the four-way mean rose by 1.29 points. This is encouraging evidence that a
targeted concept curriculum need not trade away all neighboring behavior. It
is still mainly a single-pretraining-seed screening result and should not be
described as a replicated effect.

### Alias binding

The next hypothesis was that property knowledge might transfer better if the
model repeatedly bound concepts to temporary labels and then retrieved their
properties. The alias corpus used ordinary personal names, nonce labels, and
color-plus-nonce labels; varied two to four bindings per document; and changed
property order and discourse form across scenes, corrections, dialogue, and
property-first examples. The 100k corpus contained 1,638 documents, 4,914
bindings, and 498 source concepts, as recorded in its
[manifest](../../data/concept_curriculum/comps_alias_binding_v1_seed42_random_equal234_order_modes_100k/manifest.json).
It was added at roughly 1% and 2% in the
[9.5%](../../configs/data_mixes/babylm2026_strict_small_replace9p5pct_qaorig_roles0p5_turntaking0p5_qawhere60dest40local0p25_whonames0p25_phys2_mat2_compscp297k_aliasbind102k_seed42.yaml)
and [10.5%](../../configs/data_mixes/babylm2026_strict_small_replace10p5pct_qaorig_roles0p5_turntaking0p5_qawhere60dest40local0p25_whonames0p25_phys2_mat2_compscp297k_aliasbind200k_seed42.yaml)
mixtures.

**Provisional local diagnostic:** at the common epoch-nine checkpoint, COMPS
was 0.5432 for the 8.5% mixture without alias text, 0.5404 with about 102k alias
words, and 0.5391 with 200k alias words. These are single-seed local-run
metrics and are not yet in a checked-in result table. They explain why alias
binding was not promoted over the 8.5% recipe, but they do not establish that
alias training is intrinsically harmful.

The cautious interpretation is that explicit relational structure was not
automatically better than direct concept-property exposure. More synthetic
text was not monotonically useful, and replacing additional natural text may
have offset any benefit from the bindings.

## Child-directed rewrites and early prototypes

The project also explored whether the same physical and material facts would
be easier to learn in short caregiver-child exchanges. The augmentation
configs render positive `*MOT:` / `*CHI:` dialogue with prediction questions,
fragment answers, speaker perspective, possessive deixis, and simple
state-tracking turns; see the
[physical](../../configs/concept_curriculum/augmentation/physical_dynamics_ewok_micro_1000_slip_bridge_mot_chi_qwen3p6.yaml)
and [material](../../configs/concept_curriculum/augmentation/material_affordance_ewok_4000_mot_chi_qwen3p6.yaml)
versions. Archived mixtures tried child-directed text alone and mixtures of
original plus child-directed text, including a 0.5%-per-domain augmentation in
the [4.5% QA mixture](../../data/text_mixes/archive/stale_variants/babylm2026_strict_small_replace4p5pct_qa0p5_phys1p5_mat1p5_augphys0p5_augmat0p5_seed42/mix_config.yaml).

These variants produced tradeoffs in local single-seed screens and were moved
to the archive rather than promoted. There is no checked-in matched multi-seed
result supporting a distinct benefit from child-directed presentation, so
this line should be described as a prototype, not a positive finding.

Earlier 20-document `stir`, `pour`, and `squeeze` configurations likewise
tested action-specific affordance teaching before the broader material
curriculum was built. They remain useful design history in the
[concept-curriculum archive](../../configs/concept_curriculum/archive/), but
the repository does not record comparable completed model results for them.

## Bottom line

Targeted curricula worked best when the training text closely expressed a
known missing distinction. Turn-taking and targeted QA produced the clearest
linguistic repair, while direct concept-property text produced the strongest
combined synthetic mixture. Physical bridges showed a real but highly
localized lexical effect. Dose, downstream optimization, corpus form, and the
amount of natural text displaced all mattered: alias binding and
child-directed rewrites did not simply improve on the direct curricula.
