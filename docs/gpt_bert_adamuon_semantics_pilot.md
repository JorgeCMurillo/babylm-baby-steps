# GPT-BERT AdaMuon semantics pilot

This pilot isolates two training-recipe differences while holding the mixed
GPT-BERT model, AdaMuon hyperparameters, token budget, curriculum, seed, and
tail averaging fixed.

| Variant | Training packing | Objective batching |
| --- | --- | --- |
| `local_reference` | Continuous local token stream | One objective per update |
| `objective_only` | Continuous local token stream | Sid-style microbatches |
| `packing_only` | CLS/SEP-wrapped sequences | One objective per update |
| `sid_style` | CLS/SEP-wrapped sequences | Sid-style microbatches |

The objective-only and Sid-style variants use a masked-first 1:1 cycle and a
per-device microbatch size of eight sequences. Losses from the objective
microbatches are averaged before the optimizer update, matching Sid's update
semantics. The local variants retain causal-first, whole-update alternation.

## Prepare the Sid-style token stream

Sid's source stream has a SEP boundary after every document; CLS/SEP are added
later around each curriculum-length sequence. Build that stream once:

```bash
conda run --no-capture-output -n babylm \
  python scripts/data/build_token_shards.py \
  --config configs/tokenization/prototypes/babylm2026_strict_small_gpt_bert_mixed_sid_eos_only_shards.yaml
```

The trainer validates that `data.packing_mode: sid_wrapped` is used only with
shards whose metadata says `document_format: eos_only`.

## Run a pilot variant

The shared pilot config uses 200 shard blocks for 10 epochs: 2,000 updates and
32.768M model-input tokens. It saves both the final and final-20% tail-average
checkpoints without scheduled benchmark plotting.

```bash
GPU=0 scripts/sweeps/run_gpt_bert_adamuon_semantics_pilot.sh local_reference
GPU=0 scripts/sweeps/run_gpt_bert_adamuon_semantics_pilot.sh objective_only
GPU=0 scripts/sweeps/run_gpt_bert_adamuon_semantics_pilot.sh packing_only
GPU=0 scripts/sweeps/run_gpt_bert_adamuon_semantics_pilot.sh sid_style
```

Passing `all` runs the four variants sequentially. Set `SEED=43` for the second
seed. The wrapped packing policy reports both model-input tokens and source
tokens because two positions per sequence are reserved for CLS/SEP. It is a
controlled batch-local reproduction of Sid's boundary convention; Sid's script
also constructs and independently shuffles three global sequence pools, which
remains a separate sampling-order difference.

## Evaluate a tail-average checkpoint

The evaluator resolves the newest completed run for one variant and runs BLiMP,
BLiMP Supplement, Entity Tracking, COMPS, EWoK, and both GlobalPIQA splits. It
skips each evaluation component whose summary already exists, so interrupted
queues can be resumed safely.

```bash
GPU=0 SEED=42 \
  scripts/sweeps/eval_gpt_bert_adamuon_semantics_pilot.sh local_reference
```

## Run SuperGLUE on promoted variants

The SuperGLUE wrapper resolves the same tail-average artifacts and delegates to
the repository's resumable sequential fine-tuning evaluator. The pilot default
is learning rate `8e-5` with fine-tuning seed 42; both are overridable through
environment variables.

```bash
GPU=0 scripts/sweeps/eval_gpt_bert_adamuon_semantics_superglue.sh \
  local_reference:42 sid_style:43
```

## Two-seed zero-shot results

The table reports the mean of seed 42 and seed 43 tail-average checkpoints.
Entity Tracking is the official 6,780-item evaluation. GlobalPIQA is the macro
of its parallel and nonparallel splits. `Mean` averages the six columns in this
table; SuperGLUE is reported separately because it requires fine-tuning.

| Variant | BLiMP | Supplement | Entity Tracking | COMPS | EWoK | GlobalPIQA | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `local_reference` | 63.07 | 61.21 | 21.21 | 50.64 | 50.22 | 33.44 | 46.63 |
| `objective_only` | 63.79 | 61.78 | 21.53 | 50.69 | 50.52 | 32.95 | 46.88 |
| `packing_only` | 62.87 | 59.59 | 20.12 | 50.73 | 49.86 | 33.94 | 46.19 |
| `sid_style` | 63.29 | 60.57 | 21.04 | 50.64 | 49.57 | 32.19 | 46.22 |

On the six-task mean, Sid-style objective microbatching has a small `+0.14`
point factorial main effect, CLS/SEP-wrapped packing has a larger `-0.55` point
main effect, and their interaction is `-0.21` points. The direct Sid-style
endpoint trails the local reference by `0.41` points. Objective-only is the
highest arm, but its `+0.24` point advantage over local is modest and changed
substantially across seeds. For Entity Tracking specifically, the packing main
effect is negative (`-0.79` points), while the objective-batching main effect is
positive but smaller (`+0.62` points).

## Promoted-endpoint SuperGLUE results

The local-reference and Sid-style endpoints were also fine-tuned at learning
rate `8e-5` with fine-tuning seed 42. All entries use the pretrained
tail-average checkpoint. The repository aggregate uses accuracy for BoolQ,
MultiRC, RTE, WSC, and MNLI, and F1 for MRPC and QQP.

| Variant | Pretraining seed | BoolQ | MultiRC | RTE | WSC | MRPC | QQP | MNLI | Macro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `local_reference` | 42 | 66.67 | 65.76 | 53.24 | 67.31 | 83.28 | 63.13 | 46.92 | 63.76 |
| `local_reference` | 43 | 66.67 | 65.76 | 60.43 | 67.31 | 81.65 | 62.00 | 47.27 | 64.44 |
| `sid_style` | 42 | 66.97 | 65.55 | 57.55 | 69.23 | 82.21 | 62.11 | 47.09 | 64.39 |
| `sid_style` | 43 | 66.54 | 66.17 | 56.12 | 63.46 | 80.38 | 62.65 | 46.66 | 63.14 |
| **Local two-seed mean** | — | **66.67** | **65.76** | **56.83** | **67.31** | **82.46** | **62.57** | **47.10** | **64.10** |
| **Sid two-seed mean** | — | **66.76** | **65.86** | **56.83** | **66.35** | **81.29** | **62.38** | **46.87** | **63.76** |

The seed ordering reverses: Sid-style leads by `0.63` points at seed 42, while
local leads by `1.30` points at seed 43. Across seeds, local leads by `0.34`
points. That small effect agrees with the zero-shot comparison: Sid's packing
and objective-batching semantics do not produce a reliable aggregate gain over
the local recipe at this pilot scale.

## Combined seven-category endpoint score

This view treats the five zero-shot benchmark groups, GlobalPIQA, and the
fine-tuned SuperGLUE/GLUE macro as seven equally weighted categories. Scores
are two-seed means.

| Variant | BLiMP | Supplement | Entity Tracking | COMPS | EWoK | GlobalPIQA | SuperGLUE | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `local_reference` | 63.07 | 61.21 | 21.21 | 50.64 | 50.22 | 33.44 | 64.10 | **49.13** |
| `sid_style` | 63.29 | 60.57 | 21.04 | 50.64 | 49.57 | 32.19 | 63.76 | **48.72** |

The local endpoint leads the final seven-category mean by `0.40` points. The
difference is small, but it is consistent with the direct six-category
zero-shot endpoint comparison and gives no evidence that switching wholesale
to the Sid-style recipe improves this controlled run.

## Full Strict-Small Sid-style submission recipe

The promoted seed-42 submission config removes the 200-block pilot cap and
trains for ten complete passes over the Sid-style Strict-Small shards. At 971
updates per epoch, the run performs 9,710 updates and processes 159,088,640
model-input tokens. Its fixed `words_per_token` conversion places the last
update at exactly 100M words and saves all 19 official `chck_1M` through
`chck_100M` revisions. The final-20% weight average is saved as `final`, which
is the artifact uploaded to the Hub repository's `main` revision.

The queue deliberately separates local and external actions:

```bash
# Train locally and validate all submission artifacts without uploading.
GPU=2 scripts/sweeps/run_gpt_bert_sid_style_strict_small_submission.sh train

# Repeat the local artifact validation.
scripts/sweeps/run_gpt_bert_sid_style_strict_small_submission.sh validate

# Explicit external stages, only after choosing BABYSTEPS_HF_REPO_ID.
scripts/sweeps/run_gpt_bert_sid_style_strict_small_submission.sh publish
GPU=2 scripts/sweeps/run_gpt_bert_sid_style_strict_small_submission.sh evaluate
```

The evaluation stage defaults to the `mntp` zero-shot backend and SuperGLUE
fine-tuning learning rate `8e-5`. The training recipe is in
`configs/train/gpt_bert_mixed_sid_style_adamuon_babylm2026_strict_small_submission_seed42.yaml`.
