# Models and training recipes

## Research question

Which model and optimization choices are useful when pretraining data are
limited to BabyLM scale? We explored three related questions:

1. whether a conventional GPT-2 or a LLaMA-style causal model is the better
   use of a 10M- or 100M-word budget;
2. whether GPT-BERT benefits from emphasizing causal language modeling,
   masked-next-token prediction (MNTP), or an even mixture of the two; and
3. whether optimizer, sequence-length, checkpoint-averaging, and input-packing
   choices can improve the result without changing the corpus or model.

These questions were not all tested with the same strength of evidence. The
architecture work mainly selected practical recipes from local sweeps. The
packing and objective-batching work was a controlled two-seed factorial pilot.

## What we tried

### Causal model families

| Family | Main recipe | Purpose |
| --- | --- | --- |
| GPT-2 + Muon | Eight layers, 512 hidden units, eight heads, 16k byte-BPE, bf16, and Muon LR 0.01 | Strict-Small/10M causal baseline and the main platform for early concept-curriculum tests |
| LLaMA + Muon + Liger, 10M | Eight layers, 512 hidden units, 1,280-unit MLP, effective batch 32, Muon LR 0.01 | Architecture and training-stack comparison at the smaller scale |
| LLaMA + Muon + Liger, 100M | Twelve layers, 896 hidden units, 14 attention heads, 2,304-unit MLP, dropout 0.1, effective batch 64 | Memory-efficient main causal recipe for the 100M track |

The Muon PE optimizer assigns eligible hidden matrix parameters to Muon and
uses auxiliary AdamW groups for parameters such as embeddings, output heads,
norms, and biases. The early GPT-2 work also swept 8k versus 16k BPE,
Muon learning rates `0.0025`, `0.005`, and `0.01`, and multiple seeds. Liger
kernels were used with LLaMA as an efficiency intervention, not as a separate
modeling objective. The active recipe details are in the
[GPT-2 config](../../configs/train/gpt2_8l512_bpe16384_babylm2026_strict_small_muon.yaml),
[LLaMA config](../../configs/train/llama_12l896_bpe16384_babylm2026_strict_muon_liger.yaml),
and [runbook](../runbook.md#gpt-2--muon-10m-runs).

### GPT-BERT objective balance

GPT-BERT can use the same transformer in causal and bidirectional masked
modes. We represented the objective balance explicitly as a repeating schedule:

| Recipe | Causal : MNTP updates | Optimizers represented in the repo |
| --- | ---: | --- |
| Causal-focused | 15:1 | LAMB and Muon PE |
| Mixed | 1:1 | LAMB, Muon PE, and AdamMuon |
| Masked-focused | 1:15 | LAMB |

The masked objective anneals the corruption rate from 30% to 15% and includes
random replacements, kept tokens, and a small z-loss. The 1:1 Muon recipe
became the common controlled platform for the synthetic-data experiments, so
those experiments could change the text while keeping model, tokenizer,
objective schedule, and training hyperparameters fixed. See the
[causal-focused](../../configs/train/gpt_bert_baseline_causal_focus_babylm2026_strict_small.yaml),
[mixed](../../configs/train/gpt_bert_baseline_mixed_babylm2026_strict_small.yaml),
and [masked-focused](../../configs/train/gpt_bert_baseline_masked_focus_babylm2026_strict_small.yaml)
configs.

### Muon, AdamMuon, sequence curriculum, and tail averaging

After the Muon PE runs, we tried an AdamMuon GPT-BERT recipe with a primary
learning rate of `0.02`, auxiliary AdamW learning rate of `0.006`, and an
adaptive second-moment setting of `0.95`. This recipe bundled two additional
ideas:

- a `128 -> 256 -> 512` sequence-length curriculum, using the lengths for the
  first 60%, next 20%, and final 20% of training while preserving 16,384 input
  tokens per optimizer update; and
- an average of weights sampled every ten steps over the final 20% of
  training, saved alongside the ordinary final checkpoint.

The standard-data and linguistic-repair campaigns evaluated the tail-averaged
artifact. The complete settings are in the
[AdamMuon curriculum config](../../configs/train/gpt_bert_baseline_mixed_babylm2026_strict_small_adamuon_lr0p02_aux0p006_tailavg_seed42.yaml)
and are summarized in the [project README](../../README.md#linguistic-repair-mixes-nested-1-and-15).

### Controlled Sid-style semantics pilot

We then isolated two differences between the local AdamMuon recipe and a
Sid-style training implementation. All other major settings—including model,
optimizer, token budget, sequence curriculum, seed handling, and final-20%
tail averaging—were held fixed.

| Variant | Stream packing | Objective batching |
| --- | --- | --- |
| `local_reference` | Continuous token stream | One objective for the whole optimizer update |
| `objective_only` | Continuous token stream | Masked-first 1:1 objective microbatches, losses averaged before one update |
| `packing_only` | CLS/SEP around each training sequence | One objective for the whole update |
| `sid_style` | CLS/SEP around each training sequence | Sid-style objective microbatches |

Each arm used 200 shard blocks for ten passes, or 2,000 optimizer updates and
32.768M model-input tokens, and was run at pretraining seeds 42 and 43. This
was a batch-local reproduction of the relevant semantics; Sid's independent
global sequence-pool shuffling was not reproduced. The complete design is in
the [semantics pilot report](../gpt_bert_adamuon_semantics_pilot.md).

## Main results

### Architecture and scale

GPT-2 + Muon remained the more useful causal recipe at the 10M scale. The 10M
LLaMA run was retained mainly as an integration and efficiency check because
it was less useful than the corresponding GPT-2 recipe. At 100M, the result
reversed operationally: the 12-layer, 896-wide LLaMA recipe produced the best
full zero-shot aggregate among the completed local LLaMA runs and was much
stronger than the local GPT-2 100M baseline. LLaMA + Liger therefore became
the main 100M path, especially for memory and speed.

This is recipe-selection evidence rather than a controlled scaling law. The
checked-in record does not establish that LLaMA beats every comparably tuned
GPT-2 model at 100M; the runbook explicitly preserves that uncertainty.

### GPT-BERT objectives and optimizer stack

All three objective balances were represented and exercised as research
paths, but the repository does not contain a matched multi-seed result table
that isolates the causal:MNTP ratio. The defensible result is therefore that
the 1:1 schedule became the most useful experimental scaffold—not that 1:1
was proven intrinsically superior to 15:1 or 1:15.

Likewise, Muon was promoted across GPT-2, LLaMA, and GPT-BERT, and AdamMuon
with the length curriculum and tail average became a serious GPT-BERT
follow-up. However, those AdamMuon changes were bundled in the main campaigns.
There is no checked-in factorial comparison that separately identifies the
effect of AdamMuon, shorter early sequences, or weight averaging. Their status
is a successful training recipe, not three independently demonstrated gains.

### Packing and objective batching

The controlled semantics pilot gives a clearer answer:

| Variant | Six-task zero-shot mean | Interpretation |
| --- | ---: | --- |
| `local_reference` | 46.63 | Reference |
| `objective_only` | **46.88** | Small gain, but strongly seed-sensitive |
| `packing_only` | 46.19 | Wrapped packing hurt |
| `sid_style` | 46.22 | No wholesale gain over the local recipe |

Across the factorial comparison, objective microbatching had a small `+0.14`
point main effect, CLS/SEP-wrapped packing had a larger `-0.55` point main
effect, and their interaction was `-0.21` points. The full Sid-style endpoint
trailed the local endpoint by 0.41 points on the zero-shot mean. On SuperGLUE,
the local two-seed mean was 64.10 versus 63.76 for Sid style. Combining the six
zero-shot categories with SuperGLUE gave 49.13 for local and 48.72 for Sid
style, a roughly 0.40-point local advantage.

The seed ordering reversed on SuperGLUE: Sid style led at seed 42, while local
led by more at seed 43. The result therefore supports neither a reliable
Sid-style improvement nor a strong claim for objective microbatching alone.
It does provide fairly consistent evidence that adding CLS/SEP around every
curriculum-length sequence was harmful at this pilot scale.

## Interpretation

The model choice interacted with data scale and engineering constraints.
GPT-2 was a strong, simple 10M-word baseline; the larger LLaMA recipe became
more compelling at 100M, where Liger made the chosen shape practical. This is
more useful as guidance for allocating a fixed compute and data budget than as
a universal architecture ranking.

The optimizer work also illustrates an evidence distinction that matters
throughout this project. A recipe can train reliably and become the best
platform for subsequent experiments without proving which component caused
the improvement. Muon, AdamMuon, the sequence curriculum, and tail averaging
should be described as tested recipe components until matched ablations
separate them.

Finally, small data-pipeline details can matter as much as nominal optimizer
choices. In the cleanest comparison, changing how documents were wrapped was
more consequential than changing whether the two objectives shared an
optimizer update. Reproducing an external recipe therefore requires treating
packing, boundary tokens, objective granularity, and sampling order as part of
the experimental intervention, not as invisible implementation details.

## Evidence

- The [project README](../../README.md#train-2026-strict-small-gpt-2--muon)
  records the active GPT-2, LLaMA, and GPT-BERT paths and explains why LLaMA +
  Liger was selected for the 100M track.
- The [runbook](../runbook.md#gpt-2--muon-10m-runs) records the earlier sweeps,
  the relative 10M GPT-2/LLaMA assessment, and the 100M LLaMA recipe-selection
  result.
- The active [GPT-2](../../configs/train/gpt2_8l512_bpe16384_babylm2026_strict_small_muon.yaml)
  and [LLaMA](../../configs/train/llama_12l896_bpe16384_babylm2026_strict_muon_liger.yaml)
  configs specify the promoted causal recipes.
- The [causal-focused](../../configs/train/gpt_bert_baseline_causal_focus_babylm2026_strict_small.yaml),
  [mixed](../../configs/train/gpt_bert_baseline_mixed_babylm2026_strict_small.yaml),
  and [masked-focused](../../configs/train/gpt_bert_baseline_masked_focus_babylm2026_strict_small.yaml)
  configs define the GPT-BERT objective-ratio exploration; the
  [Muon mixed config](../../configs/train/gpt_bert_baseline_mixed_babylm2026_strict_small_muon.yaml)
  defines the shared synthetic-data platform.
- The [AdamMuon config](../../configs/train/gpt_bert_baseline_mixed_babylm2026_strict_small_adamuon_lr0p02_aux0p006_tailavg_seed42.yaml)
  records the optimizer, curriculum, fixed-token-per-update policy, and tail
  average.
- The [controlled semantics report](../gpt_bert_adamuon_semantics_pilot.md#two-seed-zero-shot-results)
  contains the two-seed zero-shot, SuperGLUE, factorial-effect, and combined
  endpoint results.
