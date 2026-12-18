# Language and learned world-state pipeline

This directory owns the standalone language run configuration and human-facing
data contracts. Python implementation lives in `src/initium/data/language/`.
It is intentionally separate from the existing `workspace-capability` dataset:
that remains the controlled episodic benchmark and does not become a broad text
corpus when trained for more steps.

## Included pipeline

1. `tools/build_language_corpus.py` builds a documented text corpus from a
   user-supplied manifest. It normalizes text, redacts common email/phone
   patterns, filters short/noisy rows, exact-deduplicates documents, assigns a
   deterministic 98/1/1 document split, trains a byte-level BPE tokenizer on
   train text only, writes flat little-endian uint16 token streams plus
   compressed document-provenance indexes, and records licenses and token
   counts. It never downloads data. Supply only material whose license permits
   this use; inspect the emitted report and held-out splits.
2. `state_records.py` builds a symbolic transition curriculum with exact before
   and after states, actions, independently rendered same-state text views, and
   logic labels. This teaches consistency within that simulator; it is not
   physical grounding. Real image/audio/action observations need a separately
   licensed adapter and synchronized state annotations.
3. `dialogue.py` reads multi-turn JSONL conversations and masks loss to assistant
   turns while retaining the complete preceding conversation in model input.
   Format and state policy match `lang_chat`'s transcript-carry behavior; adapt
   the runtime before changing that policy.
4. `objectives.py` and `heads.py` provide causal token loss, VICReg-style paired
   view loss, action-conditioned future-state loss, and supervised logic loss.
   `pipeline.py` provides weighted objective interleaving and document packing.
5. `memory.py` provides source/confidence/time-aware facts and requires explicit
   approval before durable user memory writes. Treat it as the inspectable
   product policy around latent workspace state, not as a trained capability.
6. `checkpoint.py` saves model, optimizer, scheduler, RNG, data position, config
   fingerprint, and tokenizer fingerprint for exact-run resume checks;
   `profiling.py` captures tokens/sec, peak CUDA memory, and inference latency.
   `evaluation.py` separates language, meaning, world model, memory,
   conversation, generalization, and data integrity suites, and records the six
   scale-readiness gates from the plan.
7. `collators.py` builds padded objective batches while keeping state-pair IDs
   explicit and assistant-only dialogue labels masked correctly. `model.py`
   assembles the requested split-graph Mamba1 model, parallel dense
   workspace, modulation path, tied input/output token embeddings, and JEPA/logic heads.
   `trainer.py` and `train.py` connect all objectives to one optimizer loop.
   The runner applies composed neuromodulator arms, a validation-based
   retention signal, gradient and loss outlier gates, consolidation, held-out
   objective evaluations, and the configured checkpoint cadence.

## Build the corpus

Create a JSONL manifest (paths are relative to the manifest). Each source file
must contain one complete document per line; plain UTF-8 and `.gz` UTF-8 files
are supported. Do not split a book into arbitrary short lines, because a line
is treated as a document for deduplication and train/validation/test assignment.

```json
{"path":"sources/books.txt","license":"CC-BY-4.0","source":"books-v1"}
```

Install the project and optional tokenizer dependency, then build the corpus.
For a large corpus, build on Colab's local `/content` disk, not in the mounted
Drive folder. Keep compressed sources and the manifest in Drive, copy them to
`/content`, and point the manifest at those local files:

```bash
pip install -e '.[text]'
python tools/build_language_corpus.py /content/language-input/sources.jsonl /content/language-build --vocab-size 32000 --token-format uint16
python tools/build_language_world_data.py /content/language-build/world --count 10000 --seed 0
```

Input text files are treated as one document per line; `.gz` text sources are
accepted too. This keeps deterministic document-level splits and deduplication
meaningful. The default `--token-format uint16` writes about 2 bytes per token
to `tokens/{train,validation,test}.u16`; the compressed document index preserves
each row's source, license, and token offsets. Inspect
`build/corpus_manifest.json`. The flat uint16 representation uses about 6 GB
for 3 billion tokens, before the tokenizer, compressed provenance index, world
data, and checkpoints. The builder also needs temporary uncompressed text on
local disk while it deduplicates documents and trains the tokenizer. Check
`/content` free space before building. After inspecting the manifest, copy the
build to Drive for persistence; before training in a new runtime, copy the
corpus back to `/content`. Colab runtimes are temporary and mounted-Drive
small-file I/O is slower than local-disk I/O.

To reuse a compatible external fast tokenizer, provide its `tokenizer.json`:
`--tokenizer-json /path/to/tokenizer.json`. It must contain the required
language markers (`<pad>`, `<unk>`, `<eos>`, role markers, and state markers),
have no more than 65,536 IDs for uint16, and be the exact tokenizer later
passed to training. The runner uses the tokenizer's actual pad ID when masking
sequences; it does not assume padding is token ID zero.

For a streaming Hugging Face dataset, `tools/build_streaming_hf_corpus.py`
downloads no full text copy: it streams, tokenizes in batches, and writes
trainer-compatible packed files, provenance indexes, tokenizer JSON, and a
manifest. Example: `pip install datasets transformers tqdm`, then
`python tools/build_streaming_hf_corpus.py --dataset Zyphra/dclm-dedup
--tokenizer EleutherAI/gpt-neox-20b --output /content/dclm_3b
--target-tokens 3000000000`. It assigns document IDs to 98/1/1 train,
validation, and test splits and counts one `<eos>` per document in the exact
token budget.

For dialogue, `tools/build_oasst_dialogue.py` converts the OpenAssistant
message-tree dataset into the runner's conversation JSONL format. It keeps
English messages not explicitly marked deleted, rejected, or synthetic, and
accepts messages with no tree state or `ready_for_export`. It preserves the
dataset's train/validation split and emits one root-to-assistant-leaf branch
per conversation. Missing review/tree metadata is currently accepted.
Branches with a shared prefix become separate rows, so highly branching trees
can repeat and overweight that prefix. The dataset is listed as Apache-2.0;
keep its source and license attribution in the output metadata.

Supply licensed dialogue JSONL shards, one
conversation per line, with `conversation_id`, `split` (`train`, `validation`,
or `test`), and `turns` containing `{ "role": ..., "content": ... }` objects.
Keep held-out conversations separate by `split`.

```bash
python -m initium.data.language.train --config data/language/run_config.json --corpus-manifest data/language/build/corpus_manifest.json --world-data-dir data/language/build/world --dialogue-jsonl data/language/dialogue.jsonl --output-dir data/language/runs/langall-M-N1-N2-N3-N5-N4
```

On Colab, replace the data paths with `/content/language-build/...`, set
`--tokenizer-path /content/language-build/tokenizer/tokenizer.json`, and write
the output directory under mounted Drive. First do a short GPU fit/throughput
check, for example `--batch-size 2 --max-sequence-tokens 1024
--split-graph-activation-checkpointing --total-steps 500
--checkpoint-every 100 --evaluate-every 100`. A 15 GB T4 may not fit the
default FP32 batch of 16 at 2048 tokens. Measure peak VRAM and tokens/sec on
your runtime before settling on a batch size and estimating the full run.
Checkpoint to Drive and leave enough free space for a checkpoint and its
temporary save copy.

The supplied config enables all five objectives, so all five streams are
required. The run writes `latest.pt`, `resolved_config.json`, and per-objective
validation losses to `evaluations.jsonl`. Resume with `--resume` followed by the
`latest.pt` path. Checkpoints fingerprint the tokenizer and every source file,
and preserve model/optimizer state, neuromodulator state, RNG state, objective
samplers, consolidation anchors, and data cursors.

The runner writes periodic throughput and runtime diagnostics to stdout and
`diagnostics.jsonl`: optimizer steps/sec, text token positions/sec, gradient
norm/clipping and gate events, current/peak CUDA memory, neuromodulator EMAs,
group multipliers and learning rates, parallel-workspace write/readback metrics,
per-parameter-group gradient norms, and per-target modulation RMS/saturation,
effective `dt`/A/B/C/D scales, output magnitude, and SSM state norms. At fixed
evaluation intervals it also
compares held-out text loss with full workspace readback, workspace bypass, and
shuffled readback. At reported evaluations, modulation diagnostics compare full
modulation with each active target removed individually and all targets removed
together, on the same validation windows. The final report also separates
full-workspace and bypass NLL for tokens repeated earlier in the window, tokens
not seen earlier, and short/long position buckets; it is saved to
`context_use_metrics.json`. A positive `modulation_<target>_bypass_loss_delta`
means removing that target increased loss. These ablations are observational
diagnostics and do not change the optimizer or neuromodulator updates. Disable
the extra forward passes with `--no-modulation-pathway-diagnostics`.

Core-style overrides include `--split-graph-num-blocks`,
`--split-graph-mamba-d-state`, `--workspace-num-slots`,
`--workspace-key-dim`, `--workspace-scan-chunk`, `--mod-targets`,
`--mod-blocks`, `--mod-rank`, `--mod-lambda`, `--neuromod-combine`,
`--neuromod-range`, `--neuromod-every`, `--neuromod-slew`,
`--neuromod-groups`, `--batch-size`, `--hidden-size`, `--lr`, `--lr-min`,
`--warmup-steps`, `--total-steps`, and `--checkpoint-every`. Text gradients can
be accumulated across independently backpropagated microbatches with
`--accum-steps`; `--adam-beta1` and `--adam-beta2` control AdamW's moments.
The language config defaults to beta2 0.95 and sparse workspace writes to the
two strongest slots (`--workspace-write-topk 0` restores dense soft writes).
The same `--workspace-write-topk` setting also sparsifies slot selection in
the `parallel_affine` MoE broadcast writer; a value of 2 lets each routed
specialist write to its two highest-scoring slots.
Run
`initium-train-language --help` for the full list. Overrides are validated and
stored in `resolved_config.json`. Training-affecting changes produce a different
checkpoint fingerprint; the output cadence flags described below are safe to
change while resuming. Split-graph Mamba1, FP32, and token-ID input are fixed
requirements for this model assembly; block count and Mamba state sizes are
configurable.

The modulation head supports the Mamba-1 `dt`, scalar `a` (A-timescale), `B`,
`C`, and `D` pathways. Keep the existing `dt` target and add input-integration
and readout modulation with `--modulate-b --modulate-c`; alternatively set the
full target list explicitly with `--mod-targets dt B C`. The `a` and `D`
pathways can be enabled with `--modulate-a` and `--modulate-d`. Each target has
an independent `--mod-alpha-*` bound. B/C/D are bounded multiplicative changes
to their base parameters; A modulation is a positive scalar timescale paired
with inverse B scaling. These options change model parameters and require a
new run (or an explicitly compatible warm start), not an ordinary resume.

When resuming, reporting and save cadence can be adjusted without changing the
training fingerprint: use `--log-every`, `--checkpoint-every`,
`--evaluation-log-every`, `--no-evaluation-logging`, or
`--no-diagnostics-jsonl`. `--evaluation-log-every` only controls printed/saved
evaluation reports and their observational ablations. Evaluations still run at `--evaluate-every`, whose text
loss feeds retention control and therefore remains checkpoint-critical when
retention control is enabled. Checkpoint writes are now independent of the
fixed `--consolidation-anchor-every` training cadence.

## Architecture candidate

An experimental MoE specialist-broadcast workspace is available for the
parallel Mamba language path. Configure a block list such as
`--workspace-moe-broadcast-blocks 3 4 5 6`, use
`--no-workspace-parallel-dense` to isolate it from the dense residual
workspace, and set `--workspace-num-slots` for its shared slot capacity. The
same learned broadcast module is shared across configured MoE layers, while
each layer has its own causal slot state so later layers cannot read future
tokens from an earlier layer's sequence-wide final state. A layer's selected
experts write to/read from the shared mechanism; the broadcast-enriched result
feeds the next Mamba layer and its experts. This is an experimental GWT-style
specialist path, not evidence of cognitive equivalence.
The MoE workspace recurrence is token-sequential and may dominate runtime at
long context. On CUDA, `--workspace-moe-compile-recurrence` compiles and
prewarms the continuous-gate recurrence before optimizer step 1; startup may
take several minutes, after which the eager Python transition loop is avoided.
Per-token workspace diagnostics are disabled during training by default and
collected during evaluation. Enable `--workspace-moe-training-diagnostics` to
restore per-step read/write metrics at additional runtime cost.

For sequence-parallel slot updates, use
`--workspace-moe-update-mode parallel_affine` and omit
`--workspace-moe-compile-recurrence`. This mode derives competitive slot
weights and write gates from each selected specialist output, then applies the
causal slot trajectory with the existing chunked affine scan. It keeps
specialist selection, shared slot access, and broadcast into later layers, but
changes the write rule: a token's write proposal no longer depends on the
previous slot contents. It can use more activation memory than the recurrent
mode because prefix states are available at every token. Treat it as a
separate architecture experiment and compare loss, workspace bypass/shuffle
deltas, routing health, and peak VRAM against the recurrent baseline.

To test whether the workspace acts as a global channel between otherwise
independent Mamba sequence chunks, set `--carry-chunks N` (default 1 keeps the
ordinary full-sequence call). For example, with 1,024-token sequences,
`--carry-chunks 4` runs four 256-token chunks and carries only the workspace
state between them; the Mamba sequence state is restarted for each chunk.
This makes cross-chunk information depend on workspace access and is an
architecture experiment, not a speed-only optimization. Chunking can change
throughput and activation memory. The requested count is a maximum: shorter
objective batches use the largest number of chunks that keeps each chunk at
least 64 tokens, and batches under 128 tokens run as one chunk.
Readback and retrieval auxiliary losses are computed per chunk and averaged;
workspace diagnostics are averaged over chunks. Use the same model/data/run
settings for a `--carry-chunks 1` control, and start in a fresh output folder
because the setting is recorded in the resolved config and checkpoint
fingerprint.

Optional `--mod-interlayer-refresh` recalculates the modulation decision from
each layer's post-broadcast hidden state for the next configured layer. For a
clean comparison, use `--mod-blocks 4 5 6 7` with MoE broadcast on block 3 or
earlier. This mode increases compute and changes checkpoint compatibility.
The MoE broadcast path can be tested without modulation using `--no-modulation`.
MoE load-balance loss is included in the shared training objective, and the
usual workspace bypass/shuffle evaluation measures whether broadcast affects
held-out text loss. Step diagnostics include per-block MoE routing health and
workspace slot/read metrics. Start with a matched run using
`--no-workspace-parallel-dense --workspace-moe-broadcast-blocks 3 4 5 6
--no-modulation`; then compare a fresh run with
`--modulation --mod-interlayer-refresh --mod-blocks 4 5 6 7`.

`run_config.json` records the requested combination: split-graph Mamba1 with
four blocks, no DNC memory, token-ID input, 128-slot parallel dense workspace
on block 1 (64-dimensional keys, scan chunks of 32), modulation, and the four
neuromodulation arms with retention control, outlier gating, and consolidation
lambda 0.1. It also records seed 0, FP32, 130,000 steps, and 5,000-step
checkpoints. The code exposes `core_training_args()` for those architecture
flags; the blank `dataset-type` and `workspace-task-track` in the supplied
snippet are placeholders, not usable CLI values.

The standalone `initium.data.language.train` entrypoint trains this pipeline;
the existing `core_training` loop remains for episodic `BaseDataset` runs.
Retention control uses a rise in held-out text loss between evaluations as its
retention signal because broad corpus training has no episodic lesson
curriculum. The runner reports separate held-out losses for text, same-state
alignment, transitions, logic, and dialogue. A matched-control comparison and
the broader task suites remain required for the scale gate. Do not use
`lang_all` as a substitute: it remains the closed synthetic task curriculum.
A tokenizer change requires new embeddings/output projection; do not resume an
old checkpoint as if its vocabulary were compatible.

## Matched control and scale gates

Train the workspace candidate and a simpler control against the identical
tokenizer, documents, split, token budget, optimizer budget, and held-out suites.
The control should disable the dense workspace and JEPA heads while retaining
the same shared Mamba backbone and text objective. Track throughput, peak
activation and optimizer memory, checkpoint size/resume, and inference latency.
Scale only when all fields in `ScaleGateReport` pass and JEPA gains hold on
held-out paraphrases, unseen entities/combinations, and action outcomes.

Keep train/validation/test ids disjoint; reserve test data for final reporting.
Add contamination scans for every external evaluation set and preserve source
license records. JEPA alignment is only one metric, never the model score.

## Training comparisons and checkpoints

Text validation uses a seeded panel controlled by `fixed_evaluation_batches`
(default 128). Every evaluation reuses the same windows and aggregates summed
token loss over valid next-token targets, so `text_loss` can be compared across
steps. Workspace full, bypass, and shuffle scores use this same panel. Other
objective validation streams remain separate. The more expensive workspace
and modulation diagnostics run every `workspace_diagnostic_every` steps
(default 5,000). The panel seed is recorded in `resolved_config.json`.

The runner writes `latest.pt` as the resumable training checkpoint,
`best.pt` as the raw-weight snapshot with the lowest fixed-panel text loss, and
`best_ema.pt` as the lowest-loss EMA-weight snapshot. Best snapshots are
inference-only; use `latest.pt` to resume optimizer and data-stream state. The
snapshot loader is `load_model_snapshot()` in `checkpoint.py`. A candidate must
improve by `best_min_improvement` (default 0.005) before the snapshot is
replaced. Raw and EMA scores are both written to `evaluations.jsonl`.

`text_tokens_seen` counts input token positions presented to the text objective,
including repeated sampled windows. `train_corpus_passes` is this count divided
by the manifest's train-token count; it is a corpus-equivalent exposure measure,
not a unique-token count. Both are checkpointed and restored on resume.

The default schedule is warmup, stable learning rate, then a linear decay to
`minimum_learning_rate`. `lr_decay_steps` sets the tail length. By default the
tail begins `lr_decay_steps` before the configured run end; set the absolute
`lr_decay_start_step` to branch a decay from a shared checkpoint independently
of the cosine schedule's original horizon. `--lr-schedule cosine` retains the
previous schedule. The default global clipping limit is 3.0; an optional
`adaptive_grad_clip_factor` clips at that multiple of the running gradient-norm
EMA. Logs include the active clip threshold and applied scale.

Use `--profile-steps 50 --profile-warmup-steps 5` to write a CPU/CUDA Chrome
trace under `OUTPUT_DIR/profiles`. Profiling is off by default. To compare
workspace and null runs from one shared checkpoint, pass the same checkpoint to
`--resume`, use separate output directories, and keep the data, token budget,
and schedule identical. The null arm can add `--workspace-null`; the checkpoint
continues to preserve the shared optimizer and stream state for both branches.

## Conversational reliability and data caveats

The current language experiments show that this architecture can produce
locally coherent, ordered language. The weak point in the small-model chat
examples has looked more like dialogue data, target construction, and
inference-time conditioning than a reason to redesign the architecture. Treat
that as a working diagnosis from these runs, not a general claim that the
architecture or its workspace is validated for every language task. Future
experiments should prioritize data integrity and controlled evaluations before
adding architectural mechanisms.

Keep these observations and checks with future dialogue experiments:

* The `intermediate-99k` run reported about 744 million text-token positions
  seen and 0.253 corpus passes. This is exposure including repeated positions,
  not 744 million unique tokens, and it excludes tokens processed by the
  dialogue objective. For a roughly 100M-parameter model, this is still a
  relatively small text-training budget. The often-cited roughly 20
  tokens-per-parameter compute-optimal result comes from Transformer scaling
  experiments; use it only as a rough reference for this custom architecture,
  not a target or guarantee ([Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)).
* The OASST converter expands each user-rooted tree into one row per
  assistant-leaf branch. Shared prefixes repeat across branches, and the
  converter does not enforce alternating roles. Audit role sequences, source
  quality, duplicate-prefix frequency, and review metadata on the actual JSONL
  before training.
* The dialogue encoder keeps the full history as input but supervises assistant
  turns only. The dialogue collator currently truncates from the right by
  taking the first `max_sequence_tokens`; on long rows this can remove or cut
  off the final assistant target. Measure the fraction of assistant target
  tokens retained. Prefer constructing training windows that preserve a
  complete assistant target and the relevant preceding context.
* Sampling probability and loss weight are separate controls. In the
  `intermediate-99k` run, dialogue was sampled with weight 0.44 while the
  dialogue loss weight was 0.25; the logs show a dialogue loss near 3.11 scaled
  to a total loss near 0.78. Report both settings and compare any loss-weight
  change from a shared checkpoint, while measuring text retention as well as
  held-out dialogue quality.
* Treat adding a new data source or objective as a controlled data injection.
  Record its source, filtering/version, sampling fraction, loss multiplier,
  injection step/checkpoint, and token counts. Compare against a run from the
  same checkpoint without that injection; check both the target behavior and
  regressions on the existing fixed-panel tasks.
* The OASST builder emits user/assistant turns but no system turns. The current
  chat CLI's long default system prompt is therefore a training/inference
  mismatch. An empty system prompt improved the observed `intermediate-99k`
  samples, but did not make their answers reliable. Use an empty prompt as the
  checkpoint's baseline; train on system messages in the same format before
  relying on system-prompt behavior.
* Keep tokenizer and checkpoint paired exactly. Before attributing malformed
  words or code to model quality, verify the tokenizer fingerprint and
  encode/decode round trips. A legacy warning about an unexpected cached scan
  mask, with no missing model keys, is not by itself evidence of a bad load.
* Test prompt injection separately from training-data injection. Include cases
  where quoted text, retrieved documents, or user-provided code contain
  instruction-like strings that conflict with the conversation request. Keep
  untrusted content distinguishable from the actual instruction, and measure
  whether the response follows the intended task or the embedded instruction.
  Do not assume ordinary dialogue next-token training teaches this distinction.
* Evaluate dialogue on a fixed held-out panel, not only sampled chats or
  dialogue perplexity. Include direct answers, multi-turn fact recall, topic
  continuity, code correctness, and conflicting/injected instructions. For
  context use, compare the same follow-up with correct, removed, and swapped
  histories. This distinguishes learning to imitate dialogue style from using
  the preceding turns.

For this model scale, define the reliability target narrowly (for example,
short conversational replies and recall of facts in the active context). Broad,
dependable open-domain assistance is not established by these experiments.
Keep architecture comparisons matched, and avoid spending additional compute
on architecture changes when the unresolved variable is dialogue data or its
training/inference format.
