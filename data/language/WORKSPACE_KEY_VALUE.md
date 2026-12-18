# Global workspace key/value experiment

This experiment tests a cue-driven selection and broadcast cycle. The model sees
several distinct key/value bindings, unrelated filler, and then a query key. The
parallel workspace reads its persistent slots **before** the query token is
written. The resulting readback is broadcast to downstream Mamba blocks; the
language head must predict the bound value. A contrastive readback loss also
requires that the pre-write workspace representation identify the correct value
among the example's candidates.

The cue influences slot selection through the workspace's normal query-to-slot
attention. It is not concatenated into the contrastive scoring head, and the
contrastive target is selected from explicit key/value metadata that is never
passed into the model. This keeps the retrieval score dependent on the shared
workspace readout.

## Build data

The builder needs the same tokenizer used by the language model. It writes
compressed `train.jsonl.gz`, `validation.jsonl.gz`, `test.jsonl.gz`, and a
manifest:

```bash
python tools/build_workspace_key_value.py \
  --tokenizer /content/dclm_3b/tokenizer/tokenizer.json \
  --output-dir /content/workspace-kv \
  --train-examples 20000 --validation-examples 2000 --test-examples 2000 \
  --pairs 16 --min-delay 256 --max-delay 1024 \
  --max-sequence-tokens 2048 --seed 42
```

The generated sequences use verified single-token lexical IDs for keys, values,
and filler, with the tokenizer's existing language markers for pair boundaries
and the query/answer turn. Candidate count is fixed per generated dataset so
retrieval accuracy and its random baseline (`1 / pairs`) are straightforward to
interpret.

## Train

Add this task to the existing interleaved run with:

```bash
--workspace-kv-data-dir /content/workspace-kv \
--workspace-kv-loss-weight 1.0 \
--workspace-kv-sampling-weight 0.05 \
--workspace-kv-retrieval-weight 0.1
```

Providing the data directory enables `workspace_read_before_write` by default;
`--workspace-read-before-write` makes the behavior explicit, and the trainer
rejects an enabled key/value objective if it is disabled. Change the task loss
weight, sampling weight, and readback retrieval weight independently.

## Read the diagnostics

At evaluation, the trainer reports direct workspace retrieval loss/accuracy and
answer-token accuracy under the intact workspace, workspace bypass, and
shuffled readback. The bypass and shuffle conditions use the same held-out
examples as the intact condition. Retrieval loss should be near `ln(pairs)` and
accuracy near `1 / pairs` when the readback is removed; intact retrieval should
beat both baselines. Answer accuracy measures whether downstream computation
can use what the workspace broadcasts.

This operationalizes selection, persistent shared state, and downstream global
access. It does not claim to model consciousness or establish a full biological
Global Neuronal Workspace: there are no independently trained cognitive
specialists, no neural ignition measurement, and no claim that these task
markers correspond to brain representations. The experiment asks the narrower,
testable question of whether a capacity-limited shared workspace selects a
relevant binding and makes it useful to downstream language computation.
