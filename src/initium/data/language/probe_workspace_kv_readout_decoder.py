"""Train a frozen-feature decoder directly on readouts, without query state.

The readout decoder learns from workspace readouts and target value-token IDs
on the KV training split. A matched contextual-state decoder is trained as a
positive control. Both are evaluated on held-out examples with full, zeroed,
and example-permuted readouts; the language model and workspace remain frozen.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from initium.data.language.batch_stream import JsonlBatchStream
from initium.data.language.probe_workspace_kv_decoder import (
    _checkpoint_model,
    _features,
)
from initium.data.language.probe_workspace_kv_token_decoder import (
    ContextToTokenDecoder,
    _aggregate,
    _class_indices,
    _metrics,
)


def _readout_condition_metrics(decoder, feature_batches, class_token_ids, condition):
    parts = []
    for features in feature_batches:
        readout = features["readout"]
        if condition == "zero_readout":
            readout = torch.zeros_like(readout)
        elif condition == "permuted_readout":
            if readout.shape[0] < 2:
                raise ValueError("permuted-readout evaluation requires batch size >= 2")
            readout = readout.roll(1, dims=0)
        logits = decoder(readout)
        labels = _class_indices(features["answer_token_ids"], class_token_ids)
        parts.append(_metrics(logits, labels))
    return _aggregate(parts)


def _contextual_control_metrics(decoder, feature_batches, class_token_ids):
    parts = []
    for features in feature_batches:
        hidden = features["candidates"]["contextual_hidden"]
        labels = _class_indices(features["candidate_ids"], class_token_ids)
        logits = decoder(hidden.reshape(-1, hidden.shape[-1]))
        parts.append(_metrics(logits, labels.reshape(-1)))
    return _aggregate(parts)


def _retrieval_reference(feature_batches, class_token_ids, condition):
    parts = []
    for features in feature_batches:
        if condition == "full":
            logits = features["retrieval_logits"]
        else:
            readout = features["readout"]
            if condition == "zero_readout":
                readout = torch.zeros_like(readout)
            elif condition == "permuted_readout":
                readout = readout.roll(1, dims=0)
            logits = (
                F.normalize(readout, dim=-1).unsqueeze(1)
                * F.normalize(features["candidates"]["contextual_hidden"], dim=-1)
            ).sum(-1) / features["retrieval_temperature"]
        labels = features["target"]
        parts.append(_metrics(logits, labels))
    return _aggregate(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--workspace-kv-data-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="JSON report path; a sibling .pt file stores decoder weights",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--train-steps", type=int, default=2000)
    parser.add_argument("--eval-examples", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.batch_size, args.train_steps, args.eval_examples) < 1:
        raise SystemExit("batch size, train steps, and eval examples must be positive")
    if args.batch_size < 2:
        raise SystemExit("batch size must be at least 2 for readout permutation")
    if args.eval_examples % args.batch_size:
        raise SystemExit("eval examples must be a multiple of batch size")
    if args.learning_rate <= 0:
        raise SystemExit("learning rate must be positive")
    train_path = args.workspace_kv_data_dir / "train.jsonl.gz"
    test_path = args.workspace_kv_data_dir / "test.jsonl.gz"
    if not train_path.is_file() or not test_path.is_file():
        raise SystemExit(
            "workspace KV data directory must contain train.jsonl.gz and test.jsonl.gz"
        )

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    model, config, tokenizer, checkpoint_step = _checkpoint_model(
        args.checkpoint, args.tokenizer_path, device
    )
    from initium.data.language.collators import LanguageCollator

    collator = LanguageCollator(tokenizer, max_length=config.max_sequence_tokens)
    train_stream = JsonlBatchStream(
        [train_path], batch_size=args.batch_size, seed=args.seed, split="train"
    )
    first_features = _features(model, collator, train_stream.next_batch(), device)
    class_token_ids = torch.unique(first_features["candidate_ids"].reshape(-1)).sort().values
    candidate_count = first_features["candidate_count"]
    if class_token_ids.numel() != candidate_count:
        raise SystemExit(
            "expected the training batch to contain the complete fixed value-token set; "
            f"found {class_token_ids.numel()} unique tokens for {candidate_count} candidates"
        )
    class_token_ids = class_token_ids.to(device)

    readout_decoder = ContextToTokenDecoder(config.hidden_size, candidate_count).to(device)
    context_decoder = ContextToTokenDecoder(config.hidden_size, candidate_count).to(device)
    optimizer = torch.optim.AdamW(
        list(readout_decoder.parameters()) + list(context_decoder.parameters()),
        lr=args.learning_rate,
    )
    readout_decoder.train()
    context_decoder.train()
    for step in range(1, args.train_steps + 1):
        features = (
            first_features
            if step == 1
            else _features(model, collator, train_stream.next_batch(), device)
        )
        answer_labels = _class_indices(features["answer_token_ids"], class_token_ids)
        readout_loss = F.cross_entropy(readout_decoder(features["readout"]).float(), answer_labels)
        candidate_labels = _class_indices(features["candidate_ids"], class_token_ids)
        contextual = features["candidates"]["contextual_hidden"]
        context_logits = context_decoder(contextual.reshape(-1, config.hidden_size))
        context_loss = F.cross_entropy(context_logits.float(), candidate_labels.reshape(-1))
        loss = (readout_loss + context_loss) / 2.0
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.train_steps:
            print(
                f"decoder_step={step} readout_nll={float(readout_loss.detach()):.5f} "
                f"contextual_value_nll={float(context_loss.detach()):.5f}",
                flush=True,
            )

    test_stream = JsonlBatchStream(
        [test_path], batch_size=args.batch_size, seed=args.seed + 1, split="test"
    )
    feature_batches = []
    remaining = args.eval_examples
    with torch.no_grad():
        while remaining > 0:
            rows = test_stream.next_batch()[:remaining]
            feature_batches.append(_features(model, collator, rows, device))
            remaining -= len(rows)

    readout_decoder.eval()
    context_decoder.eval()
    with torch.no_grad():
        readout_evaluation = {
            condition: _readout_condition_metrics(
                readout_decoder, feature_batches, class_token_ids, condition
            )
            for condition in ("full", "zero_readout", "permuted_readout")
        }
        contextual_control = _contextual_control_metrics(
            context_decoder, feature_batches, class_token_ids
        )
        retrieval = {
            condition: _retrieval_reference(feature_batches, class_token_ids, condition)
            for condition in ("full", "zero_readout", "permuted_readout")
        }

    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": checkpoint_step,
        "workspace_kv_data_dir": str(args.workspace_kv_data_dir),
        "decoder_train_steps": args.train_steps,
        "decoder_batch_size": args.batch_size,
        "decoder_learning_rate": args.learning_rate,
        "eval_examples": args.eval_examples,
        "value_token_ids": class_token_ids.cpu().tolist(),
        "chance_accuracy": 1.0 / candidate_count,
        "retrieval_reference": retrieval,
        "readout_trained_decoder": readout_evaluation,
        "contextual_state_positive_control": contextual_control,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    torch.save(
        {
            "readout_decoder": readout_decoder.state_dict(),
            "contextual_decoder": context_decoder.state_dict(),
            "value_token_ids": class_token_ids.cpu(),
        },
        args.output.with_suffix(".pt"),
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
