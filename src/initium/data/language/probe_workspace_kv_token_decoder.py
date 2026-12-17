"""Train a frozen-feature token decoder, then test it on workspace readouts.

The probe is trained only on contextual value states from KV training examples.
That same decoder is evaluated on held-out value states and on the corresponding
workspace readout with full, zeroed, and example-permuted readouts. Query state
is never provided to the decoder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from initium.data.language.batch_stream import JsonlBatchStream
from initium.data.language.probe_workspace_kv_decoder import (
    _checkpoint_model,
    _features,
)


class ContextToTokenDecoder(nn.Module):
    def __init__(self, hidden_size: int, num_value_tokens: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, num_value_tokens),
        )

    def forward(self, features):
        return self.net(features)


def _class_indices(token_ids, class_token_ids):
    indices = torch.searchsorted(class_token_ids, token_ids)
    safe = indices.clamp(max=class_token_ids.numel() - 1)
    if not torch.equal(class_token_ids[safe], token_ids):
        missing = torch.unique(token_ids[class_token_ids[safe] != token_ids]).tolist()
        raise ValueError(f"KV data contains value token IDs absent from decoder classes: {missing}")
    return indices


def _metrics(logits, labels):
    labels = labels.to(logits.device)
    losses = F.cross_entropy(logits.float(), labels, reduction="none")
    correct = (logits.argmax(-1) == labels).sum().item()
    gold = logits.gather(1, labels[:, None]).squeeze(1)
    other = logits.scatter(1, labels[:, None], float("-inf")).amax(-1)
    count = int(labels.numel())
    return {
        "count": count,
        "accuracy": int(correct) / max(1, count),
        "mean_token_nll": float(losses.sum()) / max(1, count),
        "mean_target_margin": float((gold - other).sum()) / max(1, count),
    }


def _aggregate(parts):
    total = {
        "count": sum(part["count"] for part in parts),
        "correct": sum(round(part["accuracy"] * part["count"]) for part in parts),
        "nll_sum": sum(part["mean_token_nll"] * part["count"] for part in parts),
        "margin_sum": sum(part["mean_target_margin"] * part["count"] for part in parts),
    }
    count = max(1, total["count"])
    return {
        "count": total["count"],
        "accuracy": total["correct"] / count,
        "mean_token_nll": total["nll_sum"] / count,
        "mean_target_margin": total["margin_sum"] / count,
    }


def _retrieval_reference(feature_batches, condition):
    parts = []
    for features in feature_batches:
        if condition == "full":
            logits = features["retrieval_logits"]
        else:
            readout = features["readout"]
            if condition == "zero_readout":
                readout = torch.zeros_like(readout)
            elif condition == "permuted_readout":
                if readout.shape[0] < 2:
                    raise ValueError("permuted-readout evaluation requires batch size >= 2")
                readout = readout.roll(1, dims=0)
            logits = (
                F.normalize(readout, dim=-1).unsqueeze(1)
                * F.normalize(features["candidates"]["contextual_hidden"], dim=-1)
            ).sum(-1) / features["retrieval_temperature"]
        parts.append(_metrics(logits, features["target"]))
    return _aggregate(parts)


def _evaluate_decoder(decoder, feature_batches, class_token_ids, condition):
    contextual_parts = []
    readout_parts = []
    for features in feature_batches:
        candidate_ids = features["candidate_ids"]
        candidate_labels = _class_indices(candidate_ids, class_token_ids)
        candidate_hidden = features["candidates"]["contextual_hidden"]
        contextual_logits = decoder(candidate_hidden.reshape(-1, candidate_hidden.shape[-1]))
        contextual_parts.append(_metrics(contextual_logits, candidate_labels.reshape(-1)))

        readout = features["readout"]
        if condition == "zero_readout":
            readout = torch.zeros_like(readout)
        elif condition == "permuted_readout":
            if readout.shape[0] < 2:
                raise ValueError("permuted-readout evaluation requires batch size >= 2")
            readout = readout.roll(1, dims=0)
        readout_logits = decoder(readout)
        answer_labels = _class_indices(features["answer_token_ids"], class_token_ids)
        readout_parts.append(_metrics(readout_logits, answer_labels))
    return {
        "contextual_value_state_control": _aggregate(contextual_parts),
        "workspace_readout_to_token": _aggregate(readout_parts),
    }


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
            "expected each KV row to contain the same complete value-token set; "
            f"found {class_token_ids.numel()} unique tokens for {candidate_count} candidates"
        )
    class_token_ids = class_token_ids.to(device)

    decoder = ContextToTokenDecoder(config.hidden_size, candidate_count).to(device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=args.learning_rate)
    decoder.train()
    for step in range(1, args.train_steps + 1):
        features = (
            first_features
            if step == 1
            else _features(model, collator, train_stream.next_batch(), device)
        )
        labels = _class_indices(features["candidate_ids"], class_token_ids).reshape(-1)
        states = features["candidates"]["contextual_hidden"].reshape(-1, config.hidden_size)
        logits = decoder(states)
        loss = F.cross_entropy(logits.float(), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.train_steps:
            print(
                f"decoder_step={step} contextual_value_nll={float(loss.detach()):.5f}", flush=True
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
    decoder.eval()
    with torch.no_grad():
        evaluations = {
            condition: _evaluate_decoder(decoder, feature_batches, class_token_ids, condition)
            for condition in ("full", "zero_readout", "permuted_readout")
        }
        retrieval = {
            condition: _retrieval_reference(feature_batches, condition)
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
        "decoder_evaluation": evaluations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    torch.save(
        {"decoder": decoder.state_dict(), "value_token_ids": class_token_ids.cpu()},
        args.output.with_suffix(".pt"),
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
