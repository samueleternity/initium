"""Train a small LM/copy mixture gate over a frozen workspace checkpoint.

The frozen model supplies normal next-token probabilities and a workspace
retrieval distribution over candidate values. A learned gate mixes the two
distributions. Evaluation compares the same gate with full, zeroed, and
example-permuted readouts.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from initium.data.language.batch_stream import JsonlBatchStream
from initium.data.language.collators import LanguageCollator
from initium.data.language.probe_workspace_kv_decoder import (
    _checkpoint_model,
    _features,
)


class PointerGeneratorGate(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        gate_size = max(16, hidden_size // 4)
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Linear(hidden_size * 2, gate_size),
            nn.GELU(),
            nn.Linear(gate_size, 1),
        )
        output_layer = self.net[-1]
        if not isinstance(output_layer, nn.Linear):
            raise TypeError("pointer-generator output layer must be linear")
        nn.init.zeros_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)

    def forward(self, answer_state, workspace_readout):
        features = torch.cat((answer_state, workspace_readout), dim=-1)
        return torch.sigmoid(self.net(features).squeeze(-1))


def _candidate_logits(readout, features):
    return (
        F.normalize(readout, dim=-1).unsqueeze(1)
        * F.normalize(features["candidates"]["contextual_hidden"], dim=-1)
    ).sum(-1) / features["retrieval_temperature"]


def _mixture(features, gate_net, readout, candidate_logits):
    lm_probabilities = F.softmax(features["lm_answer_logits"].float(), dim=-1)
    candidate_probabilities = F.softmax(candidate_logits.float(), dim=-1)
    candidate_ids = features["candidate_ids"]
    copy_probabilities = torch.zeros_like(lm_probabilities).scatter_add(
        1, candidate_ids, candidate_probabilities
    )
    gate = gate_net(features["lm_answer_state"], readout)
    probabilities = (1.0 - gate[:, None]) * lm_probabilities + gate[:, None] * copy_probabilities
    return probabilities, gate, candidate_probabilities


def _accumulate(probabilities, gate, candidate_probabilities, features, totals):
    answer_ids = features["answer_token_ids"]
    target_indices = features["target"]
    candidate_ids = features["candidate_ids"]
    answer_probability = probabilities.gather(1, answer_ids[:, None]).squeeze(1)
    predictions = probabilities.argmax(-1)
    copy_index = candidate_probabilities.argmax(-1)
    batch_indices = torch.arange(candidate_ids.shape[0], device=candidate_ids.device)
    copied_ids = candidate_ids[batch_indices, copy_index]
    lm_predictions = features["lm_answer_prediction"]
    count = int(answer_ids.numel())
    totals["count"] += count
    totals["mixture_correct"] += int((predictions == answer_ids).sum().item())
    totals["copy_correct"] += int((copied_ids == answer_ids).sum().item())
    totals["pointer_selection_correct"] += int((copy_index == target_indices).sum().item())
    totals["lm_correct"] += int((lm_predictions == answer_ids).sum().item())
    totals["nll_sum"] += float(-answer_probability.clamp_min(1e-12).log().sum())
    totals["gate_sum"] += float(gate.sum())


def _finish(totals):
    count = max(1, totals["count"])
    return {
        "examples": totals["count"],
        "mixture_answer_accuracy": totals["mixture_correct"] / count,
        "mixture_answer_nll": totals["nll_sum"] / count,
        "mean_copy_gate": totals["gate_sum"] / count,
        "pointer_selection_accuracy": totals["pointer_selection_correct"] / count,
        "copied_answer_accuracy": totals["copy_correct"] / count,
        "native_lm_answer_accuracy": totals["lm_correct"] / count,
    }


def _evaluate_condition(gate_net, feature_batches, condition):
    totals = {
        "count": 0,
        "mixture_correct": 0,
        "copy_correct": 0,
        "pointer_selection_correct": 0,
        "lm_correct": 0,
        "nll_sum": 0.0,
        "gate_sum": 0.0,
    }
    for features in feature_batches:
        readout = features["readout"]
        if condition == "zero_readout":
            readout = torch.zeros_like(readout)
            candidate_logits = torch.zeros_like(features["retrieval_logits"])
        elif condition == "permuted_readout":
            if readout.shape[0] < 2:
                raise ValueError("permuted-readout evaluation requires batch size >= 2")
            readout = readout.roll(1, dims=0)
            candidate_logits = _candidate_logits(readout, features)
        else:
            candidate_logits = features["retrieval_logits"]
        probabilities, gate, candidate_probabilities = _mixture(
            features, gate_net, readout, candidate_logits
        )
        _accumulate(probabilities, gate, candidate_probabilities, features, totals)
    return _finish(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--workspace-kv-data-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="JSON report path; a sibling .pt file stores gate weights",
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
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise SystemExit("learning rate must be finite and positive")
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
    gate_net = PointerGeneratorGate(config.hidden_size).to(device)
    optimizer = torch.optim.AdamW(gate_net.parameters(), lr=args.learning_rate)
    collator = LanguageCollator(tokenizer, max_length=config.max_sequence_tokens)
    train_stream = JsonlBatchStream(
        [train_path], batch_size=args.batch_size, seed=args.seed, split="train"
    )
    gate_net.train()
    train_losses = []
    for step in range(1, args.train_steps + 1):
        features = _features(
            model,
            collator,
            train_stream.next_batch(),
            device,
            include_lm_logits=True,
        )
        probabilities, gate, _ = _mixture(
            features, gate_net, features["readout"], features["retrieval_logits"]
        )
        answer_ids = features["answer_token_ids"]
        answer_probability = probabilities.gather(1, answer_ids[:, None]).squeeze(1)
        loss = -answer_probability.clamp_min(1e-12).log().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        train_losses.append(float(loss.detach()))
        if step == 1 or step % 100 == 0 or step == args.train_steps:
            print(
                f"pointer_generator_step={step} answer_nll={float(loss.detach()):.5f} "
                f"gate_mean={float(gate.detach().mean()):.4f}",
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
            feature_batches.append(_features(model, collator, rows, device, include_lm_logits=True))
            remaining -= len(rows)
    gate_net.eval()
    with torch.no_grad():
        evaluations = {
            condition: _evaluate_condition(gate_net, feature_batches, condition)
            for condition in ("full", "zero_readout", "permuted_readout")
        }
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": checkpoint_step,
        "workspace_kv_data_dir": str(args.workspace_kv_data_dir),
        "frozen_backbone": True,
        "readout_ablation_scope": "copy branch only; native LM probabilities remain fixed",
        "gate_train_steps": args.train_steps,
        "gate_batch_size": args.batch_size,
        "gate_learning_rate": args.learning_rate,
        "eval_examples": args.eval_examples,
        "chance_accuracy": 1.0 / feature_batches[0]["candidate_count"],
        "training_loss": {
            "first_batch": train_losses[0],
            "last_batch": train_losses[-1],
            "mean_last_100": sum(train_losses[-100:]) / min(100, len(train_losses)),
        },
        "pointer_generator": evaluations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    torch.save(gate_net.state_dict(), args.output.with_suffix(".pt"))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
