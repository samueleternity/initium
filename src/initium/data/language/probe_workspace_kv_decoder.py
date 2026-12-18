"""Fit frozen-checkpoint probes from workspace readouts to KV answer candidates.

The probe compares readout-only versus query-plus-readout features, and static
token embeddings versus contextual value states as candidate representations.
It evaluates each fitted probe with the original readout, a zeroed readout, and
readouts permuted across examples. The language model and workspace stay frozen.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import fields
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from initium.data.language.batch_stream import JsonlBatchStream
from initium.data.language.checkpoint import file_sha256
from initium.data.language.collators import LanguageCollator
from initium.data.language.config import ArchitectureConfig, LanguageRunConfig, LossWeights
from initium.data.language.model import LanguageWorldModel
from initium.data.language.tokenizer import load_tokenizer
from initium.data.language.workspace_key_value import key_value_retrieval_loss


class DecoderProbe(nn.Module):
    def __init__(self, hidden_size: int, *, use_query: bool):
        super().__init__()
        self.use_query = bool(use_query)
        input_size = hidden_size * (2 if self.use_query else 1)
        self.query = nn.Sequential(
            nn.LayerNorm(input_size),
            nn.Linear(input_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size, bias=False),
        )
        self.candidate = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size, bias=False),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def forward(self, query_state, readout, candidate_features):
        source = torch.cat((query_state, readout), dim=-1) if self.use_query else readout
        query = F.normalize(self.query(source), dim=-1)
        candidates = F.normalize(self.candidate(candidate_features), dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return torch.einsum("bd,bcd->bc", query, candidates) * scale


def _checkpoint_model(checkpoint_path: Path, tokenizer_path: Path, device: torch.device):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    raw = payload.get("config")
    if not isinstance(raw, dict):
        raise ValueError("checkpoint has no resolved language run config")
    if payload.get("tokenizer_sha256") != file_sha256(tokenizer_path):
        raise ValueError("tokenizer does not match the checkpoint")
    if raw.get("workspace_null", False):
        raise ValueError("decoder probes require a workspace-enabled checkpoint")

    architecture_raw = dict(raw.get("architecture", {}))
    for name in (
        "neuromod_combine",
        "neuromod_groups",
        "modulation_targets",
        "modulation_blocks",
        "workspace_moe_broadcast_blocks",
        "workspace_broadcast_blocks",
    ):
        if name in architecture_raw:
            architecture_raw[name] = tuple(architecture_raw[name])
    architecture = ArchitectureConfig(**architecture_raw)
    root_names = {
        field.name
        for field in fields(LanguageRunConfig)
        if field.name not in {"architecture", "loss_weights"}
    }
    root_values = {name: raw[name] for name in root_names if name in raw}
    config = LanguageRunConfig(
        **root_values,
        architecture=architecture,
        loss_weights=LossWeights(**raw.get("loss_weights", {})),
    )
    tokenizer = load_tokenizer(tokenizer_path)
    model = LanguageWorldModel(
        config.vocab_size,
        hidden_size=config.hidden_size,
        architecture=architecture,
        pad_token_id=tokenizer.token_to_id("<pad>"),
        workspace_kv_direct_answer_head=config.workspace_kv_direct_answer_weight > 0,
    )
    model.load_state_dict(payload["model"], strict=True)
    model.carry_chunks = int(raw.get("carry_chunks", 1))
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, config, tokenizer, int(payload.get("step", -1))


def _features(model, collator, rows, device, *, include_lm_logits: bool = False):
    batch = collator.workspace_key_value(rows)
    ids = batch["input_ids"].to(device)
    with torch.no_grad():
        hidden, _ = model.encode(ids)
        workspace = getattr(model.backbone, "parallel_workspace", None)
        if (
            workspace is None
            or workspace.last_retrieval_hidden is None
            or workspace.last_retrieval_readout is None
        ):
            raise RuntimeError("checkpoint did not expose query and workspace readout features")
        query_hidden = workspace.last_retrieval_hidden
        full_readout = workspace.last_retrieval_readout
        batch_indices = torch.arange(ids.shape[0], device=device)
        query_positions = batch["query_positions"].to(device)
        value_positions = batch["value_positions"].to(device)
        answer_positions = batch["answer_positions"].to(device)
        candidate_ids = ids[batch_indices[:, None], value_positions]
        answer_ids = batch["answer_token_ids"].to(device)
        query_state = query_hidden[batch_indices, query_positions].detach()
        readout = full_readout[batch_indices, query_positions].detach()
        contextual_candidates = query_hidden[batch_indices[:, None], value_positions].detach()
        token_candidates = model.output_weight()[candidate_ids].detach()
        target_indices = batch["target_indices"].to(device)
        answer_context = hidden[batch_indices, answer_positions - 1]
        answer_logits = F.linear(answer_context, model.output_weight())
        lm_answer_prediction = answer_logits.argmax(-1)
        candidate_answer_logits = answer_logits.gather(1, candidate_ids)
        lm_candidate_prediction = candidate_answer_logits.argmax(-1)
        retrieval_loss, retrieval_accuracy, retrieval_logits = key_value_retrieval_loss(
            full_readout, query_hidden, batch, temperature=workspace.retrieval_temperature
        )
        retrieval_temperature = float(workspace.retrieval_temperature)
        model.pop_modulation_aux_loss()
    features = {
        "query": query_state,
        "readout": readout,
        "lm_answer_state": answer_context.detach(),
        "candidates": {
            "token_embedding": token_candidates,
            "contextual_hidden": contextual_candidates,
        },
        "candidate_ids": candidate_ids.detach(),
        "answer_token_ids": answer_ids.detach(),
        "lm_answer_prediction": lm_answer_prediction.detach(),
        "lm_candidate_prediction": candidate_ids.gather(1, lm_candidate_prediction[:, None])
        .squeeze(1)
        .detach(),
        "target": target_indices,
        "candidate_count": int(candidate_ids.shape[1]),
        "retrieval_loss": retrieval_loss.detach(),
        "retrieval_accuracy": retrieval_accuracy.detach(),
        "retrieval_logits": retrieval_logits.detach(),
        "retrieval_temperature": retrieval_temperature,
    }
    if include_lm_logits:
        features["lm_answer_logits"] = answer_logits.detach()
    return features


def _summarize(logits, targets, totals):
    targets = targets.to(logits.device)
    losses = F.cross_entropy(logits.float(), targets, reduction="none")
    correct = (logits.argmax(-1) == targets).sum().item()
    gold = logits.gather(1, targets[:, None]).squeeze(1)
    other = logits.scatter(1, targets[:, None], float("-inf")).amax(-1)
    count = int(targets.numel())
    totals["count"] += count
    totals["loss_sum"] += float(losses.sum())
    totals["correct"] += int(correct)
    totals["margin_sum"] += float((gold - other).sum())


def _finish(totals):
    count = max(1, totals["count"])
    return {
        "count": totals["count"],
        "accuracy": totals["correct"] / count,
        "mean_candidate_nll": totals["loss_sum"] / count,
        "mean_target_margin": totals["margin_sum"] / count,
    }


def _probe_metrics(probes, feature_batches, *, permute_readout: bool, zero_readout: bool):
    sums = {name: {"count": 0, "loss_sum": 0.0, "correct": 0, "margin_sum": 0.0} for name in probes}
    for features in feature_batches:
        readout = features["readout"]
        if zero_readout:
            readout = torch.zeros_like(readout)
        elif permute_readout:
            if readout.shape[0] < 2:
                raise ValueError("permuted-readout evaluation requires batch size >= 2")
            readout = readout.roll(1, dims=0)
        for name, probe in probes.items():
            candidate_kind, query_kind = name.split("__", 1)
            query = features["query"] if query_kind == "query_readout" else None
            scores = probe(query, readout, features["candidates"][candidate_kind])
            _summarize(scores, features["target"], sums[name])
    return {name: _finish(total) for name, total in sums.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--workspace-kv-data-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="JSON report path; a sibling .pt file stores probe weights",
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
        raise SystemExit("eval examples must be a multiple of batch size for readout permutation")
    if args.learning_rate <= 0:
        raise SystemExit("learning rate must be positive")
    if not (args.workspace_kv_data_dir / "train.jsonl.gz").is_file():
        raise SystemExit("workspace KV data directory has no train.jsonl.gz")
    if not (args.workspace_kv_data_dir / "test.jsonl.gz").is_file():
        raise SystemExit("workspace KV data directory has no test.jsonl.gz")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    model, config, tokenizer, checkpoint_step = _checkpoint_model(
        args.checkpoint, args.tokenizer_path, device
    )
    collator = LanguageCollator(tokenizer, max_length=config.max_sequence_tokens)

    hidden_size = config.hidden_size
    probes = nn.ModuleDict(
        {
            f"{candidate}__{query}": DecoderProbe(hidden_size, use_query=query == "query_readout")
            for candidate in ("token_embedding", "contextual_hidden")
            for query in ("readout_only", "query_readout")
        }
    ).to(device)
    optimizer = torch.optim.AdamW(probes.parameters(), lr=args.learning_rate)
    train_stream = JsonlBatchStream(
        [args.workspace_kv_data_dir / "train.jsonl.gz"],
        batch_size=args.batch_size,
        seed=args.seed,
        split="train",
    )
    probes.train()
    for step in range(1, args.train_steps + 1):
        features = _features(model, collator, train_stream.next_batch(), device)
        total_loss = None
        for name, probe in probes.items():
            candidate_kind, query_kind = name.split("__", 1)
            query = features["query"] if query_kind == "query_readout" else None
            logits = probe(query, features["readout"], features["candidates"][candidate_kind])
            loss = F.cross_entropy(logits.float(), features["target"])
            total_loss = loss if total_loss is None else total_loss + loss
        optimizer.zero_grad(set_to_none=True)
        (total_loss / len(probes)).backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.train_steps:
            print(
                f"probe_step={step} mean_loss={float(total_loss.detach()) / len(probes):.5f}",
                flush=True,
            )

    eval_stream = JsonlBatchStream(
        [args.workspace_kv_data_dir / "test.jsonl.gz"],
        batch_size=args.batch_size,
        seed=args.seed + 1,
        split="test",
    )
    feature_batches = []
    remaining = args.eval_examples
    with torch.no_grad():
        while remaining > 0:
            rows = eval_stream.next_batch()[:remaining]
            feature_batches.append(_features(model, collator, rows, device))
            remaining -= len(rows)

    probes.eval()
    with torch.no_grad():
        conditions = {
            "full": _probe_metrics(
                probes, feature_batches, permute_readout=False, zero_readout=False
            ),
            "zero_readout": _probe_metrics(
                probes, feature_batches, permute_readout=False, zero_readout=True
            ),
            "permuted_readout": _probe_metrics(
                probes, feature_batches, permute_readout=True, zero_readout=False
            ),
        }
    retrieval_totals = {
        "full": {"count": 0, "loss_sum": 0.0, "correct": 0},
        "permuted_readout": {"count": 0, "loss_sum": 0.0, "correct": 0},
    }
    for features in feature_batches:
        count = int(features["target"].numel())
        for condition in (
            "full",
            "permuted_readout",
        ):
            if condition == "full":
                logits = features["retrieval_logits"]
            else:
                readout = features["readout"].roll(1, dims=0)
                # The readout retrieval reference is computed from cached query and
                # contextual candidate features to avoid another model forward.
                logits = (
                    F.normalize(readout, dim=-1).unsqueeze(1)
                    * F.normalize(features["candidates"]["contextual_hidden"], dim=-1)
                ).sum(-1) / features["retrieval_temperature"]
            target = features["target"]
            losses = F.cross_entropy(logits.float(), target, reduction="none")
            correct = (logits.argmax(-1) == target).sum().item()
            retrieval_totals[condition]["count"] += count
            retrieval_totals[condition]["loss_sum"] += float(losses.sum())
            retrieval_totals[condition]["correct"] += int(correct)
    retrieval = {
        name: {
            "count": value["count"],
            "accuracy": value["correct"] / max(1, value["count"]),
            "mean_candidate_nll": value["loss_sum"] / max(1, value["count"]),
        }
        for name, value in retrieval_totals.items()
    }
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": checkpoint_step,
        "workspace_kv_data_dir": str(args.workspace_kv_data_dir),
        "probe_train_steps": args.train_steps,
        "probe_batch_size": args.batch_size,
        "probe_learning_rate": args.learning_rate,
        "eval_examples": args.eval_examples,
        "chance_accuracy": 1.0 / feature_batches[0]["candidate_count"],
        "retrieval_reference": retrieval,
        "probe_conditions": conditions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    torch.save(
        {name: probe.state_dict() for name, probe in probes.items()}, args.output.with_suffix(".pt")
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
