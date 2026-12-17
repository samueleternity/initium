"""Compare same-chunk and carry-only token repeats across two checkpoints.

This is an inference-only diagnostic. It scores naturally occurring repeated
tokens in fixed validation windows and contrasts a workspace checkpoint with
its matched workspace-null control.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import fields
from pathlib import Path

import torch
import torch.nn.functional as F

from initium.data.language.batch_stream import JsonlBatchStream
from initium.data.language.checkpoint import file_sha256
from initium.data.language.config import ArchitectureConfig, LanguageRunConfig, LossWeights
from initium.data.language.model import LanguageWorldModel
from initium.data.language.packed_stream import PackedTokenBatchStream
from initium.data.language.tokenizer import SPECIAL_TOKENS, load_tokenizer


def _read_checkpoint(path: Path, tokenizer_path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    raw = payload.get("config")
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: checkpoint has no resolved run config")
    if payload.get("tokenizer_sha256") != file_sha256(tokenizer_path):
        raise ValueError(f"{path}: tokenizer does not match checkpoint")

    arch_raw = dict(raw.get("architecture", {}))
    for name in (
        "neuromod_combine",
        "neuromod_groups",
        "modulation_targets",
        "modulation_blocks",
        "workspace_moe_broadcast_blocks",
        "workspace_broadcast_blocks",
    ):
        if name in arch_raw:
            arch_raw[name] = tuple(arch_raw[name])
    architecture = ArchitectureConfig(**arch_raw)
    root_names = {
        field.name
        for field in fields(LanguageRunConfig)
        if field.name not in {"architecture", "loss_weights"}
    }
    root_values = {name: raw[name] for name in root_names if name in raw}
    loss_weights = LossWeights(**raw.get("loss_weights", {}))
    config = LanguageRunConfig(**root_values, architecture=architecture, loss_weights=loss_weights)

    tokenizer = load_tokenizer(tokenizer_path)
    model = LanguageWorldModel(
        config.vocab_size,
        hidden_size=config.hidden_size,
        architecture=architecture,
        pad_token_id=tokenizer.token_to_id("<pad>"),
    )
    model.load_state_dict(payload["model"], strict=True)
    model.carry_chunks = int(raw.get("carry_chunks", 1))
    model.backbone.workspace_eval_bypass = bool(raw.get("workspace_null", False))
    model.eval()
    return model, config, raw, tokenizer, int(payload.get("step", -1))


def _validation_batches(
    manifest_path: Path,
    *,
    batch_size: int,
    sequence_length: int,
    seed: int,
    eos_id: int | None,
    batches: int,
):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = manifest_path.parent
    if manifest.get("token_format", "jsonl") == "uint16-little-endian-flat-v1":
        packed = manifest.get("packed_tokens", {})
        token_count = manifest.get("token_counts", {}).get("validation_tokens")
        if "validation" not in packed or not token_count:
            raise ValueError("corpus manifest has no packed validation split")
        stream: PackedTokenBatchStream | JsonlBatchStream = PackedTokenBatchStream(
            root / packed["validation"],
            token_count=int(token_count),
            batch_size=batch_size,
            sequence_length=sequence_length,
            seed=seed,
            eos_id=eos_id,
        )
    elif manifest.get("token_format", "jsonl") == "jsonl":
        paths = [root / path for path in manifest.get("shards", {}).get("validation", [])]
        if not paths:
            raise ValueError("corpus manifest has no JSONL validation shards")
        stream = JsonlBatchStream(paths, batch_size=batch_size, seed=seed, split="validation")
    else:
        raise ValueError(f"unsupported corpus token format {manifest.get('token_format')!r}")
    return [stream.next_batch() for _ in range(batches)]


def _make_ids(rows, *, sequence_length: int, pad_id: int) -> torch.Tensor:
    ids = torch.full((len(rows), sequence_length), pad_id, dtype=torch.long)
    for index, row in enumerate(rows):
        tokens = row["input_ids"][:sequence_length]
        ids[index, : len(tokens)] = torch.as_tensor(tokens, dtype=torch.long)
    return ids


def _repeat_targets(ids: torch.Tensor, *, chunk_count: int, special_ids: set[int], pad_id: int):
    """Classify repeated-token prediction positions by the previous occurrence."""
    length = ids.shape[1]
    chunk_size = math.ceil(length / chunk_count)
    targets: dict[str, list[tuple[int, int, int]]] = {
        "same_chunk": [],
        "earlier_chunk": [],
    }
    for batch_index, sequence in enumerate(ids.tolist()):
        latest_position: dict[int, int] = {}
        for position, token_id in enumerate(sequence):
            if token_id == pad_id or token_id in special_ids:
                continue
            previous = latest_position.get(token_id)
            if previous is not None and position > 0:
                category = (
                    "same_chunk"
                    if previous // chunk_size == position // chunk_size
                    else "earlier_chunk"
                )
                targets[category].append((batch_index, position, token_id))
            latest_position[token_id] = position
    return targets


@torch.inference_mode()
def _score_model(
    model,
    batches,
    *,
    sequence_length: int,
    pad_id: int,
    special_ids: set[int],
    device: torch.device,
):
    chunk_count = model.carry_chunks
    if chunk_count < 2 or sequence_length // 64 < chunk_count:
        raise ValueError("checkpoint must use at least two carry chunks of 64 tokens")
    totals: dict[str, dict[str, float | int]] = {
        name: {"count": 0, "nll_sum": 0.0, "correct": 0} for name in ("same_chunk", "earlier_chunk")
    }
    for rows in batches:
        ids = _make_ids(rows, sequence_length=sequence_length, pad_id=pad_id).to(device)
        hidden, _ = model.encode(ids)
        model.pop_modulation_aux_loss()
        targets = _repeat_targets(
            ids.cpu(), chunk_count=chunk_count, special_ids=special_ids, pad_id=pad_id
        )
        weight = model.output_weight().float()
        for category, positions in targets.items():
            for offset in range(0, len(positions), 256):
                part = positions[offset : offset + 256]
                batch_indices = torch.tensor([item[0] for item in part], device=device)
                context_positions = torch.tensor([item[1] - 1 for item in part], device=device)
                labels = torch.tensor([item[2] for item in part], device=device)
                logits = F.linear(hidden[batch_indices, context_positions].float(), weight)
                log_probs = F.log_softmax(logits, dim=-1)
                totals[category]["nll_sum"] += float(-log_probs.gather(1, labels[:, None]).sum())
                totals[category]["correct"] += int((logits.argmax(-1) == labels).sum())
                totals[category]["count"] += len(part)

    results: dict[str, dict[str, float | int | None]] = {}
    for name, values in totals.items():
        count = values["count"]
        results[name] = {
            "count": count,
            "mean_nll": values["nll_sum"] / count if count else None,
            "accuracy": values["correct"] / count if count else None,
        }
    return results


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-manifest", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--workspace-checkpoint", type=Path, required=True)
    parser.add_argument("--null-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("workspace_seen_repeat_metrics.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batches", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261203)
    return parser.parse_args()


def main():
    args = _parse_args()
    device = torch.device(args.device)
    if args.batches < 1 or args.batch_size < 1:
        raise SystemExit("--batches and --batch-size must be positive")
    workspace_model, workspace_config, workspace_raw, tokenizer, workspace_step = _read_checkpoint(
        args.workspace_checkpoint, args.tokenizer_path
    )
    null_model, null_config, null_raw, _, null_step = _read_checkpoint(
        args.null_checkpoint, args.tokenizer_path
    )
    if workspace_raw.get("workspace_null", False):
        raise ValueError("workspace checkpoint was marked workspace_null")
    if null_raw.get("workspace_null", False) is not True:
        raise ValueError("null checkpoint was not trained with workspace_null enabled")
    if workspace_model.carry_chunks != null_model.carry_chunks:
        raise ValueError("checkpoints use different carry chunk counts")
    if workspace_config.max_sequence_tokens != null_config.max_sequence_tokens:
        raise ValueError("checkpoints use different sequence lengths")
    if workspace_config.vocab_size != null_config.vocab_size:
        raise ValueError("checkpoints use different vocab sizes")
    if workspace_step != null_step:
        raise ValueError(f"checkpoints are from different steps ({workspace_step} vs {null_step})")
    workspace_match_config = dict(workspace_raw)
    null_match_config = dict(null_raw)
    workspace_match_config.pop("workspace_null", None)
    null_match_config.pop("workspace_null", None)
    if workspace_match_config != null_match_config:
        raise ValueError(
            "checkpoint run configs differ beyond workspace_null; controls are not matched"
        )

    sequence_length = workspace_config.max_sequence_tokens
    pad_id = tokenizer.token_to_id("<pad>")
    eos_id = tokenizer.token_to_id("<eos>") if workspace_raw.get("single_doc_windows") else None
    batches = _validation_batches(
        args.corpus_manifest,
        batch_size=args.batch_size,
        sequence_length=sequence_length,
        seed=args.seed,
        eos_id=eos_id,
        batches=args.batches,
    )
    special_ids = {
        token_id
        for token in SPECIAL_TOKENS
        if (token_id := tokenizer.token_to_id(token)) is not None
    }
    workspace_model.to(device)
    workspace_metrics = _score_model(
        workspace_model,
        batches,
        sequence_length=sequence_length,
        pad_id=pad_id,
        special_ids=special_ids,
        device=device,
    )
    workspace_model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    null_model.to(device)
    null_metrics = _score_model(
        null_model,
        batches,
        sequence_length=sequence_length,
        pad_id=pad_id,
        special_ids=special_ids,
        device=device,
    )
    comparison = {}
    for category in ("same_chunk", "earlier_chunk"):
        workspace = workspace_metrics[category]
        null = null_metrics[category]
        comparison[category] = {
            "workspace_minus_null_accuracy": (
                workspace["accuracy"] - null["accuracy"]
                if workspace["accuracy"] is not None and null["accuracy"] is not None
                else None
            ),
            "workspace_nll_gain": (
                null["mean_nll"] - workspace["mean_nll"]
                if workspace["mean_nll"] is not None and null["mean_nll"] is not None
                else None
            ),
        }
    same_gain = comparison["same_chunk"]["workspace_nll_gain"]
    earlier_gain = comparison["earlier_chunk"]["workspace_nll_gain"]
    carry_selectivity = (
        earlier_gain - same_gain if earlier_gain is not None and same_gain is not None else None
    )
    report = {
        "workspace_checkpoint": str(args.workspace_checkpoint),
        "null_checkpoint": str(args.null_checkpoint),
        "step": workspace_step,
        "batches": args.batches,
        "batch_size": args.batch_size,
        "sequence_length": sequence_length,
        "carry_chunks": workspace_model.carry_chunks,
        "metrics": {"workspace": workspace_metrics, "null": null_metrics},
        "comparison": comparison,
        "carry_selectivity_nll": carry_selectivity,
        "interpretation": (
            "carry-channel-consistent"
            if carry_selectivity is not None and earlier_gain > 0 and carry_selectivity > 0
            else "no-selective-earlier-chunk-gain"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
