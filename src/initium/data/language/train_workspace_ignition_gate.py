"""Fine-tune only the workspace ignition salience gate from a baseline checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import fields
from pathlib import Path

import torch

from initium.data.language.batch_stream import JsonlBatchStream
from initium.data.language.checkpoint import file_sha256, save_checkpoint
from initium.data.language.collators import LanguageCollator
from initium.data.language.config import ArchitectureConfig, LanguageRunConfig, LossWeights
from initium.data.language.model import LanguageWorldModel
from initium.data.language.objectives import chunked_lm_loss
from initium.data.language.packed_stream import PackedTokenBatchStream
from initium.data.language.tokenizer import load_tokenizer
from initium.data.language.train import _evaluate_workspace_ignition_controls, _module_diagnostics


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--corpus-manifest", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--expected-checkpoint-step", type=int, default=15_000)
    parser.add_argument("--steps", type=int, default=2_000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--ignition-rate", type=float, default=0.1)
    parser.add_argument("--ignition-lambda", type=float, default=0.1)
    parser.add_argument("--evaluation-batches", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--single-doc-windows", action="store_true")
    return parser.parse_args()


def _config_from_checkpoint(
    config_path: Path,
    payload: dict,
    *,
    rate: float,
    ignition_lambda: float,
    sequence_length: int | None,
):
    """Use checkpoint architecture/size, allowing only the new gate to be added."""
    base = LanguageRunConfig.load(config_path)
    saved = payload.get("config", {})
    architecture_values = dict(base.architecture.__dict__)
    architecture_values.update(saved.get("architecture", {}))
    for name in (
        "neuromod_combine",
        "neuromod_groups",
        "modulation_targets",
        "modulation_blocks",
        "workspace_moe_broadcast_blocks",
        "workspace_broadcast_blocks",
        "workspace_competition_blocks",
    ):
        if name in architecture_values:
            architecture_values[name] = tuple(architecture_values[name])
    architecture_values.update(
        {
            "workspace_ignition": True,
            "workspace_ignition_rate": rate,
            "workspace_ignition_lambda": ignition_lambda,
        }
    )
    architecture = ArchitectureConfig(**architecture_values)
    allowed = {item.name for item in fields(LanguageRunConfig)} - {
        "architecture",
        "loss_weights",
    }
    values = {key: getattr(base, key) for key in allowed}
    values.update({key: saved[key] for key in allowed if key in saved})
    values["loss_weights"] = LossWeights(**saved.get("loss_weights", base.loss_weights.__dict__))
    values["architecture"] = architecture
    if sequence_length is not None:
        values["max_sequence_tokens"] = sequence_length
    return LanguageRunConfig(**values)


def _load_baseline_into_gate_model(model, payload):
    saved = payload.get("model")
    if not isinstance(saved, dict):
        raise ValueError("baseline checkpoint has no model state dictionary")
    current = model.state_dict()
    saved_keys, current_keys = set(saved), set(current)
    missing = current_keys - saved_keys
    expected_missing = {
        "backbone.parallel_workspace.Ws.weight",
        "backbone.parallel_workspace.Ws.bias",
    }
    if missing != expected_missing:
        raise ValueError(
            "baseline must differ from ignition model only by the new Ws gate; "
            f"missing={sorted(missing)}"
        )
    unexpected = saved_keys - current_keys
    if unexpected:
        raise ValueError(f"baseline has unexpected model parameters: {sorted(unexpected)[:8]}")
    mismatches = [key for key in saved_keys if tuple(saved[key].shape) != tuple(current[key].shape)]
    if mismatches:
        raise ValueError(f"baseline model parameter shapes differ: {mismatches[:8]}")
    result = model.load_state_dict(saved, strict=False)
    if set(result.missing_keys) != expected_missing or result.unexpected_keys:
        raise ValueError("baseline weights did not load with only Ws left initialized")


def _streams(
    manifest_path: Path,
    tokenizer,
    *,
    batch_size: int,
    sequence_length: int,
    seed: int,
    single_doc_windows: bool,
):
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = manifest_path.parent
    token_format = manifest.get("token_format", "jsonl")
    eos_id = tokenizer.token_to_id("<eos>") if single_doc_windows else None

    def make(split, split_seed):
        if token_format == "uint16-little-endian-flat-v1":
            paths = manifest.get("packed_tokens", {})
            counts = manifest.get("token_counts", {})
            count_key = f"{split}_tokens"
            if split not in paths or count_key not in counts:
                raise ValueError(f"corpus manifest has no packed {split} split")
            return PackedTokenBatchStream(
                root / paths[split],
                token_count=counts[count_key],
                batch_size=batch_size,
                sequence_length=sequence_length,
                seed=split_seed,
                eos_id=eos_id,
            )
        if token_format == "jsonl":
            shards = [root / path for path in manifest.get("shards", {}).get(split, [])]
            if not shards:
                raise ValueError(f"corpus manifest has no JSONL {split} shards")
            return JsonlBatchStream(shards, batch_size=batch_size, seed=split_seed, split=split)
        raise ValueError(f"unsupported corpus token format {token_format!r}")

    return manifest, make("train", seed), make("validation", seed + 1)


def _evaluate_mode(model, rows_by_batch, collator, device, mode: str):
    workspace = model.backbone.parallel_workspace
    prior_mode = workspace.ignition_eval_mode
    was_training = model.training
    workspace.ignition_eval_mode = mode
    losses, diagnostics = [], []
    try:
        model.eval()
        with torch.inference_mode():
            for rows in rows_by_batch:
                batch = collator.text(rows)
                hidden, _ = model.encode(batch["input_ids"].to(device))
                losses.append(
                    float(
                        chunked_lm_loss(hidden, model.output_weight(), batch["labels"].to(device))
                    )
                )
                diagnostics.append(_module_diagnostics(workspace.last_diag))
    finally:
        workspace.ignition_eval_mode = prior_mode
        model.train(was_training)
    names = set().union(*(row.keys() for row in diagnostics)) if diagnostics else set()
    return {
        "text_loss": sum(losses) / max(len(losses), 1),
        "examples": sum(len(rows) for rows in rows_by_batch),
        "diagnostics": {
            name: sum(row[name] for row in diagnostics if name in row)
            / max(sum(name in row for row in diagnostics), 1)
            for name in sorted(names)
        },
    }


def _save_snapshot(
    path: Path, model, optimizer, step: int, config, tokenizer_path: Path, metadata: dict
):
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        step=step,
        config=config.to_dict(),
        tokenizer_path=tokenizer_path,
        data_state={},
        extra_state={"ignition_gate_only": True, "gate_metadata": metadata},
    )


def main():
    args = _arguments()
    if (
        min(
            args.steps,
            args.batch_size,
            args.evaluation_batches,
            args.log_every,
            args.checkpoint_every,
        )
        < 1
    ):
        raise SystemExit("steps, batch size, evaluation batches, and intervals must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise SystemExit("learning rate must be finite and positive")
    if not 0.0 < args.ignition_rate < 1.0 or args.ignition_lambda < 0:
        raise SystemExit("ignition rate must be in (0, 1) and lambda must be nonnegative")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    payload = torch.load(args.baseline_checkpoint, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported baseline language checkpoint schema")
    if payload.get("step") != args.expected_checkpoint_step:
        raise ValueError(
            f"expected baseline checkpoint step {args.expected_checkpoint_step}, "
            f"found {payload.get('step')}"
        )

    config = _config_from_checkpoint(
        args.config,
        payload,
        rate=args.ignition_rate,
        ignition_lambda=args.ignition_lambda,
        sequence_length=args.sequence_length,
    )
    tokenizer_path = args.tokenizer_path or Path(config.tokenizer_path)
    if not tokenizer_path.is_absolute():
        tokenizer_path = Path.cwd() / tokenizer_path
    tokenizer_path = tokenizer_path.resolve()
    expected_tokenizer_hash = payload.get("tokenizer_sha256")
    if expected_tokenizer_hash and file_sha256(tokenizer_path) != expected_tokenizer_hash:
        raise ValueError("tokenizer differs from the baseline checkpoint tokenizer")
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError(
            f"checkpoint vocab_size={config.vocab_size} but tokenizer has "
            f"{tokenizer.get_vocab_size()}"
        )
    sequence_length = config.max_sequence_tokens
    manifest, train_stream, validation_stream = _streams(
        args.corpus_manifest,
        tokenizer,
        batch_size=args.batch_size,
        sequence_length=sequence_length,
        seed=args.seed,
        single_doc_windows=args.single_doc_windows,
    )
    collator = LanguageCollator(tokenizer, max_length=sequence_length)
    validation_rows = [validation_stream.next_batch() for _ in range(args.evaluation_batches)]

    model = LanguageWorldModel(
        config.vocab_size,
        hidden_size=config.hidden_size,
        architecture=config.architecture,
        pad_token_id=tokenizer.token_to_id("<pad>"),
    ).to(device=device, dtype=torch.float32)
    _load_baseline_into_gate_model(model, payload)
    del payload

    workspace = model.backbone.parallel_workspace
    if workspace is None or workspace.Ws is None:
        raise ValueError("resolved baseline architecture did not create an ignition gate")
    gate_parameters = [workspace.Ws.weight, workspace.Ws.bias]
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in gate_parameters:
        parameter.requires_grad_(True)
    trainable_ids = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if trainable_ids != {id(parameter) for parameter in gate_parameters}:
        raise RuntimeError("only the ignition salience gate may be trainable")
    optimizer = torch.optim.AdamW(gate_parameters, lr=args.learning_rate, weight_decay=0.0)
    metadata = {
        "source_checkpoint": str(args.baseline_checkpoint.resolve()),
        "source_checkpoint_step": args.expected_checkpoint_step,
        "source_checkpoint_sha256": file_sha256(args.baseline_checkpoint),
        "corpus_manifest": str(args.corpus_manifest.resolve()),
        "corpus_manifest_sha256": file_sha256(args.corpus_manifest),
        "tokenizer": str(tokenizer_path),
        "tokenizer_sha256": file_sha256(tokenizer_path),
        "sequence_length": sequence_length,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "ignition_rate": args.ignition_rate,
        "ignition_lambda": args.ignition_lambda,
        "trainable_parameters": [
            "backbone.parallel_workspace.Ws.weight",
            "backbone.parallel_workspace.Ws.bias",
        ],
        "seed": args.seed,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "training.jsonl"
    log_path.write_text("", encoding="utf-8")
    _save_snapshot(
        args.output_dir / "latest.pt", model, optimizer, 0, config, tokenizer_path, metadata
    )

    # Forced-open ignition is functionally the baseline's ungated workspace path.
    baseline_reference = _evaluate_mode(model, validation_rows, collator, device, "always_open")
    started = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        rows = train_stream.next_batch()
        batch = collator.text(rows)
        ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        optimizer.zero_grad(set_to_none=True)
        hidden, _ = model.encode(ids)
        language_loss = chunked_lm_loss(hidden, model.output_weight(), labels)
        auxiliary = model.pop_modulation_aux_loss()
        auxiliary_loss = auxiliary if auxiliary is not None else language_loss.new_zeros(())
        loss = language_loss + auxiliary_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite gate-only loss at step {step}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(gate_parameters, 1.0)
        optimizer.step()

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            record = {
                "step": step,
                "language_loss": float(language_loss.detach()),
                "ignition_auxiliary_loss": float(auxiliary_loss.detach()),
                "gate_grad_norm": float(grad_norm.detach()),
                "diagnostics": _module_diagnostics(workspace.last_diag),
            }
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
            print(
                f"gate_step={step} text_loss={record['language_loss']:.5f} "
                f"rate_penalty={record['ignition_auxiliary_loss']:.6g} "
                f"fire_rate={record['diagnostics'].get('ignition_fire_rate', float('nan')):.4f} "
                f"prob_mean={record['diagnostics'].get('ignition_probability_mean', float('nan')):.4f} "
                f"grad_norm={record['gate_grad_norm']:.4g}",
                flush=True,
            )
        if step % args.checkpoint_every == 0 or step == args.steps:
            _save_snapshot(
                args.output_dir / "latest.pt",
                model,
                optimizer,
                step,
                config,
                tokenizer_path,
                metadata,
            )

    controls = _evaluate_workspace_ignition_controls(model, validation_rows, collator, device)
    controlled_modes = controls["modes"]
    report = {
        "step": args.steps,
        "source_checkpoint_step": args.expected_checkpoint_step,
        "baseline_ungated_reference": baseline_reference,
        "ignition_controls": controls,
        "comparisons": {
            "always_open_minus_baseline_reference": (
                controlled_modes["always_open"]["text_loss"] - baseline_reference["text_loss"]
            ),
            "random_topk_minus_salience_topk": (
                controlled_modes["random_topk"]["text_loss"]
                - controlled_modes["salience_topk"]["text_loss"]
            ),
            "always_open_minus_salience_topk": (
                controlled_modes["always_open"]["text_loss"]
                - controlled_modes["salience_topk"]["text_loss"]
            ),
            "lowest_salience_minus_salience_topk": (
                controlled_modes["lowest_salience"]["text_loss"]
                - controlled_modes["salience_topk"]["text_loss"]
            ),
        },
        "metadata": metadata,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (args.output_dir / "workspace_ignition_gate_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("workspace ignition gate report=" + json.dumps(report, sort_keys=True), flush=True)
    print(f"training complete; checkpoint={args.output_dir / 'latest.pt'}", flush=True)


if __name__ == "__main__":
    main()
