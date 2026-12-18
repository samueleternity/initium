"""Paired frozen-baseline fine-tuning: writer competition vs competition + ignition."""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import replace
from pathlib import Path

import torch

from initium.data.language.checkpoint import file_sha256, save_checkpoint
from initium.data.language.collators import LanguageCollator
from initium.data.language.model import LanguageWorldModel
from initium.data.language.objectives import chunked_lm_loss
from initium.data.language.tokenizer import load_tokenizer
from initium.data.language.train import (
    _evaluate_workspace_ignition_controls,
    _module_diagnostics,
)
from initium.data.language.train_workspace_ignition_gate import (
    _config_from_checkpoint,
    _streams,
)


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--ignition-checkpoint",
        type=Path,
        required=True,
        help="gate-only checkpoint whose Ws weights initialize the combined arm",
    )
    parser.add_argument("--corpus-manifest", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--expected-baseline-step", type=int, default=15_000)
    parser.add_argument("--expected-ignition-step", type=int, default=5_000)
    parser.add_argument("--steps", type=int, default=5_000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--competition-blocks", type=int, nargs=2, default=(0, 1))
    parser.add_argument("--competition-top-k", type=int, default=0)
    parser.add_argument("--ignition-target-rate", type=float, default=0.75)
    parser.add_argument("--ignition-lambda", type=float, default=0.1)
    parser.add_argument("--evaluation-rate", type=float, default=0.75)
    parser.add_argument(
        "--evaluation-batches",
        type=int,
        default=256,
        help="number of fixed validation batches; 256 x batch-size 2 = 512 examples",
    )
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=1_000)
    parser.add_argument("--single-doc-windows", action="store_true")
    return parser.parse_args()


def _seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _copy_baseline_weights(model, baseline_state, *, ignition: bool):
    current = model.state_dict()
    baseline_keys, current_keys = set(baseline_state), set(current)
    added = current_keys - baseline_keys
    expected = {
        "backbone.parallel_workspace.competition_query.weight",
        "backbone.parallel_workspace.competition_key.weight",
    }
    if ignition:
        expected |= {
            "backbone.parallel_workspace.Ws.weight",
            "backbone.parallel_workspace.Ws.bias",
        }
    if added != expected:
        raise ValueError(
            "model must add only competition parameters and, for the combined arm, Ws; "
            f"added={sorted(added)}"
        )
    missing, shape_mismatches = baseline_keys - current_keys, []
    if missing:
        raise ValueError(f"baseline has parameters absent from candidate: {sorted(missing)[:8]}")
    for name in baseline_keys:
        if tuple(baseline_state[name].shape) != tuple(current[name].shape):
            shape_mismatches.append(name)
    if shape_mismatches:
        raise ValueError(f"baseline architecture/parameter shapes differ: {shape_mismatches[:8]}")
    result = model.load_state_dict(baseline_state, strict=False)
    if set(result.missing_keys) != expected or result.unexpected_keys:
        raise ValueError("baseline load left parameters beyond the expected new modules")


def _evaluation_loss(model, rows_by_batch, collator, device):
    was_training = model.training
    model.eval()
    losses = []
    try:
        with torch.inference_mode():
            for rows in rows_by_batch:
                batch = collator.text(rows)
                hidden, _ = model.encode(batch["input_ids"].to(device))
                losses.append(
                    float(
                        chunked_lm_loss(hidden, model.output_weight(), batch["labels"].to(device))
                    )
                )
    finally:
        model.train(was_training)
    return {
        "text_loss": sum(losses) / max(len(losses), 1),
        "examples": sum(len(rows) for rows in rows_by_batch),
    }


def _train_arm(
    *,
    model,
    trainable,
    config,
    rows_stream,
    collator,
    device,
    steps: int,
    learning_rate: float,
    seed: int,
    arm_dir: Path,
    checkpoint_every: int,
    log_every: int,
    tokenizer_path: Path,
    metadata: dict,
):
    _seed(seed)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in trainable:
        parameter.requires_grad_(True)
    expected_ids = {id(parameter) for parameter in trainable}
    actual_ids = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if actual_ids != expected_ids:
        raise RuntimeError("unexpected trainable parameters in frozen-baseline arm")
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.0)
    arm_dir.mkdir(parents=True, exist_ok=True)
    log_path = arm_dir / "training.jsonl"
    log_path.write_text("", encoding="utf-8")

    def save(step):
        save_checkpoint(
            arm_dir / "latest.pt",
            model=model,
            optimizer=optimizer,
            step=step,
            config=config.to_dict(),
            tokenizer_path=tokenizer_path,
            data_state={},
            extra_state={"frozen_baseline_pair": metadata},
        )

    save(0)
    model.train()
    for step in range(1, steps + 1):
        rows = rows_stream.next_batch()
        batch = collator.text(rows)
        optimizer.zero_grad(set_to_none=True)
        hidden, _ = model.encode(batch["input_ids"].to(device))
        language_loss = chunked_lm_loss(hidden, model.output_weight(), batch["labels"].to(device))
        auxiliary = model.pop_modulation_aux_loss()
        auxiliary_loss = auxiliary if auxiliary is not None else language_loss.new_zeros(())
        loss = language_loss + auxiliary_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss in arm at step {step}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        if step % log_every == 0 or step in (1, steps):
            workspace = model.backbone.parallel_workspace
            diagnostics = _module_diagnostics(workspace.last_diag)
            record = {
                "step": step,
                "text_loss": float(language_loss.detach()),
                "auxiliary_loss": float(auxiliary_loss.detach()),
                "grad_norm": float(grad_norm.detach()),
                "diagnostics": diagnostics,
            }
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
            print(
                f"arm_step={step} text_loss={record['text_loss']:.5f} "
                f"aux={record['auxiliary_loss']:.6g} grad_norm={record['grad_norm']:.4g} "
                f"fire_rate={diagnostics.get('ignition_fire_rate', float('nan')):.4f} "
                f"prob_mean={diagnostics.get('ignition_probability_mean', float('nan')):.4f}",
                flush=True,
            )
        if step % checkpoint_every == 0 or step == steps:
            save(step)
    return optimizer


def main():
    args = _arguments()
    if (
        min(
            args.steps,
            args.batch_size,
            args.sequence_length,
            args.evaluation_batches,
            args.log_every,
            args.checkpoint_every,
        )
        < 1
    ):
        raise SystemExit("steps, batch, sequence, evaluation, and logging values must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise SystemExit("learning rate must be finite and positive")
    if not 0.0 < args.ignition_target_rate < 1.0:
        raise SystemExit("ignition target rate must be between zero and one")
    if not 0.0 < args.evaluation_rate < 1.0:
        raise SystemExit("evaluation rate must be between zero and one")
    if args.ignition_lambda < 0 or args.competition_top_k < 0:
        raise SystemExit("ignition lambda and competition top-k must be nonnegative")

    _seed(args.seed)
    device = torch.device(args.device)
    baseline_path = args.baseline_checkpoint.resolve()
    gate_path = args.ignition_checkpoint.resolve()
    baseline_payload = torch.load(baseline_path, map_location="cpu", weights_only=False)
    gate_payload = torch.load(gate_path, map_location="cpu", weights_only=False)
    if baseline_payload.get("schema_version") != 1 or gate_payload.get("schema_version") != 1:
        raise ValueError("unsupported language checkpoint schema")
    if int(baseline_payload.get("step", -1)) != args.expected_baseline_step:
        raise ValueError(f"baseline checkpoint is not at step {args.expected_baseline_step}")
    if int(gate_payload.get("step", -1)) != args.expected_ignition_step:
        raise ValueError(f"ignition checkpoint is not at step {args.expected_ignition_step}")
    if baseline_payload.get("tokenizer_sha256") != gate_payload.get("tokenizer_sha256"):
        raise ValueError("baseline and ignition checkpoints use different tokenizers")

    baseline_raw_config = baseline_payload.get("config", {})
    source_arch = baseline_raw_config.get("architecture", {})
    if source_arch.get("workspace_competition", False) or source_arch.get(
        "workspace_ignition", False
    ):
        raise ValueError("source baseline must have competition and ignition disabled")
    template = _config_from_checkpoint(
        args.config,
        baseline_payload,
        rate=args.ignition_target_rate,
        ignition_lambda=args.ignition_lambda,
        sequence_length=args.sequence_length,
    )
    competition_blocks = tuple(args.competition_blocks)
    if len(set(competition_blocks)) != 2:
        raise SystemExit("exactly two distinct competition source blocks are required")
    comp_arch = replace(
        template.architecture,
        workspace_competition=True,
        workspace_competition_blocks=competition_blocks,
        workspace_competition_top_k=args.competition_top_k,
        workspace_ignition=False,
    )
    combined_arch = replace(
        comp_arch,
        workspace_ignition=True,
        workspace_ignition_rate=args.ignition_target_rate,
        workspace_ignition_lambda=args.ignition_lambda,
    )
    comp_config = replace(template, architecture=comp_arch)
    combined_config = replace(template, architecture=combined_arch)

    tokenizer_path = args.tokenizer_path or Path(template.tokenizer_path)
    if not tokenizer_path.is_absolute():
        tokenizer_path = Path.cwd() / tokenizer_path
    tokenizer_path = tokenizer_path.resolve()
    if file_sha256(tokenizer_path) != baseline_payload.get("tokenizer_sha256"):
        raise ValueError("tokenizer differs from the paired checkpoints")
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.get_vocab_size() != template.vocab_size:
        raise ValueError("tokenizer vocabulary size differs from the baseline config")

    _, _, validation_stream = _streams(
        args.corpus_manifest,
        tokenizer,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        seed=args.seed,
        single_doc_windows=args.single_doc_windows,
    )
    validation_rows = [validation_stream.next_batch() for _ in range(args.evaluation_batches)]
    collator = LanguageCollator(tokenizer, max_length=args.sequence_length)
    baseline_state = baseline_payload["model"]
    gate_state = gate_payload["model"]
    gate_metadata = gate_payload.get("extra_state", {}).get("gate_metadata", {})
    baseline_digest = file_sha256(baseline_path)
    gate_source_digest = gate_metadata.get("source_checkpoint_sha256")
    if gate_source_digest and gate_source_digest != baseline_digest:
        raise ValueError("gate checkpoint was trained from a different baseline checkpoint")
    for name, value in baseline_state.items():
        if name not in gate_state or not torch.equal(value, gate_state[name]):
            raise ValueError(f"gate checkpoint modified baseline parameter {name}")
    gate_weight_names = (
        "backbone.parallel_workspace.Ws.weight",
        "backbone.parallel_workspace.Ws.bias",
    )
    if any(name not in gate_state for name in gate_weight_names):
        raise ValueError("ignition checkpoint is missing Ws parameters")

    metadata = {
        "baseline_checkpoint": str(baseline_path),
        "baseline_sha256": baseline_digest,
        "baseline_step": args.expected_baseline_step,
        "ignition_checkpoint": str(gate_path),
        "ignition_checkpoint_sha256": file_sha256(gate_path),
        "ignition_checkpoint_step": args.expected_ignition_step,
        "competition_blocks": list(competition_blocks),
        "competition_top_k": args.competition_top_k,
        "steps_per_arm": args.steps,
        "batch_size": args.batch_size,
        "sequence_length": args.sequence_length,
        "learning_rate": args.learning_rate,
        "ignition_target_rate": args.ignition_target_rate,
        "ignition_eval_rate": args.evaluation_rate,
        "evaluation_examples": sum(len(rows) for rows in validation_rows),
        "seed": args.seed,
        "frozen_parameters": "all baseline parameters",
    }

    # Measure the original checkpoint on the exact same held-out windows.
    baseline_arch = replace(
        template.architecture,
        workspace_competition=False,
        workspace_competition_blocks=(),
        workspace_ignition=False,
    )
    baseline_model = LanguageWorldModel(
        template.vocab_size,
        hidden_size=template.hidden_size,
        architecture=baseline_arch,
        pad_token_id=tokenizer.token_to_id("<pad>"),
    ).to(device=device, dtype=torch.float32)
    baseline_model.load_state_dict(baseline_state, strict=True)
    baseline_metrics = _evaluation_loss(baseline_model, validation_rows, collator, device)
    del baseline_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Arm A: freeze the baseline and learn only writer competition parameters.
    _seed(args.seed)
    comp_model = LanguageWorldModel(
        template.vocab_size,
        hidden_size=comp_config.hidden_size,
        architecture=comp_arch,
        pad_token_id=tokenizer.token_to_id("<pad>"),
    ).to(device=device, dtype=torch.float32)
    _copy_baseline_weights(comp_model, baseline_state, ignition=False)
    competition_names = (
        "backbone.parallel_workspace.competition_query.weight",
        "backbone.parallel_workspace.competition_key.weight",
    )
    named_comp = dict(comp_model.named_parameters())
    common_competition_init = {
        name: named_comp[name].detach().cpu().clone() for name in competition_names
    }
    _, comp_train_stream, _ = _streams(
        args.corpus_manifest,
        tokenizer,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        seed=args.seed,
        single_doc_windows=args.single_doc_windows,
    )
    arm_metadata = metadata | {"arm": "competition_only"}
    comp_optimizer = _train_arm(
        model=comp_model,
        trainable=[named_comp[name] for name in competition_names],
        config=comp_config,
        rows_stream=comp_train_stream,
        collator=collator,
        device=device,
        steps=args.steps,
        learning_rate=args.learning_rate,
        seed=args.seed,
        arm_dir=args.output_dir / "competition-only",
        checkpoint_every=args.checkpoint_every,
        log_every=args.log_every,
        tokenizer_path=tokenizer_path,
        metadata=arm_metadata,
    )
    comp_only_metrics = _evaluation_loss(comp_model, validation_rows, collator, device)
    del comp_optimizer, comp_train_stream, comp_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Arm B: same baseline and competition initialization, plus pretrained Ws.
    _seed(args.seed)
    combined_model = LanguageWorldModel(
        template.vocab_size,
        hidden_size=combined_config.hidden_size,
        architecture=combined_arch,
        pad_token_id=tokenizer.token_to_id("<pad>"),
    ).to(device=device, dtype=torch.float32)
    _copy_baseline_weights(combined_model, baseline_state, ignition=True)
    named_combined = dict(combined_model.named_parameters())
    with torch.no_grad():
        for name, value in common_competition_init.items():
            named_combined[name].copy_(value.to(device=device))
        for name in gate_weight_names:
            named_combined[name].copy_(gate_state[name].to(device=device))
    combined_trainable_names = (*competition_names, *gate_weight_names)
    _, combined_train_stream, _ = _streams(
        args.corpus_manifest,
        tokenizer,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        seed=args.seed,
        single_doc_windows=args.single_doc_windows,
    )
    combined_metadata = metadata | {"arm": "competition_plus_ignition"}
    _train_arm(
        model=combined_model,
        trainable=[named_combined[name] for name in combined_trainable_names],
        config=combined_config,
        rows_stream=combined_train_stream,
        collator=collator,
        device=device,
        steps=args.steps,
        learning_rate=args.learning_rate,
        seed=args.seed,
        arm_dir=args.output_dir / "competition-plus-ignition",
        checkpoint_every=args.checkpoint_every,
        log_every=args.log_every,
        tokenizer_path=tokenizer_path,
        metadata=combined_metadata,
    )
    combined_controls = _evaluate_workspace_ignition_controls(
        combined_model,
        validation_rows,
        collator,
        device,
        evaluation_rate=args.evaluation_rate,
    )

    modes = combined_controls["modes"]
    report = {
        "metadata": metadata,
        "baseline_frozen_reference": baseline_metrics,
        "competition_only": comp_only_metrics,
        "competition_plus_ignition": combined_controls,
        "comparisons": {
            "combined_salience_minus_competition_only": (
                modes["salience_topk"]["text_loss"] - comp_only_metrics["text_loss"]
            ),
            "combined_random_minus_competition_only": (
                modes["random_topk"]["text_loss"] - comp_only_metrics["text_loss"]
            ),
            "combined_always_open_minus_competition_only": (
                modes["always_open"]["text_loss"] - comp_only_metrics["text_loss"]
            ),
            "random_minus_salience": (
                modes["random_topk"]["text_loss"] - modes["salience_topk"]["text_loss"]
            ),
            "lowest_minus_salience": (
                modes["lowest_salience"]["text_loss"] - modes["salience_topk"]["text_loss"]
            ),
            "always_open_minus_salience": (
                modes["always_open"]["text_loss"] - modes["salience_topk"]["text_loss"]
            ),
        },
    }
    report_path = args.output_dir / "competition_ignition_pair_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("competition/ignition paired report=" + json.dumps(report, sort_keys=True), flush=True)
    print(f"wrote {report_path}", flush=True)


if __name__ == "__main__":
    main()
