"""Evaluate a trained ignition gate at a fixed, exact firing budget."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from initium.data.language.checkpoint import file_sha256
from initium.data.language.collators import LanguageCollator
from initium.data.language.model import LanguageWorldModel
from initium.data.language.tokenizer import load_tokenizer
from initium.data.language.train import _evaluate_workspace_ignition_controls
from initium.data.language.train_workspace_ignition_gate import (
    _config_from_checkpoint,
    _streams,
)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="gate-only checkpoint produced by train_workspace_ignition_gate",
    )
    parser.add_argument("--corpus-manifest", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--evaluation-rate",
        type=float,
        default=0.1,
        help="fraction of valid tokens opened for top/random/bottom controls",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--evaluation-batches", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--single-doc-windows", action="store_true")
    return parser.parse_args()


def main():
    args = _parse_args()
    if not 0.0 < args.evaluation_rate < 1.0:
        raise SystemExit("--evaluation-rate must be between 0 and 1")
    if min(args.batch_size, args.evaluation_batches) < 1:
        raise SystemExit("batch size and evaluation batches must be positive")

    checkpoint_path = args.checkpoint.resolve()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != 1 or "model" not in payload:
        raise ValueError("unsupported or incomplete language checkpoint")
    saved_config = payload.get("config", {})
    checkpoint_step = int(payload.get("step", -1))
    saved_architecture = saved_config.get("architecture", {})
    if not saved_architecture.get("workspace_ignition", False):
        raise ValueError("checkpoint config does not enable workspace ignition")
    config = _config_from_checkpoint(
        args.config,
        payload,
        rate=float(saved_architecture.get("workspace_ignition_rate", 0.1)),
        ignition_lambda=float(saved_architecture.get("workspace_ignition_lambda", 0.1)),
        sequence_length=args.sequence_length,
    )

    tokenizer_path = args.tokenizer_path or Path(config.tokenizer_path)
    if not tokenizer_path.is_absolute():
        tokenizer_path = Path.cwd() / tokenizer_path
    tokenizer_path = tokenizer_path.resolve()
    if payload.get("tokenizer_sha256") and (
        file_sha256(tokenizer_path) != payload["tokenizer_sha256"]
    ):
        raise ValueError("tokenizer differs from the gate checkpoint tokenizer")
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError("tokenizer vocabulary size differs from the checkpoint config")

    _, _, validation_stream = _streams(
        args.corpus_manifest,
        tokenizer,
        batch_size=args.batch_size,
        sequence_length=config.max_sequence_tokens,
        seed=args.seed,
        single_doc_windows=args.single_doc_windows,
    )
    validation_rows = [validation_stream.next_batch() for _ in range(args.evaluation_batches)]
    collator = LanguageCollator(tokenizer, max_length=config.max_sequence_tokens)
    device = torch.device(args.device)
    model = LanguageWorldModel(
        config.vocab_size,
        hidden_size=config.hidden_size,
        architecture=config.architecture,
        pad_token_id=tokenizer.token_to_id("<pad>"),
    ).to(device=device, dtype=torch.float32)
    model.load_state_dict(payload["model"], strict=True)
    del payload

    controls = _evaluate_workspace_ignition_controls(
        model,
        validation_rows,
        collator,
        device,
        evaluation_rate=args.evaluation_rate,
    )
    modes = controls["modes"]
    report = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "checkpoint_step": checkpoint_step,
        "corpus_manifest": str(args.corpus_manifest.resolve()),
        "corpus_manifest_sha256": file_sha256(args.corpus_manifest),
        "evaluation_examples": sum(len(rows) for rows in validation_rows),
        "evaluation_batches": len(validation_rows),
        "batch_size": args.batch_size,
        "sequence_length": config.max_sequence_tokens,
        "evaluation_rate": args.evaluation_rate,
        "controls": controls,
        "comparisons": {
            "random_minus_salience_text_loss": (
                modes["random_topk"]["text_loss"] - modes["salience_topk"]["text_loss"]
            ),
            "lowest_minus_salience_text_loss": (
                modes["lowest_salience"]["text_loss"] - modes["salience_topk"]["text_loss"]
            ),
            "always_open_minus_salience_text_loss": (
                modes["always_open"]["text_loss"] - modes["salience_topk"]["text_loss"]
            ),
            "always_closed_minus_salience_text_loss": (
                modes["always_closed"]["text_loss"] - modes["salience_topk"]["text_loss"]
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        "workspace ignition fixed-rate evaluation=" + json.dumps(report, sort_keys=True), flush=True
    )
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
