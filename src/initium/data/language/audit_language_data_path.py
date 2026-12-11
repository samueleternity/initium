"""Check that a language checkpoint matches the corpus and tokenizer being used."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from initium.data.language.checkpoint import file_sha256
from initium.data.language.tokenizer import load_tokenizer


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus-manifest", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    return parser.parse_args()


def _split_paths(manifest: dict, root: Path):
    token_format = manifest.get("token_format", "jsonl")
    if token_format == "uint16-little-endian-flat-v1":
        packed = manifest.get("packed_tokens", {})
        return token_format, {
            split: [root / packed[split]] for split in ("train", "validation")
            if split in packed
        }
    if token_format == "jsonl":
        shards = manifest.get("shards", {})
        return token_format, {
            split: [root / path for path in shards.get(split, [])]
            for split in ("train", "validation") if shards.get(split)
        }
    raise ValueError(f"unsupported corpus token format {token_format!r}")


def main():
    args = _parse_args()
    checkpoint_path = args.checkpoint.resolve()
    manifest_path = args.corpus_manifest.resolve()
    tokenizer_path = args.tokenizer_path.resolve()
    payload = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported language checkpoint schema")
    config = payload.get("config", {})
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_hash = file_sha256(manifest_path)
    tokenizer_hash = file_sha256(tokenizer_path)
    tokenizer = load_tokenizer(tokenizer_path)
    mismatches = []
    checks = {}

    saved_manifest_hash = config.get("corpus_manifest_sha256")
    checks["corpus_manifest"] = {
        "saved_sha256": saved_manifest_hash,
        "current_sha256": manifest_hash,
        "match": saved_manifest_hash == manifest_hash if saved_manifest_hash else None,
    }
    if saved_manifest_hash and saved_manifest_hash != manifest_hash:
        mismatches.append("corpus manifest hash differs from the checkpoint")
    if not saved_manifest_hash:
        mismatches.append("checkpoint does not record a corpus manifest hash")

    saved_tokenizer_hash = payload.get("tokenizer_sha256")
    checks["tokenizer"] = {
        "saved_sha256": saved_tokenizer_hash,
        "current_sha256": tokenizer_hash,
        "match": saved_tokenizer_hash == tokenizer_hash if saved_tokenizer_hash else None,
        "vocab_size": tokenizer.get_vocab_size(),
        "checkpoint_vocab_size": config.get("vocab_size"),
    }
    if saved_tokenizer_hash and saved_tokenizer_hash != tokenizer_hash:
        mismatches.append("tokenizer hash differs from the checkpoint")
    if config.get("vocab_size") is not None and config["vocab_size"] != tokenizer.get_vocab_size():
        mismatches.append("tokenizer vocabulary size differs from the checkpoint config")

    token_format, split_paths = _split_paths(manifest, manifest_path.parent)
    input_hashes = config.get("input_hashes", {})
    saved_train_hashes = input_hashes.get("text")
    saved_validation_hashes = config.get("validation_text_hashes")
    actual_train_hashes = [file_sha256(path) for path in split_paths.get("train", [])]
    actual_validation_hashes = [
        file_sha256(path) for path in split_paths.get("validation", [])
    ]
    checks["text_data"] = {
        "format": token_format,
        "train_paths": [str(path) for path in split_paths.get("train", [])],
        "validation_paths": [str(path) for path in split_paths.get("validation", [])],
        "saved_train_sha256": saved_train_hashes,
        "current_train_sha256": actual_train_hashes,
        "train_match": saved_train_hashes == actual_train_hashes
        if saved_train_hashes is not None else None,
        "saved_validation_sha256": saved_validation_hashes,
        "current_validation_sha256": actual_validation_hashes,
        "validation_match": saved_validation_hashes == actual_validation_hashes
        if saved_validation_hashes is not None else None,
    }
    if saved_train_hashes is None or saved_validation_hashes is None:
        mismatches.append("checkpoint does not record both text split hashes")
    else:
        if saved_train_hashes != actual_train_hashes:
            mismatches.append("training text shard hashes differ from the checkpoint")
        if saved_validation_hashes != actual_validation_hashes:
            mismatches.append("validation text shard hashes differ from the checkpoint")

    if token_format == "uint16-little-endian-flat-v1":
        token_counts = manifest.get("token_counts", {})
        size_checks = {}
        for split, paths in split_paths.items():
            key = f"{split}_tokens"
            expected_bytes = int(token_counts[key]) * 2 if key in token_counts else None
            actual_bytes = paths[0].stat().st_size
            size_checks[split] = {
                "manifest_tokens": token_counts.get(key),
                "expected_bytes": expected_bytes,
                "actual_bytes": actual_bytes,
                "size_match": expected_bytes == actual_bytes if expected_bytes else None,
            }
            if expected_bytes is None or expected_bytes != actual_bytes:
                mismatches.append(f"packed {split} token count does not match file size")
        checks["packed_file_sizes"] = size_checks

    report = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": payload.get("step"),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "saved_single_doc_windows": config.get("single_doc_windows"),
        "checks": checks,
        "mismatches": mismatches,
        "data_path_verified": not mismatches,
    }
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
