"""Stream a Hugging Face text dataset into Initium's packed uint16 corpus format.

Example (Colab):
    python tools/build_streaming_hf_corpus.py \
        --dataset Zyphra/dclm-dedup \
        --tokenizer EleutherAI/gpt-neox-20b \
        --output /content/dclm_3b \
        --target-tokens 3000000000

Requires ``datasets``, ``transformers``, and ``tqdm``. Dataset rows are split
deterministically by document ID into train/validation/test at 98/1/1. Token
counts include one Initium ``<eos>`` marker after each retained document.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from array import array
from pathlib import Path

SPECIAL_TOKENS = (
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "<system>",
    "<user>",
    "<assistant>",
    "<tool>",
    "<turn_end>",
    "<state>",
    "<action>",
    "<memory>",
    "<refusal>",
)
SPLITS = ("train", "validation", "test")


def _split_for_id(doc_id: str) -> str:
    value = int.from_bytes(hashlib.sha256(doc_id.encode("utf-8")).digest()[:8], "big")
    fraction = value / 2**64
    if fraction < 0.98:
        return "train"
    if fraction < 0.99:
        return "validation"
    return "test"


def _stable_id(row: dict, text: str) -> str:
    value = row.get("id") or row.get("_id")
    return str(value) if value is not None else hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_ids(handle, ids: list[int], buffer: array) -> array:
    buffer.extend(ids)
    if len(buffer) >= 1_000_000:
        if sys.byteorder != "little":
            buffer.byteswap()
        buffer.tofile(handle)
        if sys.byteorder != "little":
            buffer.byteswap()
        buffer = array("H")
    return buffer


def _flush(handle, buffer: array) -> None:
    if buffer:
        if sys.byteorder != "little":
            buffer.byteswap()
        buffer.tofile(handle)


def build(
    dataset_name: str,
    tokenizer_name: str,
    output: Path,
    target_tokens: int,
    *,
    text_column: str,
    id_column: str,
    shuffle_buffer: int,
    seed: int,
    tokenize_batch_size: int,
    license_name: str,
    dataset_config: str | None,
    split_name: str,
):
    try:
        from datasets import load_dataset
        from tqdm.auto import tqdm
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Install dependencies first: pip install datasets transformers tqdm"
        ) from exc

    if target_tokens < 300:
        raise ValueError("target token count must be at least 300")
    if tokenize_batch_size < 1 or shuffle_buffer < 1:
        raise ValueError("batch size and shuffle buffer must be positive")

    output.mkdir(parents=True, exist_ok=True)
    tokenizer_dir = output / "tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("a fast Hugging Face tokenizer is required to export tokenizer.json")
    tokenizer.add_special_tokens(
        {
            "pad_token": "<pad>",
            "unk_token": "<unk>",
            "bos_token": "<bos>",
            "eos_token": "<eos>",
            "additional_special_tokens": [
                token
                for token in SPECIAL_TOKENS
                if token not in {"<pad>", "<unk>", "<bos>", "<eos>"}
            ],
        }
    )
    tokenizer.save_pretrained(tokenizer_dir)
    vocab_size = len(tokenizer)
    if vocab_size > 65_536:
        raise ValueError(f"tokenizer has {vocab_size} IDs; uint16 supports at most 65,536")
    if max(tokenizer.get_vocab().values()) >= 65_536:
        raise ValueError("tokenizer contains an ID outside the uint16 range")

    dataset_args = {"path": dataset_name, "split": split_name, "streaming": True}
    if dataset_config:
        dataset_args["name"] = dataset_config
    dataset = load_dataset(**dataset_args).shuffle(seed=seed, buffer_size=shuffle_buffer)

    targets = {
        "train": int(target_tokens * 0.98),
        "validation": int(target_tokens * 0.01),
        "test": target_tokens - int(target_tokens * 0.98) - int(target_tokens * 0.01),
    }
    token_root = output / "tokens"
    index_root = output / "document_index"
    token_root.mkdir(exist_ok=True)
    index_root.mkdir(exist_ok=True)
    handles = {name: (token_root / f"{name}.u16").open("wb") for name in SPLITS}
    indexes = {
        name: gzip.open(index_root / f"{name}.jsonl.gz", "wt", encoding="utf-8") for name in SPLITS
    }
    buffers = {name: array("H") for name in SPLITS}
    counts = {name: 0 for name in SPLITS}
    docs = {name: 0 for name in SPLITS}
    token_offset = {name: 0 for name in SPLITS}
    batch_rows: list[tuple[str, str, str]] = []
    progress = tqdm(total=target_tokens, unit="tokens", dynamic_ncols=True)

    def consume_batch():
        if not batch_rows:
            return
        texts = [row[1] for row in batch_rows]
        encoded = tokenizer(texts, add_special_tokens=False, return_attention_mask=False)[
            "input_ids"
        ]
        for (doc_id, _text, source_split), ids in zip(batch_rows, encoded):
            split = source_split
            remaining = targets[split] - counts[split]
            if remaining <= 0:
                continue
            if not ids:
                continue
            ids = list(ids)
            ids.append(tokenizer.eos_token_id)
            if len(ids) > remaining:
                ids = ids[:remaining]
                ids[-1] = tokenizer.eos_token_id
            if min(ids) < 0 or max(ids) >= 65_536:
                raise ValueError("token ID outside uint16 range")
            offset = token_offset[split]
            buffers[split] = _write_ids(handles[split], ids, buffers[split])
            token_offset[split] += len(ids)
            counts[split] += len(ids)
            docs[split] += 1
            indexes[split].write(
                json.dumps(
                    {
                        "doc_id": doc_id,
                        "source": dataset_name,
                        "license": license_name,
                        "token_offset": offset,
                        "token_count": len(ids),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            progress.update(len(ids))
        batch_rows.clear()

    # Batch size is bounded even when source documents are unusually long.
    try:
        for row in dataset:
            text = row.get(text_column, "")
            if not isinstance(text, str) or not text.strip():
                continue
            doc_id = _stable_id({"id": row.get(id_column)}, text)
            split = _split_for_id(doc_id)
            if counts[split] >= targets[split]:
                continue
            batch_rows.append((doc_id, text, split))
            if len(batch_rows) >= tokenize_batch_size:
                consume_batch()
                if all(counts[name] >= targets[name] for name in SPLITS):
                    break
        if not all(counts[name] >= targets[name] for name in SPLITS):
            consume_batch()
    finally:
        for name in SPLITS:
            _flush(handles[name], buffers[name])
            handles[name].close()
            indexes[name].close()
        progress.close()

    if not all(counts[name] == targets[name] for name in SPLITS):
        raise RuntimeError(f"dataset ended before split targets were met: {counts} of {targets}")

    manifest = {
        "schema_version": 2,
        "token_format": "uint16-little-endian-flat-v1",
        "dataset": dataset_name,
        "dataset_config": dataset_config,
        "dataset_split": split_name,
        "dataset_license": license_name,
        "split_policy": "sha256(document id), 98/1/1; exact per-split token budgets",
        "tokenizer": {
            "name": tokenizer_name,
            "path": "tokenizer/tokenizer.json",
            "vocab_size": vocab_size,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        },
        "tokenizer_path": "tokenizer/tokenizer.json",
        "packed_tokens": {name: f"tokens/{name}.u16" for name in SPLITS},
        "document_index": {name: f"document_index/{name}.jsonl.gz" for name in SPLITS},
        "token_counts": {f"{name}_tokens": counts[name] for name in SPLITS},
        "document_counts": docs,
        "target_tokens": target_tokens,
        "shuffle_seed": seed,
        "shuffle_buffer": shuffle_buffer,
    }
    (output / "corpus_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    for name in SPLITS:
        expected = counts[name] * 2
        actual = (token_root / f"{name}.u16").stat().st_size
        if actual != expected:
            raise RuntimeError(f"{name}: expected {expected} bytes, found {actual}")
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Zyphra/dclm-dedup")
    parser.add_argument("--dataset-config")
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--id-column", default="id")
    parser.add_argument("--tokenizer", default="EleutherAI/gpt-neox-20b")
    parser.add_argument("--output", type=Path, default=Path("/content/dclm_3b"))
    parser.add_argument("--target-tokens", type=int, default=3_000_000_000)
    parser.add_argument("--shuffle-buffer", type=int, default=10_000)
    parser.add_argument("--tokenize-batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--license", default="CC-BY-4.0")
    args = parser.parse_args()
    build(
        args.dataset,
        args.tokenizer,
        args.output,
        args.target_tokens,
        text_column=args.text_column,
        id_column=args.id_column,
        shuffle_buffer=args.shuffle_buffer,
        seed=args.seed,
        tokenize_batch_size=args.tokenize_batch_size,
        license_name=args.license,
        dataset_config=args.dataset_config,
        split_name=args.dataset_split,
    )


if __name__ == "__main__":
    main()
