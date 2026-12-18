"""Build synthetic delayed key/value recall examples for the language workspace.

Example:
  python tools/build_workspace_key_value.py --tokenizer data/language/tokenizer.json \
      --output-dir data/language/workspace-kv --pairs 16 --min-delay 256 --max-delay 1024
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
from pathlib import Path

from tokenizers import Tokenizer


def _lexical_token_ids(tokenizer, limit: int):
    special_ids = {
        tokenizer.token_to_id(token)
        for token in (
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
    }
    found = []
    for token_id in range(tokenizer.get_vocab_size()):
        if token_id in special_ids:
            continue
        surface = tokenizer.decode([token_id]).strip()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,17}", surface):
            continue
        plain = tokenizer.encode(surface, add_special_tokens=False).ids
        spaced = tokenizer.encode(" " + surface, add_special_tokens=False).ids
        if plain == [token_id] or spaced == [token_id]:
            found.append((token_id, surface))
        if len(found) >= limit:
            break
    if len(found) < limit:
        raise ValueError(
            f"tokenizer provides only {len(found)} verified single-token words; need {limit}"
        )
    return found


def _make_row(
    rng,
    token_pools,
    markers,
    *,
    pairs: int,
    min_delay: int,
    max_delay: int,
    split: str,
    example_id: int,
):
    keys, values, noise = token_pools
    selected_keys = rng.sample(keys, pairs)
    selected_values = rng.sample(values, pairs)
    pair_order = list(range(pairs))
    rng.shuffle(pair_order)
    target_index = rng.randrange(pairs)
    target_pair = pair_order[target_index]
    tokens = [markers["bos"]]
    value_positions_by_pair = {}
    for pair_index in pair_order:
        tokens.extend((markers["memory"], selected_keys[pair_index], markers["action"]))
        value_positions_by_pair[pair_index] = len(tokens)
        tokens.append(selected_values[pair_index])
    filler_count = rng.randint(min_delay, max_delay)
    tokens.extend(rng.choices(noise, k=filler_count))
    tokens.append(markers["user"])
    query_position = len(tokens)
    tokens.append(selected_keys[target_pair])
    tokens.append(markers["assistant"])
    answer_position = len(tokens)
    answer_id = selected_values[target_pair]
    tokens.extend((answer_id, markers["turn_end"]))
    value_positions = [value_positions_by_pair[pair_index] for pair_index in pair_order]
    return {
        "split": split,
        "example_id": example_id,
        "input_ids": tokens,
        "query_position": query_position,
        "value_positions": value_positions,
        "target_index": target_index,
        "answer_position": answer_position,
        "answer_token_id": answer_id,
        "delay_tokens": query_position - value_positions[target_index],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-examples", type=int, default=20_000)
    parser.add_argument("--validation-examples", type=int, default=2_000)
    parser.add_argument("--test-examples", type=int, default=2_000)
    parser.add_argument(
        "--pairs", type=int, default=16, help="distinct key/value bindings per example; >=2"
    )
    parser.add_argument(
        "--min-delay",
        type=int,
        default=256,
        help="minimum filler tokens between bindings and the query",
    )
    parser.add_argument("--max-delay", type=int, default=1024)
    parser.add_argument("--max-sequence-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.train_examples, args.validation_examples, args.test_examples) < 1:
        raise SystemExit("each split must contain at least one example")
    if args.pairs < 2 or args.min_delay < 1 or args.max_delay < args.min_delay:
        raise SystemExit("pairs must be >=2 and delay bounds must be positive and ordered")
    worst_length = 1 + 4 * args.pairs + args.max_delay + 5
    if worst_length > args.max_sequence_tokens:
        raise SystemExit(
            f"maximum generated length {worst_length} exceeds "
            f"--max-sequence-tokens {args.max_sequence_tokens}"
        )
    tokenizer_path = args.tokenizer.resolve()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    markers = {
        name: tokenizer.token_to_id(token)
        for name, token in {
            "bos": "<bos>",
            "memory": "<memory>",
            "action": "<action>",
            "user": "<user>",
            "assistant": "<assistant>",
            "turn_end": "<turn_end>",
        }.items()
    }
    if any(token_id is None for token_id in markers.values()):
        raise SystemExit("tokenizer is missing one or more required language special tokens")
    needed = 3 * args.pairs + 128
    lexical = _lexical_token_ids(tokenizer, needed)
    keys = [token_id for token_id, _ in lexical[: args.pairs]]
    values = [token_id for token_id, _ in lexical[args.pairs : 2 * args.pairs]]
    noise = [token_id for token_id, _ in lexical[2 * args.pairs :]]
    if len(set(keys + values)) != 2 * args.pairs:
        raise SystemExit("failed to construct distinct single-token key and value vocabularies")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    counts = {
        "train": args.train_examples,
        "validation": args.validation_examples,
        "test": args.test_examples,
    }
    example_id = 0
    for split, count in counts.items():
        path = args.output_dir / f"{split}.jsonl.gz"
        lengths, delays = [], []
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as output:
            for _ in range(count):
                row = _make_row(
                    rng,
                    (keys, values, noise),
                    markers,
                    pairs=args.pairs,
                    min_delay=args.min_delay,
                    max_delay=args.max_delay,
                    split=split,
                    example_id=example_id,
                )
                if len(row["input_ids"]) > args.max_sequence_tokens:
                    raise RuntimeError("generated row exceeded validated maximum length")
                lengths.append(len(row["input_ids"]))
                delays.append(row["delay_tokens"])
                output.write(json.dumps(row, separators=(",", ":")) + "\n")
                example_id += 1
        print(
            f"{split}: {count:,} examples, mean length={sum(lengths) / len(lengths):.1f}, "
            f"mean key/value delay={sum(delays) / len(delays):.1f}, file={path}"
        )
    digest = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 1,
        "task": "cue-selected-delayed-key-value-retrieval",
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_sha256": digest,
        "seed": args.seed,
        "pairs_per_example": args.pairs,
        "filler_tokens": {"min": args.min_delay, "max": args.max_delay},
        "max_sequence_tokens": args.max_sequence_tokens,
        "counts": counts,
        "files": {split: f"{split}.jsonl.gz" for split in counts},
        "objective": (
            "answer-only next-token supervision plus contrastive retrieval from the "
            "workspace readout computed before the cue token is written"
        ),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"manifest: {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
