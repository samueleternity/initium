"""Convert OpenAssistant/oasst1 message trees to Initium dialogue JSONL.

Requires ``datasets``. Keeps English, non-deleted, positively reviewed,
non-synthetic messages from the dataset's supplied train/validation splits.
Each root-to-assistant-leaf branch becomes one conversation row.

Example:
    python tools/build_oasst_dialogue.py /content/language-dialogue/oasst1.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def _keep_message(row: dict, language: str) -> bool:
    if row.get("lang") != language:
        return False
    if row.get("deleted") is True or row.get("review_result") is False:
        return False
    if row.get("synthetic") is True:
        return False
    if row.get("tree_state") not in (None, "ready_for_export"):
        return False
    role = row.get("role")
    return role in {"prompter", "assistant"} and bool(str(row.get("text", "")).strip())


def _conversation_rows(rows: list[dict], split: str, language: str):
    messages = {row["message_id"]: row for row in rows if _keep_message(row, language)}
    children: dict[str, list[dict]] = defaultdict(list)
    roots = []
    for row in messages.values():
        parent_id = row.get("parent_id")
        if parent_id is None:
            roots.append(row)
        elif parent_id in messages:
            children[parent_id].append(row)

    emitted = set()

    def walk(node: dict, path: list[dict]):
        next_path = [*path, node]
        descendants = children.get(node["message_id"], [])
        if not descendants:
            if node.get("role") != "assistant":
                return
            turns = [
                {
                    "role": "user" if item["role"] == "prompter" else "assistant",
                    "content": str(item["text"]).strip(),
                }
                for item in next_path
            ]
            if not any(turn["role"] == "assistant" for turn in turns):
                return
            leaf_id = node["message_id"]
            key = (node.get("message_tree_id", node["message_id"]), leaf_id)
            if key in emitted:
                return
            emitted.add(key)
            yield {
                "conversation_id": f"oasst1:{key[0]}:{leaf_id}",
                "split": split,
                "turns": turns,
                "metadata": {
                    "source": "OpenAssistant/oasst1",
                    "license": "Apache-2.0",
                    "language": language,
                    "message_tree_id": key[0],
                    "leaf_message_id": leaf_id,
                },
            }
            return
        for child in descendants:
            yield from walk(child, next_path)

    for root in roots:
        if root.get("role") == "prompter":
            yield from walk(root, [])


def build(output: Path, *, dataset_name: str, language: str):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install the dataset dependency first: pip install datasets") from exc

    dataset = load_dataset(dataset_name)
    absent = {"train", "validation"} - set(dataset)
    if absent:
        raise ValueError(f"dataset is missing required splits: {sorted(absent)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "validation": 0}
    with output.open("w", encoding="utf-8") as sink:
        for split in ("train", "validation"):
            rows = list(dataset[split])
            for conversation in _conversation_rows(rows, split, language):
                sink.write(json.dumps(conversation, ensure_ascii=False) + "\n")
                counts[split] += 1
    if not counts["train"] or not counts["validation"]:
        raise RuntimeError(f"conversion produced an empty split: {counts}")
    print(
        json.dumps(
            {
                "output": str(output),
                "language": language,
                "conversations": counts,
                "license": "Apache-2.0",
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", default="OpenAssistant/oasst1")
    parser.add_argument("--language", default="en")
    args = parser.parse_args()
    build(args.output, dataset_name=args.dataset, language=args.language)


if __name__ == "__main__":
    main()
