"""Inference diagnostics for language checkpoints: layer ablation and workspace use.

Run with ``python -m initium.data.language.diagnose_language_checkpoint``.
The report is descriptive: layer specialization is inferred from which
task-specific losses worsen when each dynamically discovered layer is bypassed.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from dataclasses import fields
from pathlib import Path

import torch
import torch.nn.functional as F

from initium.data.language.batch_stream import JsonlBatchStream
from initium.data.language.checkpoint import file_sha256
from initium.data.language.collators import LanguageCollator
from initium.data.language.config import ArchitectureConfig, LanguageRunConfig, LossWeights
from initium.data.language.model import LanguageWorldModel
from initium.data.language.packed_stream import PackedTokenBatchStream
from initium.data.language.tokenizer import load_tokenizer
from initium.data.language.train import _forward_loss


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="checkpoint file or directory of language checkpoint files",
    )
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument(
        "--corpus-manifest",
        type=Path,
        help="text validation source; manifest token format may be JSONL or packed",
    )
    parser.add_argument(
        "--config",
        "--validation-config",
        dest="validation_config",
        type=Path,
        help="fallback resolved run config for legacy checkpoints without config",
    )
    parser.add_argument(
        "--world-data-dir",
        type=Path,
        help="directory containing validation-split transitions.jsonl and logic.jsonl",
    )
    parser.add_argument("--dialogue-jsonl", type=Path, nargs="+")
    parser.add_argument("--dialogue-validation-jsonl", dest="dialogue_jsonl_legacy", type=Path)
    parser.add_argument("--logic-validation-jsonl", type=Path)
    parser.add_argument("--transition-validation-jsonl", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--batches", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2701)
    parser.add_argument(
        "--max-layers", type=int, help="optional cap for quick runs; default evaluates every layer"
    )
    parser.add_argument("--probe-epochs", type=int, default=80)
    parser.add_argument("--probe-max-examples", type=int, default=2048)
    return parser.parse_args()


def _payload_model_state(payload):
    for key in ("model", "model_state_dict", "state_dict"):
        value = payload.get(key)
        if isinstance(value, dict) and value and all(torch.is_tensor(v) for v in value.values()):
            return value
    if payload and all(torch.is_tensor(v) for v in payload.values()):
        return payload
    raise ValueError("checkpoint contains no recognizable model state dictionary")


def _config_from_payload(payload, fallback_path):
    raw = payload.get("config") or payload.get("run_config")
    if not isinstance(raw, dict):
        if fallback_path is None:
            raise ValueError("legacy checkpoint has no run config; supply --validation-config")
        return LanguageRunConfig.load(fallback_path), {}
    architecture_raw = dict(raw.get("architecture", {}))
    for key in (
        "neuromod_combine",
        "neuromod_groups",
        "modulation_targets",
        "modulation_blocks",
        "workspace_moe_broadcast_blocks",
        "workspace_broadcast_blocks",
        "workspace_competition_blocks",
        "workspace_feedback_broadcast_blocks",
    ):
        if key in architecture_raw:
            architecture_raw[key] = tuple(architecture_raw[key])
    architecture_fields = {item.name for item in fields(ArchitectureConfig)}
    unknown_architecture = set(architecture_raw) - architecture_fields
    if unknown_architecture:
        warnings.warn(
            f"ignoring legacy config fields unknown to this evaluator: "
            f"{sorted(unknown_architecture)}",
            RuntimeWarning,
            stacklevel=2,
        )
        architecture_raw = {
            key: value for key, value in architecture_raw.items() if key in architecture_fields
        }
    if "workspace_intermediate_write_stages" in architecture_raw:
        architecture_raw["workspace_intermediate_write_stages"] = tuple(
            tuple(stage) for stage in architecture_raw["workspace_intermediate_write_stages"]
        )
    architecture = ArchitectureConfig(**architecture_raw)
    root_names = {
        item.name
        for item in fields(LanguageRunConfig)
        if item.name not in {"architecture", "loss_weights"}
    }
    root = {key: value for key, value in raw.items() if key in root_names}
    loss_raw = raw.get("loss_weights", {})
    loss_fields = {item.name for item in fields(LossWeights)}
    loss_raw = {key: value for key, value in loss_raw.items() if key in loss_fields}
    return LanguageRunConfig(
        **root,
        architecture=architecture,
        loss_weights=LossWeights(**loss_raw),
    ), raw


def _rows_from_path(path, batch_size, seed, batches, split="validation"):
    stream = JsonlBatchStream([path], batch_size=batch_size, seed=seed, split=split)
    return [stream.next_batch() for _ in range(batches)]


def _text_rows(manifest_path, batch_size, sequence_length, seed, batches, eos_id):
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = manifest_path.parent
    if manifest.get("token_format", "jsonl") == "uint16-little-endian-flat-v1":
        packed = manifest.get("packed_tokens", {})
        token_count = manifest.get("token_counts", {}).get("validation_tokens")
        if "validation" not in packed or not token_count:
            raise ValueError("corpus manifest lacks packed validation tokens")
        stream = PackedTokenBatchStream(
            root / packed["validation"],
            token_count=int(token_count),
            batch_size=batch_size,
            sequence_length=sequence_length,
            seed=seed,
            eos_id=eos_id,
        )
    else:
        paths = [root / name for name in manifest.get("shards", {}).get("validation", [])]
        if not paths:
            raise ValueError("corpus manifest lacks JSONL validation shards")
        stream = JsonlBatchStream(paths, batch_size=batch_size, seed=seed, split="validation")
    return [stream.next_batch() for _ in range(batches)]


def _score(model, collator, tokenizer, device, objective, rows):
    total, count = 0.0, 0
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for batch_rows in rows:
                result = _forward_loss(
                    model,
                    collator,
                    tokenizer,
                    device,
                    objective,
                    batch_rows,
                    split="validation",
                )
                loss = getattr(result, objective)
                if loss is None:
                    continue
                if objective == "text":
                    batch = collator.text(batch_rows)
                    weight = int(batch["labels"][:, 1:].ne(-100).sum())
                elif objective == "dialogue":
                    from initium.data.language.train import _make_dialogues

                    encoded = _make_dialogues(
                        batch_rows, tokenizer, collator.max_length, split="validation"
                    )
                    batch = collator.dialogue(encoded)
                    weight = int(batch["labels"][:, 1:].ne(-100).sum())
                elif objective == "transition":
                    weight = int(collator.transition(batch_rows)["valid"].sum())
                else:
                    weight = len(batch_rows)
                total += float(loss) * weight
                count += weight
    finally:
        model.train(was_training)
    return {"loss": total / max(count, 1), "weight": count}


def _layer_modules(model):
    backbone = model.backbone.backbone
    blocks = getattr(backbone, "blocks", None)
    if blocks is None:
        raise ValueError("checkpoint backbone exposes no dynamically enumerable block stack")
    return backbone, list(blocks)


def _activation_features(model, collator, tokenizer, device, task, rows, *, batch_size=8):
    """Collect frozen layer activations pooled over valid tokens per example."""
    from initium.data.language.train import _make_dialogues

    blocks = list(model.backbone.backbone.blocks)
    captured = [[] for _ in blocks]
    handles = []
    for index, block in enumerate(blocks):
        handles.append(
            block.register_forward_hook(
                lambda _module, _inputs, output, i=index: (
                    captured[i].append(output.detach().float().mean(dim=1).cpu())
                    if torch.is_tensor(output) and output.ndim == 3
                    else None
                )
            )
        )
    labels = []
    try:
        with torch.inference_mode():
            if task not in {"logic", "transition", "dialogue", "text"}:
                return None, None
            for start in range(0, len(rows), max(1, batch_size)):
                sample = rows[start : start + max(1, batch_size)]
                if task == "logic":
                    batch = collator.logic(sample)
                    model.encode(batch["input_ids"].to(device))
                    labels.extend(batch["labels"].long().tolist())
                elif task == "transition":
                    batch = collator.transition(sample)
                    model.encode(batch["before_ids"].to(device))
                    model.encode(batch["after_ids"].to(device))
                    labels.extend(batch["valid"].long().tolist())
                elif task == "dialogue":
                    encoded = _make_dialogues(
                        sample, tokenizer, collator.max_length, split="validation"
                    )
                    if not encoded:
                        continue
                    batch = collator.dialogue(encoded)
                    model.encode(batch["input_ids"].to(device))
                    assistant_fraction = batch["labels"].ne(-100).float().mean(dim=1)
                    labels.extend(assistant_fraction.gt(0.5).long().tolist())
                else:
                    batch = collator.text(sample)
                    ids = batch["input_ids"]
                    model.encode(ids.to(device))
                    punctuation = set(".,!?;:")
                    labels.extend(
                        int(
                            any(
                                any(
                                    ch in punctuation
                                    for ch in (tokenizer.id_to_token(int(tok)) or "")
                                )
                                for tok in row
                                if int(tok) >= 0
                            )
                        )
                        for row in ids
                    )
    finally:
        for handle in handles:
            handle.remove()
    features = []
    for layer_chunks in captured:
        if not layer_chunks:
            features.append(None)
        elif task == "transition" and len(layer_chunks) >= 2:
            before = layer_chunks[0::2]
            after = layer_chunks[1::2]
            paired = [
                (
                    left[: min(left.shape[0], right.shape[0])]
                    + right[: min(left.shape[0], right.shape[0])]
                )
                * 0.5
                for left, right in zip(before, after)
            ]
            features.append(torch.cat(paired, dim=0))
        else:
            features.append(torch.cat(layer_chunks, dim=0))
    if features:
        count = min(
            [len(labels), *(feature.shape[0] for feature in features if feature is not None)]
        )
        labels = labels[:count]
        features = [feature[:count] if feature is not None else None for feature in features]
    return features, labels


def _linear_probe(features, labels, *, epochs, seed):
    """Fit a capacity-limited linear classifier and shuffled-label control."""
    if features is None or not labels:
        return None
    x = features.float()
    y = torch.as_tensor(labels, dtype=torch.long)
    n = min(x.shape[0], y.shape[0])
    x, y = x[:n], y[:n]
    raw_classes, y = torch.unique(y, sorted=True, return_inverse=True)
    # Balance the probe panel so majority-class accuracy cannot masquerade
    # as decodability, especially for simple linguistic-form labels.
    class_indices = [
        torch.nonzero(y == index, as_tuple=False).flatten() for index in range(raw_classes.numel())
    ]
    supported = [indices for indices in class_indices if indices.numel()]
    if len(supported) >= 2:
        balanced_count = min(indices.numel() for indices in supported)
        generator = torch.Generator().manual_seed(seed)
        selected = torch.cat(
            [
                indices[torch.randperm(indices.numel(), generator=generator)[:balanced_count]]
                for indices in supported
            ]
        )
        selected = selected[torch.randperm(selected.numel(), generator=generator)]
        x, y = x[selected], y[selected]
    classes = raw_classes
    y = torch.searchsorted(classes, y)
    n = x.shape[0]
    if n < 8 or classes.numel() < 2:
        return {
            "examples": n,
            "classes": int(classes.numel()),
            "status": "insufficient_class_support",
        }
    split = max(1, int(n * 0.8))
    if split >= n:
        split = n - 1
    mean, std = x[:split].mean(0), x[:split].std(0).clamp_min(1e-5)
    x = ((x - mean) / std).clamp(-10, 10)
    train_x, test_x = x[:split], x[split:]
    train_y, test_y = y[:split], y[split:]
    generator = torch.Generator().manual_seed(seed)

    def fit_score(targets):
        layer = torch.nn.Linear(x.shape[-1], int(classes.numel()))
        optimizer = torch.optim.AdamW(layer.parameters(), lr=0.03, weight_decay=0.01)
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(layer(train_x), targets)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            predictions = layer(test_x).argmax(-1)
            return float(predictions.eq(test_y).float().mean())

    real_accuracy = fit_score(train_y)
    shuffled_train = train_y[torch.randperm(len(train_y), generator=generator)]
    control_accuracy = fit_score(shuffled_train)
    return {
        "examples": n,
        "train_examples": split,
        "test_examples": n - split,
        "classes": int(classes.numel()),
        "accuracy": real_accuracy,
        "shuffled_label_control_accuracy": control_accuracy,
        "selectivity": real_accuracy - control_accuracy,
    }


def _activation_patch_test(model, collator, tokenizer, device, task, rows, layer):
    """Cross-patch layer outputs between task examples with distinct labels."""
    if task not in {"logic", "transition"}:
        return None
    block = model.backbone.backbone.blocks[layer]
    if task == "logic":
        batch = collator.logic(rows)
        inputs = batch["input_ids"]
        labels = batch["labels"].tolist()
    else:
        batch = collator.transition(rows)
        inputs = batch["before_ids"]
        labels = batch["action_ids"].tolist()
    pair = None
    if task == "logic":
        # Match on world state; vary the logical query/answer label.
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                if labels[i] != labels[j] and rows[i].get("state_id") == rows[j].get("state_id"):
                    pair = (i, j)
                    break
            if pair is not None:
                break
    else:
        # The transition file has no matched counterfactual pairs.
        return {"status": "requires_matched_before_state_counterfactuals"}
    if pair is None:
        return {"status": "no_different_label_pair"}
    left, right = pair
    original = {}
    with torch.inference_mode():

        def capture(_module, _inputs, output):
            original["donor"] = output.detach()

        capture_handle = block.register_forward_hook(capture)
        try:
            model.encode(inputs[[left, right]].to(device))
        finally:
            capture_handle.remove()
        base_output = original["donor"]
        paired_rows = [[rows[left], rows[right]]]
        baseline = _score(model, collator, tokenizer, device, task, paired_rows)
        calls = {"count": 0}

        def patch(_module, _inputs, output):
            if task == "transition" and calls["count"] > 0:
                return output
            calls["count"] += 1
            patched = output.clone()
            patched[0] = base_output[1]
            patched[1] = base_output[0]
            return patched

        patch_handle = block.register_forward_hook(patch)
        try:
            patched = _score(model, collator, tokenizer, device, task, paired_rows)
        finally:
            patch_handle.remove()
    return {
        "pair_indices": [left, right],
        "labels": [labels[left], labels[right]],
        "baseline_loss": baseline["loss"],
        "cross_patched_loss": patched["loss"],
        "loss_delta": patched["loss"] - baseline["loss"],
        "matched_state_id": rows[left].get("state_id"),
        "note": "swaps layer outputs between queries over the same state but different logic labels; positive delta indicates causal sensitivity, not feature localization",
    }


def _run(args, checkpoint_path, output_path):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config, raw_config = _config_from_payload(payload, args.validation_config)
    checkpoint_step = int(payload.get("step", -1))
    tokenizer_path = args.tokenizer_path or Path(config.tokenizer_path)
    tokenizer_path = (
        tokenizer_path.resolve()
        if tokenizer_path.is_absolute()
        else (Path.cwd() / tokenizer_path).resolve()
    )
    if (
        payload.get("tokenizer_sha256")
        and file_sha256(tokenizer_path) != payload["tokenizer_sha256"]
    ):
        raise ValueError("checkpoint tokenizer hash does not match the selected tokenizer")
    tokenizer = load_tokenizer(tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size != config.vocab_size:
        raise ValueError(
            f"checkpoint vocab size {config.vocab_size} != tokenizer size {vocab_size}"
        )
    if args.sequence_length:
        sequence_length = args.sequence_length
    else:
        sequence_length = config.max_sequence_tokens
    device = torch.device(args.device)
    model = LanguageWorldModel(
        vocab_size,
        hidden_size=config.hidden_size,
        architecture=config.architecture,
        pad_token_id=tokenizer.token_to_id("<pad>"),
    ).to(device=device, dtype=torch.float32)
    state_dict = _payload_model_state(payload)
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        warnings.warn(
            "legacy checkpoint loaded non-strictly; "
            f"missing={incompatible.missing_keys[:8]}, "
            f"unexpected={incompatible.unexpected_keys[:8]}",
            RuntimeWarning,
            stacklevel=2,
        )
    del payload
    model.eval()
    model.backbone.workspace_eval_bypass = bool(raw_config.get("workspace_null", False))

    datasets = {}
    if args.corpus_manifest:
        datasets["text"] = _text_rows(
            args.corpus_manifest,
            args.batch_size,
            sequence_length,
            args.seed,
            args.batches,
            tokenizer.token_to_id("</s>"),
        )
    if args.world_data_dir:
        world_root = args.world_data_dir.resolve()
        for name, filename in (("logic", "logic.jsonl"), ("transition", "transitions.jsonl")):
            path = world_root / filename
            if path.is_file():
                datasets[name] = _rows_from_path(
                    path, args.batch_size, args.seed + len(datasets), args.batches
                )
    dialogue_paths = list(args.dialogue_jsonl or [])
    if args.dialogue_jsonl_legacy:
        dialogue_paths.append(args.dialogue_jsonl_legacy)
    if dialogue_paths:
        datasets["dialogue"] = [
            rows
            for path_index, path in enumerate(dialogue_paths)
            for rows in _rows_from_path(
                path.resolve(),
                args.batch_size,
                args.seed + len(datasets) + path_index,
                max(1, args.batches // len(dialogue_paths)),
            )
        ][: args.batches]
    if not datasets:
        raise ValueError("provide --corpus-manifest and/or task validation JSONL files")
    collator = LanguageCollator(tokenizer, max_length=sequence_length)
    backbone, layers = _layer_modules(model)
    actual_layer_count = len(layers)
    if args.max_layers is not None:
        layers = layers[: max(0, min(args.max_layers, actual_layer_count))]

    baselines = {
        task: _score(model, collator, tokenizer, device, task, rows)
        for task, rows in datasets.items()
    }
    probe_rows = {
        task: [row for batch_rows in rows for row in batch_rows][: args.probe_max_examples]
        for task, rows in datasets.items()
        if task in {"text", "logic", "transition", "dialogue"}
    }
    probes_by_task = {}
    for task, rows in probe_rows.items():
        features, labels = _activation_features(
            model,
            collator,
            tokenizer,
            device,
            task,
            rows,
            # Keep evaluation batches unchanged; activation capture uses small
            # inference microbatches because retaining Mamba block outputs for
            # all layers can otherwise exhaust GPU memory.
            batch_size=min(args.batch_size, 2),
        )
        if features is None:
            continue
        probes_by_task[task] = {
            f"layer_{index}": _linear_probe(
                feature, labels, epochs=args.probe_epochs, seed=args.seed + index
            )
            for index, feature in enumerate(features)
            if feature is not None
        }
    layer_ablation = []
    activation_stats = {}
    for index, layer in enumerate(layers):
        captured = []

        def capture_activation(_module, _inputs, output, records=captured):
            if torch.is_tensor(output):
                records.append(float(output.detach().float().square().mean().sqrt().cpu()))

        handle = layer.register_forward_hook(capture_activation)
        record = {"layer": index}
        try:

            def bypass(_module, inputs, _output):
                return inputs[0]

            handle.remove()
            handle = layer.register_forward_hook(bypass)
            for task, rows in datasets.items():
                ablated = _score(model, collator, tokenizer, device, task, rows)
                delta = ablated["loss"] - baselines[task]["loss"]
                record[f"{task}_loss_delta"] = delta
            if captured:
                activation_stats[str(index)] = sum(captured) / len(captured)
        finally:
            handle.remove()
        record["most_sensitive_task"] = max(datasets, key=lambda task: record[f"{task}_loss_delta"])
        layer_ablation.append(record)

    activation_patching = {}
    for task in ("logic", "transition"):
        if task in datasets:
            patch_rows = [row for batch_rows in datasets[task] for row in batch_rows][
                : args.probe_max_examples
            ]
            for index in range(len(layers)):
                activation_patching.setdefault(f"layer_{index}", {})[task] = _activation_patch_test(
                    model, collator, tokenizer, device, task, patch_rows, index
                )

    workspace = getattr(model.backbone, "parallel_workspace", None)
    workspace_metrics = {"enabled": workspace is not None}
    if (
        workspace is not None
        and "text" in datasets
        and not bool(raw_config.get("workspace_null", False))
    ):

        def measure_workspace():
            diag, occupancy, full_slots, slot_rms = {}, [], [], []
            for rows in datasets["text"]:
                batch = collator.text(rows)
                ids = batch["input_ids"].to(device)
                with torch.inference_mode():
                    _, state = model.encode(ids)
                for name, value in workspace.last_diag.items():
                    if torch.is_tensor(value) and value.numel() == 1:
                        diag[name] = diag.get(name, 0.0) + float(value.detach().cpu())
                state_chx = state[0] if isinstance(state, tuple) else None
                slot_states = (
                    state_chx.get("_initium_workspace_state")
                    if isinstance(state_chx, dict)
                    else None
                )
                if slot_states is not None:
                    slot_norm = slot_states.detach().float().square().sum(-1).sqrt()
                    active_slots = slot_norm.gt(1e-4)
                    occupancy.append(float(active_slots.float().mean().cpu()))
                    full_slots.append(float(active_slots.all(-1).float().mean().cpu()))
                    slot_rms.append(
                        float(slot_states.detach().float().square().mean().sqrt().cpu())
                    )
            n = max(len(datasets["text"]), 1)
            result = {key: value / n for key, value in diag.items()}
            if occupancy:
                result["observed_slot_occupancy_fraction"] = sum(occupancy) / len(occupancy)
                result["examples_with_all_slots_active_fraction"] = sum(full_slots) / len(
                    full_slots
                )
                result["final_slot_state_rms"] = sum(slot_rms) / len(slot_rms)
            return result

        selected_writer = measure_workspace()
        workspace_metrics["competition_enabled"] = bool(workspace.competition_blocks)
        workspace_metrics["competition_source_blocks"] = list(workspace.competition_blocks)
        workspace_metrics["writer_stage_blocks"] = [
            list(stage) for stage in workspace.intermediate_write_stages
        ]
        workspace_metrics["selected_writer"] = selected_writer
        if workspace.competition_blocks:
            original_competition = workspace._compete_writers

            def uniform_writer(h, candidates, *, expected_sources=None):
                count = candidates.shape[2]
                if expected_sources is not None and count != expected_sources:
                    raise ValueError("uniform writer candidate count mismatch")
                weights = candidates.new_full((*candidates.shape[:3],), 1.0 / count)
                return candidates.float().mean(dim=2), weights

            try:
                workspace._compete_writers = uniform_writer
                uniform_writer_metrics = measure_workspace()
            finally:
                workspace._compete_writers = original_competition
            for name in list(uniform_writer_metrics):
                stage_match = re.search(r"writer_stage_(\d+)_", name)
                source_count = (
                    len(workspace.intermediate_write_stages[int(stage_match.group(1)) - 1])
                    if stage_match
                    else len(workspace.competition_blocks)
                )
                if source_count < 1:
                    continue
                if "writer_competition_source_" in name and name.endswith("_frequency"):
                    uniform_writer_metrics[name] = 1.0 / source_count
                elif name.endswith("writer_competition_entropy"):
                    uniform_writer_metrics[name] = 1.0 if source_count > 1 else 0.0
                elif name.endswith("writer_competition_top_probability"):
                    uniform_writer_metrics[name] = 1.0 / source_count
            workspace_metrics["uniform_writer_control"] = uniform_writer_metrics
            workspace_metrics["competition_minus_uniform_occupancy"] = selected_writer.get(
                "observed_slot_occupancy_fraction", 0.0
            ) - uniform_writer_metrics.get("observed_slot_occupancy_fraction", 0.0)
    elif workspace is not None:
        workspace_metrics["diagnostic_note"] = (
            "slot fullness needs text validation rows; workspace was nulled or no text panel was supplied"
        )

    report = {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "step": checkpoint_step,
        "model_layer_count": actual_layer_count,
        "layers_evaluated": len(layers),
        "evaluation_seed": args.seed,
        "evaluation_batches_per_task": args.batches,
        "baseline_losses": baselines,
        "layer_ablation": layer_ablation,
        "layer_activation_rms": activation_stats,
        "linear_probes": probes_by_task,
        "activation_patching": activation_patching,
        "workspace": workspace_metrics,
        "interpretation": (
            "A layer's largest positive task loss delta marks the task most sensitive "
            "to bypassing that layer; this is evidence of functional specialization, "
            "not a semantic proof of what the layer represents."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output_path.resolve()),
                "layers": actual_layer_count,
                "baselines": baselines,
                "workspace": workspace_metrics,
            },
            indent=2,
        )
    )


def main():
    args = _arguments()
    if min(args.batch_size, args.batches) < 1:
        raise SystemExit("batch size and batches must be positive")
    checkpoints = (
        sorted(args.checkpoint.glob("*.pt")) if args.checkpoint.is_dir() else [args.checkpoint]
    )
    if not checkpoints:
        raise SystemExit(f"no .pt checkpoints found under {args.checkpoint}")
    if len(checkpoints) == 1:
        _run(args, checkpoints[0], args.output)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        for checkpoint_path in checkpoints:
            _run(args, checkpoint_path, args.output / f"{checkpoint_path.stem}.json")


if __name__ == "__main__":
    main()
