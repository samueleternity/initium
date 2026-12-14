"""Resumable checkpoint helpers with tokenizer/config and data-position state."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

import torch


def canonical_config_hash(config: dict) -> str:
    """Return the normalized config fingerprint stored inside a checkpoint.

    Resume compatibility is checked against the saved model and optimizer
    structure; this digest validates the saved config payload itself. Defaults
    below keep fingerprints stable across config fields added in later versions.
    """
    compatible = json.loads(json.dumps(config))
    # Defaults introduced with the optional synthetic key/value workspace task
    # preserve resume compatibility for checkpoints written before that task.
    compatible.setdefault("workspace_kv_retrieval_weight", 0.1)
    compatible.setdefault("workspace_kv_candidate_answer_weight", 0.0)
    compatible.setdefault("workspace_kv_direct_answer_weight", 0.0)
    compatible.setdefault("loss_weights", {}).setdefault("workspace_kv", 0.0)
    compatible.setdefault("objective_sampling_weights", {}).setdefault("workspace_kv", 0.0)
    compatible.pop("log_every", None)
    compatible.pop("checkpoint_every", None)
    compatible.pop("evaluation_log_every", None)
    compatible.pop("evaluation_logging", None)
    compatible.pop("diagnostics_jsonl", None)
    architecture = compatible.get("architecture")
    if isinstance(architecture, dict):
        architecture.setdefault("workspace_read_before_write", False)
        architecture.setdefault("workspace_ignition", False)
        architecture.setdefault("workspace_ignition_rate", 0.1)
        architecture.setdefault("workspace_ignition_lambda", 0.1)
        architecture.setdefault("workspace_broadcast_blocks", [])
        architecture.setdefault("workspace_competition", False)
        architecture.setdefault("workspace_competition_blocks", [])
        architecture.setdefault("workspace_competition_top_k", 0)
        architecture.setdefault("workspace_intermediate_write_stages", [])
        # Old runs refreshed consolidation anchors at checkpoint boundaries.
        # Preserve that learned schedule when loading their checkpoints.
        architecture.setdefault(
            "consolidation_anchor_every", architecture.get("checkpoint_every", 5_000)
        )
        architecture.pop("checkpoint_every", None)
    if compatible.get("architecture", {}).get("neuromod_retention_control") is False:
        # Evaluation cadence/batch count affect weights only when their text
        # loss is used as a retention signal.
        compatible.pop("evaluate_every", None)
        compatible.pop("evaluation_batches", None)
    payload = json.dumps(compatible, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _strict_config_hash(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_model_state_compatibility(saved_state: dict, model) -> None:
    """Reject resumes whose current model cannot represent the saved weights."""
    current_state = model.state_dict()
    saved_keys, current_keys = set(saved_state), set(current_state)
    missing = sorted(saved_keys - current_keys)
    unexpected = sorted(current_keys - saved_keys)
    shape_mismatches = sorted(
        (name, tuple(saved_state[name].shape), tuple(current_state[name].shape))
        for name in saved_keys & current_keys
        if saved_state[name].shape != current_state[name].shape
    )
    if missing or unexpected or shape_mismatches:
        details = []
        if missing:
            details.append(f"missing current model entries: {missing[:5]}")
        if unexpected:
            details.append(f"new current model entries: {unexpected[:5]}")
        if shape_mismatches:
            details.append(
                "shape mismatches (checkpoint, current): "
                f"{shape_mismatches[:5]}"
            )
        raise ValueError(
            "resume model parameters are incompatible; " + "; ".join(details)
        )


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_checkpoint(path, *, model, optimizer, step: int, config: dict,
                    tokenizer_path: str | Path, data_state: dict, scheduler=None,
                    extra_state: dict | None = None):
    """Atomically persist model, optimizer, RNG, and data-position state."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "step": int(step),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "config": config,
        "config_sha256": canonical_config_hash(config),
        "tokenizer_sha256": file_sha256(tokenizer_path),
        "data_state": data_state,
        "extra_state": extra_state or {},
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(fd)
    try:
        torch.save(payload, temp_name)
        os.replace(temp_name, target)
    finally:
        if os.path.exists(temp_name):
            os.remove(temp_name)


def save_model_snapshot(path, *, model, step: int, config: dict,
                        tokenizer_path: str | Path, validation_metrics: dict,
                        weight_kind: str):
    """Atomically save an inference-only best-weight snapshot."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "initium_language_model_snapshot",
        "schema_version": 1,
        "step": int(step),
        "weight_kind": str(weight_kind),
        "model": model.state_dict(),
        "config": config,
        "config_sha256": canonical_config_hash(config),
        "tokenizer_sha256": file_sha256(tokenizer_path),
        "validation_metrics": dict(validation_metrics),
    }
    fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(fd)
    try:
        torch.save(payload, temp_name)
        os.replace(temp_name, target)
    finally:
        if os.path.exists(temp_name):
            os.remove(temp_name)


def load_model_snapshot(path, *, model, tokenizer_path: str | Path, map_location="cpu"):
    """Load a best-weight snapshot without optimizer or data-stream state."""
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if payload.get("kind") != "initium_language_model_snapshot" or payload.get("schema_version") != 1:
        raise ValueError("unsupported language model snapshot")
    saved_config = payload.get("config", {})
    if payload.get("config_sha256") not in {
        _strict_config_hash(saved_config), canonical_config_hash(saved_config)
    }:
        raise ValueError("snapshot config fingerprint is invalid")
    if payload.get("tokenizer_sha256") != file_sha256(tokenizer_path):
        raise ValueError("tokenizer differs from model snapshot tokenizer")
    _validate_model_state_compatibility(payload["model"], model)
    model.load_state_dict(payload["model"])
    return {"step": int(payload["step"]), "weight_kind": payload["weight_kind"],
            "validation_metrics": payload.get("validation_metrics", {}),
            "config": saved_config}


def load_checkpoint(path, *, model, optimizer, config: dict, tokenizer_path: str | Path,
                    scheduler=None, map_location="cpu") -> dict:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported language checkpoint schema")
    saved_config = payload.get("config", {})
    if payload.get("config_sha256") not in {
        _strict_config_hash(saved_config), canonical_config_hash(saved_config)
    }:
        raise ValueError("checkpoint config fingerprint is invalid")
    if payload.get("tokenizer_sha256") != file_sha256(tokenizer_path):
        raise ValueError("tokenizer differs from checkpoint tokenizer")
    _validate_model_state_compatibility(payload["model"], model)

    # Keep the saved optimizer moments, while using the current run's optimizer
    # hyperparameters. This lets a resumed run adopt a new LR/weight decay/etc.
    current_optimizer_groups = [
        {key: value for key, value in group.items() if key != "params"}
        for group in optimizer.param_groups
    ]
    saved_optimizer = payload["optimizer"]
    saved_groups = saved_optimizer.get("param_groups", [])
    if (len(saved_groups) != len(current_optimizer_groups)
            or any(len(saved.get("params", [])) != len(current.get("params", []))
                   for saved, current in zip(saved_groups, optimizer.param_groups))):
        raise ValueError("resume optimizer parameter groups are incompatible")

    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(saved_optimizer)
    for group, current_options in zip(optimizer.param_groups, current_optimizer_groups):
        group.update(current_options)
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    random.setstate(payload["python_rng"])
    torch.set_rng_state(payload["torch_rng"])
    if torch.cuda.is_available() and payload.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
    return {"step": payload["step"], "data_state": payload["data_state"],
            "extra_state": payload.get("extra_state", {})}
