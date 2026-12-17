"""Evaluate workspace candidate retrieval as a direct pointer/copy answer.

This inference-only diagnostic ranks contextual candidate-value states with the
workspace readout, copies the token ID at the highest-scoring candidate, and
compares full, zeroed, and example-permuted readouts. It also reports the frozen
language model's ordinary next-token answer accuracy as a reference.
It also forces a one-hot read from the slot most strongly written at the
target value, testing whether a useful value is stored but missed by the reader.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from initium.data.language.batch_stream import JsonlBatchStream
from initium.data.language.collators import LanguageCollator
from initium.data.language.probe_workspace_kv_decoder import (
    _checkpoint_model,
    _features,
)


def _features_with_query_trace(model, collator, rows, device):
    workspace = getattr(getattr(model, "backbone", None), "parallel_workspace", None)
    if workspace is not None:
        workspace.token_diagnostic_query_positions = [int(row["query_position"]) for row in rows]
    return _features(model, collator, rows, device)


def _attach_workspace_token_metrics(model, features, rows):
    workspace = getattr(getattr(model, "backbone", None), "parallel_workspace", None)
    traces = getattr(workspace, "last_token_diagnostics", None) if workspace is not None else None
    if not traces:
        features["workspace_token_metrics"] = [None] * len(rows)
        features["oracle_write_slot_logits"] = [None] * len(rows)
        features["exclude_target_write_slot_logits"] = [None] * len(rows)
        features["read_topk_logits"] = {}
        features["read_rank_leave_one_out_logits"] = {}
        return

    write_weights = traces["write_weights"].detach().float()
    write_updates = traces["write_update"].detach().float()
    read_weights = traces["read_weights"].detach().float()
    query_slot_states = traces.get("query_slot_states")
    query_slot_mask = traces.get("query_slot_mask")
    max_position = max(max(int(position) for position in row["value_positions"]) for row in rows)
    max_position = max(max_position, max(int(row["query_position"]) for row in rows))
    if max_position >= write_updates.shape[1]:
        raise RuntimeError(
            "workspace token trace does not cover the full encoded sequence; "
            "check carry-chunk trace concatenation"
        )
    slot_log = math.log(max(2, int(write_weights.shape[-1])))
    slot_count = int(write_weights.shape[-1])
    features["workspace_slot_count"] = slot_count
    top_k_values = sorted({min(k, slot_count) for k in (1, 2, 4, 8, 16, slot_count)})
    per_example = []
    oracle_logits = []
    excluded_slot_logits = []
    read_topk_logits = {k: [] for k in top_k_values}
    read_rank_leave_one_out_logits = {rank: [] for rank in range(1, min(8, slot_count) + 1)}
    for batch_index, row in enumerate(rows):
        value_positions = torch.tensor(
            row["value_positions"], device=write_updates.device, dtype=torch.long
        )
        target_index = int(row["target_index"])
        target_update = write_updates[batch_index, int(value_positions[target_index].item())]
        query_read = read_weights[batch_index, int(row["query_position"])]
        update_total = target_update.sum()
        update_distribution = target_update / update_total.clamp_min(1e-12)
        target_write_top_slot = int(target_update.argmax().item())
        query_read_top_slot = int(query_read.argmax().item())
        candidate_weights = write_weights[batch_index, value_positions]
        candidate_updates = write_updates[batch_index, value_positions]
        write_entropies = (
            -(candidate_weights * candidate_weights.clamp_min(1e-8).log()).sum(-1) / slot_log
        )
        read_entropy = -(query_read * query_read.clamp_min(1e-8).log()).sum() / slot_log
        has_write = float(update_total.item()) > 0.0
        oracle_available = (
            query_slot_states is not None
            and query_slot_mask is not None
            and bool(query_slot_mask[batch_index].item())
            and has_write
        )
        if oracle_available:
            oracle_state = query_slot_states[batch_index, target_write_top_slot].detach().float()
            candidates = features["candidates"]["contextual_hidden"][batch_index].detach().float()
            oracle_logits.append(
                (
                    F.normalize(oracle_state, dim=-1).unsqueeze(0) * F.normalize(candidates, dim=-1)
                ).sum(-1)
                / features["retrieval_temperature"]
            )
        else:
            oracle_logits.append(None)
            candidates = features["candidates"]["contextual_hidden"][batch_index].detach().float()
        if (
            query_slot_states is not None
            and query_slot_mask is not None
            and bool(query_slot_mask[batch_index].item())
        ):
            slot_bank = query_slot_states[batch_index].detach().float()
            reconstructed_readout = (query_read.unsqueeze(-1) * slot_bank).sum(0)
            reference_readout = features["readout"][batch_index].detach().float()
            reconstruction_cosine = float(
                F.cosine_similarity(
                    reconstructed_readout.unsqueeze(0), reference_readout.unsqueeze(0), dim=-1
                ).item()
            )
            reconstruction_rmse = float(
                torch.sqrt(torch.mean((reconstructed_readout - reference_readout).square())).item()
            )

            excluded_weights = query_read.clone()
            excluded_weights[target_write_top_slot] = 0.0
            excluded_weights = excluded_weights / excluded_weights.sum().clamp_min(1e-12)
            excluded_readout = (excluded_weights.unsqueeze(-1) * slot_bank).sum(0)
            excluded_slot_logits.append(
                (
                    F.normalize(excluded_readout, dim=-1).unsqueeze(0)
                    * F.normalize(candidates, dim=-1)
                ).sum(-1)
                / features["retrieval_temperature"]
                if has_write
                else None
            )
            for k in top_k_values:
                selected = query_read.topk(k).indices
                selected_weights = torch.zeros_like(query_read).scatter(
                    0, selected, query_read[selected]
                )
                selected_weights = selected_weights / selected_weights.sum().clamp_min(1e-12)
                topk_readout = (selected_weights.unsqueeze(-1) * slot_bank).sum(0)
                read_topk_logits[k].append(
                    (
                        F.normalize(topk_readout, dim=-1).unsqueeze(0)
                        * F.normalize(candidates, dim=-1)
                    ).sum(-1)
                    / features["retrieval_temperature"]
                )
            ranked_slots = query_read.argsort(descending=True)
            for rank, rank_logits in read_rank_leave_one_out_logits.items():
                ablated_weights = query_read.clone()
                ablated_weights[ranked_slots[rank - 1]] = 0.0
                ablated_weights = ablated_weights / ablated_weights.sum().clamp_min(1e-12)
                ablated_readout = (ablated_weights.unsqueeze(-1) * slot_bank).sum(0)
                rank_logits.append(
                    (
                        F.normalize(ablated_readout, dim=-1).unsqueeze(0)
                        * F.normalize(candidates, dim=-1)
                    ).sum(-1)
                    / features["retrieval_temperature"]
                )
        else:
            reconstruction_cosine = None
            reconstruction_rmse = None
            excluded_slot_logits.append(None)
            for k in top_k_values:
                read_topk_logits[k].append(None)
            for rank_logits in read_rank_leave_one_out_logits.values():
                rank_logits.append(None)
        per_example.append(
            {
                "target_write_update_sum": float(update_total.item()),
                "target_write_weight_entropy": float(write_entropies[target_index].item()),
                "target_write_top_slot": target_write_top_slot,
                "target_write_top_update": float(target_update.max().item()),
                "query_read_entropy": float(read_entropy.item()),
                "query_read_max_probability": float(query_read.max().item()),
                "query_read_top_slot": query_read_top_slot,
                "target_write_read_overlap": float(
                    (update_distribution * query_read).sum().item() if has_write else 0.0
                ),
                "query_read_mass_on_target_write_top_slot": float(
                    query_read[target_write_top_slot].item() if has_write else 0.0
                ),
                "target_write_read_top_slot_agreement": (
                    target_write_top_slot == query_read_top_slot if has_write else False
                ),
                "oracle_query_read_mass_on_target_write_top_slot": float(
                    query_read[target_write_top_slot].item() if has_write else 0.0
                ),
                "query_readout_reconstruction_cosine": reconstruction_cosine,
                "query_readout_reconstruction_rmse": reconstruction_rmse,
                "candidate_write_update_sums": [
                    float(candidate_updates[index].sum().item())
                    for index in range(candidate_updates.shape[0])
                ],
            }
        )
    features["workspace_token_metrics"] = per_example
    features["oracle_write_slot_logits"] = oracle_logits
    features["exclude_target_write_slot_logits"] = excluded_slot_logits
    features["read_topk_logits"] = {k: values for k, values in read_topk_logits.items()}
    features["read_rank_leave_one_out_logits"] = read_rank_leave_one_out_logits


def _batch_metrics(features, condition):
    readout = features["readout"]
    if condition.startswith("leave_out_read_rank_"):
        rank = int(condition.rsplit("_", 1)[1])
        logits_by_example = features.get("read_rank_leave_one_out_logits", {}).get(rank, [])
        if len(logits_by_example) != int(features["target"].numel()) or any(
            logits is None for logits in logits_by_example
        ):
            raise RuntimeError(f"leave-one-out read-rank-{rank} diagnostic is unavailable")
        logits = torch.stack(logits_by_example)
    elif condition.startswith("read_top_k_"):
        k = int(condition.rsplit("_", 1)[1])
        logits_by_example = features.get("read_topk_logits", {}).get(k, [])
        if len(logits_by_example) != int(features["target"].numel()) or any(
            logits is None for logits in logits_by_example
        ):
            raise RuntimeError(f"top-{k} learned-read slot diagnostic is unavailable")
        logits = torch.stack(logits_by_example)
    elif condition == "exclude_target_write_slot":
        logits_by_example = features.get("exclude_target_write_slot_logits", [])
        if len(logits_by_example) != int(features["target"].numel()) or any(
            logits is None for logits in logits_by_example
        ):
            raise RuntimeError(
                "target-write-slot exclusion is unavailable for one or more examples"
            )
        logits = torch.stack(logits_by_example)
    elif condition == "oracle_write_slot":
        oracle_logits = features.get("oracle_write_slot_logits", [])
        if len(oracle_logits) != int(features["target"].numel()) or any(
            logits is None for logits in oracle_logits
        ):
            raise RuntimeError(
                "oracle write-slot diagnostic is unavailable for one or more examples"
            )
        logits = torch.stack(oracle_logits)
    elif condition == "zero_readout":
        readout = torch.zeros_like(readout)
    elif condition == "permuted_readout":
        if readout.shape[0] < 2:
            raise ValueError("permuted-readout evaluation requires batch size >= 2")
        readout = readout.roll(1, dims=0)
    if condition == "full":
        logits = features["retrieval_logits"]
    elif condition not in {
        "oracle_write_slot",
        "exclude_target_write_slot",
    } and not condition.startswith(("read_top_k_", "leave_out_read_rank_")):
        logits = (
            F.normalize(readout, dim=-1).unsqueeze(1)
            * F.normalize(features["candidates"]["contextual_hidden"], dim=-1)
        ).sum(-1) / features["retrieval_temperature"]

    target_indices = features["target"]
    candidate_ids = features["candidate_ids"]
    answer_ids = features["answer_token_ids"]
    batch_indices = torch.arange(logits.shape[0], device=logits.device)
    selected_indices = logits.argmax(-1)
    copied_ids = candidate_ids[batch_indices, selected_indices]
    target_candidates = candidate_ids.gather(1, target_indices[:, None]).squeeze(1)
    if not torch.equal(target_candidates, answer_ids):
        raise ValueError("target candidate token IDs do not match answer token IDs")
    losses = F.cross_entropy(logits.float(), target_indices, reduction="none")
    gold = logits.gather(1, target_indices[:, None]).squeeze(1)
    other = logits.scatter(1, target_indices[:, None], float("-inf")).amax(-1)
    cosine_scores = logits.float() * features["retrieval_temperature"]
    target_cosine = cosine_scores.gather(1, target_indices[:, None]).squeeze(1)
    distractor_mask = torch.ones_like(cosine_scores, dtype=torch.bool)
    distractor_mask.scatter_(1, target_indices[:, None], False)
    distractor_cosines = cosine_scores.masked_fill(~distractor_mask, 0.0)
    mean_distractor_cosine = distractor_cosines.sum(-1) / max(1, logits.shape[-1] - 1)
    best_distractor_cosine = cosine_scores.masked_fill(~distractor_mask, float("-inf")).amax(-1)
    workspace_token_metrics = features.get("workspace_token_metrics", [None] * len(target_indices))
    candidate_correct = selected_indices == target_indices
    copied_correct = copied_ids == answer_ids
    return {
        "count": int(target_indices.numel()),
        "candidate_accuracy": int(candidate_correct.sum().item()),
        "copied_answer_accuracy": int(copied_correct.sum().item()),
        "candidate_nll_sum": float(losses.sum()),
        "target_margin_sum": float((gold - other).sum()),
        "per_example": [
            {
                "candidate_correct": bool(candidate_correct[index].item()),
                "copied_correct": bool(copied_correct[index].item()),
                "candidate_nll": float(losses[index].item()),
                "target_margin": float((gold - other)[index].item()),
                "target_cosine": float(target_cosine[index].item()),
                "mean_distractor_cosine": float(mean_distractor_cosine[index].item()),
                "best_distractor_cosine": float(best_distractor_cosine[index].item()),
                "target_vs_best_cosine_margin": float(
                    (target_cosine - best_distractor_cosine)[index].item()
                ),
                "target_position": int(target_indices[index].item()),
                "selected_position": int(selected_indices[index].item()),
                **(
                    workspace_token_metrics[index]
                    if workspace_token_metrics[index] is not None
                    else {}
                ),
            }
            for index in range(target_indices.numel())
        ],
    }


def _combine(parts):
    count = sum(part["count"] for part in parts)
    denom = max(1, count)
    rows = [row for part in parts for row in part["per_example"]]
    token_metric_names = (
        "target_write_update_sum",
        "target_write_weight_entropy",
        "target_write_top_update",
        "query_read_entropy",
        "query_read_max_probability",
        "target_write_read_overlap",
        "query_read_mass_on_target_write_top_slot",
        "query_readout_reconstruction_cosine",
        "query_readout_reconstruction_rmse",
    )
    return {
        "examples": count,
        "candidate_accuracy": sum(part["candidate_accuracy"] for part in parts) / denom,
        "copied_answer_accuracy": sum(part["copied_answer_accuracy"] for part in parts) / denom,
        "candidate_nll": sum(part["candidate_nll_sum"] for part in parts) / denom,
        "target_margin": sum(part["target_margin_sum"] for part in parts) / denom,
        "target_cosine": sum(
            sum(row["target_cosine"] for row in part["per_example"]) for part in parts
        )
        / denom,
        "mean_distractor_cosine": sum(
            sum(row["mean_distractor_cosine"] for row in part["per_example"]) for part in parts
        )
        / denom,
        "best_distractor_cosine": sum(
            sum(row["best_distractor_cosine"] for row in part["per_example"]) for part in parts
        )
        / denom,
        "target_vs_best_cosine_margin": sum(
            sum(row["target_vs_best_cosine_margin"] for row in part["per_example"])
            for part in parts
        )
        / denom,
        **{
            key: sum(row[key] for row in rows if key in row)
            / max(1, sum(key in row for row in rows))
            for key in token_metric_names
            if any(key in row for row in rows)
        },
        "target_write_read_top_slot_agreement_rate": (
            sum(row["target_write_read_top_slot_agreement"] for row in rows)
            / max(1, sum("target_write_read_top_slot_agreement" in row for row in rows))
            if any("target_write_read_top_slot_agreement" in row for row in rows)
            else None
        ),
    }


def _paired_condition_delta(reference_parts, ablated_parts):
    reference_rows = [row for part in reference_parts for row in part["per_example"]]
    ablated_rows = [row for part in ablated_parts for row in part["per_example"]]
    if len(reference_rows) != len(ablated_rows):
        raise ValueError("paired readout conditions have different example counts")
    count = len(reference_rows)
    wins = sum(
        not reference["candidate_correct"] and ablated["candidate_correct"]
        for reference, ablated in zip(reference_rows, ablated_rows)
    )
    losses = sum(
        reference["candidate_correct"] and not ablated["candidate_correct"]
        for reference, ablated in zip(reference_rows, ablated_rows)
    )
    return {
        "examples": count,
        "accuracy_delta_leave_out_minus_full": (
            sum(
                int(ablated["candidate_correct"]) - int(reference["candidate_correct"])
                for reference, ablated in zip(reference_rows, ablated_rows)
            )
            / max(1, count)
        ),
        "nll_delta_leave_out_minus_full": (
            sum(
                ablated["candidate_nll"] - reference["candidate_nll"]
                for reference, ablated in zip(reference_rows, ablated_rows)
            )
            / max(1, count)
        ),
        "correct_to_incorrect_after_removal": losses,
        "incorrect_to_correct_after_removal": wins,
        "unchanged_correct": sum(
            reference["candidate_correct"] and ablated["candidate_correct"]
            for reference, ablated in zip(reference_rows, ablated_rows)
        ),
        "unchanged_incorrect": sum(
            not reference["candidate_correct"] and not ablated["candidate_correct"]
            for reference, ablated in zip(reference_rows, ablated_rows)
        ),
    }


def _parse_delay_bins(edges):
    if len(edges) < 2 or any(right <= left for left, right in zip(edges, edges[1:])):
        raise SystemExit("delay-bin edges must contain at least two strictly increasing integers")
    return list(edges)


def _combine_by_delay(parts, delay_batches, edges):
    bins = []
    for lower, upper in zip(edges, edges[1:]):
        rows = []
        for part, delays in zip(parts, delay_batches):
            for row, delay in zip(part["per_example"], delays):
                in_bin = lower <= delay < upper
                if upper == edges[-1]:
                    in_bin = lower <= delay <= upper
                if in_bin:
                    rows.append((row, delay))
        count = len(rows)
        denominator = max(1, count)
        bins.append(
            {
                "delay_range_tokens": [lower, upper],
                "upper_inclusive": upper == edges[-1],
                "examples": count,
                "observed_delay_min": min((delay for _, delay in rows), default=None),
                "observed_delay_max": max((delay for _, delay in rows), default=None),
                "observed_delay_mean": (
                    sum(delay for _, delay in rows) / denominator if count else None
                ),
                "candidate_accuracy": (
                    sum(row["candidate_correct"] for row, _ in rows) / denominator
                ),
                "copied_answer_accuracy": (
                    sum(row["copied_correct"] for row, _ in rows) / denominator
                ),
                "candidate_nll": (sum(row["candidate_nll"] for row, _ in rows) / denominator),
                "target_margin": (sum(row["target_margin"] for row, _ in rows) / denominator),
            }
        )
    total = sum(len(part["per_example"]) for part in parts)
    binned = sum(item["examples"] for item in bins)
    return {"bins": bins, "examples_outside_bins": total - binned}


def _combine_by_target_position(parts, candidate_count):
    rows = [row for part in parts for row in part["per_example"]]
    confusion = [[0 for _ in range(candidate_count)] for _ in range(candidate_count)]
    for row in rows:
        confusion[row["target_position"]][row["selected_position"]] += 1

    positions = []
    for position in range(candidate_count):
        position_rows = [row for row in rows if row["target_position"] == position]
        count = len(position_rows)
        denominator = max(1, count)
        positions.append(
            {
                "target_pair_order_position": position,
                "examples": count,
                "candidate_accuracy": sum(row["candidate_correct"] for row in position_rows)
                / denominator,
                "copied_answer_accuracy": sum(row["copied_correct"] for row in position_rows)
                / denominator,
                "candidate_nll": sum(row["candidate_nll"] for row in position_rows) / denominator,
                "target_margin": sum(row["target_margin"] for row in position_rows) / denominator,
                "target_cosine": sum(row["target_cosine"] for row in position_rows) / denominator,
                "mean_distractor_cosine": sum(
                    row["mean_distractor_cosine"] for row in position_rows
                )
                / denominator,
                "best_distractor_cosine": sum(
                    row["best_distractor_cosine"] for row in position_rows
                )
                / denominator,
                "target_vs_best_cosine_margin": sum(
                    row["target_vs_best_cosine_margin"] for row in position_rows
                )
                / denominator,
                **{
                    key: sum(row[key] for row in position_rows if key in row)
                    / max(1, sum(key in row for row in position_rows))
                    for key in (
                        "target_write_update_sum",
                        "target_write_weight_entropy",
                        "target_write_top_update",
                        "query_read_entropy",
                        "query_read_max_probability",
                        "target_write_read_overlap",
                        "query_read_mass_on_target_write_top_slot",
                        "query_readout_reconstruction_cosine",
                        "query_readout_reconstruction_rmse",
                    )
                    if any(key in row for row in position_rows)
                },
                "target_write_read_top_slot_agreement_rate": (
                    sum(row["target_write_read_top_slot_agreement"] for row in position_rows)
                    / max(
                        1,
                        sum("target_write_read_top_slot_agreement" in row for row in position_rows),
                    )
                    if any("target_write_read_top_slot_agreement" in row for row in position_rows)
                    else None
                ),
            }
        )
    return {
        "positions": positions,
        "confusion_matrix": confusion,
        "confusion_matrix_semantics": "rows=true target pair-order position; columns=selected candidate position",
    }


def _workspace_diagnostics(model):
    workspace = getattr(getattr(model, "backbone", None), "parallel_workspace", None)
    diagnostics = getattr(workspace, "last_diag", {}) if workspace is not None else {}
    return {
        str(name): float(value.detach().float().mean().item())
        for name, value in diagnostics.items()
        if torch.is_tensor(value) and value.numel() == 1
    }


def _average_diagnostics(snapshots):
    keys = sorted({key for snapshot in snapshots for key in snapshot})
    return {
        key: sum(snapshot[key] for snapshot in snapshots if key in snapshot)
        / max(1, sum(key in snapshot for snapshot in snapshots))
        for key in keys
    }


def _permuted_target_position_rows(row, *, candidate_count, max_sequence_tokens, seed):
    """Move the target binding through the pair order while preserving its exact delay."""
    ids = list(row["input_ids"])
    value_positions = [int(position) for position in row["value_positions"]]
    if len(value_positions) != candidate_count:
        raise ValueError("row candidate count changed during paired position probe")
    pair_end = 1 + 4 * candidate_count
    blocks = [ids[position - 3 : position + 1] for position in value_positions]
    if any(len(block) != 4 for block in blocks):
        raise ValueError("malformed workspace KV pair block")
    original_target = int(row["target_index"])
    original_target_value_position = value_positions[original_target]
    original_query_position = int(row["query_position"])
    delay = original_query_position - original_target_value_position
    target_key = blocks[original_target][1]
    if ids[original_query_position] != target_key:
        raise ValueError("target binding key does not match the query key")
    filler = ids[pair_end : original_query_position - 1]
    suffix = ids[original_query_position - 1 :]
    source_id = int(row.get("example_id", 0))
    variants = []

    # Moving the target to each order position changes total length. Skip rows for
    # which the longest counterfactual would exceed the checkpoint's context.
    max_variant_length = delay + 8 + 4 * (candidate_count - 1)
    if max_variant_length > max_sequence_tokens:
        return []

    for target_position in range(candidate_count):
        reordered = [block for index, block in enumerate(blocks) if index != original_target]
        reordered.insert(target_position, blocks[original_target])
        new_value_positions = [4 + 4 * index for index in range(candidate_count)]
        new_query_position = new_value_positions[target_position] + delay
        filler_count = new_query_position - pair_end - 1
        if filler_count < 0:
            raise ValueError("exact-delay counterfactual produced a negative filler length")
        if filler_count <= len(filler):
            new_filler = filler[:filler_count]
        else:
            if not filler:
                raise ValueError("cannot extend an empty filler sequence")
            rng = random.Random(seed + source_id * 1_000_003 + target_position)
            new_filler = filler + [rng.choice(filler) for _ in range(filler_count - len(filler))]

        new_ids = [ids[0]] + [token for block in reordered for token in block]
        new_ids.extend(new_filler)
        new_ids.extend(suffix)
        shift = new_query_position - original_query_position
        variants.append(
            {
                **row,
                "input_ids": new_ids,
                "query_position": new_query_position,
                "value_positions": new_value_positions,
                "target_index": target_position,
                "answer_position": int(row["answer_position"]) + shift,
                "_position_probe_source_id": source_id,
                "_position_probe_original_target_position": original_target,
                "_position_probe_target_position": target_position,
                "_position_probe_delay_tokens": delay,
            }
        )
        if len(new_ids) > max_sequence_tokens:
            raise AssertionError("counterfactual length validation was inconsistent")
    return variants


def _shift_position_zero_after_bos(row, *, candidate_count, shift_tokens, max_sequence_tokens):
    """Shift all bindings right without changing their order or target delay."""
    if shift_tokens <= 0:
        return None
    ids = list(row["input_ids"])
    pair_end = 1 + 4 * candidate_count
    query_position = int(row["query_position"])
    filler = ids[pair_end : query_position - 1]
    if len(filler) < shift_tokens:
        raise ValueError("not enough filler tokens to construct the BOS-prefix control")
    new_ids = [ids[0], *filler[:shift_tokens], *ids[1:]]
    if len(new_ids) > max_sequence_tokens:
        return None
    return {
        **row,
        "input_ids": new_ids,
        "query_position": query_position + shift_tokens,
        "value_positions": [int(position) + shift_tokens for position in row["value_positions"]],
        "answer_position": int(row["answer_position"]) + shift_tokens,
        "_position_probe_prefix_shift_tokens": shift_tokens,
    }


def _prepend_dummy_binding(row, *, candidate_count, max_sequence_tokens):
    """Shift real bindings with one valid, unscored memory record."""
    ids = list(row["input_ids"])
    value_positions = [int(position) for position in row["value_positions"]]
    pair_end = 1 + 4 * candidate_count
    query_position = int(row["query_position"])
    filler = ids[pair_end : query_position - 1]
    if len(filler) < 2:
        raise ValueError("not enough filler tokens to construct the dummy-binding control")
    first_pair = ids[value_positions[0] - 3 : value_positions[0] + 1]
    dummy_pair = [first_pair[0], filler[0], first_pair[2], filler[1]]
    new_ids = [ids[0], *dummy_pair, *ids[1:]]
    if len(new_ids) > max_sequence_tokens:
        return None
    return {
        **row,
        "input_ids": new_ids,
        "query_position": query_position + 4,
        "value_positions": [position + 4 for position in value_positions],
        "answer_position": int(row["answer_position"]) + 4,
        "_position_probe_dummy_binding": True,
    }


def _evaluate_paired_position_probe(
    model,
    collator,
    rows,
    *,
    candidate_count,
    max_sequence_tokens,
    device,
    batch_size,
    seed,
    probe_examples,
    prefix_shift_tokens,
):
    if probe_examples == 0:
        return {"enabled": False}

    variants = []
    source_count = 0
    skipped_context = 0
    position_zero_rows = {}
    for row in rows:
        if source_count >= probe_examples:
            break
        row_variants = _permuted_target_position_rows(
            row,
            candidate_count=candidate_count,
            max_sequence_tokens=max_sequence_tokens,
            seed=seed,
        )
        if not row_variants:
            skipped_context += 1
            continue
        variants.extend(row_variants)
        position_zero_rows[int(row_variants[0]["_position_probe_source_id"])] = row_variants[0]
        source_count += 1

    if not variants:
        return {
            "enabled": True,
            "source_examples": 0,
            "skipped_for_context_limit": skipped_context,
            "by_target_pair_order_position": [],
        }

    measured = {}
    original_position_by_source = {}
    workspace_diag_batches = []
    for start in range(0, len(variants), batch_size):
        chunk = variants[start : start + batch_size]
        features = _features_with_query_trace(model, collator, chunk, device)
        _attach_workspace_token_metrics(model, features, chunk)
        workspace_diag_batches.append(_workspace_diagnostics(model))
        part = _batch_metrics(features, "full")
        readouts = features["readout"].detach().float().cpu()
        candidate_states = features["candidates"]["contextual_hidden"].detach().float().cpu()
        for batch_index, (variant, metrics) in enumerate(zip(chunk, part["per_example"])):
            source_id = variant["_position_probe_source_id"]
            target_position = variant["_position_probe_target_position"]
            original_position_by_source[source_id] = variant[
                "_position_probe_original_target_position"
            ]
            metrics["_readout_vector"] = readouts[batch_index].clone()
            metrics["_target_hidden_vector"] = candidate_states[
                batch_index, target_position
            ].clone()
            measured.setdefault(source_id, {})[target_position] = metrics

    position_summaries = []
    for position in range(candidate_count):
        position_rows = [
            (source_id, values[position])
            for source_id, values in measured.items()
            if position in values
        ]
        count = len(position_rows)
        denominator = max(1, count)
        correct = [row["candidate_correct"] for _, row in position_rows]
        nll = [row["candidate_nll"] for _, row in position_rows]
        margins = [row["target_margin"] for _, row in position_rows]
        paired_accuracy_delta = []
        paired_nll_delta = []
        paired_target_cosine_delta = []
        paired_best_distractor_cosine_delta = []
        paired_cosine_margin_delta = []
        readout_cosine_to_original = []
        target_state_cosine_to_original = []
        readout_only_cosine_delta = []
        target_state_only_cosine_delta = []
        readout_target_interaction = []
        for source_id, current in position_rows:
            original_position = original_position_by_source[source_id]
            original = measured[source_id][original_position]
            paired_accuracy_delta.append(
                float(current["candidate_correct"]) - float(original["candidate_correct"])
            )
            paired_nll_delta.append(current["candidate_nll"] - original["candidate_nll"])
            paired_target_cosine_delta.append(current["target_cosine"] - original["target_cosine"])
            paired_best_distractor_cosine_delta.append(
                current["best_distractor_cosine"] - original["best_distractor_cosine"]
            )
            paired_cosine_margin_delta.append(
                current["target_vs_best_cosine_margin"] - original["target_vs_best_cosine_margin"]
            )
            original_readout = original["_readout_vector"]
            original_target_state = original["_target_hidden_vector"]
            moved_readout = current["_readout_vector"]
            moved_target_state = current["_target_hidden_vector"]
            cosine_original = float(
                F.cosine_similarity(original_readout, original_target_state, dim=0).item()
            )
            cosine_readout_moved = float(
                F.cosine_similarity(moved_readout, original_target_state, dim=0).item()
            )
            cosine_target_moved = float(
                F.cosine_similarity(original_readout, moved_target_state, dim=0).item()
            )
            cosine_both_moved = float(
                F.cosine_similarity(moved_readout, moved_target_state, dim=0).item()
            )
            readout_cosine_to_original.append(
                float(F.cosine_similarity(moved_readout, original_readout, dim=0).item())
            )
            target_state_cosine_to_original.append(
                float(F.cosine_similarity(moved_target_state, original_target_state, dim=0).item())
            )
            readout_only_cosine_delta.append(cosine_readout_moved - cosine_original)
            target_state_only_cosine_delta.append(cosine_target_moved - cosine_original)
            readout_target_interaction.append(
                cosine_both_moved - cosine_readout_moved - cosine_target_moved + cosine_original
            )
        position_summaries.append(
            {
                "target_pair_order_position": position,
                "examples": count,
                "candidate_accuracy": sum(correct) / denominator,
                "candidate_nll": sum(nll) / denominator,
                "target_margin": sum(margins) / denominator,
                "target_cosine": sum(row["target_cosine"] for _, row in position_rows)
                / denominator,
                "mean_distractor_cosine": sum(
                    row["mean_distractor_cosine"] for _, row in position_rows
                )
                / denominator,
                "best_distractor_cosine": sum(
                    row["best_distractor_cosine"] for _, row in position_rows
                )
                / denominator,
                "target_vs_best_cosine_margin": sum(
                    row["target_vs_best_cosine_margin"] for _, row in position_rows
                )
                / denominator,
                "paired_accuracy_delta_vs_original_position": (
                    sum(paired_accuracy_delta) / denominator
                ),
                "paired_nll_delta_vs_original_position": sum(paired_nll_delta) / denominator,
                "paired_target_cosine_delta_vs_original_position": (
                    sum(paired_target_cosine_delta) / denominator
                ),
                "paired_best_distractor_cosine_delta_vs_original_position": (
                    sum(paired_best_distractor_cosine_delta) / denominator
                ),
                "paired_cosine_margin_delta_vs_original_position": (
                    sum(paired_cosine_margin_delta) / denominator
                ),
                "readout_cosine_to_original_readout": (
                    sum(readout_cosine_to_original) / denominator
                ),
                "target_state_cosine_to_original_target_state": (
                    sum(target_state_cosine_to_original) / denominator
                ),
                "cross_swap_readout_only_cosine_delta": (
                    sum(readout_only_cosine_delta) / denominator
                ),
                "cross_swap_target_state_only_cosine_delta": (
                    sum(target_state_only_cosine_delta) / denominator
                ),
                "cross_swap_readout_target_interaction": (
                    sum(readout_target_interaction) / denominator
                ),
                **{
                    key: sum(row[key] for _, row in position_rows if key in row)
                    / max(1, sum(key in row for _, row in position_rows))
                    for key in (
                        "target_write_update_sum",
                        "target_write_weight_entropy",
                        "target_write_top_update",
                        "query_read_entropy",
                        "query_read_max_probability",
                        "target_write_read_overlap",
                        "query_read_mass_on_target_write_top_slot",
                        "query_readout_reconstruction_cosine",
                        "query_readout_reconstruction_rmse",
                    )
                    if any(key in row for _, row in position_rows)
                },
                "target_write_read_top_slot_agreement_rate": (
                    sum(row["target_write_read_top_slot_agreement"] for _, row in position_rows)
                    / max(
                        1,
                        sum(
                            "target_write_read_top_slot_agreement" in row
                            for _, row in position_rows
                        ),
                    )
                    if any(
                        "target_write_read_top_slot_agreement" in row for _, row in position_rows
                    )
                    else None
                ),
            }
        )

    prefix_variants = []
    prefix_baselines = {}
    prefix_skipped_context = 0
    if prefix_shift_tokens > 0:
        for source_id, row in position_zero_rows.items():
            shifted = _shift_position_zero_after_bos(
                row,
                candidate_count=candidate_count,
                shift_tokens=prefix_shift_tokens,
                max_sequence_tokens=max_sequence_tokens,
            )
            if shifted is None:
                prefix_skipped_context += 1
                continue
            prefix_variants.append(shifted)
            prefix_baselines[source_id] = measured[source_id][0]

    prefix_metrics = []
    prefix_workspace_diag_batches = []
    for start in range(0, len(prefix_variants), batch_size):
        chunk = prefix_variants[start : start + batch_size]
        features = _features_with_query_trace(model, collator, chunk, device)
        _attach_workspace_token_metrics(model, features, chunk)
        prefix_workspace_diag_batches.append(_workspace_diagnostics(model))
        part = _batch_metrics(features, "full")
        for variant, metrics in zip(chunk, part["per_example"]):
            baseline = prefix_baselines[variant["_position_probe_source_id"]]
            prefix_metrics.append(
                {
                    "baseline_correct": bool(baseline["candidate_correct"]),
                    "prefix_correct": bool(metrics["candidate_correct"]),
                    "baseline_nll": baseline["candidate_nll"],
                    "prefix_nll": metrics["candidate_nll"],
                    "baseline_target_cosine": baseline["target_cosine"],
                    "prefix_target_cosine": metrics["target_cosine"],
                    "accuracy_delta": float(metrics["candidate_correct"])
                    - float(baseline["candidate_correct"]),
                    "nll_delta": metrics["candidate_nll"] - baseline["candidate_nll"],
                    "target_cosine_delta": metrics["target_cosine"] - baseline["target_cosine"],
                    "best_distractor_cosine_delta": (
                        metrics["best_distractor_cosine"] - baseline["best_distractor_cosine"]
                    ),
                    "cosine_margin_delta": (
                        metrics["target_vs_best_cosine_margin"]
                        - baseline["target_vs_best_cosine_margin"]
                    ),
                }
            )

    prefix_denominator = max(1, len(prefix_metrics))
    bos_prefix_control = {
        "enabled": prefix_shift_tokens > 0,
        "shift_tokens_after_bos": prefix_shift_tokens,
        "examples": len(prefix_metrics),
        "skipped_for_context_limit": prefix_skipped_context,
        "control": "target remains at pair-order position 0; all bindings and target-to-query delay are unchanged; first binding is shifted later in absolute token position",
        "unshifted_position_zero_candidate_accuracy": (
            sum(row["baseline_correct"] for row in prefix_metrics) / prefix_denominator
            if prefix_metrics
            else None
        ),
        "prefix_shifted_candidate_accuracy": (
            sum(row["prefix_correct"] for row in prefix_metrics) / prefix_denominator
            if prefix_metrics
            else None
        ),
        "unshifted_position_zero_candidate_nll": (
            sum(row["baseline_nll"] for row in prefix_metrics) / prefix_denominator
            if prefix_metrics
            else None
        ),
        "prefix_shifted_candidate_nll": (
            sum(row["prefix_nll"] for row in prefix_metrics) / prefix_denominator
            if prefix_metrics
            else None
        ),
        "unshifted_position_zero_target_cosine": (
            sum(row["baseline_target_cosine"] for row in prefix_metrics) / prefix_denominator
            if prefix_metrics
            else None
        ),
        "prefix_shifted_target_cosine": (
            sum(row["prefix_target_cosine"] for row in prefix_metrics) / prefix_denominator
            if prefix_metrics
            else None
        ),
        "paired_accuracy_delta_vs_unshifted_position_zero": (
            sum(row["accuracy_delta"] for row in prefix_metrics) / prefix_denominator
            if prefix_metrics
            else None
        ),
        "paired_nll_delta_vs_unshifted_position_zero": (
            sum(row["nll_delta"] for row in prefix_metrics) / prefix_denominator
            if prefix_metrics
            else None
        ),
        "paired_target_cosine_delta_vs_unshifted_position_zero": (
            sum(row["target_cosine_delta"] for row in prefix_metrics) / prefix_denominator
            if prefix_metrics
            else None
        ),
        "paired_best_distractor_cosine_delta_vs_unshifted_position_zero": (
            sum(row["best_distractor_cosine_delta"] for row in prefix_metrics) / prefix_denominator
            if prefix_metrics
            else None
        ),
        "paired_cosine_margin_delta_vs_unshifted_position_zero": (
            sum(row["cosine_margin_delta"] for row in prefix_metrics) / prefix_denominator
            if prefix_metrics
            else None
        ),
        "workspace_diagnostics": _average_diagnostics(prefix_workspace_diag_batches),
    }

    dummy_variants = []
    dummy_baselines = {}
    dummy_skipped_context = 0
    for source_id, row in position_zero_rows.items():
        dummy = _prepend_dummy_binding(
            row,
            candidate_count=candidate_count,
            max_sequence_tokens=max_sequence_tokens,
        )
        if dummy is None:
            dummy_skipped_context += 1
            continue
        dummy_variants.append(dummy)
        dummy_baselines[source_id] = measured[source_id][0]

    dummy_metrics = []
    dummy_workspace_diag_batches = []
    for start in range(0, len(dummy_variants), batch_size):
        chunk = dummy_variants[start : start + batch_size]
        features = _features_with_query_trace(model, collator, chunk, device)
        _attach_workspace_token_metrics(model, features, chunk)
        dummy_workspace_diag_batches.append(_workspace_diagnostics(model))
        part = _batch_metrics(features, "full")
        for variant, metrics in zip(chunk, part["per_example"]):
            baseline = dummy_baselines[variant["_position_probe_source_id"]]
            dummy_metrics.append(
                {
                    "baseline_correct": bool(baseline["candidate_correct"]),
                    "dummy_correct": bool(metrics["candidate_correct"]),
                    "baseline_nll": baseline["candidate_nll"],
                    "dummy_nll": metrics["candidate_nll"],
                    "baseline_target_cosine": baseline["target_cosine"],
                    "dummy_target_cosine": metrics["target_cosine"],
                    "accuracy_delta": float(metrics["candidate_correct"])
                    - float(baseline["candidate_correct"]),
                    "nll_delta": metrics["candidate_nll"] - baseline["candidate_nll"],
                    "target_cosine_delta": metrics["target_cosine"] - baseline["target_cosine"],
                    "best_distractor_cosine_delta": (
                        metrics["best_distractor_cosine"] - baseline["best_distractor_cosine"]
                    ),
                    "cosine_margin_delta": (
                        metrics["target_vs_best_cosine_margin"]
                        - baseline["target_vs_best_cosine_margin"]
                    ),
                }
            )

    dummy_denominator = max(1, len(dummy_metrics))
    dummy_binding_control = {
        "enabled": True,
        "examples": len(dummy_metrics),
        "skipped_for_context_limit": dummy_skipped_context,
        "control": "prepend one valid four-token memory record using two non-candidate filler tokens; real bindings retain order and target-to-query delay; target remains candidate position 0",
        "unshifted_position_zero_candidate_accuracy": (
            sum(row["baseline_correct"] for row in dummy_metrics) / dummy_denominator
            if dummy_metrics
            else None
        ),
        "dummy_prefix_candidate_accuracy": (
            sum(row["dummy_correct"] for row in dummy_metrics) / dummy_denominator
            if dummy_metrics
            else None
        ),
        "unshifted_position_zero_candidate_nll": (
            sum(row["baseline_nll"] for row in dummy_metrics) / dummy_denominator
            if dummy_metrics
            else None
        ),
        "dummy_prefix_candidate_nll": (
            sum(row["dummy_nll"] for row in dummy_metrics) / dummy_denominator
            if dummy_metrics
            else None
        ),
        "unshifted_position_zero_target_cosine": (
            sum(row["baseline_target_cosine"] for row in dummy_metrics) / dummy_denominator
            if dummy_metrics
            else None
        ),
        "dummy_prefix_target_cosine": (
            sum(row["dummy_target_cosine"] for row in dummy_metrics) / dummy_denominator
            if dummy_metrics
            else None
        ),
        "paired_accuracy_delta_vs_unshifted_position_zero": (
            sum(row["accuracy_delta"] for row in dummy_metrics) / dummy_denominator
            if dummy_metrics
            else None
        ),
        "paired_nll_delta_vs_unshifted_position_zero": (
            sum(row["nll_delta"] for row in dummy_metrics) / dummy_denominator
            if dummy_metrics
            else None
        ),
        "paired_target_cosine_delta_vs_unshifted_position_zero": (
            sum(row["target_cosine_delta"] for row in dummy_metrics) / dummy_denominator
            if dummy_metrics
            else None
        ),
        "paired_best_distractor_cosine_delta_vs_unshifted_position_zero": (
            sum(row["best_distractor_cosine_delta"] for row in dummy_metrics) / dummy_denominator
            if dummy_metrics
            else None
        ),
        "paired_cosine_margin_delta_vs_unshifted_position_zero": (
            sum(row["cosine_margin_delta"] for row in dummy_metrics) / dummy_denominator
            if dummy_metrics
            else None
        ),
        "workspace_diagnostics": _average_diagnostics(dummy_workspace_diag_batches),
    }

    return {
        "enabled": True,
        "source_examples": source_count,
        "variants_evaluated": len(variants),
        "skipped_for_context_limit": skipped_context,
        "workspace_diagnostics": _average_diagnostics(workspace_diag_batches),
        "bos_prefix_shift_control": bos_prefix_control,
        "dummy_binding_prefix_control": dummy_binding_control,
        "controls": (
            "same bindings and exact target-to-query delay; target pair moved while "
            "distractor relative order is preserved; filler is truncated or extended "
            "from that example's filler tokens to maintain the delay"
        ),
        "by_target_pair_order_position": position_summaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--workspace-kv-data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-examples", type=int, default=1024)
    parser.add_argument(
        "--position-probe-examples",
        type=int,
        default=256,
        help="source examples for the paired all-position counterfactual probe; 0 disables it",
    )
    parser.add_argument(
        "--prefix-shift-tokens",
        type=int,
        default=4,
        help="also shift position-zero bindings by this many tokens after BOS; 0 disables",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--delay-bin-edges",
        type=int,
        nargs="+",
        default=[256, 400, 550, 700, 850, 1024],
        help="increasing delay_tokens edges; bins are left-closed/right-open, except the last",
    )
    args = parser.parse_args()
    if (
        args.batch_size < 2
        or args.eval_examples < 1
        or args.position_probe_examples < 0
        or args.prefix_shift_tokens < 0
    ):
        raise SystemExit(
            "batch size must be >=2, eval examples positive, and probe/shift values nonnegative"
        )
    if args.eval_examples % args.batch_size:
        raise SystemExit("eval examples must be a multiple of batch size")
    delay_edges = _parse_delay_bins(args.delay_bin_edges)
    test_path = args.workspace_kv_data_dir / "test.jsonl.gz"
    if not test_path.is_file():
        raise SystemExit("workspace KV data directory has no test.jsonl.gz")

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model, config, tokenizer, checkpoint_step = _checkpoint_model(
        args.checkpoint, args.tokenizer_path, device
    )
    workspace = getattr(getattr(model, "backbone", None), "parallel_workspace", None)
    if workspace is not None:
        workspace.capture_token_diagnostics = True
    collator = LanguageCollator(tokenizer, max_length=config.max_sequence_tokens)
    stream = JsonlBatchStream([test_path], batch_size=args.batch_size, seed=args.seed, split="test")
    if args.eval_examples > stream.split_row_count:
        raise SystemExit(
            f"requested {args.eval_examples} eval examples, but test split has "
            f"only {stream.split_row_count}; rebuild the dataset with a larger --test-examples"
        )
    batches = []
    delay_batches = []
    eval_rows = []
    workspace_diag_batches = []
    remaining = args.eval_examples
    with torch.no_grad():
        while remaining > 0:
            rows = stream.next_batch()[:remaining]
            if any("delay_tokens" not in row for row in rows):
                raise SystemExit("test rows must include delay_tokens for delay-binned metrics")
            features = _features_with_query_trace(model, collator, rows, device)
            _attach_workspace_token_metrics(model, features, rows)
            batches.append(features)
            workspace_diag_batches.append(_workspace_diagnostics(model))
            delay_batches.append([int(row["delay_tokens"]) for row in rows])
            eval_rows.extend(rows)
            remaining -= len(rows)

    conditions = {}
    slot_count = int(batches[0]["workspace_slot_count"])
    top_k_values = sorted({min(k, slot_count) for k in (1, 2, 4, 8, 16, slot_count)})
    condition_names = [
        "full",
        *(f"read_top_k_{k}" for k in top_k_values),
        *(f"leave_out_read_rank_{rank}" for rank in range(1, min(8, slot_count) + 1)),
        "exclude_target_write_slot",
        "oracle_write_slot",
        "zero_readout",
        "permuted_readout",
    ]
    condition_parts = {}
    for condition in condition_names:
        parts = [_batch_metrics(features, condition) for features in batches]
        condition_parts[condition] = parts
        conditions[condition] = _combine(parts)
        conditions[condition]["by_delay_tokens"] = _combine_by_delay(
            parts, delay_batches, delay_edges
        )
        conditions[condition]["by_target_pair_order_position"] = _combine_by_target_position(
            parts, batches[0]["candidate_count"]
        )
    chance = 1.0 / batches[0]["candidate_count"]
    native_lm_count = sum(int(features["answer_token_ids"].numel()) for features in batches)
    native_lm_accuracy = sum(
        int((features["lm_answer_prediction"] == features["answer_token_ids"]).sum().item())
        for features in batches
    ) / max(1, native_lm_count)
    native_lm_candidate_accuracy = sum(
        int((features["lm_candidate_prediction"] == features["answer_token_ids"]).sum().item())
        for features in batches
    ) / max(1, native_lm_count)
    position_probe = _evaluate_paired_position_probe(
        model,
        collator,
        eval_rows,
        candidate_count=batches[0]["candidate_count"],
        max_sequence_tokens=config.max_sequence_tokens,
        device=device,
        batch_size=args.batch_size,
        seed=args.seed,
        probe_examples=args.position_probe_examples,
        prefix_shift_tokens=args.prefix_shift_tokens,
    )
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": checkpoint_step,
        "workspace_kv_data_dir": str(args.workspace_kv_data_dir),
        "examples": native_lm_count,
        "chance_accuracy": chance,
        "native_language_model": {
            "answer_accuracy": native_lm_accuracy,
            "candidate_restricted_answer_accuracy": native_lm_candidate_accuracy,
        },
        "workspace_diagnostics": _average_diagnostics(workspace_diag_batches),
        "pointer_copy": conditions,
        "oracle_vs_learned_reader": {
            "candidate_accuracy_delta": (
                conditions["oracle_write_slot"]["candidate_accuracy"]
                - conditions["full"]["candidate_accuracy"]
            ),
            "candidate_nll_delta": (
                conditions["oracle_write_slot"]["candidate_nll"]
                - conditions["full"]["candidate_nll"]
            ),
        },
        "slot_mixture_diagnostics": {
            "top_k_values": top_k_values,
            "readout_reconstruction_cosine": conditions["full"].get(
                "query_readout_reconstruction_cosine"
            ),
            "readout_reconstruction_rmse": conditions["full"].get(
                "query_readout_reconstruction_rmse"
            ),
            "full_vs_target_write_slot_excluded_accuracy_delta": (
                conditions["full"]["candidate_accuracy"]
                - conditions["exclude_target_write_slot"]["candidate_accuracy"]
            ),
            "full_vs_target_write_slot_excluded_nll_delta": (
                conditions["exclude_target_write_slot"]["candidate_nll"]
                - conditions["full"]["candidate_nll"]
            ),
        },
        "read_rank_leave_one_out": {
            "rank_semantics": "rank 1 is the largest learned query read weight; for each example, remove that rank's slot, renormalize all remaining read weights, and rescore",
            "paired_vs_full": {
                str(rank): _paired_condition_delta(
                    condition_parts["full"],
                    condition_parts[f"leave_out_read_rank_{rank}"],
                )
                for rank in range(1, min(8, slot_count) + 1)
            },
        },
        "oracle_write_slot_intervention": (
            "at the query, replace the learned read distribution with a one-hot read from the slot having the largest write update at the target value token; score that slot state against the same contextual candidate states"
        ),
        "paired_position_permutation_probe": position_probe,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
