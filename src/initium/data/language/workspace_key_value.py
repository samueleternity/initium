"""Explicit key/value workspace task utilities for the language trainer."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def key_value_retrieval_loss(readout, candidate_hidden, batch, *, temperature: float = 0.1):
    """Score paired value states using only the cue-conditioned workspace readout.

    The cue and target labels select the correct row during data construction. Neither
    cue features nor candidate keys are passed to this scoring function, preventing a
    side-channel from solving the contrastive retrieval objective.
    """
    if readout is None or candidate_hidden is None:
        raise RuntimeError("parallel workspace did not expose its key/value readback tensors")
    if temperature <= 0:
        raise ValueError("retrieval temperature must be positive")
    device = readout.device
    query_positions = batch["query_positions"].to(device)
    value_positions = batch["value_positions"].to(device)
    target_indices = batch["target_indices"].to(device)
    batch_indices = torch.arange(readout.shape[0], device=device)
    query = readout[batch_indices, query_positions].float()
    values = candidate_hidden[batch_indices[:, None], value_positions].detach().float()
    logits = (
        F.normalize(query, dim=-1).unsqueeze(1)
        * F.normalize(values, dim=-1)
    ).sum(-1) / float(temperature)
    loss = F.cross_entropy(logits, target_indices)
    accuracy = (logits.argmax(-1) == target_indices).float().mean()
    return loss, accuracy, logits


def answer_accuracy(logits, batch):
    """Exact next-token answer accuracy at the single supervised answer per row."""
    device = logits.device
    batch_indices = torch.arange(logits.shape[0], device=device)
    answer_positions = batch["answer_positions"].to(device)
    answer_ids = batch["answer_token_ids"].to(device)
    prediction = logits[batch_indices, answer_positions - 1].argmax(-1)
    return (prediction == answer_ids).float().mean()
