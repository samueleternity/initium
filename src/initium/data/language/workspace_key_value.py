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


def candidate_answer_metrics(logits, batch):
    """Score the answer among the example's candidate values, plus its logit margin."""
    device = logits.device
    batch_indices = torch.arange(logits.shape[0], device=device)
    answer_positions = batch["answer_positions"].to(device)
    value_positions = batch["value_positions"].to(device)
    target_indices = batch["target_indices"].to(device)
    input_ids = batch["input_ids"].to(device)
    candidate_token_ids = input_ids[batch_indices[:, None], value_positions]
    candidate_logits = logits[
        batch_indices, answer_positions - 1
    ].gather(1, candidate_token_ids)
    loss = F.cross_entropy(candidate_logits.float(), target_indices)
    accuracy = (candidate_logits.argmax(-1) == target_indices).float().mean()
    target_logits = candidate_logits.gather(1, target_indices[:, None]).squeeze(1)
    competitors = candidate_logits.scatter(
        1, target_indices[:, None], float("-inf")
    ).amax(-1)
    margin = (target_logits - competitors).mean()
    return loss, accuracy, margin


def direct_answer_logits(answer_head, query_hidden, workspace_readout, output_weight, batch):
    """Score values from the pre-workspace query state and its retrieved readout."""
    if answer_head is None:
        raise ValueError("direct workspace KV answer head is not enabled")
    if workspace_readout is None:
        raise RuntimeError("parallel workspace did not expose readout for direct answer scoring")
    device = query_hidden.device
    batch_indices = torch.arange(query_hidden.shape[0], device=device)
    query_positions = batch["query_positions"].to(device)
    input_ids = batch["input_ids"].to(device)
    value_positions = batch["value_positions"].to(device)
    candidate_ids = input_ids[batch_indices[:, None], value_positions]
    query_state = query_hidden[batch_indices, query_positions]
    readout = workspace_readout[batch_indices, query_positions]
    candidate_embeddings = output_weight[candidate_ids].detach()
    return answer_head(query_state, readout, candidate_embeddings)


def direct_answer_metrics(logits, batch):
    """Candidate-restricted loss, accuracy, and target-vs-best margin."""
    device = logits.device
    target_indices = batch["target_indices"].to(device)
    loss = F.cross_entropy(logits.float(), target_indices)
    accuracy = (logits.argmax(-1) == target_indices).float().mean()
    target_logits = logits.gather(1, target_indices[:, None]).squeeze(1)
    competitors = logits.scatter(1, target_indices[:, None], float("-inf")).amax(-1)
    margin = (target_logits - competitors).mean()
    return loss, accuracy, margin
