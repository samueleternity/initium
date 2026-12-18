"""Composable language, JEPA-style, transition, and logic losses."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from initium.data.language.config import LossWeights


def causal_lm_loss(logits: torch.Tensor, token_ids: torch.Tensor, *, ignore_index: int = -100):
    """Next-token loss at every unmasked document position (B,T,V; B,T)."""
    if logits.size(1) < 2:
        return logits.sum() * 0.0
    targets = token_ids[:, 1:].reshape(-1)
    if not targets.ne(ignore_index).any():
        return logits.sum() * 0.0
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)), targets, ignore_index=ignore_index
    )


def chunked_lm_loss(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    chunk: int = 2048,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Next-token CE with chunked vocabulary projection and recomputed backward."""
    if hidden.ndim != 3 or token_ids.ndim != 2 or hidden.shape[:2] != token_ids.shape:
        raise ValueError("hidden states and token IDs must have compatible (batch, time) shapes")
    if chunk < 1:
        raise ValueError("chunk must be positive")
    if hidden.size(1) < 2:
        return hidden.sum() * 0.0
    states = hidden[:, :-1].reshape(-1, hidden.size(-1))
    targets = token_ids[:, 1:].reshape(-1)
    count = targets.ne(ignore_index).sum().clamp_min(1)

    def part(states_chunk, output_weight, target_chunk):
        logits = F.linear(states_chunk, output_weight)
        return F.cross_entropy(logits, target_chunk, ignore_index=ignore_index, reduction="sum")

    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, states.size(0), chunk):
        state_chunk = states[start : start + chunk]
        target_chunk = targets[start : start + chunk]
        if torch.is_grad_enabled() and (state_chunk.requires_grad or weight.requires_grad):
            total = total + checkpoint(part, state_chunk, weight, target_chunk, use_reentrant=False)
        else:
            total = total + part(state_chunk, weight, target_chunk)
    return total / count


@torch.no_grad()
def chunked_lm_token_losses(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    chunk: int = 2048,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Per-target next-token CE without retaining a full-sequence vocabulary tensor."""
    if hidden.ndim != 3 or token_ids.ndim != 2 or hidden.shape[:2] != token_ids.shape:
        raise ValueError("hidden states and token IDs must have compatible (batch, time) shapes")
    if chunk < 1:
        raise ValueError("chunk must be positive")
    states = hidden[:, :-1].reshape(-1, hidden.size(-1))
    targets = token_ids[:, 1:].reshape(-1)
    losses = hidden.new_zeros(targets.shape, dtype=torch.float32)
    for start in range(0, states.size(0), chunk):
        end = min(start + chunk, states.size(0))
        logits = F.linear(states[start:end].float(), weight.float())
        losses[start:end] = F.cross_entropy(
            logits, targets[start:end], reduction="none", ignore_index=ignore_index
        )
    return losses.view_as(token_ids[:, 1:])


def same_state_loss(
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    variance_weight: float = 1.0,
    covariance_weight: float = 0.04,
    eps: float = 1e-4,
) -> torch.Tensor:
    """View agreement plus VICReg variance/covariance anti-collapse regularization."""
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("paired state embeddings must have identical (batch, dim) shapes")
    invariance = F.mse_loss(first, second)
    z = torch.cat((first, second), dim=0)
    z = z - z.mean(dim=0)
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    variance = F.relu(1.0 - std).mean()
    if z.size(0) < 2:
        covariance = z.new_zeros(())
    else:
        cov = z.T @ z / (z.size(0) - 1)
        off_diag = cov - torch.diag(torch.diagonal(cov))
        covariance = off_diag.square().sum() / z.size(1)
    return invariance + variance_weight * variance + covariance_weight * covariance


def transition_loss(
    predicted_future: torch.Tensor, target_future: torch.Tensor, *, margin: float = 1.0
) -> torch.Tensor:
    """Action-conditioned latent prediction with a negative-state separation term."""
    if predicted_future.shape != target_future.shape or predicted_future.ndim != 2:
        raise ValueError("transition embeddings must have identical (batch, dim) shapes")
    positive = F.smooth_l1_loss(predicted_future, target_future)
    if predicted_future.size(0) < 2:
        return positive
    negatives = target_future.roll(1, dims=0)
    pos_dist = (predicted_future - target_future).norm(dim=-1)
    neg_dist = (predicted_future - negatives).norm(dim=-1)
    valid = (target_future != negatives).any(dim=-1)
    contrast = F.relu(margin + pos_dist - neg_dist)
    return positive + (contrast[valid].mean() if valid.any() else positive.new_zeros(()))


def logic_state_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor | None = None):
    """Supervise discrete state/update/contradiction labels."""
    losses = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
    )
    if mask is None:
        return losses.mean()
    weights = mask.to(losses.dtype).reshape(-1)
    return (losses * weights).sum() / weights.sum().clamp_min(1)


@dataclass
class LossBundle:
    text: torch.Tensor | None = None
    same_state: torch.Tensor | None = None
    transition: torch.Tensor | None = None
    logic: torch.Tensor | None = None
    dialogue: torch.Tensor | None = None
    workspace_kv: torch.Tensor | None = None
    auxiliary: torch.Tensor | None = None

    def total(self, weights: LossWeights | None = None) -> torch.Tensor:
        if weights is None:
            weights = LossWeights()
        available = {
            "text": self.text,
            "same_state": self.same_state,
            "transition": self.transition,
            "logic": self.logic,
            "dialogue": self.dialogue,
            "workspace_kv": self.workspace_kv,
        }
        terms = [
            value * getattr(weights, name)
            for name, value in available.items()
            if value is not None and getattr(weights, name) > 0
        ]
        if self.auxiliary is not None:
            terms.append(self.auxiliary)
        if not terms:
            raise ValueError("no enabled objective losses were supplied")
        return torch.stack(terms).sum()
