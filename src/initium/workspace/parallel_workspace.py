"""Dense, fully parallel workspace: per-token slot writes via a chunked affine scan."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _affine_scan(
    a: torch.Tensor,
    b: torch.Tensor,
    c0: torch.Tensor,
    chunk: int,
    tril_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """c_t = a_t * c_{t-1} + b_t. a: (B,T,S), b: (B,T,S,D), c0: (B,S,D) -> (B,T,S,D)."""
    B, T, S, D = b.shape
    pad = (-T) % chunk
    if pad:  # identity padding at the end (a=1, b=0)
        a = F.pad(a, (0, 0, 0, pad), value=1.0)
        b = F.pad(b, (0, 0, 0, 0, 0, pad))
    n = (T + pad) // chunk
    L = a.log().clamp_min(-9.0).view(B, n, chunk, S).cumsum(2)
    diff = L.unsqueeze(3) - L.unsqueeze(2)  # (B,n,i,j,S) = L_i - L_j
    if tril_mask is None:
        tril_mask = torch.ones(chunk, chunk, dtype=torch.bool, device=b.device).tril()
    tril = tril_mask.view(1, 1, chunk, chunk, 1)
    decay = diff.masked_fill(~tril, float("-inf")).exp()
    loc = torch.einsum("bnijs,bnjsd->bnisd", decay, b.view(B, n, chunk, S, D))
    tot, ends = L[:, :, -1].exp(), loc[:, :, -1]
    prev, carry = [], c0
    for i in range(n):  # n = T/chunk iterations only
        prev.append(carry)
        carry = tot[:, i, :, None] * carry + ends[:, i]
    c = loc + L.exp().unsqueeze(-1) * torch.stack(prev, 1).unsqueeze(2)
    return c.reshape(B, n * chunk, S, D)[:, :T]


class ParallelWorkspace(nn.Module):
    _scan_tril_mask: torch.Tensor

    def __init__(
        self,
        d_model: int,
        num_slots: int = 5,
        key_dim: int = 64,
        chunk: int = 32,
        write_topk: int = 0,
        moe_feed: bool = False,
        readback_prediction_lambda: float = 0.0,
        read_before_write: bool = False,
        retrieval_lambda: float = 0.0,
        retrieval_mode: str = "lag",
        retrieval_min_lag: int = 8,
        retrieval_max_lag: int = 128,
        retrieval_queries: int = 8,
        retrieval_negatives: int = 31,
        retrieval_temperature: float = 0.1,
        ignition: bool = False,
        ignition_rate: float = 0.1,
        ignition_lambda: float = 0.1,
        broadcast_blocks: tuple = (),
        recurrent_feedback: bool = False,
        feedback_broadcast_blocks: tuple | None = None,
        ignition_feedback_only: bool = False,
        reader_conditioned_ignition: bool = False,
        competition_blocks: tuple = (),
        competition_topk: int = 0,
        intermediate_write_stages: tuple = (),
    ):
        super().__init__()
        if min(d_model, num_slots, key_dim, chunk) < 1:
            raise ValueError("parallel workspace dimensions must be positive")
        if not 0 <= write_topk <= num_slots:
            raise ValueError("write_topk must be between zero and num_slots")
        if not math.isfinite(readback_prediction_lambda) or readback_prediction_lambda < 0:
            raise ValueError("readback prediction loss weight must be finite and nonnegative")
        if not math.isfinite(retrieval_lambda) or retrieval_lambda < 0:
            raise ValueError("retrieval loss weight must be finite and nonnegative")
        if retrieval_mode not in {"lag", "content", "key_value"}:
            raise ValueError("retrieval mode must be one of: lag, content, key_value")
        if not math.isfinite(ignition_rate) or not 0.0 < ignition_rate < 1.0:
            raise ValueError("ignition rate must be finite and between zero and one")
        if not math.isfinite(ignition_lambda) or ignition_lambda < 0:
            raise ValueError("ignition regularization weight must be finite and nonnegative")
        if min(retrieval_min_lag, retrieval_queries, retrieval_negatives) < 1:
            raise ValueError("retrieval lag, query count, and negative count must be positive")
        if retrieval_max_lag <= retrieval_min_lag:
            raise ValueError("retrieval max lag must exceed min lag to provide negatives")
        if not math.isfinite(retrieval_temperature) or retrieval_temperature <= 0:
            raise ValueError("retrieval temperature must be finite and positive")
        self.d_model, self.num_slots, self.key_dim, self.chunk = d_model, num_slots, key_dim, chunk
        self.write_topk = int(write_topk)
        self.ignition = bool(ignition)
        self.ignition_rate = float(ignition_rate)
        self.ignition_lambda = float(ignition_lambda)
        self.Ws = nn.Linear(d_model, 1) if self.ignition else None
        self.ignition_eval_mode = "salience_topk"
        self.ignition_eval_rate: float | None = None
        self._ignition_eval_random_seed = 0
        self._ignition_eval_random_counter = 0
        if self.Ws is not None:
            nn.init.normal_(self.Ws.weight, mean=0.0, std=0.01)
            nn.init.constant_(
                self.Ws.bias, math.log(self.ignition_rate / (1.0 - self.ignition_rate))
            )
        self.broadcast_blocks = tuple(int(b) for b in broadcast_blocks)
        self.recurrent_feedback = bool(recurrent_feedback)
        self.ignition_feedback_only = bool(ignition_feedback_only)
        if self.recurrent_feedback and (not self.ignition or not self.broadcast_blocks):
            raise ValueError(
                "recurrent workspace feedback requires ignition and dense broadcast readers"
            )
        if self.ignition_feedback_only and not self.recurrent_feedback:
            raise ValueError("feedback-only ignition requires recurrent workspace feedback")
        # Reuse the workspace's trained key/value projections so enabling this
        # forward-path experiment adds no parameters and can branch from an
        # existing ignition checkpoint. The single feedback gain is fixed and
        # bounded to avoid an unconstrained positive loop.
        self.feedback_gain = 0.1
        self.feedback_broadcast_blocks = tuple(
            self.broadcast_blocks
            if feedback_broadcast_blocks is None
            else (int(b) for b in feedback_broadcast_blocks)
        )
        if self.recurrent_feedback and (
            not self.feedback_broadcast_blocks
            or len(set(self.feedback_broadcast_blocks)) != len(self.feedback_broadcast_blocks)
            or any(b not in self.broadcast_blocks for b in self.feedback_broadcast_blocks)
        ):
            raise ValueError("feedback broadcast blocks must be a nonempty subset of dense readers")
        self.reader_conditioned_ignition = bool(reader_conditioned_ignition)
        if self.reader_conditioned_ignition and not (
            self.ignition and self.recurrent_feedback and self.ignition_feedback_only
        ):
            raise ValueError(
                "reader-conditioned ignition requires ignition, recurrent feedback, "
                "and feedback-only gating"
            )
        self.reader_ignition_heads = nn.ModuleDict()
        if self.reader_conditioned_ignition:
            initial_bias = math.log(self.ignition_rate / (1.0 - self.ignition_rate))
            for block in self.feedback_broadcast_blocks:
                head = nn.Linear(3 * d_model, 1)
                nn.init.zeros_(head.weight)
                nn.init.constant_(head.bias, initial_bias)
                self.reader_ignition_heads[str(block)] = head
        self.competition_blocks = tuple(int(b) for b in competition_blocks)
        self.competition_topk = int(competition_topk)
        self.intermediate_write_stages = tuple(
            tuple(int(b) for b in stage) for stage in intermediate_write_stages
        )
        if len(self.competition_blocks) == 1:
            raise ValueError("writer competition requires at least two source blocks")
        if self.competition_blocks and not 0 <= self.competition_topk <= len(
            self.competition_blocks
        ):
            raise ValueError("competition_topk must be zero (soft) or within the source count")
        previous_stage_end = max(self.competition_blocks, default=-1)
        seen_stage_blocks = set(self.competition_blocks)
        for stage in self.intermediate_write_stages:
            if (
                len(stage) < 2
                or len(set(stage)) != len(stage)
                or min(stage) <= previous_stage_end
                or any(block in seen_stage_blocks for block in stage)
                or (self.competition_topk and self.competition_topk > len(stage))
            ):
                raise ValueError("intermediate competition stages must be ordered source groups")
            if not any(block > max(stage) for block in self.broadcast_blocks):
                raise ValueError("intermediate competition stage has no later reader")
            if not any(previous_stage_end < block <= max(stage) for block in self.broadcast_blocks):
                raise ValueError("intermediate competition stage has no prior reader")
            previous_stage_end = max(stage)
            seen_stage_blocks.update(stage)
        if self.intermediate_write_stages and not self.competition_blocks:
            raise ValueError("intermediate writer stages require initial writer competition")
        self.competition_query = (
            nn.Linear(d_model, key_dim, bias=False) if self.competition_blocks else None
        )
        self.competition_key = (
            nn.Linear(d_model, key_dim, bias=False) if self.competition_blocks else None
        )
        _nb = len(self.broadcast_blocks)
        self.bc_Wq = nn.ModuleList(nn.Linear(d_model, key_dim) for _ in range(_nb))
        self.bc_Wo = nn.ModuleList(nn.Linear(d_model, d_model) for _ in range(_nb))
        for module in self.bc_Wo:
            if not isinstance(module, nn.Linear):
                raise TypeError("workspace broadcast outputs must be linear layers")
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)
        self.scale = key_dim**-0.5
        # This mask is invariant across batches and steps. A non-persistent
        # buffer follows .to(device) without changing checkpoint state dicts.
        self.register_buffer(
            "_scan_tril_mask",
            torch.ones(chunk, chunk, dtype=torch.bool).tril(),
            persistent=False,
        )
        self.last_diag: dict[str, Any] = {}
        self.slot_keys = nn.Parameter(torch.randn(num_slots, key_dim))
        self.read_keys = nn.Parameter(torch.randn(num_slots, key_dim))
        self.Wk = nn.Linear(d_model, key_dim)
        self.Wv = nn.Linear(d_model, d_model)
        self.Wu = nn.Linear(d_model, num_slots)
        self.Wq = nn.Linear(d_model, key_dim)
        self.Wo = nn.Linear(d_model, d_model)
        self.read_gate = nn.Parameter(torch.zeros(()))
        self.readout_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.probe = nn.Linear(d_model, 16)
        nn.init.zeros_(self.Wo.weight)
        nn.init.zeros_(self.Wo.bias)
        nn.init.constant_(self.Wu.bias, -3.0)
        self.moe_feed = bool(moe_feed)
        self.read_before_write = bool(read_before_write)
        self.readback_prediction_lambda = float(readback_prediction_lambda)
        self.readback_predictor = (
            nn.Linear(d_model, d_model, bias=False) if self.readback_prediction_lambda > 0 else None
        )
        self.retrieval_lambda = float(retrieval_lambda)
        self.retrieval_mode = retrieval_mode
        self.retrieval_min_lag = int(retrieval_min_lag)
        self.retrieval_max_lag = int(retrieval_max_lag)
        self.retrieval_queries = int(retrieval_queries)
        self.retrieval_negatives = int(retrieval_negatives)
        self.retrieval_temperature = float(retrieval_temperature)
        self.retrieval_query = (
            nn.Linear(d_model + (32 if retrieval_mode == "lag" else 0), d_model, bias=False)
            if self.retrieval_lambda > 0
            else None
        )
        self.retrieval_key = (
            nn.Linear(d_model, d_model, bias=False) if self.retrieval_lambda > 0 else None
        )
        self.retrieval_lag_embedding = (
            nn.Embedding(self.retrieval_max_lag + 1, 32)
            if self.retrieval_lambda > 0 and retrieval_mode == "lag"
            else None
        )
        self.retrieval_value = (
            nn.Linear(d_model, d_model, bias=False)
            if self.retrieval_lambda > 0 and retrieval_mode == "key_value"
            else None
        )
        self._aux_loss: torch.Tensor | None = None
        self.last_retrieval_readout: torch.Tensor | None = None
        self.last_retrieval_hidden: torch.Tensor | None = None
        self.capture_token_diagnostics = False
        self.last_token_diagnostics: dict[str, torch.Tensor] | None = None
        self.token_diagnostic_query_positions: list[int] | None = None
        if self.moe_feed:
            self.moe_norm = nn.LayerNorm(d_model)
            self.Wm = nn.Linear(d_model, d_model, bias=False)
            nn.init.zeros_(self.Wm.weight)

    def init_state(self, batch: int, device=None) -> torch.Tensor:
        return torch.zeros(batch, self.num_slots, self.d_model, device=device, dtype=torch.float32)

    def broadcast_read(self, k, h, slots, bypass=False, gate=None):
        """Block-k reader over the shared slot trajectory (B,T,S,D)."""
        if bypass:
            return torch.zeros_like(h)
        with torch.autocast(device_type=h.device.type, enabled=False):
            alpha = (self.bc_Wq[k](h.float()) @ self.read_keys.t() * self.scale).softmax(-1)
            message = self.bc_Wo[k](torch.einsum("bts,btsd->btd", alpha, slots))
            return message if gate is None else message * gate.float().unsqueeze(-1)

    def refine_slots_from_feedback(self, slots, receiver_outputs, gate, valid_mask=None):
        """Refine ephemeral slot activity once; persistent memory writes stay unchanged."""
        if not self.recurrent_feedback:
            raise RuntimeError("recurrent workspace feedback is disabled")
        if not receiver_outputs:
            raise ValueError("recurrent workspace feedback requires reader outputs")
        with torch.autocast(device_type=slots.device.type, enabled=False):
            receiver_stack = torch.stack([value.float() for value in receiver_outputs], dim=0)
            if isinstance(gate, tuple | list):
                reader_gates = torch.stack([value.float() for value in gate], dim=0)
                weighted_feedback = (receiver_stack * reader_gates.unsqueeze(-1)).sum(0)
                access = reader_gates.mean(0)
                feedback = weighted_feedback / reader_gates.sum(0).clamp_min(1.0).unsqueeze(-1)
            else:
                feedback = receiver_stack.mean(0)
                access = gate.float()
            normalized = self.readout_norm(feedback)
            query = self.Wk(normalized)
            slot_weights = (query @ self.read_keys.t() * self.scale).softmax(-1)
            update = torch.tanh(self.Wv(normalized))
            update = update.unsqueeze(2) * slot_weights.unsqueeze(-1)
            if valid_mask is not None:
                access = access * valid_mask.to(device=access.device, dtype=access.dtype)
            gain = slots.new_tensor(self.feedback_gain, dtype=torch.float32)
            refined = self.readout_norm(
                slots.float() + gain * access.unsqueeze(-1).unsqueeze(-1) * update
            )
        return refined, feedback, gain

    def reader_conditioned_ignition_gate(
        self,
        block,
        reader_input,
        workspace_message,
        reader_output,
        valid_mask=None,
    ):
        """Predict this reader's second-pass gate from its input, read, and response."""
        if not self.reader_conditioned_ignition:
            raise RuntimeError("reader-conditioned ignition is disabled")
        head = self.reader_ignition_heads[str(block)]
        with torch.autocast(device_type=reader_output.device.type, enabled=False):
            local = self.readout_norm(reader_input.float())
            message = self.readout_norm(workspace_message.float())
            response = self.readout_norm((reader_output - reader_input).float())
            features = torch.cat((local, message, response), dim=-1)
            probability = torch.sigmoid(head(features).squeeze(-1))
        gate, fired = self._ignition_gate(probability, valid_mask)
        return probability, gate, fired

    def add_reader_ignition_rate_loss(self, probabilities, valid_mask=None):
        """Constrain the mean second-pass reader firing rate to its configured target."""
        if not probabilities:
            raise ValueError("reader ignition rate loss requires reader probabilities")
        stack = torch.stack(probabilities, dim=0)
        mask = (
            torch.ones_like(stack[0])
            if valid_mask is None
            else valid_mask.to(device=stack.device, dtype=stack.dtype)
        )
        rate = (stack * mask.unsqueeze(0)).sum() / (mask.sum().clamp_min(1.0) * stack.shape[0])
        if self.training:
            term = self.ignition_lambda * (rate - self.ignition_rate).square()
            self._aux_loss = term if self._aux_loss is None else self._aux_loss + term
        return rate

    def _compete_writers(
        self,
        h: torch.Tensor,
        candidates: torch.Tensor,
        *,
        expected_sources: int | None = None,
    ):
        """Select among block-level writer representations, then pool the winners."""
        if self.competition_query is None or self.competition_key is None:
            raise ValueError("writer candidates were provided without configured competition")
        if candidates.ndim != 4 or candidates.shape[:2] != h.shape[:2]:
            raise ValueError("competition candidates must have shape (batch,time,sources,width)")
        if expected_sources is not None and candidates.shape[2] != expected_sources:
            raise ValueError("competition candidate count does not match configured source blocks")
        if candidates.shape[2] < 2:
            raise ValueError("writer competition requires at least two candidate sources")
        scores = (
            self.competition_query(h.float()).unsqueeze(2)
            * self.competition_key(candidates.float())
        ).sum(-1) * self.scale
        soft_weights = scores.softmax(-1)
        if self.competition_topk:
            selected = scores.topk(self.competition_topk, dim=-1).indices
            hard_mask = torch.zeros_like(scores).scatter(-1, selected, 1.0)
            hard_weights = soft_weights * hard_mask
            hard_weights = hard_weights / hard_weights.sum(-1, keepdim=True).clamp_min(1e-8)
            weights = hard_weights + soft_weights - soft_weights.detach()
        else:
            weights = soft_weights
        pooled = (weights.unsqueeze(-1) * candidates.float()).sum(2)
        return pooled, weights

    def update_from_competition_sources(
        self,
        h: torch.Tensor,
        state: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        competition_sources: torch.Tensor,
        expected_sources: int,
        write_factors: tuple[tuple[torch.Tensor, torch.Tensor], ...],
        shuffle_readback: bool = False,
    ):
        """Build a causal slot trajectory from a later layer competition stage.

        This composes the new layer's write transition after all earlier write
        transitions at each token, without injecting another read into the
        writer block. The composed causal scan uses the chunk's incoming state,
        so early tokens are never seeded from a later token's state.
        """
        if self.competition_query is None or self.competition_key is None:
            raise ValueError("intermediate writer updates require configured competition")
        if competition_sources is None:
            raise ValueError("intermediate writer updates require captured layer sources")
        if h.ndim != 3 or state.ndim != 3 or competition_sources.ndim != 4:
            raise ValueError("invalid intermediate writer tensor ranks")
        if competition_sources.shape[:2] != h.shape[:2]:
            raise ValueError("intermediate writer candidates must align with hidden states")

        with torch.autocast(device_type=h.device.type, enabled=False):
            h = h.float()
            source, source_weights = self._compete_writers(
                h, competition_sources, expected_sources=expected_sources
            )
            write_weights = (self.Wk(source) @ self.slot_keys.t() * self.scale).softmax(-1)
            if self.write_topk:
                values, indices = write_weights.topk(self.write_topk, dim=-1)
                write_weights = torch.zeros_like(write_weights).scatter(-1, indices, values)
                write_weights = write_weights / write_weights.sum(-1, keepdim=True).clamp_min(
                    torch.finfo(write_weights.dtype).tiny
                )
            update_gate = (torch.sigmoid(self.Wu(h)) * write_weights).clamp(max=0.1)
            if valid_mask is not None:
                update_gate = update_gate * valid_mask.unsqueeze(-1).to(update_gate.dtype)
            slot_values = self.Wv(source)
            factors = (*write_factors, (update_gate, slot_values))
            effective_decay = torch.ones_like(update_gate)
            effective_addition = None
            for prior_gate, _prior_values in factors:
                effective_decay = effective_decay * (1.0 - prior_gate)
            suffix_decay = torch.ones_like(update_gate)
            for prior_gate, prior_values in reversed(factors):
                contribution = (suffix_decay * prior_gate).unsqueeze(-1) * prior_values.unsqueeze(2)
                effective_addition = (
                    contribution
                    if effective_addition is None
                    else effective_addition + contribution
                )
                suffix_decay = suffix_decay * (1.0 - prior_gate)
            if effective_addition is None:
                raise RuntimeError("workspace write factors produced no slot updates")
            slot_history = _affine_scan(
                effective_decay,
                effective_addition,
                state.float(),
                self.chunk,
                self._scan_tril_mask,
            )
            next_state = slot_history[:, -1]
            if self.read_before_write:
                before_write = torch.cat((state.float().unsqueeze(1), slot_history[:, :-1]), dim=1)
                visible_slots = self.readout_norm(before_write)
            else:
                visible_slots = self.readout_norm(slot_history)
            if shuffle_readback:
                if visible_slots.shape[0] > 1:
                    visible_slots = visible_slots.roll(1, 0)
                elif self.num_slots > 1:
                    visible_slots = visible_slots.roll(1, 2)

            mask = (
                torch.ones(h.shape[:2], device=h.device, dtype=torch.float32)
                if valid_mask is None
                else valid_mask.to(device=h.device, dtype=torch.float32)
            )
            denominator = mask.sum().clamp_min(1.0)
            source_weights = source_weights.detach().float()
            update_gate = update_gate.detach().float()
            source_entropy = -(
                source_weights.clamp_min(1e-8) * source_weights.clamp_min(1e-8).log()
            ).sum(-1) / max(math.log(max(source_weights.shape[-1], 2)), 1e-8)
            diagnostics = {
                "writer_competition_entropy": (source_entropy * mask).sum() / denominator,
                "writer_competition_top_probability": (source_weights.amax(-1) * mask).sum()
                / denominator,
                "write_gate_mean": (update_gate.sum(-1) * mask).sum() / denominator,
                **{
                    f"writer_competition_source_{index}_frequency": (
                        (source_weights.argmax(-1) == index).float() * mask
                    ).sum()
                    / denominator
                    for index in range(source_weights.shape[-1])
                },
            }
        return next_state, visible_slots, factors, diagnostics

    def _ignition_gate(self, probability: torch.Tensor, valid_mask: torch.Tensor | None):
        """Sample gates in training and select the same probability mass at eval."""
        if self.training:
            sampled = (torch.rand_like(probability) < probability).to(probability.dtype)
            gate = sampled + probability - probability.detach()
            return gate, sampled

        valid = (
            torch.ones_like(probability, dtype=torch.bool)
            if valid_mask is None
            else valid_mask.to(device=probability.device).bool()
        )
        counts = valid.sum(-1)
        mean_probability = (probability * valid).sum(-1) / counts.clamp_min(1)
        mode = self.ignition_eval_mode
        if mode == "always_open":
            fired = valid.to(probability.dtype)
            return fired, fired
        if mode == "always_closed":
            fired = torch.zeros_like(probability)
            return fired, fired
        if mode == "random_topk":
            generator = torch.Generator(device=probability.device)
            generator.manual_seed(
                int(self._ignition_eval_random_seed) + int(self._ignition_eval_random_counter)
            )
            self._ignition_eval_random_counter += 1
            scores = torch.rand(probability.shape, device=probability.device, generator=generator)
        elif mode == "salience_topk":
            scores = probability
        elif mode == "lowest_salience":
            scores = -probability
        else:
            raise ValueError(f"unknown workspace ignition evaluation mode: {mode}")
        if self.ignition_eval_rate is not None:
            if not 0.0 <= self.ignition_eval_rate <= 1.0:
                raise ValueError("ignition_eval_rate must be in [0, 1]")
            # Use one exact token budget across the batch. Per-sequence rounding
            # can drift from the requested rate for short or padded examples.
            flat_valid = valid.reshape(-1)
            flat_scores = scores.masked_fill(~valid, float("-inf")).reshape(-1)
            count = int(
                torch.round(flat_valid.sum().float() * float(self.ignition_eval_rate)).item()
            )
            order = torch.argsort(flat_scores, descending=True, stable=True)
            flat_fired = torch.zeros_like(flat_valid)
            if count:
                flat_fired[order[:count]] = True
            fired = (flat_fired & flat_valid).reshape_as(valid).to(probability.dtype)
            return fired, fired

        fire_counts = torch.round(mean_probability * counts).long()
        order = torch.argsort(
            scores.masked_fill(~valid, float("-inf")),
            dim=-1,
            descending=True,
            stable=True,
        )
        ranks = torch.empty_like(order)
        ranks.scatter_(
            1,
            order,
            torch.arange(probability.shape[1], device=probability.device).expand_as(order),
        )
        fired = ((ranks < fire_counts.unsqueeze(-1)) & valid).to(probability.dtype)
        return fired, fired

    def forward(
        self,
        h,
        state,
        valid_mask=None,
        bypass=False,
        shuffle_readback=False,
        routed=None,
        permute_readback=False,
        competition_sources=None,
        collect_kv_records: bool = False,
    ):
        self._aux_loss = None
        self.last_retrieval_readout = None
        self.last_retrieval_hidden = None
        self.last_token_diagnostics = None
        seg = 128
        self._token_diagnostic_segment_start = 0
        if torch.is_grad_enabled() or h.shape[1] <= seg or self.broadcast_blocks:
            result = self._forward_seg(
                h,
                state,
                valid_mask,
                bypass,
                shuffle_readback,
                routed,
                permute_readback,
                competition_sources,
                collect_kv_records,
            )
            self.last_retrieval_readout = result[2].get("retrieval_readout")
            self.last_retrieval_hidden = result[2].get("retrieval_hidden")
            self.last_token_diagnostics = result[2].get("token_diagnostics")
            if (
                not self.training
                and self.retrieval_query is not None
                and result[2].get("retrieval_readout") is not None
            ):
                retrieval_loss = self._retrieval_objective(
                    h, result[2]["retrieval_readout"], valid_mask, deterministic=True
                )
                if retrieval_loss is not None:
                    self.last_diag["retrieval_loss"] = retrieval_loss.detach()
            return result
        deltas, readouts, retrieval_readouts, retrieval_hiddens = [], [], [], []
        diagnostic_sums: dict[str, torch.Tensor] = {}
        diagnostic_weight = h.new_zeros((), dtype=torch.float32)
        token_diagnostic_parts: dict[str, list[torch.Tensor]] = {}
        kv_record_parts, kv_mask_parts = [], []
        for s in range(0, h.shape[1], seg):
            self._token_diagnostic_segment_start = s
            segment_mask = None if valid_mask is None else valid_mask[:, s : s + seg]
            d, state, aux = self._forward_seg(
                h[:, s : s + seg],
                state,
                segment_mask,
                bypass,
                shuffle_readback,
                None if routed is None else routed[:, s : s + seg],
                permute_readback,
                None if competition_sources is None else competition_sources[:, s : s + seg],
                collect_kv_records,
            )
            deltas.append(d)
            if "readout" in aux:
                readouts.append(aux["readout"])
            if "retrieval_readout" in aux:
                retrieval_readouts.append(aux["retrieval_readout"])
            if "retrieval_hidden" in aux:
                retrieval_hiddens.append(aux["retrieval_hidden"])
            if "kv_records" in aux:
                kv_record_parts.append(aux["kv_records"])
                kv_mask_parts.append(aux["kv_commit_mask"])
            if "token_diagnostics" in aux:
                for name, value in aux["token_diagnostics"].items():
                    token_diagnostic_parts.setdefault(name, []).append(value)
            if self.last_diag:
                weight = (
                    segment_mask.float().sum()
                    if segment_mask is not None
                    else h.new_tensor(float(d.shape[0] * d.shape[1]))
                ).clamp_min(1.0)
                diagnostic_weight = diagnostic_weight + weight
                for name, value in self.last_diag.items():
                    if torch.is_tensor(value) and value.numel() == 1:
                        diagnostic_sums[name] = (
                            diagnostic_sums.get(name, torch.zeros_like(value, dtype=torch.float32))
                            + value.detach().float() * weight
                        )
        if diagnostic_sums:
            self.last_diag = {
                name: value / diagnostic_weight for name, value in diagnostic_sums.items()
            }
        full_readout = torch.cat(readouts, 1) if readouts else None
        self.last_retrieval_readout = (
            torch.cat(retrieval_readouts, 1) if retrieval_readouts else None
        )
        self.last_retrieval_hidden = torch.cat(retrieval_hiddens, 1) if retrieval_hiddens else None
        self.last_token_diagnostics = (
            {
                **{
                    name: torch.cat(parts, 1)
                    for name, parts in token_diagnostic_parts.items()
                    if name not in {"query_slot_states", "query_slot_mask"}
                },
                **(
                    {
                        "query_slot_states": sum(
                            token_diagnostic_parts["query_slot_states"][1:],
                            token_diagnostic_parts["query_slot_states"][0],
                        ),
                        "query_slot_mask": torch.stack(
                            token_diagnostic_parts["query_slot_mask"]
                        ).any(0),
                    }
                    if "query_slot_states" in token_diagnostic_parts
                    else {}
                ),
            }
            if token_diagnostic_parts
            else None
        )
        if self.retrieval_query is not None and self.last_retrieval_readout is not None:
            retrieval_loss = self._retrieval_objective(
                h, self.last_retrieval_readout, valid_mask, deterministic=True
            )
            if retrieval_loss is not None:
                self.last_diag["retrieval_loss"] = retrieval_loss.detach()
        aux = {"readout": full_readout} if full_readout is not None else {}
        if self.last_retrieval_readout is not None:
            aux["retrieval_readout"] = self.last_retrieval_readout
            aux["retrieval_hidden"] = self.last_retrieval_hidden
        if kv_record_parts:
            aux["kv_records"] = torch.cat(kv_record_parts, dim=1)
            aux["kv_commit_mask"] = torch.cat(kv_mask_parts, dim=1)
        return torch.cat(deltas, 1), state, aux

    def _retrieval_objective(self, h, readout, valid_mask, *, deterministic: bool):
        """Run the selected lag, content-cued, or key/value retrieval objective."""
        if self.retrieval_query is None:
            return None
        if self.retrieval_mode in {"content", "key_value"}:
            return self._content_retrieval_objective(
                h,
                readout,
                valid_mask,
                deterministic=deterministic,
                key_value=self.retrieval_mode == "key_value",
            )
        with torch.autocast(device_type=h.device.type, enabled=False):
            h, readout = h.float(), readout.float()
            valid = (
                torch.ones(h.shape[:2], device=h.device, dtype=torch.bool)
                if valid_mask is None
                else valid_mask.to(device=h.device, dtype=torch.bool)
            )
            anchor_batch, anchor_positions, positive_lags, candidate_positions = [], [], [], []
            required_negatives = min(
                self.retrieval_negatives,
                self.retrieval_max_lag - self.retrieval_min_lag,
            )
            first_anchor = self.retrieval_min_lag + required_negatives
            if required_negatives < 1:
                return None
            for batch_index in range(h.shape[0]):
                valid_length = int(valid[batch_index].sum().item())
                if valid_length <= first_anchor:
                    continue
                eligible = valid_length - first_anchor
                query_count = min(self.retrieval_queries, eligible)
                if deterministic:
                    sampled_anchors = (
                        torch.linspace(first_anchor, valid_length - 1, steps=query_count)
                        .round()
                        .long()
                        .unique()
                        .tolist()
                    )
                else:
                    sampled_anchors = (
                        torch.randperm(eligible, device="cpu")[:query_count] + first_anchor
                    ).tolist()
                for anchor in sampled_anchors:
                    max_lag = min(self.retrieval_max_lag, anchor)
                    available_lags = list(range(self.retrieval_min_lag, max_lag + 1))
                    if deterministic:
                        positive_index = (anchor * 1103515245 + batch_index) % len(available_lags)
                    else:
                        positive_index = int(torch.randint(len(available_lags), (), device="cpu"))
                    positive_lag = available_lags[positive_index]
                    negative_lags = [
                        lag for index, lag in enumerate(available_lags) if index != positive_index
                    ]
                    negative_count = required_negatives
                    if deterministic:
                        chosen = (
                            torch.linspace(0, len(negative_lags) - 1, steps=negative_count)
                            .round()
                            .long()
                            .unique()
                            .tolist()
                        )
                        negative_lags = [negative_lags[index] for index in chosen]
                    else:
                        chosen = torch.randperm(len(negative_lags), device="cpu")[
                            :negative_count
                        ].tolist()
                        negative_lags = [negative_lags[index] for index in chosen]
                    anchor_batch.append(batch_index)
                    anchor_positions.append(anchor)
                    positive_lags.append(positive_lag)
                    candidate_positions.append(
                        [anchor - positive_lag, *(anchor - lag for lag in negative_lags)]
                    )
            if not anchor_positions:
                return None
            batch_indices = torch.tensor(anchor_batch, device=h.device, dtype=torch.long)
            anchor_indices = torch.tensor(anchor_positions, device=h.device, dtype=torch.long)
            positive_lag_tensor = torch.tensor(positive_lags, device=h.device, dtype=torch.long)
            candidate_indices = torch.tensor(candidate_positions, device=h.device, dtype=torch.long)
            lag_embedding = self.retrieval_lag_embedding
            if lag_embedding is None:
                raise RuntimeError("lag retrieval requires a lag embedding")
            lag_code = lag_embedding(positive_lag_tensor)
            query = self.retrieval_query(
                torch.cat((readout[batch_indices, anchor_indices], lag_code), dim=-1)
            )
            retrieval_key = self.retrieval_key
            if retrieval_key is None:
                raise RuntimeError("lag retrieval requires a key projection")
            keys = retrieval_key(h[batch_indices[:, None], candidate_indices].detach())
            logits = (F.normalize(query, dim=-1).unsqueeze(1) * F.normalize(keys, dim=-1)).sum(
                -1
            ) / self.retrieval_temperature
            return F.cross_entropy(
                logits, torch.zeros(logits.shape[0], dtype=torch.long, device=h.device)
            )

    def _content_retrieval_objective(self, h, readout, valid_mask, *, deterministic, key_value):
        """Retrieve the content-matched past item, optionally its paired next-state value."""
        with torch.autocast(device_type=h.device.type, enabled=False):
            h, readout = h.float(), readout.float()
            valid = (
                torch.ones(h.shape[:2], device=h.device, dtype=torch.bool)
                if valid_mask is None
                else valid_mask.to(device=h.device, dtype=torch.bool)
            )
            rows = []
            needed_negatives = min(
                self.retrieval_negatives,
                self.retrieval_max_lag - self.retrieval_min_lag,
            )
            for batch_index in range(h.shape[0]):
                valid_length = int(valid[batch_index].sum().item())
                # Key/value mode uses the token after the key as its associated value.
                first_anchor = self.retrieval_min_lag + needed_negatives + int(key_value)
                if valid_length <= first_anchor:
                    continue
                eligible = valid_length - first_anchor
                count = min(self.retrieval_queries, eligible)
                if deterministic:
                    anchors = (
                        torch.linspace(first_anchor, valid_length - 1, steps=count)
                        .round()
                        .long()
                        .unique()
                        .tolist()
                    )
                else:
                    anchors = (
                        torch.randperm(eligible, device="cpu")[:count] + first_anchor
                    ).tolist()
                for anchor in anchors:
                    max_lag = min(self.retrieval_max_lag, anchor - int(key_value))
                    positions = list(range(anchor - max_lag, anchor - self.retrieval_min_lag + 1))
                    if not positions:
                        continue
                    cue = h[batch_index, anchor].detach()
                    candidate_keys = h[batch_index, positions].detach()
                    # The cue defines a deterministic content-based positive. This label is
                    # stop-gradient; the workspace readout must learn to recover it.
                    positive_i = int(
                        (F.normalize(candidate_keys, dim=-1) @ F.normalize(cue, dim=-1)).argmax()
                    )
                    negative_positions = [p for i, p in enumerate(positions) if i != positive_i]
                    negative_count = min(needed_negatives, len(negative_positions))
                    if negative_count == 0:
                        continue
                    if deterministic:
                        indices = (
                            torch.linspace(0, len(negative_positions) - 1, steps=negative_count)
                            .round()
                            .long()
                            .unique()
                            .tolist()
                        )
                    else:
                        indices = torch.randperm(len(negative_positions), device="cpu")[
                            :negative_count
                        ].tolist()
                    selected = [positions[positive_i], *(negative_positions[i] for i in indices)]
                    rows.append((batch_index, anchor, selected, cue))
            if not rows:
                return None
            batch_ids = torch.tensor([row[0] for row in rows], device=h.device, dtype=torch.long)
            anchor_ids = torch.tensor([row[1] for row in rows], device=h.device, dtype=torch.long)
            candidate_ids = torch.tensor(
                [row[2] for row in rows], device=h.device, dtype=torch.long
            )
            # The cue defines the positive index and is used by workspace attention;
            # it is deliberately absent from the retrieval scoring head input.
            query = self.retrieval_query(readout[batch_ids, anchor_ids])
            if key_value:
                # Candidate positions encode keys; their following states are values.
                values = self.retrieval_value(h[batch_ids[:, None], candidate_ids + 1].detach())
                logits = (
                    F.normalize(query, dim=-1).unsqueeze(1) * F.normalize(values, dim=-1)
                ).sum(-1) / self.retrieval_temperature
            else:
                retrieval_key = self.retrieval_key
                if retrieval_key is None:
                    raise RuntimeError("content retrieval requires a key projection")
                keys = retrieval_key(h[batch_ids[:, None], candidate_ids].detach())
                logits = (F.normalize(query, dim=-1).unsqueeze(1) * F.normalize(keys, dim=-1)).sum(
                    -1
                ) / self.retrieval_temperature
            return F.cross_entropy(
                logits, torch.zeros(logits.shape[0], dtype=torch.long, device=h.device)
            )

    def _forward_seg(
        self,
        h,
        state,
        valid_mask=None,
        bypass=False,
        shuffle_readback=False,
        routed=None,
        permute_readback=False,
        competition_sources=None,
        collect_kv_records: bool = False,
    ):
        """h: (B,T,D); state: (B,S,D). Returns (delta (B,T,D) fp32, new_state, aux)."""
        with torch.autocast(device_type=h.device.type, enabled=False):
            h = h.float()
            rd = None if routed is None else self.Wm(self.moe_norm(routed.detach().float()))
            source_competition = None
            if self.competition_blocks:
                if competition_sources is None:
                    raise ValueError("configured writer competition requires layer source states")
                src, source_competition = self._compete_writers(
                    h, competition_sources, expected_sources=len(self.competition_blocks)
                )
            else:
                src = h
            w = (self.Wk(src) @ self.slot_keys.t() * self.scale).softmax(-1)
            if self.write_topk:
                values, indices = w.topk(self.write_topk, dim=-1)
                w = torch.zeros_like(w).scatter(-1, indices, values)
                w = w / w.sum(-1, keepdim=True).clamp_min(torch.finfo(w.dtype).tiny)
            u = (torch.sigmoid(self.Wu(h)) * w).clamp(max=0.1)
            # Ignition controls global access below; memory storage itself keeps
            # updating so a sparse broadcast gate cannot starve the write path.
            if self.Ws is not None:
                sal = torch.sigmoid(self.Ws(h).squeeze(-1))
                if self.reader_conditioned_ignition:
                    # The gate is computed later, after each reader has reacted
                    # to the open first-pass broadcast.
                    gate = torch.ones_like(sal)
                    ignition_fired = torch.ones_like(sal)
                else:
                    gate, ignition_fired = self._ignition_gate(sal, valid_mask)
            if valid_mask is not None:  # padding never writes
                u = u * valid_mask.unsqueeze(-1).to(u.dtype)
            write_values = self.Wv(src)
            c = _affine_scan(
                1.0 - u,
                u.unsqueeze(-1) * write_values.unsqueeze(2),
                state.float(),
                self.chunk,
                self._scan_tril_mask,
            )
            new_state = c[:, -1]
            kv_records = kv_commit_mask = None
            if collect_kv_records:
                record_count = min(2, self.num_slots)
                _record_weights, record_indices = w.topk(record_count, dim=-1)
                kv_records = c.gather(
                    2,
                    record_indices.unsqueeze(-1).expand(-1, -1, -1, c.shape[-1]),
                )
                kv_commit_mask = torch.ones(record_indices.shape, device=h.device, dtype=torch.bool)
                if valid_mask is not None:
                    kv_commit_mask &= valid_mask.unsqueeze(-1).bool()
                selected_write_mass = u.gather(2, record_indices)
                kv_commit_mask &= selected_write_mass.gt(0)
            previous_c = torch.cat((state.float().unsqueeze(1), c[:, :-1]), dim=1)
            cr_after_write = self.readout_norm(c)
            cr_before_write = self.readout_norm(previous_c)
            if shuffle_readback:
                if cr_after_write.shape[0] > 1:
                    cr_after_write = cr_after_write.roll(1, 0)
                    cr_before_write = cr_before_write.roll(1, 0)
                elif self.num_slots > 1:
                    cr_after_write = cr_after_write.roll(1, 2)
                    cr_before_write = cr_before_write.roll(1, 2)
            read_logits = self.Wq(h if rd is None else h + rd) @ self.read_keys.t() * self.scale
            alpha = (4.0 * torch.tanh(read_logits / 4.0)).softmax(-1)
            readout_after_write = torch.einsum("bts,btsd->btd", alpha, cr_after_write)
            readout_before_write = torch.einsum("bts,btsd->btd", alpha, cr_before_write)
            r = readout_before_write if self.read_before_write else readout_after_write
            if permute_readback:
                if r.shape[0] < 2:
                    raise ValueError("readback permutation requires batch size >= 2")
                r = r.roll(1, dims=0)
            delta = torch.zeros_like(h) if bypass else torch.sigmoid(self.read_gate) * self.Wo(r)
            delta_before_ignition = delta
            if self.Ws is not None and not self.ignition_feedback_only:
                delta = delta * gate.unsqueeze(-1)
            causal_retrieval = self.read_before_write or self.retrieval_mode in {
                "content",
                "key_value",
            }
            retrieval_readout = (
                torch.zeros_like(readout_before_write)
                if bypass
                else (readout_before_write if causal_retrieval else r)
            )
            readback_prediction_loss = None
            retrieval_loss = None
            auxiliary_terms = []
            if self.training and self.readback_predictor is not None:
                if h.shape[1] > 1:
                    prediction = F.layer_norm(self.readback_predictor(r[:, :-1]), (self.d_model,))
                    target = F.layer_norm(h[:, 1:].detach(), (self.d_model,))
                    pair_mask = (
                        torch.ones(h.shape[:2], device=h.device, dtype=torch.float32)
                        if valid_mask is None
                        else valid_mask.to(device=h.device, dtype=torch.float32)
                    )
                    pair_mask = pair_mask[:, :-1] * pair_mask[:, 1:]
                    per_position = (prediction - target).square().mean(-1)
                    readback_prediction_loss = (
                        per_position * pair_mask
                    ).sum() / pair_mask.sum().clamp_min(1.0)
                else:
                    readback_prediction_loss = r.sum() * 0.0
                auxiliary_terms.append(self.readback_prediction_lambda * readback_prediction_loss)
            if self.training and self.retrieval_query is not None:
                retrieval_loss = self._retrieval_objective(
                    h, retrieval_readout, valid_mask, deterministic=False
                )
                if retrieval_loss is not None:
                    auxiliary_terms.append(self.retrieval_lambda * retrieval_loss)
            if self.training and self.Ws is not None and not self.reader_conditioned_ignition:
                _m = (
                    torch.ones(h.shape[:2], device=h.device)
                    if valid_mask is None
                    else valid_mask.float()
                )
                _rate = (sal * _m).sum() / _m.sum().clamp_min(1.0)
                auxiliary_terms.append(self.ignition_lambda * (_rate - self.ignition_rate).square())
            self._aux_loss = (
                sum(auxiliary_terms[1:], auxiliary_terms[0]) if auxiliary_terms else None
            )
            if collect_kv_records:
                # The bridge stores the post-write contents of the two most
                # addressed slots. Invalid and zero-write positions are masked.
                self._last_kv_records = kv_records
                self._last_kv_commit_mask = kv_commit_mask
            with torch.no_grad():
                mask = (
                    torch.ones(h.shape[:2], device=h.device, dtype=torch.float32)
                    if valid_mask is None
                    else valid_mask.to(device=h.device, dtype=torch.float32)
                )
                denom = mask.sum().clamp_min(1.0)

                def masked_mean(value):
                    return (value.float() * mask).sum() / denom

                def masked_rms(value):
                    expanded = mask.unsqueeze(-1)
                    return (
                        (value.detach().float().square() * expanded).sum()
                        / (denom * value.shape[-1])
                    ).sqrt()

                def normalized_entropy(probability):
                    entropy = -(
                        probability.float() * probability.float().clamp_min(1e-8).log()
                    ).sum(-1)
                    return entropy / max(math.log(max(self.num_slots, 2)), 1e-8)

                ignition_diagnostics = {}
                if self.Ws is not None:
                    ignition_probability = sal.detach().float().clamp(1e-6, 1.0 - 1e-6)
                    ignition_mean = masked_mean(ignition_probability)
                    delta_before_rms = masked_rms(delta_before_ignition)
                    delta_after_rms = masked_rms(delta)
                    ignition_diagnostics = {
                        "ignition_fire_rate": masked_mean(ignition_fired.detach()),
                        "ignition_token_fire_rate": masked_mean(ignition_fired.detach()),
                        "ignition_feedback_only": torch.tensor(
                            float(self.ignition_feedback_only), device=h.device
                        ),
                        "ignition_probability_mean": ignition_mean,
                        "ignition_probability_std": masked_mean(
                            (ignition_probability - ignition_mean).square()
                        ).sqrt(),
                        "ignition_probability_entropy": masked_mean(
                            -(
                                ignition_probability * ignition_probability.log()
                                + (1.0 - ignition_probability) * (1.0 - ignition_probability).log()
                            )
                        ),
                        "ignition_delta_before_rms": delta_before_rms,
                        "ignition_delta_after_rms": delta_after_rms,
                        "ignition_delta_rms_ratio": (
                            delta_after_rms / delta_before_rms.clamp_min(1e-8)
                        ),
                    }

                write_usage = (w.detach().float() * mask.unsqueeze(-1)).sum((0, 1))
                write_usage = write_usage / write_usage.sum().clamp_min(1e-8)
                read_usage = (alpha.detach().float() * mask.unsqueeze(-1)).sum((0, 1))
                read_usage = read_usage / read_usage.sum().clamp_min(1e-8)
                hard_usage = torch.nn.functional.one_hot(
                    w.detach().argmax(-1), self.num_slots
                ).float()
                hard_usage = (hard_usage * mask.unsqueeze(-1)).sum((0, 1)) / denom
                average_write = (u.detach().float() * mask.unsqueeze(-1)).sum((0, 1)) / denom
                self.last_diag = {
                    "delta_rms": masked_rms(delta),
                    "delta_to_hidden_rms": (masked_rms(delta) / masked_rms(h).clamp_min(1e-8)),
                    "Wo_rms": self.Wo.weight.detach().square().mean().sqrt(),
                    "read_gate": torch.sigmoid(self.read_gate.detach()),
                    "write_token_entropy": masked_mean(normalized_entropy(w.detach())),
                    "write_usage_entropy": normalized_entropy(write_usage.unsqueeze(0)).mean(),
                    "write_hard_slot_use_entropy": normalized_entropy(
                        (hard_usage / hard_usage.sum().clamp_min(1e-8)).unsqueeze(0)
                    ).mean(),
                    "write_active_slot_fraction": (hard_usage > 0).float().mean(),
                    "write_mass_active_slot_fraction": (
                        average_write > average_write.sum().clamp_min(1e-8) / self.num_slots * 0.05
                    )
                    .float()
                    .mean(),
                    "write_gate_mean": masked_mean(u.detach().sum(-1)),
                    "read_token_entropy": masked_mean(normalized_entropy(alpha.detach())),
                    "read_usage_entropy": normalized_entropy(read_usage.unsqueeze(0)).mean(),
                    "read_active_slot_fraction": (
                        read_usage > read_usage.sum().clamp_min(1e-8) / self.num_slots * 0.05
                    )
                    .float()
                    .mean(),
                    **(
                        {
                            "writer_competition_entropy": masked_mean(
                                -(
                                    source_competition.detach().float()
                                    * source_competition.detach().float().clamp_min(1e-8).log()
                                ).sum(-1)
                                / max(math.log(max(source_competition.shape[-1], 2)), 1e-8)
                            ),
                            "writer_competition_top_probability": masked_mean(
                                source_competition.detach().amax(-1)
                            ),
                            **{
                                f"writer_competition_source_{index}_frequency": (
                                    (source_competition.detach().argmax(-1) == index)
                                    .float()
                                    .mul(mask)
                                    .sum()
                                    / denom
                                )
                                for index in range(source_competition.shape[-1])
                            },
                        }
                        if source_competition is not None
                        else {}
                    ),
                    **ignition_diagnostics,
                    **(
                        {"Wm_rms": self.Wm.weight.detach().square().mean().sqrt()}
                        if self.moe_feed
                        else {}
                    ),
                    **(
                        {"readback_prediction_loss": readback_prediction_loss.detach()}
                        if readback_prediction_loss is not None
                        else {}
                    ),
                    **(
                        {"retrieval_loss": retrieval_loss.detach()}
                        if retrieval_loss is not None
                        else {}
                    ),
                }
        slots = cr_before_write if self.read_before_write else cr_after_write
        diagnostic_slots = cr_before_write if causal_retrieval else slots
        if permute_readback and self.broadcast_blocks:
            slots = slots.roll(1, dims=0)
            diagnostic_slots = diagnostic_slots.roll(1, dims=0)
        aux = {
            "readout": r,
            "retrieval_readout": retrieval_readout,
            "retrieval_hidden": h,
            **(
                {"kv_records": kv_records, "kv_commit_mask": kv_commit_mask}
                if collect_kv_records
                else {}
            ),
            **({"write_factors": ((u, write_values),)} if self.intermediate_write_stages else {}),
            **({"broadcast_gate": gate} if self.Ws is not None else {}),
            **({"slots": slots} if self.broadcast_blocks else {}),
            **(
                {
                    "token_diagnostics": {
                        "write_weights": w.detach(),
                        "write_update": u.detach(),
                        "read_weights": alpha.detach(),
                        **self._query_slot_diagnostic(diagnostic_slots),
                    }
                }
                if self.capture_token_diagnostics
                else {}
            ),
        }
        if torch.is_grad_enabled():
            si = w.argmax(-1)
            aux["written"] = c.gather(
                2, si[..., None, None].expand(-1, -1, 1, c.shape[-1])
            ).squeeze(2)
        return delta, new_state, aux

    def _query_slot_diagnostic(self, slots: torch.Tensor) -> dict[str, torch.Tensor]:
        """Capture only each example's query-time slot bank to keep diagnostics small."""
        positions = self.token_diagnostic_query_positions
        if positions is None:
            return {}
        states = slots.new_zeros((slots.shape[0], slots.shape[2], slots.shape[3]))
        mask = torch.zeros((slots.shape[0],), device=slots.device, dtype=torch.bool)
        segment_start = int(getattr(self, "_token_diagnostic_segment_start", 0))
        for batch_index, position in enumerate(positions[: slots.shape[0]]):
            local_position = int(position) - segment_start
            if 0 <= local_position < slots.shape[1]:
                states[batch_index] = slots[batch_index, local_position].detach()
                mask[batch_index] = True
        return {"query_slot_states": states, "query_slot_mask": mask}

    def pop_aux_loss(self) -> torch.Tensor | None:
        loss, self._aux_loss = self._aux_loss, None
        return loss
