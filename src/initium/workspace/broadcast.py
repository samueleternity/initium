"""Persistent shared-object write and broadcast read for MoE specialists.

The module owns no episode state. Callers pass the slot matrix between steps,
which keeps resets explicit and makes continuation/checkpointing possible.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from initium.workspace.adaptive_v3 import AdaptiveWorkspaceOperatorBank
from initium.workspace.adaptive_v4 import AdaptiveWorkspaceOperatorBankV4
from initium.workspace.bistability import BistableWriteGate
from initium.workspace.nth_farthest import select_nth_farthest

_WORKSPACE_CAPABILITY_VOCAB_SIZE = 320
_WORKSPACE_CAPABILITY_SCALAR_BASE = 136
_WORKSPACE_CAPABILITY_SCALAR_COUNT = 16
_WORKSPACE_CAPABILITY_SOURCE_BASE = 96
_WORKSPACE_CAPABILITY_SOURCE_COUNT = 8


def _normalize_address(value: torch.Tensor) -> torch.Tensor:
    """Unit-normalize addresses with bounded gradients and compiler-friendly ops.

    Routed MoE deltas can be extremely small after residual scaling. Ordinary
    L2 normalization then amplifies gradients by the inverse vector norm, which
    made the recurrent address path numerically unstable. Preserve exact unit
    vectors in the forward pass while scaling the normalization Jacobian so its
    local gain is at most 1. The straight-through scale is detached and uses
    only reductions supported by the fused Colab recurrence backend.
    """
    value = value.float()
    norm_sq = value.square().sum(dim=-1, keepdim=True)
    norm = norm_sq.clamp_min(1e-12).sqrt()
    normalized = value / norm
    backward_scale = norm.clamp(max=1.0).detach()
    return normalized.detach() + (normalized - normalized.detach()) * backward_scale


def _condition_address_input(value: torch.Tensor) -> torch.Tensor:
    """Scale tiny address inputs in forward while keeping source gradients tame."""
    scaled = value * WorkspaceBroadcast._ADDRESS_PROJECTION_INPUT_SCALE
    return value + (scaled - value).detach()


def _cap_vector_rms(value: torch.Tensor, max_rms: float) -> torch.Tensor:
    """Bound each vector's RMS while preserving direction and smaller values."""
    value_float = value.float()
    rms_sq = value_float.square().mean(dim=-1, keepdim=True).clamp_min(1e-12)
    rms = rms_sq.sqrt()
    scale = (float(max_rms) / rms).clamp(max=1.0)
    return value * scale.to(value.dtype)


def _cap_readback_to_reference(
    readback: torch.Tensor, reference: torch.Tensor, max_ratio: float
) -> torch.Tensor:
    """Keep semantic-memory residuals bounded relative to their current writer."""
    reference_rms_sq = (
        reference.detach().float().square().mean(dim=-1, keepdim=True).clamp_min(1e-12)
    )
    readback_rms_sq = readback.float().square().mean(dim=-1, keepdim=True).clamp_min(1e-12)
    reference_rms = reference_rms_sq.sqrt()
    readback_rms = readback_rms_sq.sqrt()
    scale = (reference_rms * float(max_ratio) / readback_rms).clamp(max=1.0)
    return readback * scale.to(readback.dtype)


class WorkspaceBroadcast(nn.Module):
    """Competitive MoE-selected writes and all-expert shared-slot readback.

    Inputs are specialist deltas ``(B, E, D)`` and sparse MoE routes
    ``(B, K)``/weights ``(B, K)``. The router's selection determines which
    specialists write. By default writes/readback use shared content slots.
    Learned entity-keyed mode stores learned address/value pairs; semantic
    entity mode accepts stable token-ID addresses and an event write mask while
    retaining learned specialist values.
    """

    _RECONSIDERATION_ERROR_EMA_DECAY = 0.9
    _SEMANTIC_ENTITY_COUNT = 64
    _SEMANTIC_POSITION_COUNT = 16
    _SEMANTIC_CONTENT_RMS_LIMIT = 1.0
    _SEMANTIC_READBACK_MAX_RATIO = 1.0
    _SPARSE_RECURRENCE_MAX_ACTIVE_FRACTION = 0.6
    # MoE residuals may be scaled to ~1e-5 before entering workspace. This
    # homogeneous scale improves address-projection gradient conditioning;
    # address normalization leaves forward similarities unchanged.
    _ADDRESS_PROJECTION_INPUT_SCALE = 10_000.0

    _operation_add_indices: torch.Tensor
    _operation_low_indices: torch.Tensor
    _operation_high_indices: torch.Tensor
    _operation_compare_indices: torch.Tensor
    _operation_rank_indices: torch.Tensor

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        num_slots: int = 5,
        *,
        gate_variant: str = "continuous",
        bistable_selection_scale: float = 1.0,
        bistable_noise_scale: float = 0.75,
        bistable_gradient_mode: str = "truncated",
        bptt_horizon: int = 0,
        reconsideration_enabled: bool = False,
        reconsideration_surprise_threshold: float = 0.5,
        reconsideration_trigger_mode: str = "innovation",
        prediction_error_salience_enabled: bool = False,
        compile_recurrence: bool = False,
        entity_keyed_writes: bool = False,
        semantic_entity_addressing: bool = False,
        permutation_transactional: bool = False,
        nth_farthest_exact_readout: bool = False,
        retrieval_exact_readout: bool = False,
        key_value_readout: bool = False,
        value_vocab_size: int = _WORKSPACE_CAPABILITY_VOCAB_SIZE,
        operation_executor: bool = False,
        operation_diagnostics: bool = False,
        adaptive_v3_enabled: bool = False,
        adaptive_v3_rank: int = 32,
        adaptive_v3_usage_floor_weight: float = 0.0,
        adaptive_v3_readback_consistency_weight: float = 0.0,
        adaptive_v3_attention_temperature: float = 12.0,
        adaptive_v3_temperature_enabled: bool = False,
        adaptive_v3_straight_through_binding: bool = False,
        adaptive_v3_entity_destinations: bool = False,
        adaptive_v3_split_context_norm: bool = False,
        adaptive_v3_use_backbone_context: bool = False,
        adaptive_v3_teacher_forced_operator_outputs: bool = False,
        adaptive_v3_class_balanced_operator_loss: bool = False,
        adaptive_v3_compile_operators: bool = False,
        adaptive_v4_enabled: bool = False,
        sparse_recurrence: bool = False,
        parallel_scan: bool = False,
        attentional_cue_readout: bool = False,
        slot_readout: bool = False,
        semantic_entity_count: int = 64,
        key_match_threshold: float = 0.5,
        diagnostics_enabled: bool = True,
    ):
        super().__init__()
        if d_model < 1 or num_experts < 1:
            raise ValueError("d_model and num_experts must be positive")
        if num_slots < 0:
            raise ValueError("num_slots must be >= 0")
        if compile_recurrence and num_slots == 0:
            raise ValueError("compiled workspace recurrence requires at least one slot")
        if not math.isfinite(key_match_threshold) or not -1.0 <= key_match_threshold <= 1.0:
            raise ValueError("key_match_threshold must be finite and in [-1, 1]")
        if gate_variant not in ("continuous", "bistable"):
            raise ValueError("gate_variant must be 'continuous' or 'bistable'")
        if bptt_horizon < 0:
            raise ValueError("bptt_horizon must be >= 0 (0 disables truncation)")
        if not math.isfinite(reconsideration_surprise_threshold) or not (
            0.0 <= reconsideration_surprise_threshold <= 1.0
        ):
            raise ValueError("reconsideration_surprise_threshold must be finite and in [0, 1]")
        if reconsideration_trigger_mode not in (
            "innovation",
            "random_rate_matched",
            "prediction_error",
            "prediction_error_random_rate_matched",
        ):
            raise ValueError("unknown workspace reconsideration trigger mode")
        self.d_model = d_model
        self.num_experts = num_experts
        self.num_slots = num_slots
        self.gate_variant = gate_variant
        self.bistable_selection_scale = float(bistable_selection_scale)
        self.bistable_noise_scale = float(bistable_noise_scale)
        self.bptt_horizon = int(bptt_horizon)
        self.reconsideration_enabled = bool(reconsideration_enabled)
        self.reconsideration_surprise_threshold = float(reconsideration_surprise_threshold)
        self.reconsideration_trigger_mode = reconsideration_trigger_mode
        self.prediction_error_salience_enabled = bool(prediction_error_salience_enabled)
        self.compile_recurrence = bool(compile_recurrence)
        self.entity_keyed_writes = bool(entity_keyed_writes)
        self.semantic_entity_addressing = bool(semantic_entity_addressing)
        self._SEMANTIC_ENTITY_COUNT = int(semantic_entity_count)
        # Semantic IDs are exact one-hot keys over the 64-entity vocabulary.
        # Keeping padded d_model-wide key vectors through every recurrent
        # state duplicates 448 guaranteed-zero features per slot and token.
        # Store only that address code; non-semantic learned addresses retain
        # their full width and their existing behavior.
        self._address_dim = (
            self._SEMANTIC_ENTITY_COUNT if self.semantic_entity_addressing else d_model
        )
        self.permutation_transactional = bool(permutation_transactional)
        self.nth_farthest_exact_readout = bool(nth_farthest_exact_readout)
        self.retrieval_exact_readout = bool(retrieval_exact_readout)
        self.key_value_readout = bool(key_value_readout)
        self.operation_executor = bool(operation_executor)
        self.operation_diagnostics_enabled = bool(operation_diagnostics)
        self.adaptive_v3_enabled = bool(adaptive_v3_enabled)
        self.sparse_recurrence_enabled = bool(sparse_recurrence)
        self.parallel_scan_enabled = bool(parallel_scan)
        self._parallel_scan_fallback_warned = False
        self.attentional_cue_readout_enabled = bool(attentional_cue_readout)
        if self.nth_farthest_exact_readout and not self.semantic_entity_addressing:
            raise ValueError("Nth-farthest exact readout requires semantic entity addressing")
        if self.retrieval_exact_readout and not self.semantic_entity_addressing:
            raise ValueError("retrieval exact readout requires semantic entity addressing")
        if self.key_value_readout and not self.semantic_entity_addressing:
            raise ValueError("key-value readout requires semantic entity addressing")
        if self.attentional_cue_readout_enabled and not self.key_value_readout:
            raise ValueError("attentional cue readout requires the semantic key-value decoder")
        if self.operation_executor and not self.key_value_readout:
            raise ValueError("operation executor requires key-value readout")
        if self.operation_diagnostics_enabled and not self.operation_executor:
            raise ValueError("operation diagnostics require the operation executor")
        if self.adaptive_v3_enabled and not (
            self.semantic_entity_addressing and self.key_value_readout
        ):
            raise ValueError(
                "adaptive workspace V3 requires semantic entity addressing and key-value readout"
            )
        if self.permutation_transactional and not self.semantic_entity_addressing:
            raise ValueError("permutation transactional mode requires semantic entity addressing")
        if self.semantic_entity_addressing and not self.entity_keyed_writes:
            raise ValueError("semantic entity addressing requires entity-keyed workspace writes")
        if self.semantic_entity_addressing and d_model < self._SEMANTIC_ENTITY_COUNT:
            raise ValueError("semantic entity addressing requires workspace width >= 64")
        if self.semantic_entity_addressing and key_match_threshold <= 0:
            raise ValueError("semantic entity addressing requires a positive key-match threshold")
        self.key_match_threshold = float(key_match_threshold)
        self.semantic_state_decoder = (
            nn.Linear(d_model, self._SEMANTIC_POSITION_COUNT)
            if self.semantic_entity_addressing
            else None
        )
        self.semantic_vector_decoder = (
            nn.Linear(d_model, 6 * 16) if self.nth_farthest_exact_readout else None
        )
        self.semantic_retrieval_value_decoder = (
            nn.Linear(d_model, 16) if self.retrieval_exact_readout else None
        )
        self.semantic_value_decoder = (
            nn.Linear(d_model, int(value_vocab_size)) if self.key_value_readout else None
        )
        self.adaptive_v3 = (
            AdaptiveWorkspaceOperatorBank(
                d_model,
                self._address_dim,
                rank=adaptive_v3_rank,
                usage_floor_weight=adaptive_v3_usage_floor_weight,
                readback_consistency_weight=adaptive_v3_readback_consistency_weight,
                attention_temperature=adaptive_v3_attention_temperature,
                temperature_enabled=adaptive_v3_temperature_enabled,
                straight_through_binding=adaptive_v3_straight_through_binding,
                entity_destinations=adaptive_v3_entity_destinations,
                split_context_norm=adaptive_v3_split_context_norm,
                use_backbone_context=adaptive_v3_use_backbone_context,
                teacher_forced_operator_outputs=adaptive_v3_teacher_forced_operator_outputs,
                class_balanced_operator_loss=adaptive_v3_class_balanced_operator_loss,
                compile_operators=adaptive_v3_compile_operators,
            )
            if self.adaptive_v3_enabled and not adaptive_v4_enabled
            else None
        )
        self.adaptive_v3_eval_bypass = False
        self.adaptive_v4 = (
            AdaptiveWorkspaceOperatorBankV4(
                d_model, self._address_dim, compile_ops=adaptive_v3_compile_operators
            )
            if adaptive_v4_enabled
            else None
        )
        if self.adaptive_v4 is not None:
            # Non-registered alias so the V3 call sites drive V4; checkpoint keys stay adaptive_v4.*
            object.__setattr__(self, "adaptive_v3", self.adaptive_v4)
        if slot_readout and not self.key_value_readout:
            raise ValueError("slot readout requires key-value readout")
        self.slot_pointer = (
            nn.Linear(d_model, self._SEMANTIC_ENTITY_COUNT) if slot_readout else None
        )
        self.slot_match_query = nn.Linear(d_model, d_model, bias=False) if slot_readout else None
        self.slot_match_key = nn.Linear(d_model, d_model, bias=False) if slot_readout else None
        context_copy_enabled = slot_readout and self._SEMANTIC_ENTITY_COUNT == 128
        self.context_copy_query = (
            nn.Linear(d_model, d_model, bias=False) if context_copy_enabled else None
        )
        self.context_copy_key = (
            nn.Linear(d_model, d_model, bias=False) if context_copy_enabled else None
        )
        self.slot_readout_scale = nn.Parameter(torch.ones(())) if slot_readout else None
        self.slot_text_head = None
        self.register_buffer("slot_text_cols", None, persistent=False)
        self.semantic_attentional_color_decoder = (
            nn.Linear(d_model, _WORKSPACE_CAPABILITY_SOURCE_COUNT)
            if self.attentional_cue_readout_enabled
            else None
        )
        self.semantic_attentional_shape_decoder = (
            nn.Linear(d_model, _WORKSPACE_CAPABILITY_SOURCE_COUNT)
            if self.attentional_cue_readout_enabled
            else None
        )
        if self.operation_executor:
            scalar_axis = torch.arange(_WORKSPACE_CAPABILITY_SCALAR_COUNT)
            scalar_left = scalar_axis.view(-1, 1).expand(-1, _WORKSPACE_CAPABILITY_SCALAR_COUNT)
            scalar_right = scalar_axis.view(1, -1).expand(_WORKSPACE_CAPABILITY_SCALAR_COUNT, -1)
            self.register_buffer(
                "_operation_add_indices",
                ((scalar_left + scalar_right) % _WORKSPACE_CAPABILITY_SCALAR_COUNT).reshape(-1),
                persistent=False,
            )
            self.register_buffer(
                "_operation_low_indices",
                torch.minimum(scalar_left, scalar_right).reshape(-1),
                persistent=False,
            )
            self.register_buffer(
                "_operation_high_indices",
                torch.maximum(scalar_left, scalar_right).reshape(-1),
                persistent=False,
            )
            self.register_buffer(
                "_operation_compare_indices",
                (scalar_left > scalar_right).long().reshape(-1),
                persistent=False,
            )
            self.register_buffer(
                "_operation_rank_indices",
                (scalar_left < scalar_right).long().reshape(-1),
                persistent=False,
            )
        self._last_semantic_state_predictions: list[tuple[int, torch.Tensor]] = []
        self._last_semantic_query_predictions: list[
            tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = []
        self._last_semantic_pair_commits: list[tuple[int, torch.Tensor]] = []
        self._last_nth_farthest_vector_predictions: list[tuple[int, torch.Tensor]] = []
        self._last_nth_farthest_query_predictions: list[
            tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = []
        self._last_retrieval_value_predictions: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        self._last_retrieval_query_predictions: list[
            tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = []
        self._last_key_value_predictions: list[tuple[int, torch.Tensor]] = []
        self._last_attentional_cue_predictions: list[
            tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = []
        self._last_attentional_frame_predictions: list[
            tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = []
        self._last_operation_diagnostics: list[
            tuple[
                int,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ]
        ] = []
        self._compiled_recurrence_step = None
        self._compiled_recurrence_failed = False
        self._compiled_fallback_warned = False
        self._sparse_recurrence_density_warned = False
        # Optional evaluation-only observer. Kept unset during training so it
        # adds no synchronization or work to the recurrence.
        self._initium_address_assignment_observer = None
        self._last_address_assignment_indices = None
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.address_write = (
            nn.Linear(d_model, d_model, bias=False)
            if self.entity_keyed_writes and not self.semantic_entity_addressing
            else None
        )
        self.address_read = (
            nn.Linear(d_model, d_model, bias=False) if self.entity_keyed_writes else None
        )
        self.write_gate = nn.Linear(2 * d_model, d_model)
        self.prediction_error_to_write_gate = (
            nn.Linear(1, d_model, bias=False) if self.prediction_error_salience_enabled else None
        )
        self.read_gate = nn.Parameter(torch.zeros(()))
        self.write_gate_closed = False
        self.bistable_gate = (
            BistableWriteGate(
                selection_scale=bistable_selection_scale,
                noise_scale=bistable_noise_scale,
                gradient_mode=bistable_gradient_mode,
            )
            if gate_variant == "bistable"
            else None
        )
        self.diagnostics_enabled = bool(diagnostics_enabled)
        self._last_step_diag: dict[str, torch.Tensor] = {}
        self._last_diag: dict[str, torch.Tensor] = {}
        self._bistable_diagnostic_totals: dict[str, torch.Tensor] = {}
        self._bistable_diagnostic_calls = 0
        nn.init.zeros_(self.write_gate.weight)
        nn.init.zeros_(self.write_gate.bias)
        if self.prediction_error_to_write_gate is not None:
            nn.init.zeros_(self.prediction_error_to_write_gate.weight)

    def slot_pointer_logits(
        self, features: torch.Tensor, match_features=None, slot_present=None
    ) -> torch.Tensor:
        assert self.slot_pointer is not None
        if match_features is None:
            return self.slot_pointer(features.float()).float()
        assert self.slot_match_query is not None and self.slot_match_key is not None
        query = self.slot_match_query(features.float())
        keys = self.slot_match_key(match_features.float())
        logits = torch.einsum("btd,bkd->btk", query, keys) / (self.d_model**0.5)
        present = match_features.float().square().sum(-1) > 1e-12
        if slot_present is not None:
            present = present & slot_present.to(device=present.device, dtype=torch.bool)
        logits = logits.masked_fill(~present.unsqueeze(1), -1e4)
        fallback = self.slot_pointer(features.float()).float()
        return torch.where(present.any(-1).view(-1, 1, 1), logits, fallback)

    def slot_readout_logits(
        self, features: torch.Tensor, state: torch.Tensor, match_features=None
    ) -> torch.Tensor:
        """Learned concept pointer per position -> addressed slot content -> vocabulary logits."""
        address, content = torch.split(state.float(), [self._address_dim, self.d_model], dim=-1)
        occupied = (address.square().sum(-1) > 1e-12).float()
        slot_ids = address.argmax(-1)
        present = torch.zeros(
            address.shape[0], self._SEMANTIC_ENTITY_COUNT, dtype=torch.int32, device=address.device
        )
        present.scatter_add_(1, slot_ids, occupied.to(torch.int32))
        present = present > 0
        pointer = self.slot_pointer_logits(features, match_features, present).softmax(-1)
        weights = pointer.gather(-1, slot_ids.unsqueeze(1).expand(-1, pointer.shape[1], -1))
        weights = weights * occupied.unsqueeze(1)
        read = torch.einsum("bts,bsd->btd", weights, content)
        if self.slot_text_cols is not None:
            return read
        assert self.semantic_value_decoder is not None
        return self.slot_readout_scale * self.semantic_value_decoder(read)

    def slot_pointer_loss(
        self,
        features: torch.Tensor,
        state: torch.Tensor,
        target_keys: torch.Tensor,
        match_features=None,
    ) -> torch.Tensor:
        """Supervise answer-time slot selection without routing gold keys at inference."""
        if self.slot_pointer is None:
            return features.new_zeros((), dtype=torch.float32)
        address, _content = torch.split(state.float(), [self._address_dim, self.d_model], dim=-1)
        occupied = address.square().sum(-1) > 1e-12
        slot_keys = address.argmax(-1)
        key_counts = torch.zeros(
            address.shape[0],
            self.slot_pointer.out_features,
            dtype=torch.int32,
            device=address.device,
        ).scatter_add_(1, slot_keys, occupied.to(torch.int32))
        key_present = key_counts > 0
        logits = self.slot_pointer_logits(features, match_features, key_present)
        targets = target_keys.to(device=logits.device, dtype=torch.long)
        valid = targets.ge(0) & targets.lt(logits.shape[-1])
        safe_targets = targets.clamp(0, logits.shape[-1] - 1)
        valid &= key_present.gather(1, safe_targets)
        if not valid.any():
            return logits.sum() * 0.0
        return F.cross_entropy(logits[valid], targets[valid])

    def context_copy_logits(
        self,
        features: torch.Tensor,
        source_features: torch.Tensor,
        source_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Score answer positions against visible source-token positions."""
        if self.context_copy_query is None or self.context_copy_key is None:
            raise RuntimeError("context copy requires the slot-readout workspace")
        query = self.context_copy_query(features.float())
        key = self.context_copy_key(source_features.float())
        logits = torch.einsum("btd,bsd->bts", query, key) / (self.d_model**0.5)
        return logits.masked_fill(
            ~source_mask.to(device=logits.device, dtype=torch.bool).unsqueeze(1), -1e4
        )

    def context_copy_loss(
        self,
        features: torch.Tensor,
        source_features: torch.Tensor,
        source_token_ids: torch.Tensor,
        source_mask: torch.Tensor,
        target_token_ids: torch.Tensor,
        target_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Supervise the selected source occurrence, with token-mass fallback."""
        logits = self.context_copy_logits(features, source_features, source_mask)
        targets = target_token_ids.to(device=logits.device, dtype=torch.long)
        source_ids = source_token_ids.to(device=logits.device, dtype=torch.long)
        mask = source_mask.to(device=logits.device, dtype=torch.bool)
        matching = mask.unsqueeze(1) & source_ids.unsqueeze(1).eq(targets.unsqueeze(-1))
        token_valid = targets.ge(0) & matching.any(-1)
        if target_positions is None:
            valid = token_valid
            if not valid.any():
                return logits.sum() * 0.0
            log_prob = F.log_softmax(logits, dim=-1)
            target_log_prob = torch.logsumexp(log_prob.masked_fill(~matching, -1e4), dim=-1)
            return -target_log_prob[valid].mean()

        positions = target_positions.to(device=logits.device, dtype=torch.long)
        in_range = positions.ge(0) & positions.lt(source_ids.shape[-1])
        safe_positions = positions.clamp(min=0, max=max(source_ids.shape[-1] - 1, 0))
        selected_ids = (
            source_ids.unsqueeze(1)
            .expand(-1, targets.shape[1], -1)
            .gather(-1, safe_positions.unsqueeze(-1))
            .squeeze(-1)
        )
        selected_mask = (
            mask.unsqueeze(1)
            .expand(-1, targets.shape[1], -1)
            .gather(-1, safe_positions.unsqueeze(-1))
            .squeeze(-1)
        )
        exact_valid = token_valid & in_range & selected_mask & selected_ids.eq(targets)
        fallback_valid = token_valid & ~exact_valid
        if not exact_valid.any() and not fallback_valid.any():
            return logits.sum() * 0.0
        log_prob = F.log_softmax(logits, dim=-1)
        # log_softmax may promote BF16 logits to FP32 under autocast. Keep
        # the indexed-assignment buffer in the loss dtype to avoid a BF16 <-
        # FP32 index_put mismatch, and preserve FP32 loss accumulation.
        losses = log_prob.new_zeros(targets.shape)
        if exact_valid.any():
            losses[exact_valid] = -log_prob.gather(-1, safe_positions.unsqueeze(-1)).squeeze(-1)[
                exact_valid
            ]
        if fallback_valid.any():
            target_log_prob = torch.logsumexp(log_prob.masked_fill(~matching, -1e4), dim=-1)
            losses[fallback_valid] = -target_log_prob[fallback_valid]
        return losses[exact_valid | fallback_valid].mean()

    def enable_slot_text(self, cols, *, tied_input_embedding=False):
        """Logit columns `cols` are produced only from slot content."""
        if self.slot_pointer is None:
            raise ValueError("slot text readout requires slot_readout")
        self.slot_text_head = None if tied_input_embedding else nn.Linear(self.d_model, len(cols))
        self.slot_text_cols = torch.as_tensor(list(cols), dtype=torch.long)

    def pop_semantic_state_predictions(self) -> list[tuple[int, torch.Tensor]]:
        """Return and clear auxiliary predictions from the most recent call."""
        predictions = self._last_semantic_state_predictions
        self._last_semantic_state_predictions = []
        return predictions

    def pop_semantic_query_predictions(
        self,
    ) -> list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        predictions = self._last_semantic_query_predictions
        self._last_semantic_query_predictions = []
        return predictions

    def pop_semantic_pair_commits(self) -> list[tuple[int, torch.Tensor]]:
        commits = self._last_semantic_pair_commits
        self._last_semantic_pair_commits = []
        return commits

    def pop_nth_farthest_vector_predictions(self) -> list[tuple[int, torch.Tensor]]:
        predictions = self._last_nth_farthest_vector_predictions
        self._last_nth_farthest_vector_predictions = []
        return predictions

    def pop_nth_farthest_query_predictions(
        self,
    ) -> list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]:
        predictions = self._last_nth_farthest_query_predictions
        self._last_nth_farthest_query_predictions = []
        return predictions

    def _semantic_vector_logits(
        self, state: torch.Tensor, entity_ids: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        if self.semantic_vector_decoder is None:
            raise RuntimeError("Nth-farthest vector decoding is not enabled")
        address_state, content_state = torch.split(state, [self._address_dim, self.d_model], dim=-1)
        safe_ids = entity_ids.clamp(min=0, max=self._SEMANTIC_ENTITY_COUNT - 1)
        queries = F.one_hot(safe_ids, num_classes=self._SEMANTIC_ENTITY_COUNT).to(
            device=state.device, dtype=torch.float32
        )
        address_state = address_state.float()
        occupied = address_state.square().sum(dim=-1) > 1e-12
        scores = torch.einsum("bqd,bsd->bqs", queries, _normalize_address(address_state))
        scores = scores.masked_fill(~occupied.unsqueeze(1), -2.0)
        best_scores, slot_indices = scores.max(dim=-1)
        found = valid_mask & best_scores.ge(self.key_match_threshold)
        read_values = content_state.gather(
            1, slot_indices.unsqueeze(-1).expand(-1, -1, self.d_model)
        ).float()
        read_values = read_values * found.unsqueeze(-1).to(read_values.dtype)
        return self.semantic_vector_decoder(read_values).reshape(*read_values.shape[:-1], 6, 16)

    def pop_retrieval_value_predictions(
        self,
    ) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
        predictions = self._last_retrieval_value_predictions
        self._last_retrieval_value_predictions = []
        return predictions

    def pop_retrieval_query_predictions(
        self,
    ) -> list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]:
        predictions = self._last_retrieval_query_predictions
        self._last_retrieval_query_predictions = []
        return predictions

    def pop_key_value_predictions(self) -> list[tuple[int, torch.Tensor]]:
        predictions = self._last_key_value_predictions
        self._last_key_value_predictions = []
        return predictions

    def pop_attentional_cue_predictions(
        self,
    ) -> list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]:
        predictions = self._last_attentional_cue_predictions
        self._last_attentional_cue_predictions = []
        return predictions

    def pop_attentional_frame_predictions(
        self,
    ) -> list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]:
        predictions = self._last_attentional_frame_predictions
        self._last_attentional_frame_predictions = []
        return predictions

    def _semantic_content_at_ids(
        self, state: torch.Tensor, entity_ids: torch.Tensor, valid_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read content vectors from exact semantic entity addresses."""
        address_state, content_state = torch.split(
            state.float(), [self._address_dim, self.d_model], dim=-1
        )
        safe_ids = entity_ids.clamp(min=0, max=self._SEMANTIC_ENTITY_COUNT - 1)
        queries = F.one_hot(safe_ids, num_classes=self._SEMANTIC_ENTITY_COUNT).to(
            device=state.device, dtype=torch.float32
        )
        occupied = address_state.square().sum(dim=-1) > 1e-12
        scores = torch.einsum("bqd,bsd->bqs", queries, _normalize_address(address_state))
        scores = scores.masked_fill(~occupied.unsqueeze(1), -2.0)
        best_scores, slot_indices = scores.max(dim=-1)
        found = valid_mask.bool() & best_scores.ge(self.key_match_threshold)
        read_values = content_state.gather(
            1, slot_indices.unsqueeze(-1).expand(-1, -1, self.d_model)
        )
        read_values = read_values * found.unsqueeze(-1).to(read_values.dtype)
        return read_values, found

    def _attentional_cue_value_logits(
        self,
        state: torch.Tensor,
        color_ids: torch.Tensor,
        shape_ids: torch.Tensor,
        query_rows: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read the first two cue-matching temporal item records from slots."""
        if self.semantic_value_decoder is None:
            raise RuntimeError("attentional cue readout requires the semantic value decoder")
        batch = state.shape[0]
        if any(value.shape != (batch,) for value in (color_ids, shape_ids, query_rows)):
            raise ValueError("attentional cue IDs and row mask must have shape (batch,)")
        entity_count = min(self.num_slots, self._SEMANTIC_ENTITY_COUNT)
        entity_ids = torch.arange(entity_count, device=state.device, dtype=torch.long)
        address_state, _content_state = torch.split(
            state.float(), [self._address_dim, self.d_model], dim=-1
        )
        address_ids = address_state[..., : self._SEMANTIC_ENTITY_COUNT].argmax(dim=-1)
        occupied = address_state.detach().square().sum(dim=-1) > 1e-12
        slot_valid = (
            occupied.unsqueeze(-1) & address_ids.unsqueeze(-1).eq(entity_ids.view(1, 1, -1))
        ).any(dim=1)
        read_ids = entity_ids.view(1, -1).expand(batch, -1)
        read_values, _found = self._semantic_content_at_ids(state, read_ids, slot_valid)
        if (
            self.semantic_attentional_color_decoder is None
            or self.semantic_attentional_shape_decoder is None
            or self.semantic_value_decoder is None
        ):
            raise RuntimeError("attentional cue field decoders are not initialized")
        color_logits = self.semantic_attentional_color_decoder(read_values)
        shape_logits = self.semantic_attentional_shape_decoder(read_values)
        color_probabilities = color_logits.float().softmax(dim=-1)
        shape_probabilities = shape_logits.float().softmax(dim=-1)
        safe_color_ids = (color_ids - _WORKSPACE_CAPABILITY_SOURCE_BASE).clamp(
            min=0, max=_WORKSPACE_CAPABILITY_SOURCE_COUNT - 1
        )
        safe_shape_ids = (shape_ids - _WORKSPACE_CAPABILITY_SOURCE_BASE).clamp(
            min=0, max=_WORKSPACE_CAPABILITY_SOURCE_COUNT - 1
        )
        color_probability = color_probabilities.gather(
            -1, safe_color_ids[:, None, None].expand(-1, entity_count, 1)
        ).squeeze(-1)
        shape_probability = shape_probabilities.gather(
            -1, safe_shape_ids[:, None, None].expand(-1, entity_count, 1)
        ).squeeze(-1)
        match_scores = (color_probability * shape_probability).masked_fill(~slot_valid, -1.0)
        selected = match_scores.topk(k=2, dim=-1).indices.sort(dim=-1).values
        item_logits = self.semantic_value_decoder(read_values)
        scalar_logits = item_logits[
            ...,
            _WORKSPACE_CAPABILITY_SCALAR_BASE : (
                _WORKSPACE_CAPABILITY_SCALAR_BASE + _WORKSPACE_CAPABILITY_SCALAR_COUNT
            ),
        ]
        selected_logits = scalar_logits.gather(
            1,
            selected.unsqueeze(-1).expand(-1, -1, _WORKSPACE_CAPABILITY_SCALAR_COUNT),
        )
        first_logits = selected_logits[:, 0]
        second_logits = selected_logits[:, 1]
        active = query_rows & color_ids.ge(0) & shape_ids.ge(0)
        return first_logits, second_logits, active

    def _attentional_frame_field_logits(
        self, state: torch.Tensor, entity_ids: torch.Tensor, valid_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode the observed color and shape from one frame's stored slot."""
        if (
            self.semantic_attentional_color_decoder is None
            or self.semantic_attentional_shape_decoder is None
        ):
            raise RuntimeError("attentional cue field decoders are not initialized")
        read_values, found = self._semantic_content_at_ids(
            state, entity_ids.unsqueeze(1), valid_mask.unsqueeze(1)
        )
        color_logits = self.semantic_attentional_color_decoder(read_values[:, 0])
        shape_logits = self.semantic_attentional_shape_decoder(read_values[:, 0])
        return color_logits, shape_logits, found[:, 0]

    def pop_operation_diagnostics(
        self,
    ) -> list[
        tuple[
            int,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
    ]:
        diagnostics = self._last_operation_diagnostics
        self._last_operation_diagnostics = []
        return diagnostics

    def pop_adaptive_v3_aux_loss(self) -> torch.Tensor | None:
        if self.adaptive_v3 is None:
            return None
        return self.adaptive_v3.pop_aux_loss()

    def adaptive_v3_route_steps(self) -> tuple[tuple[int, torch.Tensor], ...]:
        if self.adaptive_v3 is None:
            return ()
        return self.adaptive_v3.last_route_steps()

    def adaptive_v3_training_diagnostics(self) -> dict[str, torch.Tensor]:
        if self.adaptive_v3 is None:
            return {}
        return self.adaptive_v3.last_diagnostics()

    def _semantic_retrieval_value_logits(
        self, state: torch.Tensor, entity_ids: torch.Tensor, valid_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read scalar values from exact semantic entity addresses."""
        if self.semantic_retrieval_value_decoder is None:
            raise RuntimeError("retrieval exact readout is not enabled")
        address_state, content_state = torch.split(state, [self._address_dim, self.d_model], dim=-1)
        safe_ids = entity_ids.clamp(min=0, max=self._SEMANTIC_ENTITY_COUNT - 1)
        queries = F.one_hot(safe_ids, num_classes=self._SEMANTIC_ENTITY_COUNT).to(
            device=state.device, dtype=torch.float32
        )
        address_state = address_state.float()
        occupied = address_state.square().sum(dim=-1) > 1e-12
        scores = torch.einsum("bqd,bsd->bqs", queries, _normalize_address(address_state))
        scores = scores.masked_fill(~occupied.unsqueeze(1), -2.0)
        best_scores, slot_indices = scores.max(dim=-1)
        found = valid_mask & best_scores.ge(self.key_match_threshold)
        read_values = content_state.gather(
            1, slot_indices.unsqueeze(-1).expand(-1, -1, self.d_model)
        ).float()
        read_values = read_values * found.unsqueeze(-1).to(read_values.dtype)
        return self.semantic_retrieval_value_decoder(read_values), found

    def _nth_farthest_query_logits(
        self,
        state: torch.Tensor,
        candidate_ids: torch.Tensor,
        candidate_mask: torch.Tensor,
        query_vector: torch.Tensor,
        rank: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        vector_logits = self._semantic_vector_logits(state, candidate_ids, candidate_mask)
        decoded_vectors = vector_logits.argmax(dim=-1).float()
        dimensions = query_vector.ne(-1).sum(dim=-1).clamp(min=1, max=6)
        dimension_mask = torch.arange(6, device=state.device).unsqueeze(0) < dimensions.unsqueeze(1)
        expected_candidates = candidate_mask & candidate_ids.ge(0)
        address_state = torch.split(state, [self._address_dim, self.d_model], dim=-1)[0].float()
        address_queries = F.one_hot(
            candidate_ids.clamp(min=0, max=self._SEMANTIC_ENTITY_COUNT - 1),
            num_classes=self._SEMANTIC_ENTITY_COUNT,
        ).to(device=state.device, dtype=torch.float32)
        occupied = address_state.square().sum(dim=-1) > 1e-12
        address_scores = torch.einsum(
            "bqd,bsd->bqs", address_queries, _normalize_address(address_state)
        ).masked_fill(~occupied.unsqueeze(1), -2.0)
        found = address_scores.max(dim=-1).values.ge(self.key_match_threshold)
        candidate_mask = expected_candidates & found
        active = expected_candidates.any(dim=-1)
        all_candidates_found = (~expected_candidates | found).all(dim=-1)
        candidate_counts = candidate_mask.sum(dim=-1)
        rank_valid = rank.ge(0) & rank.lt(candidate_counts)
        query_valid = active & all_candidates_found & rank_valid
        safe_mask = candidate_mask.clone()
        safe_ids = candidate_ids.clone()
        safe_vectors = decoded_vectors * dimension_mask.unsqueeze(1)
        safe_query = query_vector.clamp(min=0).float() * dimension_mask
        safe_rank = torch.minimum(rank.clamp_min(0), candidate_counts.clamp_min(1) - 1)
        safe_mask[:, 0] = torch.where(active, safe_mask[:, 0], True)
        safe_ids[:, 0] = torch.where(active, safe_ids[:, 0], 0)
        safe_vectors[:, 0] = torch.where(active.unsqueeze(-1), safe_vectors[:, 0], 0)
        safe_query = torch.where(active.unsqueeze(-1), safe_query, 0)
        safe_rank = torch.where(active, safe_rank, 0)
        selected, distances = select_nth_farthest(
            safe_vectors,
            safe_query,
            safe_ids,
            safe_rank,
            safe_mask,
        )
        selected = torch.where(query_valid, selected, torch.full_like(selected, -1))
        logits = state.new_full(
            (state.shape[0], self._SEMANTIC_ENTITY_COUNT), -20.0, dtype=torch.float32
        )
        logits.scatter_(1, selected.clamp_min(0).unsqueeze(1), 20.0)
        logits = torch.where(query_valid.unsqueeze(-1), logits, -20.0)
        return logits, selected, distances, active

    def _apply_semantic_pair_swap(
        self, state: torch.Tensor, entity_ids: torch.Tensor, active: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exchange two addressed payloads from the same pre-commit state."""
        address_state, content_state = torch.split(state, [self._address_dim, self.d_model], dim=-1)
        safe_ids = entity_ids.clamp(min=0, max=self._SEMANTIC_ENTITY_COUNT - 1)
        keys = F.one_hot(safe_ids, num_classes=self._SEMANTIC_ENTITY_COUNT).to(
            device=state.device, dtype=torch.float32
        )
        scores = torch.einsum("bpd,bsd->bps", keys, _normalize_address(address_state.float()))
        occupied = address_state.detach().float().square().sum(dim=-1) > 1e-12
        scores = scores.masked_fill(~occupied.unsqueeze(1), -2.0)
        best_scores, slot_ids = scores.max(dim=-1)
        valid = (
            active
            & entity_ids.ge(0).all(dim=-1)
            & entity_ids[:, 0].ne(entity_ids[:, 1])
            & best_scores.ge(self.key_match_threshold).all(dim=-1)
            & slot_ids[:, 0].ne(slot_ids[:, 1])
        )
        left_content = content_state.gather(
            1, slot_ids[:, 0, None, None].expand(-1, 1, self.d_model)
        ).squeeze(1)
        right_content = content_state.gather(
            1, slot_ids[:, 1, None, None].expand(-1, 1, self.d_model)
        ).squeeze(1)
        left_slot = F.one_hot(slot_ids[:, 0], num_classes=self.num_slots).bool()
        right_slot = F.one_hot(slot_ids[:, 1], num_classes=self.num_slots).bool()
        left_slot = left_slot & valid.unsqueeze(-1)
        right_slot = right_slot & valid.unsqueeze(-1)
        exchanged = torch.where(left_slot.unsqueeze(-1), right_content.unsqueeze(1), content_state)
        exchanged = torch.where(right_slot.unsqueeze(-1), left_content.unsqueeze(1), exchanged)
        return torch.cat((address_state, exchanged), dim=-1), valid

    def _semantic_query_class_logits(
        self, state: torch.Tensor, query_kind: torch.Tensor, query_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode object->position and position->object answers from slot values."""
        if self.semantic_state_decoder is None:
            raise RuntimeError("semantic query readout requires semantic entity addressing")
        address_state, content_state = torch.split(state, [self._address_dim, self.d_model], dim=-1)
        occupied = address_state.detach().float().square().sum(dim=-1) > 1e-12
        entity_to_position = self._semantic_state_logits(
            state, query_ids[:, None], query_kind.eq(1)[:, None]
        ).squeeze(1)

        slot_position_logits = self.semantic_state_decoder(content_state.float())
        slot_position_log_probs = torch.log_softmax(slot_position_logits.float(), dim=-1)
        safe_positions = query_ids.clamp(min=0, max=self._SEMANTIC_POSITION_COUNT - 1)
        entity_position_scores = slot_position_log_probs.gather(
            -1,
            safe_positions[:, None, None].expand(-1, self.num_slots, 1),
        ).squeeze(-1)
        address_ids = address_state[..., : self._SEMANTIC_ENTITY_COUNT].argmax(dim=-1)
        entity_keys = F.one_hot(
            address_ids, num_classes=self._SEMANTIC_ENTITY_COUNT
        ).bool() & occupied.unsqueeze(-1)
        entity_to_slot = entity_keys.transpose(1, 2)
        entity_scores = torch.where(
            entity_to_slot,
            entity_position_scores[:, None, :],
            torch.full_like(entity_position_scores[:, None, :], -1e4),
        ).amax(dim=-1)
        return entity_to_position, entity_scores

    def _semantic_state_logits(
        self, state: torch.Tensor, entity_ids: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        if self.semantic_state_decoder is None:
            raise RuntimeError("semantic state decoding requires semantic entity addressing")
        address_state, content_state = torch.split(state, [self._address_dim, self.d_model], dim=-1)
        safe_ids = entity_ids.clamp(min=0, max=self._SEMANTIC_ENTITY_COUNT - 1)
        queries = F.one_hot(safe_ids, num_classes=self._SEMANTIC_ENTITY_COUNT).to(
            device=state.device, dtype=torch.float32
        )
        address_state = address_state.float()
        occupied = address_state.square().sum(dim=-1) > 1e-12
        scores = torch.einsum("bqd,bsd->bqs", queries, _normalize_address(address_state))
        scores = scores.masked_fill(~occupied.unsqueeze(1), -1e4)
        read_weights = torch.softmax(scores, dim=-1)
        read_weights = read_weights * occupied.unsqueeze(1).to(read_weights.dtype)
        read_weights = read_weights / read_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        read_weights = read_weights * valid_mask.unsqueeze(-1).to(read_weights.dtype)
        read_values = torch.einsum("bqs,bsd->bqd", read_weights, content_state.float())
        return self.semantic_state_decoder(read_values)

    def _semantic_value_logits(
        self, state: torch.Tensor, entity_ids: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        """Decode vocabulary values read from semantic entity-addressed slots."""
        if self.semantic_value_decoder is None:
            raise RuntimeError("key-value readout is not enabled")
        address_state, content_state = torch.split(state, [self._address_dim, self.d_model], dim=-1)
        safe_ids = entity_ids.clamp(min=0, max=self._SEMANTIC_ENTITY_COUNT - 1)
        queries = F.one_hot(safe_ids, num_classes=self._SEMANTIC_ENTITY_COUNT).to(
            device=state.device, dtype=torch.float32
        )
        address_state = address_state.float()
        occupied = address_state.square().sum(dim=-1) > 1e-12
        scores = torch.einsum("bqd,bsd->bqs", queries, _normalize_address(address_state))
        scores = scores.masked_fill(~occupied.unsqueeze(1), -2.0)
        best_scores, slot_indices = scores.max(dim=-1)
        found = valid_mask.bool() & best_scores.ge(self.key_match_threshold)
        read_values = content_state.float().gather(
            1, slot_indices.unsqueeze(-1).expand(-1, -1, self.d_model)
        )
        read_values = read_values * found.unsqueeze(-1).to(read_values.dtype)
        return self.semantic_value_decoder(read_values)

    def _semantic_value_probabilities(
        self, state: torch.Tensor, entity_ids: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        logits = self._semantic_value_logits(state, entity_ids, valid_mask)
        return logits.float().softmax(dim=-1)

    def _operation_operand_probabilities(
        self,
        state: torch.Tensor,
        operand_kind: torch.Tensor,
        operand_value: torch.Tensor,
    ) -> torch.Tensor:
        """Read one key or materialize one input literal for every batch row."""
        key_mask = operand_kind.eq(1)
        literal_mask = operand_kind.eq(2)
        key_probs = self._semantic_value_probabilities(
            state,
            operand_value.clamp(min=0, max=self._SEMANTIC_ENTITY_COUNT - 1).unsqueeze(1),
            key_mask.unsqueeze(1),
        )[:, 0]
        literal_ids = operand_value.clamp(min=0, max=_WORKSPACE_CAPABILITY_VOCAB_SIZE - 1)
        literal_probs = F.one_hot(literal_ids, num_classes=_WORKSPACE_CAPABILITY_VOCAB_SIZE).to(
            key_probs.dtype
        )
        return torch.where(
            key_mask.unsqueeze(-1),
            key_probs,
            torch.where(literal_mask.unsqueeze(-1), literal_probs, torch.zeros_like(key_probs)),
        )

    def _execute_workspace_operation_step(
        self,
        state: torch.Tensor,
        operation_metadata: torch.Tensor,
        *,
        step: int,
        operand_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Read operands, execute one causal operation, and commit its output slot(s).

        Metadata layout is [opcode, dest0, dest1, kind0, value0, kind1, value1].
        Operand kind 1 is a semantic slot key; kind 2 is a token literal. Opcodes
        are 1=lookup, 2=copy, 3=modular add, 4=two-output sort,
        5=greater-than comparison, 6=maximum selection, and 7=two-item rank.
        """
        if self.semantic_value_decoder is None:
            raise RuntimeError("workspace operation execution requires value decoding")
        if operation_metadata.ndim != 2 or operation_metadata.shape[1] != 7:
            raise ValueError("workspace operation metadata must have shape (batch, 7)")
        operand_state = state if operand_state is None else operand_state
        opcode = operation_metadata[:, 0]
        active = opcode.gt(0)
        first = self._operation_operand_probabilities(
            operand_state, operation_metadata[:, 3], operation_metadata[:, 4]
        )
        second = self._operation_operand_probabilities(
            operand_state, operation_metadata[:, 5], operation_metadata[:, 6]
        )

        # Arithmetic is over scalar token IDs modulo the scalar count. Inputs are
        # normalized after restricting to that token range, so unsupported
        # vocabulary classes cannot leak into the arithmetic operator.
        first_scalar = first[
            :,
            _WORKSPACE_CAPABILITY_SCALAR_BASE : _WORKSPACE_CAPABILITY_SCALAR_BASE
            + _WORKSPACE_CAPABILITY_SCALAR_COUNT,
        ]
        second_scalar = second[
            :,
            _WORKSPACE_CAPABILITY_SCALAR_BASE : _WORKSPACE_CAPABILITY_SCALAR_BASE
            + _WORKSPACE_CAPABILITY_SCALAR_COUNT,
        ]
        first_scalar = first_scalar / first_scalar.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        second_scalar = second_scalar / second_scalar.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        joint = first_scalar.unsqueeze(2) * second_scalar.unsqueeze(1)
        flat_joint = joint.reshape(joint.shape[0], -1)
        batch = joint.shape[0]
        add_probs = cast(Any, torch.zeros_like(first_scalar)).scatter_add(
            1, self._operation_add_indices.unsqueeze(0).expand(batch, -1), flat_joint
        )
        low_probs = cast(Any, torch.zeros_like(first_scalar)).scatter_add(
            1, self._operation_low_indices.unsqueeze(0).expand(batch, -1), flat_joint
        )
        high_probs = cast(Any, torch.zeros_like(first_scalar)).scatter_add(
            1, self._operation_high_indices.unsqueeze(0).expand(batch, -1), flat_joint
        )
        rank_probs = cast(Any, torch.zeros_like(first_scalar)).scatter_add(
            1, self._operation_rank_indices.unsqueeze(0).expand(batch, -1), flat_joint
        )
        compare_probs = cast(Any, torch.zeros_like(first_scalar)).scatter_add(
            1,
            self._operation_compare_indices.unsqueeze(0).expand(batch, -1),
            flat_joint,
        )

        scalar_padding = (
            _WORKSPACE_CAPABILITY_SCALAR_BASE,
            _WORKSPACE_CAPABILITY_VOCAB_SIZE
            - _WORKSPACE_CAPABILITY_SCALAR_BASE
            - _WORKSPACE_CAPABILITY_SCALAR_COUNT,
        )
        add_vocab = F.pad(add_probs, scalar_padding)
        low_vocab = F.pad(low_probs, scalar_padding)
        high_vocab = F.pad(high_probs, scalar_padding)
        rank_vocab = F.pad(rank_probs, scalar_padding)
        compare_vocab = F.pad(compare_probs, scalar_padding)
        is_lookup_or_copy = opcode.eq(1) | opcode.eq(2)
        is_add = opcode.eq(3)
        is_sort = opcode.eq(4)
        is_compare = opcode.eq(5)
        is_select = opcode.eq(6)
        is_rank = opcode.eq(7)
        output0 = torch.where(
            is_lookup_or_copy.unsqueeze(-1),
            first,
            torch.where(
                is_add.unsqueeze(-1),
                add_vocab,
                torch.where(
                    is_sort.unsqueeze(-1),
                    low_vocab,
                    torch.where(
                        is_compare.unsqueeze(-1),
                        compare_vocab,
                        torch.where(
                            is_select.unsqueeze(-1),
                            high_vocab,
                            torch.where(is_rank.unsqueeze(-1), rank_vocab, torch.zeros_like(first)),
                        ),
                    ),
                ),
            ),
        )
        output1 = torch.where(is_sort.unsqueeze(-1), high_vocab, torch.zeros_like(first))

        def commit_one(
            current_state: torch.Tensor,
            destination: torch.Tensor,
            probs: torch.Tensor,
            output_active: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            safe_ids = destination.clamp(min=0, max=self._SEMANTIC_ENTITY_COUNT - 1)
            queries = F.one_hot(safe_ids, num_classes=self._SEMANTIC_ENTITY_COUNT).to(
                device=current_state.device, dtype=torch.float32
            )
            address_state, content_state = torch.split(
                current_state, [self._address_dim, self.d_model], dim=-1
            )
            occupied = address_state.float().square().sum(dim=-1) > 1e-12
            scores = torch.einsum("bd,bsd->bs", queries, _normalize_address(address_state.float()))
            matched = occupied & scores.ge(self.key_match_threshold)
            matched = matched & output_active.unsqueeze(-1)
            has_match = matched.any(dim=-1)
            free = ~occupied
            can_allocate = output_active & ~has_match & free.any(dim=-1)
            free_slot = free.to(torch.int64).argmax(dim=-1)
            allocation_mask = F.one_hot(free_slot, num_classes=self.num_slots).bool()
            allocation_mask = allocation_mask & can_allocate.unsqueeze(-1)
            destination_mask = matched | allocation_mask
            hard_values = F.one_hot(
                probs.argmax(dim=-1), num_classes=_WORKSPACE_CAPABILITY_VOCAB_SIZE
            ).to(probs.dtype)
            straight_through = hard_values + probs - probs.detach()
            assert self.semantic_value_decoder is not None
            value_vectors = straight_through @ self.semantic_value_decoder.weight.float()
            value_vectors = _cap_vector_rms(value_vectors, self._SEMANTIC_CONTENT_RMS_LIMIT)
            address_state = torch.where(
                allocation_mask.unsqueeze(-1), queries.unsqueeze(1), address_state.float()
            )
            updated_content = torch.where(
                destination_mask.unsqueeze(-1), value_vectors.unsqueeze(1), content_state.float()
            )
            updated_state = torch.cat((address_state.float(), updated_content), dim=-1).to(
                current_state.dtype
            )
            return updated_state, has_match | can_allocate

        state, committed0 = commit_one(state, operation_metadata[:, 1], output0, active)
        state, committed1 = commit_one(state, operation_metadata[:, 2], output1, active & is_sort)
        if self.operation_diagnostics_enabled and not self.training:
            value0 = self._semantic_value_logits(
                state,
                operation_metadata[:, 1].unsqueeze(1),
                active.unsqueeze(1),
            )[:, 0].argmax(dim=-1)
            value1 = self._semantic_value_logits(
                state,
                operation_metadata[:, 2].unsqueeze(1),
                (active & is_sort).unsqueeze(1),
            )[:, 0].argmax(dim=-1)
            self._last_operation_diagnostics.append(
                (
                    int(step),
                    opcode.detach(),
                    first.argmax(dim=-1).detach(),
                    second.argmax(dim=-1).detach(),
                    committed0.detach(),
                    committed1.detach(),
                    value0.detach(),
                    value1.detach(),
                )
            )
        return state

    def init_state(self, batch: int, *, device, dtype) -> torch.Tensor:
        state_width = self._address_dim + self.d_model if self.entity_keyed_writes else self.d_model
        return torch.zeros(batch, self.num_slots, state_width, device=device, dtype=dtype)

    def _entity_keyed_write_proposals(
        self,
        write_candidates: torch.Tensor,
        write_weights: torch.Tensor,
        address_state: torch.Tensor,
        candidate_addresses: torch.Tensor | None = None,
        projected_values: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Route each candidate to a matching address or allocate a free slot.

        Assignment is discrete (nearest normalized address); gradients still
        flow through the address projections and the selected key/value update.
        When several new candidates arrive together, their rank assigns them
        distinct free slots before any slot is overwritten.
        """
        if candidate_addresses is None:
            if self.address_write is None:
                raise ValueError("semantic entity addressing requires explicit entity IDs")
            candidate_addresses = self.address_write(_condition_address_input(write_candidates))
        candidate_addresses = _normalize_address(candidate_addresses)
        stored_addresses = _normalize_address(address_state)
        occupied = address_state.detach().float().square().sum(dim=-1) > 1e-12
        working_addresses = stored_addresses
        active = write_weights > 0
        assignments = []
        assignment_indices = []
        matched_candidates = []
        allocated_candidates = []
        overflow_candidates = []
        # Top-k is typically one, so this short loop makes same-token duplicate
        # entity proposals observe earlier allocations without expanding a
        # (batch, experts, experts, slots) collision tensor.
        for candidate_index in range(write_candidates.shape[1]):
            candidate = candidate_addresses[:, candidate_index]
            candidate_active = active[:, candidate_index]
            similarity = torch.einsum("bd,bsd->bs", candidate, working_addresses)
            similarity = similarity.masked_fill(~occupied, -2.0)
            best_similarity, best_slot = similarity.max(dim=-1)
            needs_allocation = candidate_active & (best_similarity < self.key_match_threshold)
            free = ~occupied
            can_allocate = needs_allocation & free.any(dim=-1)
            capacity_overflow = needs_allocation & ~can_allocate
            free_slot = free.to(torch.int64).argmax(dim=-1)
            destination = torch.where(can_allocate, free_slot, best_slot)
            assignment_active = candidate_active
            if self.semantic_entity_addressing:
                # Never overwrite a different semantic identity when all slots
                # are occupied. Dropping that write preserves existing bindings.
                assignment_active = candidate_active & ~capacity_overflow
            assignment = F.one_hot(destination, num_classes=self.num_slots).to(
                candidate_addresses.dtype
            )
            assignment = assignment * assignment_active.unsqueeze(-1).to(assignment.dtype)
            assignments.append(assignment)
            assignment_indices.append(
                torch.where(assignment_active, destination, torch.full_like(destination, -1))
            )
            matched_candidates.append(candidate_active & ~needs_allocation)
            allocated_candidates.append(can_allocate)
            overflow_candidates.append(capacity_overflow)
            new_address_mask = F.one_hot(
                destination, num_classes=self.num_slots
            ).bool() & can_allocate.unsqueeze(-1)
            working_addresses = torch.where(
                new_address_mask.unsqueeze(-1), candidate.unsqueeze(1), working_addresses
            )
            occupied = occupied | (
                F.one_hot(destination, num_classes=self.num_slots).bool()
                & assignment_active.unsqueeze(-1)
            )
        assignment = torch.stack(assignments, dim=1)
        observer = self._initium_address_assignment_observer
        if observer is not None:
            assignment_index_tensor = torch.stack(assignment_indices, dim=1)
            self._last_address_assignment_indices = torch.where(
                active,
                assignment_index_tensor,
                torch.full_like(assignment_index_tensor, -1),
            )
        weighted_assignment = assignment * write_weights.float().unsqueeze(-1)
        mass = weighted_assignment.sum(dim=1)
        denominator = mass.clamp_min(1e-6)

        values = projected_values if projected_values is not None else self.value(write_candidates)
        value_proposal = torch.einsum(
            "bes,bed->bsd", weighted_assignment.to(values.dtype), values
        ) / denominator.to(values.dtype).unsqueeze(-1)
        if self.semantic_entity_addressing:
            value_proposal = _cap_vector_rms(value_proposal, self._SEMANTIC_CONTENT_RMS_LIMIT)
        address_proposal = torch.einsum(
            "bes,bed->bsd", weighted_assignment, candidate_addresses
        ) / denominator.unsqueeze(-1)
        address_proposal = _normalize_address(address_proposal)
        active_count = active.sum().float().clamp_min(1.0)
        address_diagnostics = {
            "address_match_frac": torch.stack(matched_candidates, dim=1).sum().float()
            / active_count,
            "address_allocation_frac": torch.stack(allocated_candidates, dim=1).sum().float()
            / active_count,
            "address_capacity_overflow_frac": torch.stack(overflow_candidates, dim=1).sum().float()
            / active_count,
            "address_occupied_frac": occupied.float().mean(),
        }
        return value_proposal, mass, address_proposal, address_diagnostics

    def _compiled_recurrence_step_impl(
        self,
        selected_deltas: torch.Tensor,
        route_weights: torch.Tensor,
        route_indices: torch.Tensor,
        write_keys: torch.Tensor,
        write_values: torch.Tensor,
        read_queries: torch.Tensor,
        state: torch.Tensor,
        prediction_error: torch.Tensor,
        reconsideration_error: torch.Tensor,
        reconsideration_random_scores: torch.Tensor,
        entity_write_mask: torch.Tensor | None,
    ):
        """Pure tensor step suitable for torch.compile and autograd."""
        weights = route_weights.float()
        write_weights = weights
        if entity_write_mask is not None:
            write_weights = write_weights * entity_write_mask.reshape(-1, 1).to(write_weights.dtype)
        if self.entity_keyed_writes:
            address_state, content_state = torch.split(
                state, [self._address_dim, self.d_model], dim=-1
            )
            proposal, mass, address_proposal, address_diagnostics = (
                self._entity_keyed_write_proposals(
                    selected_deltas,
                    write_weights,
                    address_state,
                    candidate_addresses=write_keys,
                    projected_values=write_values,
                )
            )
        else:
            address_state = None
            address_proposal = None
            address_diagnostics = None
            content_state = state
            scores = torch.einsum(
                "bed,bsd->bes", write_keys.float(), self.query(state).float()
            ) / math.sqrt(self.d_model)
            attention = scores.softmax(dim=-1).to(selected_deltas.dtype)
            proposal = torch.einsum("be,bes,bed->bsd", write_weights, attention, write_values)
            mass = torch.einsum("be,bes->bs", write_weights, attention)
            proposal = proposal / mass.unsqueeze(-1).clamp_min(1e-6)
        update_logits = self.write_gate(torch.cat([content_state, proposal], dim=-1))
        if self.prediction_error_to_write_gate is not None:
            error_value = prediction_error.reshape(state.shape[0], 1).float().detach()
            update_logits = update_logits + self.prediction_error_to_write_gate(
                error_value
            ).unsqueeze(1)
        update = torch.sigmoid(update_logits)
        # A write proposal belongs to an individual slot. Masking only by
        # whether the batch item has any writer lets unrelated slots decay
        # toward their zero proposal on every token, corrupting persistent
        # values and potentially erasing their semantic addresses.
        has_writer = mass > 0
        update = update * has_writer.unsqueeze(-1).to(update.dtype)
        eligible = None
        surprise = None
        reconsideration_trigger = None
        if self.reconsideration_enabled:
            old_probe = content_state.detach().float()
            # Spell norms as primitive reductions instead of linalg.vector_norm.
            # Some Colab Triton/Inductor runtimes fail lowering a fused kernel
            # containing vector_norm (PassManager::run failed).
            old_norm_sq = old_probe.square().sum(dim=-1)
            eligible = (old_norm_sq > 1e-12) & has_writer
            if self.reconsideration_trigger_mode in (
                "prediction_error",
                "prediction_error_random_rate_matched",
            ):
                signal = reconsideration_error.reshape(state.shape[0], 1).float()
                surprise = signal.detach().clamp(0.0, 1.0).expand_as(eligible)
            else:
                proposal_probe = proposal.detach().float()
                old_norm = old_norm_sq.sqrt()
                proposal_norm = proposal_probe.square().sum(dim=-1).sqrt()
                innovation = (proposal_probe - old_probe).square().sum(dim=-1).sqrt()
                surprise = innovation / (old_norm + proposal_norm).clamp_min(1e-6)
            innovation_trigger = eligible & (surprise >= self.reconsideration_surprise_threshold)
            if self.reconsideration_trigger_mode in (
                "random_rate_matched",
                "prediction_error_random_rate_matched",
            ):
                eligible_flat = eligible.reshape(-1)
                random_scores_flat = reconsideration_random_scores.reshape(-1).masked_fill(
                    ~eligible_flat, -1.0
                )
                order = torch.argsort(random_scores_flat, descending=True)
                ranks = torch.empty_like(order)
                ranks.scatter_(0, order, torch.arange(order.numel(), device=order.device))
                target_count = innovation_trigger.sum()
                reconsideration_trigger = eligible & (ranks.reshape_as(eligible) < target_count)
            else:
                reconsideration_trigger = innovation_trigger
            update = torch.where(
                reconsideration_trigger.unsqueeze(-1),
                torch.ones_like(update),
                update,
            )
        next_content = update.mul(proposal).add((1.0 - update).mul(content_state))
        if self.semantic_entity_addressing:
            next_content = _cap_vector_rms(next_content, self._SEMANTIC_CONTENT_RMS_LIMIT)
        if self.entity_keyed_writes:
            address_update = update[..., : self._address_dim]
            assert address_proposal is not None and address_state is not None
            assert address_diagnostics is not None
            next_address = address_update.mul(address_proposal).add(
                (1.0 - address_update).mul(address_state)
            )
            next_address = _normalize_address(next_address)
            next_state = torch.cat((next_address, next_content), dim=-1)
            occupied = next_address.detach().float().square().sum(dim=-1) > 1e-12
            read_scores = torch.einsum(
                "bed,bsd->bes",
                _normalize_address(read_queries)[..., : self._address_dim],
                _normalize_address(next_address),
            )
            read_scores = read_scores.masked_fill(~occupied.unsqueeze(1), -1e4)
            read_weights = read_scores.softmax(dim=-1).to(selected_deltas.dtype)
            read_weights = read_weights * occupied.unsqueeze(1).to(read_weights.dtype)
            read_weights = read_weights / read_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            address_match_frac = address_diagnostics["address_match_frac"]
            address_allocation_frac = address_diagnostics["address_allocation_frac"]
            address_capacity_overflow_frac = address_diagnostics["address_capacity_overflow_frac"]
            address_occupied_frac = address_diagnostics["address_occupied_frac"]
        else:
            next_state = next_content
            read_scores = torch.einsum(
                "bed,bsd->bes", read_queries.float(), self.key(next_state).float()
            ) / math.sqrt(self.d_model)
            read_weights = read_scores.softmax(dim=-1).to(selected_deltas.dtype)
            address_match_frac = weights.new_zeros(())
            address_allocation_frac = weights.new_zeros(())
            address_capacity_overflow_frac = weights.new_zeros(())
            address_occupied_frac = weights.new_zeros(())
        read_values = self.value(next_content)
        broadcast = torch.einsum("bes,bsd->bed", read_weights, read_values)
        if self.semantic_entity_addressing:
            broadcast = _cap_readback_to_reference(
                broadcast, selected_deltas, self._SEMANTIC_READBACK_MAX_RATIO
            )
        read_scale = torch.sigmoid(self.read_gate).to(selected_deltas.dtype)
        output = ((selected_deltas + read_scale * broadcast) * route_weights.unsqueeze(-1)).sum(
            dim=1
        )

        # Keep logging reductions and indexed accumulation outside the compiled
        # transition. Triton can fail lowering their fused reduction graph on
        # some Colab builds; the raw tensors below are already produced by the
        # transition and let the caller compute exactly the same telemetry in
        # eager mode without changing state/update math.
        return (
            output,
            next_state,
            update,
            broadcast,
            eligible,
            surprise,
            reconsideration_trigger,
            address_match_frac,
            address_allocation_frac,
            address_capacity_overflow_frac,
            address_occupied_frac,
        )

    def _get_compiled_recurrence_step(self):
        if self._compiled_recurrence_step is None:
            compiler = getattr(torch, "compile", None)
            if compiler is None:
                raise RuntimeError("--workspace-compile-recurrence requires PyTorch 2.4 or newer")
            self._compiled_recurrence_step = compiler(
                self._compiled_recurrence_step_impl,
                # The compiled transition is called once per sequence token,
                # and all calls retain autograd state until the sequence
                # backward pass. Use the options argument without a mode
                # argument: current PyTorch rejects specifying both.
                fullgraph=True,
                # Language segment bucketing keeps an optimizer batch mixed
                # while running each chain-length bucket at its natural row
                # count. The recurrence's leading batch dimension therefore
                # varies (for example, 1..8); let Dynamo generalize that
                # dimension after its first shape change instead of forcing a
                # separate static full graph for every bucket size.
                dynamic=None,
                # Respect the lightweight default path even if the Colab
                # process has globally enabled max-autotune. This recurrence
                # is a small per-token graph; exhaustive GEMM tuning adds
                # compile-time work and can select unsupported Triton paths
                # on the small SM-count GPUs commonly assigned by Colab.
                # CUDA graph replay is intentionally disabled for this inner
                # recurrence: many token calls retain autograd state before
                # the sequence-level backward, preventing CUDAGraph Trees from
                # reclaiming the prior call's graph pool. Keep the compiled
                # Triton transition while avoiding that ineffective fast path.
                options={"max_autotune": False},
            )
        return self._compiled_recurrence_step

    def precompile_recurrence(self, batch_size: int, *, device) -> None:
        """Compile the routed continuous-gate transition before training.

        Uses a one-token synthetic input so compilation cost is paid during
        startup instead of being charged to optimizer step 1. The workspace
        state is local and discarded; this does not change model parameters,
        optimizer state, or RNG state.
        """
        if not self.compile_recurrence:
            raise RuntimeError("workspace recurrence compilation is disabled")
        if batch_size < 1:
            raise ValueError("precompile batch_size must be positive")
        device = torch.device(device)
        if device.type != "cuda":
            raise RuntimeError("workspace recurrence precompilation requires CUDA")
        if self.bistable_gate is not None:
            raise RuntimeError("compiled recurrence does not support bistable gating")
        dtype = torch.float32
        selected = torch.zeros(
            batch_size, 1, self.d_model, device=device, dtype=dtype, requires_grad=True
        )
        routes = torch.zeros(batch_size, 1, device=device, dtype=torch.long)
        weights = torch.ones(batch_size, 1, device=device, dtype=dtype, requires_grad=True)
        write_keys = self.key(selected).contiguous()
        write_values = self.value(selected).contiguous()
        read_queries = self.query(selected).contiguous()
        state = self.init_state(batch_size, device=device, dtype=dtype).requires_grad_(True)
        zeros = torch.zeros(batch_size, device=device, dtype=dtype)
        random_scores = torch.zeros(batch_size, self.num_slots, device=device, dtype=dtype)
        try:
            compiled_step = self._get_compiled_recurrence_step()
            with torch.autocast(device_type="cuda", enabled=False):
                result = compiled_step(
                    selected,
                    weights,
                    routes,
                    write_keys,
                    write_values,
                    read_queries,
                    state,
                    zeros,
                    zeros,
                    random_scores,
                    None,
                )
        except Exception as exc:
            self._compiled_recurrence_failed = True
            self._compiled_recurrence_step = None
            warnings.warn(
                "MoE workspace recurrence precompilation failed; training will use "
                f"the eager recurrence ({type(exc).__name__}: {exc}).",
                stacklevel=2,
            )
            return
        del result, selected, routes, weights, write_keys, write_values, read_queries
        del state, zeros, random_scores
        torch.cuda.synchronize(device)

    def _semantic_read_only_sequence(
        self,
        selected_deltas: torch.Tensor,
        route_weights: torch.Tensor,
        read_queries: torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        """Broadcast fixed semantic state over a span without recurrent writes."""
        address_state, content_state = torch.split(
            state.float(), [self._address_dim, self.d_model], dim=-1
        )
        occupied = address_state.detach().square().sum(dim=-1) > 1e-12
        normalized_addresses = _normalize_address(address_state)
        normalized_queries = _normalize_address(read_queries.float())[..., : self._address_dim]
        scores = torch.einsum("lbka,bsa->lbks", normalized_queries, normalized_addresses)
        occupied_by_step = occupied[None, :, None, :]
        scores = scores.masked_fill(~occupied_by_step, -1e4)
        read_weights = scores.softmax(dim=-1)
        read_weights = read_weights * occupied_by_step.to(read_weights.dtype)
        read_weights = read_weights / read_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        read_values = self.value(content_state)
        broadcast = torch.einsum("lbks,bsd->lbkd", read_weights, read_values)
        broadcast = _cap_readback_to_reference(
            broadcast, selected_deltas, self._SEMANTIC_READBACK_MAX_RATIO
        )
        read_scale = torch.sigmoid(self.read_gate).to(selected_deltas.dtype)
        return ((selected_deltas + read_scale * broadcast) * route_weights.unsqueeze(-1)).sum(dim=2)

    def _parallel_semantic_scan(
        self,
        selected_deltas: torch.Tensor,
        route_weights: torch.Tensor,
        read_queries: torch.Tensor,
        write_values: torch.Tensor,
        entity_ids: torch.Tensor,
        entity_write_mask: torch.Tensor,
        state: torch.Tensor,
        key_value_entity_ids: torch.Tensor | None,
        key_value_mask: torch.Tensor | None,
        key_value_steps: set[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run proposal-only semantic writes with an associative event scan.

        Write events are assigned deterministic entity slots first, then each
        slot's gated proposal recurrence is scanned in parallel. Readback is
        still evaluated against the exact state visible at each timestep.
        """
        ids = entity_ids.to(torch.long).transpose(0, 1).contiguous()
        write_mask = entity_write_mask.transpose(0, 1).contiguous()
        routes = route_weights.transpose(0, 1).contiguous()
        values = write_values.transpose(0, 1).contiguous()
        batch, steps = ids.shape
        if (
            write_mask.shape != (batch, steps)
            or routes.shape[:2] != (batch, steps)
            or values.shape[:2] != (batch, steps)
        ):
            raise ValueError("parallel semantic scan inputs disagree on batch/time axes")
        slots = self.num_slots
        count = self._SEMANTIC_ENTITY_COUNT
        address_dim = self._address_dim
        address_state, content_state = torch.split(
            state.float(), [address_dim, self.d_model], dim=-1
        )
        occupied = address_state.detach().square().sum(dim=-1) > 1e-12
        slot_axis = torch.arange(slots, device=state.device).expand(batch, -1)
        stored_ids = address_state.detach().argmax(dim=-1)
        slot_values = torch.where(occupied, slot_axis, slots)
        existing_slot = torch.full((batch, count), slots, device=state.device, dtype=torch.long)
        existing_slot.scatter_reduce_(1, stored_ids, slot_values, reduce="amin", include_self=True)

        if bool(((ids >= count) & write_mask).any()):
            raise ValueError("parallel semantic scan received an out-of-range entity ID")
        safe_ids = ids.clamp(0, count - 1)
        active = write_mask & ids.ge(0) & routes[..., 0].gt(0)
        identity = F.one_hot(safe_ids, num_classes=count).to(torch.bool)
        first_occurrence = torch.where(
            identity & active.unsqueeze(-1),
            torch.arange(steps, device=state.device).view(1, steps, 1),
            steps,
        ).amin(dim=1)
        is_existing = existing_slot.lt(slots)
        novel_first = torch.where(
            (~is_existing) & first_occurrence.lt(steps), first_occurrence, steps
        )
        order = torch.argsort(novel_first, dim=1, stable=True)
        ranks = torch.empty_like(order).scatter(
            1, order, torch.arange(count, device=state.device).expand(batch, -1)
        )
        free_slots = torch.where(occupied, slots, slot_axis).sort(dim=1).values
        free_count = (~occupied).sum(dim=1, keepdim=True)
        allocated = free_slots.gather(1, ranks.clamp(max=slots - 1))
        slot_by_id = torch.where(
            is_existing,
            existing_slot,
            torch.where(novel_first.lt(steps) & ranks.lt(free_count), allocated, slots),
        )
        event_slots = slot_by_id.gather(1, safe_ids)
        active = active & event_slots.lt(slots)
        event_batch, event_time = active.nonzero(as_tuple=True)
        event_slot: torch.Tensor | None = None
        scanned_content: torch.Tensor | None = None
        if event_time.numel():
            event_slot = event_slots[event_batch, event_time]
            proposal = _cap_vector_rms(
                values[event_batch, event_time, 0].float(),
                self._SEMANTIC_CONTENT_RMS_LIMIT,
            )
            gate_weight = self.write_gate.weight[:, self.d_model :]
            update = torch.sigmoid(F.linear(proposal, gate_weight, self.write_gate.bias))
            a = 1.0 - update
            b = update * proposal
            groups = event_batch * slots + event_slot
            sort_order = torch.argsort(groups * (steps + 1) + event_time, stable=True)
            event_batch = event_batch[sort_order]
            event_time = event_time[sort_order]
            event_slot = event_slot[sort_order]
            groups = groups[sort_order]
            a = a[sort_order]
            b = b[sort_order]

            initial = content_state[event_batch, event_slot]
            first = torch.ones_like(groups, dtype=torch.bool)
            first[1:] = groups[1:] != groups[:-1]
            b = b + a * initial * first.unsqueeze(-1)
            # Inclusive associative scan over affine transforms (a,b):
            # c_out = a*c_in+b. Group boundaries keep independent slots apart.
            scan_a, scan_b = a, b
            offset = 1
            while offset < scan_a.shape[0]:
                same = groups[offset:] == groups[:-offset]
                tail_a = torch.where(
                    same.unsqueeze(-1), scan_a[offset:] * scan_a[:-offset], scan_a[offset:]
                )
                tail_b = torch.where(
                    same.unsqueeze(-1),
                    scan_a[offset:] * scan_b[:-offset] + scan_b[offset:],
                    scan_b[offset:],
                )
                scan_a = torch.cat((scan_a[:offset], tail_a), dim=0)
                scan_b = torch.cat((scan_b[:offset], tail_b), dim=0)
                offset *= 2
            scanned_content = _cap_vector_rms(scan_b, self._SEMANTIC_CONTENT_RMS_LIMIT)
            event_steps = event_time.unique(sorted=True).tolist()
        else:
            event_steps = []

        timeline = sorted(set(event_steps) | key_value_steps)
        outputs: list[torch.Tensor] = []
        predictions: list[tuple[int, torch.Tensor]] = []
        cursor = 0
        for step in timeline:
            if cursor < step:
                outputs.append(
                    self._semantic_read_only_sequence(
                        selected_deltas[cursor:step].float(),
                        route_weights[cursor:step].float(),
                        read_queries[cursor:step].float(),
                        state.float(),
                    )
                )
            if step in event_steps:
                assert event_slot is not None and scanned_content is not None
                event_mask = event_time.eq(step)
                row = event_batch[event_mask]
                target_slot = event_slot[event_mask]
                content = scanned_content[event_mask]
                addr, current_content = torch.split(
                    state.float(), [address_dim, self.d_model], dim=-1
                )
                new_address = F.one_hot(
                    ids[row, step].clamp(0, count - 1),
                    num_classes=count,
                ).to(addr.dtype)
                updated_addr = addr[row].scatter(
                    1,
                    target_slot[:, None, None].expand(-1, 1, address_dim),
                    new_address[:, None, :],
                )
                updated_content = current_content[row].scatter(
                    1,
                    target_slot[:, None, None].expand(-1, 1, self.d_model),
                    content[:, None, :],
                )
                merged = torch.cat((updated_addr, updated_content), dim=-1)
                state = state.index_copy(0, row, merged)
            outputs.append(
                self._semantic_read_only_sequence(
                    selected_deltas[step : step + 1].float(),
                    route_weights[step : step + 1].float(),
                    read_queries[step : step + 1].float(),
                    state.float(),
                )
            )
            if step in key_value_steps:
                assert key_value_entity_ids is not None and key_value_mask is not None
                predictions.append(
                    (
                        step,
                        self._semantic_value_logits(
                            state,
                            key_value_entity_ids[step],
                            key_value_mask[step],
                        ),
                    )
                )
            cursor = step + 1
        if cursor < steps:
            outputs.append(
                self._semantic_read_only_sequence(
                    selected_deltas[cursor:].float(),
                    route_weights[cursor:].float(),
                    read_queries[cursor:].float(),
                    state.float(),
                )
            )
        self._last_key_value_predictions = predictions
        self._last_diag = {}
        return torch.cat(outputs, dim=0).transpose(0, 1), state

    def forward_step(
        self,
        specialist_deltas: torch.Tensor,
        route_indices: torch.Tensor,
        route_weights: torch.Tensor,
        state: torch.Tensor,
        *,
        no_selection: bool = False,
        reset_each_step: bool = False,
        bypass_broadcast: bool = False,
        shuffle_readback_across_batch: bool = False,
        bistable_noise_scale: float | None = None,
        bistable_selection_scale: float | None = None,
        deterministic_gate: bool = False,
        prediction_error: torch.Tensor | None = None,
        reconsideration_error: torch.Tensor | None = None,
        reconsideration_random_scores: torch.Tensor | None = None,
        selected_specialists_only: bool = False,
        projected_write_keys: torch.Tensor | None = None,
        projected_write_values: torch.Tensor | None = None,
        projected_read_queries: torch.Tensor | None = None,
        entity_write_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Keep the zero-slot/closed-gate bypass identical to the selection-only
        # MoE path. Active workspace attention and recurrent slot updates use
        # fp32 even when the surrounding controller is under CUDA autocast.
        if self.num_slots == 0 or self.write_gate_closed:
            return self._forward_step(
                specialist_deltas,
                route_indices,
                route_weights,
                state,
                no_selection=no_selection,
                reset_each_step=reset_each_step,
                bypass_broadcast=bypass_broadcast,
                shuffle_readback_across_batch=shuffle_readback_across_batch,
                bistable_noise_scale=bistable_noise_scale,
                bistable_selection_scale=bistable_selection_scale,
                deterministic_gate=deterministic_gate,
                prediction_error=prediction_error,
                reconsideration_error=reconsideration_error,
                reconsideration_random_scores=reconsideration_random_scores,
                selected_specialists_only=selected_specialists_only,
                projected_write_keys=projected_write_keys,
                projected_write_values=projected_write_values,
                projected_read_queries=projected_read_queries,
                entity_write_mask=entity_write_mask,
            )
        if specialist_deltas.is_cuda:
            with torch.autocast(device_type="cuda", enabled=False):
                return self._forward_step(
                    specialist_deltas.float(),
                    route_indices,
                    route_weights.float(),
                    state.float(),
                    no_selection=no_selection,
                    reset_each_step=reset_each_step,
                    bypass_broadcast=bypass_broadcast,
                    shuffle_readback_across_batch=shuffle_readback_across_batch,
                    bistable_noise_scale=bistable_noise_scale,
                    bistable_selection_scale=bistable_selection_scale,
                    deterministic_gate=deterministic_gate,
                    prediction_error=prediction_error,
                    reconsideration_error=reconsideration_error,
                    reconsideration_random_scores=reconsideration_random_scores,
                    selected_specialists_only=selected_specialists_only,
                    projected_write_keys=projected_write_keys,
                    projected_write_values=projected_write_values,
                    projected_read_queries=projected_read_queries,
                    entity_write_mask=entity_write_mask,
                )
        return self._forward_step(
            specialist_deltas.float(),
            route_indices,
            route_weights.float(),
            state.float(),
            no_selection=no_selection,
            reset_each_step=reset_each_step,
            bypass_broadcast=bypass_broadcast,
            shuffle_readback_across_batch=shuffle_readback_across_batch,
            bistable_noise_scale=bistable_noise_scale,
            bistable_selection_scale=bistable_selection_scale,
            deterministic_gate=deterministic_gate,
            prediction_error=prediction_error,
            reconsideration_error=reconsideration_error,
            reconsideration_random_scores=reconsideration_random_scores,
            selected_specialists_only=selected_specialists_only,
            projected_write_keys=projected_write_keys,
            projected_write_values=projected_write_values,
            projected_read_queries=projected_read_queries,
            entity_write_mask=entity_write_mask,
        )

    def _forward_step(
        self,
        specialist_deltas: torch.Tensor,
        route_indices: torch.Tensor,
        route_weights: torch.Tensor,
        state: torch.Tensor,
        *,
        no_selection: bool = False,
        reset_each_step: bool = False,
        bypass_broadcast: bool = False,
        shuffle_readback_across_batch: bool = False,
        bistable_noise_scale: float | None = None,
        bistable_selection_scale: float | None = None,
        deterministic_gate: bool = False,
        prediction_error: torch.Tensor | None = None,
        reconsideration_error: torch.Tensor | None = None,
        reconsideration_random_scores: torch.Tensor | None = None,
        selected_specialists_only: bool = False,
        projected_write_keys: torch.Tensor | None = None,
        projected_write_values: torch.Tensor | None = None,
        projected_read_queries: torch.Tensor | None = None,
        entity_write_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.num_slots == 0 or self.write_gate_closed:
            selected = (
                specialist_deltas
                if selected_specialists_only
                else specialist_deltas.gather(
                    1, route_indices.unsqueeze(-1).expand(-1, -1, self.d_model)
                )
            )
            if self.diagnostics_enabled:
                zero = specialist_deltas.new_zeros((), dtype=torch.float32)
                self._last_step_diag = {
                    "write_mass": zero,
                    "active_write_frac": zero,
                    "write_gate_mean": zero,
                    "slot_rms": zero,
                    "broadcast_rms": zero,
                    "specialist_rms": specialist_deltas.detach().float().square().mean().sqrt(),
                }
            return (selected * route_weights.unsqueeze(-1)).sum(dim=1), state

        batch, experts, width = specialist_deltas.shape
        expected_experts = (
            route_indices.shape[-1] if selected_specialists_only else self.num_experts
        )
        if (experts, width) != (expected_experts, self.d_model):
            raise ValueError("specialist delta shape does not match workspace configuration")
        if selected_specialists_only and no_selection:
            raise ValueError("random workspace selection requires all expert candidates")
        state_width = self._address_dim + self.d_model if self.entity_keyed_writes else self.d_model
        if state.shape != (batch, self.num_slots, state_width):
            raise ValueError("workspace state has an incompatible batch/slot/feature shape")

        if reset_each_step:
            state = torch.zeros_like(state)
        if self.entity_keyed_writes:
            address_state, content_state = torch.split(
                state, [self._address_dim, self.d_model], dim=-1
            )
        else:
            address_state, content_state = None, state
        selected_deltas = (
            specialist_deltas
            if selected_specialists_only
            else specialist_deltas.gather(
                1, route_indices.unsqueeze(-1).expand(-1, -1, self.d_model)
            )
        )
        if no_selection:
            # The random-write control intentionally samples across every
            # specialist, so it must keep the full expert dimension here.
            write_weights = torch.rand(
                batch, experts, device=specialist_deltas.device, dtype=torch.float32
            )
            write_weights = write_weights / write_weights.sum(-1, keepdim=True).clamp_min(1e-8)
            write_candidates = specialist_deltas
        else:
            # Only routed experts can contribute to the weighted write.
            # Keeping the top-k axis avoids projecting and scoring all E
            # specialists on every sequential timestep. Duplicate routes,
            # if supplied by a caller, retain their original additive effect.
            write_weights = route_weights.float()
            write_candidates = selected_deltas
        if entity_write_mask is not None:
            if not self.semantic_entity_addressing:
                raise ValueError("entity_write_mask requires semantic entity addressing")
            if entity_write_mask.shape != (batch,):
                raise ValueError("entity_write_mask must have shape (batch,)")
            write_weights = write_weights * entity_write_mask.reshape(-1, 1).to(write_weights.dtype)

        # Shared mode softly pools selected candidates into every slot.
        # Entity-keyed mode stores a separate address per slot and routes each
        # candidate to its nearest matching address, allocating free slots for
        # novel addresses while capacity remains.
        address_proposal: torch.Tensor | None = None
        address_diagnostics: dict[str, torch.Tensor] = {}
        if self.entity_keyed_writes:
            assert address_state is not None
            (
                slot_proposal,
                mass,
                address_proposal,
                address_diagnostics,
            ) = self._entity_keyed_write_proposals(
                write_candidates,
                write_weights,
                address_state,
                candidate_addresses=projected_write_keys,
                projected_values=projected_write_values,
            )
        else:
            keys = (
                projected_write_keys
                if projected_write_keys is not None
                else self.key(write_candidates)
            )
            scores = torch.einsum("bed,bsd->bes", keys.float(), self.query(content_state).float())
            scores = scores / math.sqrt(self.d_model)
            slot_attention = scores.softmax(dim=-1).to(specialist_deltas.dtype)
            values = (
                projected_write_values
                if projected_write_values is not None
                else self.value(write_candidates)
            )
            slot_proposal = torch.einsum(
                "be,bes,bed->bsd", write_weights.to(values.dtype), slot_attention, values
            )
            mass = torch.einsum("be,bes->bs", write_weights.to(values.dtype), slot_attention)
            slot_proposal = slot_proposal / mass.unsqueeze(-1).clamp_min(1e-6)
        slot_inputs = slot_proposal
        old_inputs = content_state
        update_logits = self.write_gate(torch.cat([old_inputs, slot_inputs], dim=-1))
        error_value = None
        if prediction_error is not None:
            if prediction_error.numel() not in (1, batch):
                raise ValueError("prediction_error must be scalar or have one value per batch item")
            error_value = prediction_error.reshape(batch, 1).float().detach()
            if self.prediction_error_to_write_gate is not None:
                update_logits = update_logits + self.prediction_error_to_write_gate(
                    error_value
                ).unsqueeze(1)
        elif self.prediction_error_salience_enabled:
            raise ValueError("workspace prediction-error salience requires prediction_error")
        update = torch.sigmoid(update_logits)
        # Keep the compiled transition aligned with the eager per-slot mask.
        has_writer = mass > 0
        update = update * has_writer.unsqueeze(-1).to(update.dtype)
        reconsideration_diag = {}
        reconsideration_trigger = None
        if self.reconsideration_enabled:
            # Operational surprise is normalized innovation between the
            # incoming slot proposal and its current committed content. It is
            # bounded in [0, 1], uses no target labels/future tokens, and only
            # applies to occupied slots with a current routed writer.
            old_probe = old_inputs.detach().float()
            proposal_probe = slot_inputs.detach().float()
            old_norm = torch.linalg.vector_norm(old_probe, dim=-1)
            proposal_norm = torch.linalg.vector_norm(proposal_probe, dim=-1)
            innovation = torch.linalg.vector_norm(proposal_probe - old_probe, dim=-1)
            surprise = innovation / (old_norm + proposal_norm).clamp_min(1e-6)
            eligible = (old_norm > 1e-6) & has_writer
            if self.reconsideration_trigger_mode in (
                "prediction_error",
                "prediction_error_random_rate_matched",
            ):
                if reconsideration_error is None:
                    raise ValueError(
                        "prediction-error reconsideration requires a per-step prediction_error"
                    )
                signal = reconsideration_error.reshape(batch, 1).float().detach().clamp(0.0, 1.0)
                surprise = signal.expand_as(surprise)
                innovation_trigger = eligible & (
                    surprise >= self.reconsideration_surprise_threshold
                )
            else:
                innovation_trigger = eligible & (
                    surprise >= self.reconsideration_surprise_threshold
                )
            # Draw a fixed-shape random tape in both arms. This gives the
            # rate-matched null an independent choice among eligible slots while
            # keeping global RNG advancement aligned between matched runs.
            random_scores = (
                reconsideration_random_scores
                if reconsideration_random_scores is not None
                else torch.rand_like(surprise)
            )
            if self.reconsideration_trigger_mode in (
                "random_rate_matched",
                "prediction_error_random_rate_matched",
            ):
                eligible_flat = eligible.reshape(-1)
                random_scores_flat = random_scores.reshape(-1).masked_fill(~eligible_flat, -1.0)
                order = torch.argsort(random_scores_flat, descending=True)
                ranks = torch.empty_like(order)
                ranks.scatter_(
                    0,
                    order,
                    torch.arange(order.numel(), device=order.device),
                )
                target_count = innovation_trigger.sum()
                reconsideration_trigger = eligible & (ranks.reshape_as(eligible) < target_count)
            else:
                reconsideration_trigger = innovation_trigger
            if self.diagnostics_enabled:
                eligible_count_raw = eligible.sum().float()
                eligible_count = eligible_count_raw.clamp_min(1.0)
                triggered_count = reconsideration_trigger.sum()
                reconsideration_diag = {
                    "reconsideration_eligible_frac": eligible.float().mean().detach(),
                    "reconsideration_eligible_count": eligible_count_raw.detach(),
                    "reconsideration_trigger_count": triggered_count.float().detach(),
                    "reconsideration_surprise_mean": (
                        (surprise * eligible).sum() / eligible_count
                    ).detach(),
                    "reconsideration_trigger_frac": (
                        triggered_count.float() / eligible_count
                    ).detach(),
                    "reconsideration_prediction_error_mean": (
                        (surprise * eligible).sum() / eligible_count
                    ).detach(),
                }
        bistable_diag = {}
        if self.bistable_gate is not None:
            committed, _ = self.bistable_gate(
                mass,
                selection_confidence=write_weights.sum(dim=-1),
                candidate_mask=has_writer.any(dim=-1),
                noise_scale=bistable_noise_scale,
                selection_scale=bistable_selection_scale,
                deterministic=deterministic_gate,
                collect_diagnostics=self.diagnostics_enabled,
            )
            update = update * committed.unsqueeze(-1)
            bistable_diag = self.bistable_gate.last_diagnostics()
        if reconsideration_trigger is not None:
            # A triggered reconsideration reopens the ordinary write gate for
            # that slot, replacing its old commitment with the new proposal.
            # Apply this after the optional bistable gate so the Phase 5
            # override retains its meaning in a later combined experiment.
            update = torch.where(
                reconsideration_trigger.unsqueeze(-1),
                torch.ones_like(update),
                update,
            )
        if self.diagnostics_enabled:
            writer_weights = torch.zeros(
                batch, self.num_experts, device=route_indices.device, dtype=torch.float32
            ).scatter_add_(1, route_indices, route_weights.float())
            writer_frequency = writer_weights.mean(dim=0).detach()
        next_content = update.mul(slot_inputs).add((1.0 - update).mul(old_inputs))
        if self.semantic_entity_addressing:
            next_content = _cap_vector_rms(next_content, self._SEMANTIC_CONTENT_RMS_LIMIT)
        if self.entity_keyed_writes:
            assert address_state is not None and address_proposal is not None
            address_update = update[..., : self._address_dim]
            next_address = address_update.mul(address_proposal).add(
                (1.0 - address_update).mul(address_state)
            )
            next_address = _normalize_address(next_address)
            next_state = torch.cat((next_address, next_content), dim=-1)
        else:
            next_state = next_content
        if self.diagnostics_enabled and reconsideration_trigger is not None:
            triggered_count_raw = reconsideration_trigger.sum().float()
            triggered_count = triggered_count_raw.clamp_min(1.0)
            # Reconsideration telemetry measures the committed slot content
            # change. Entity-keyed state also contains an address vector, so
            # comparing the full concatenated state (2 * d_model) against
            # old_inputs (d_model) both misreports the metric and fails during
            # eager evaluation. Keep this consistent with the compiled path.
            actual_change = torch.linalg.vector_norm((next_content - old_inputs).float(), dim=-1)
            changed_count = (reconsideration_trigger & (actual_change > 1e-6)).sum().float()
            state_delta_sq_sum = (actual_change * reconsideration_trigger).square().sum()
            reconsideration_diag["reconsideration_changed_frac"] = (
                changed_count / triggered_count
            ).detach()
            reconsideration_diag["reconsideration_changed_count"] = changed_count.detach()
            reconsideration_diag["reconsideration_state_delta_sq_sum"] = state_delta_sq_sum.detach()
            reconsideration_diag["reconsideration_state_delta_rms"] = (
                (state_delta_sq_sum / triggered_count).sqrt().detach()
            )

        if bypass_broadcast:
            # Evaluation counterfactual: preserve the selected MoE residual
            # while preventing workspace readback from influencing it. The
            # workspace write path still executes, so this isolates the
            # broadcast contribution without changing routing or the model
            # parameters loaded from the checkpoint.
            if self.diagnostics_enabled:
                self._last_step_diag = {
                    "write_mass": write_weights.detach().sum(dim=-1).mean(),
                    "active_write_frac": (write_weights.detach().sum(dim=-1) > 0).float().mean(),
                    "write_gate_mean": update.detach().float().mean(),
                    "slot_rms": next_content.detach().float().square().mean().sqrt(),
                    "broadcast_rms": next_state.new_zeros((), dtype=torch.float32),
                    "specialist_rms": specialist_deltas.detach().float().square().mean().sqrt(),
                    **reconsideration_diag,
                    **bistable_diag,
                    **address_diagnostics,
                    **(
                        {"prediction_error_mean": error_value.mean().detach()}
                        if error_value is not None
                        else {}
                    ),
                    **(
                        {
                            "prediction_error_write_scale_rms": (
                                self.prediction_error_to_write_gate.weight.detach()
                                .float()
                                .square()
                                .mean()
                                .sqrt()
                            )
                        }
                        if self.prediction_error_to_write_gate is not None
                        else {}
                    ),
                    **({"writer_frequency": writer_frequency} if self.diagnostics_enabled else {}),
                }
            return (selected_deltas * route_weights.unsqueeze(-1)).sum(dim=1), next_state

        # Only routed experts are combined into the backbone residual, so
        # computing readback for unselected experts is dead work.
        if self.entity_keyed_writes:
            assert self.address_read is not None
            read_queries = (
                projected_read_queries
                if projected_read_queries is not None
                else self.address_read(_condition_address_input(selected_deltas))
            )
        else:
            read_queries = (
                projected_read_queries
                if projected_read_queries is not None
                else self.query(selected_deltas)
            )
        read_state = (
            torch.roll(next_state, shifts=1, dims=0)
            if shuffle_readback_across_batch and next_state.shape[0] > 1
            else next_state
        )
        if self.entity_keyed_writes:
            read_addresses, read_content = torch.split(
                read_state, [self._address_dim, self.d_model], dim=-1
            )
            read_scores = torch.einsum(
                "bed,bsd->bes",
                _normalize_address(read_queries)[..., : self._address_dim],
                _normalize_address(read_addresses),
            )
            occupied = read_addresses.detach().float().square().sum(dim=-1) > 1e-12
            read_scores = read_scores.masked_fill(~occupied.unsqueeze(1), -1e4)
            read_weights = read_scores.softmax(dim=-1).to(specialist_deltas.dtype)
            read_weights = read_weights * occupied.unsqueeze(1).to(read_weights.dtype)
            read_weights = read_weights / read_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        else:
            read_content = read_state
            read_scores = torch.einsum(
                "bed,bsd->bes", read_queries.float(), self.key(read_content).float()
            )
            read_scores = read_scores / math.sqrt(self.d_model)
            read_weights = read_scores.softmax(dim=-1).to(specialist_deltas.dtype)
        read_values = self.value(read_content)
        broadcast = torch.einsum("bes,bsd->bed", read_weights, read_values)
        if self.semantic_entity_addressing:
            broadcast = _cap_readback_to_reference(
                broadcast, selected_deltas, self._SEMANTIC_READBACK_MAX_RATIO
            )
        read_scale = torch.sigmoid(self.read_gate).to(specialist_deltas.dtype)
        enriched = selected_deltas + read_scale * broadcast
        if self.diagnostics_enabled:
            self._last_step_diag = {
                "write_mass": write_weights.detach().sum(dim=-1).mean(),
                "active_write_frac": (write_weights.detach().sum(dim=-1) > 0).float().mean(),
                "write_gate_mean": update.detach().float().mean(),
                "slot_rms": next_content.detach().float().square().mean().sqrt(),
                "broadcast_rms": (read_scale.detach().float() * broadcast.detach().float())
                .square()
                .mean()
                .sqrt(),
                "specialist_rms": specialist_deltas.detach().float().square().mean().sqrt(),
                **reconsideration_diag,
                **bistable_diag,
                **address_diagnostics,
                **(
                    {"prediction_error_mean": error_value.mean().detach()}
                    if error_value is not None
                    else {}
                ),
                **(
                    {
                        "prediction_error_write_scale_rms": (
                            self.prediction_error_to_write_gate.weight.detach()
                            .float()
                            .square()
                            .mean()
                            .sqrt()
                        )
                    }
                    if self.prediction_error_to_write_gate is not None
                    else {}
                ),
                **({"writer_frequency": writer_frequency} if self.diagnostics_enabled else {}),
            }
        return (enriched * route_weights.unsqueeze(-1)).sum(dim=1), next_state

    def forward(
        self,
        specialist_deltas: torch.Tensor,
        route_indices: torch.Tensor,
        route_weights: torch.Tensor,
        state: torch.Tensor,
        *,
        no_selection: bool = False,
        reset_each_step: bool = False,
        bypass_broadcast: bool = False,
        shuffle_readback_across_batch: bool = False,
        bistable_noise_scale: float | None = None,
        bistable_selection_scale: float | None = None,
        deterministic_gate: bool = False,
        prediction_error: torch.Tensor | None = None,
        backbone_context: torch.Tensor | None = None,
        selected_specialists_only: bool = False,
        entity_ids: torch.Tensor | None = None,
        entity_write_mask: torch.Tensor | None = None,
        pair_swap_entity_ids: torch.Tensor | None = None,
        pair_swap_mask: torch.Tensor | None = None,
        pair_swap_steps: tuple[int, ...] | None = None,
        permutation_query_kind: torch.Tensor | None = None,
        permutation_query_ids: torch.Tensor | None = None,
        permutation_query_steps: tuple[int, ...] | None = None,
        state_supervision_entity_ids: torch.Tensor | None = None,
        state_supervision_mask: torch.Tensor | None = None,
        state_supervision_steps: tuple[int, ...] | None = None,
        nth_farthest_vector_entity_ids: torch.Tensor | None = None,
        nth_farthest_vector_mask: torch.Tensor | None = None,
        nth_farthest_vector_steps: tuple[int, ...] | None = None,
        nth_farthest_query_candidate_ids: torch.Tensor | None = None,
        nth_farthest_query_candidate_mask: torch.Tensor | None = None,
        nth_farthest_query_vectors: torch.Tensor | None = None,
        nth_farthest_query_ranks: torch.Tensor | None = None,
        nth_farthest_query_steps: tuple[int, ...] | None = None,
        retrieval_value_entity_ids: torch.Tensor | None = None,
        retrieval_value_mask: torch.Tensor | None = None,
        retrieval_value_steps: tuple[int, ...] | None = None,
        retrieval_query_entity_ids: torch.Tensor | None = None,
        retrieval_query_mask: torch.Tensor | None = None,
        retrieval_query_operation: torch.Tensor | None = None,
        retrieval_query_steps: tuple[int, ...] | None = None,
        key_value_entity_ids: torch.Tensor | None = None,
        key_value_mask: torch.Tensor | None = None,
        key_value_steps: tuple[int, ...] | None = None,
        attentional_cue_color_ids: torch.Tensor | None = None,
        attentional_cue_shape_ids: torch.Tensor | None = None,
        attentional_cue_query_step_ids: torch.Tensor | None = None,
        attentional_cue_readout_steps: tuple[int, ...] | None = None,
        attentional_frame_entity_ids: torch.Tensor | None = None,
        attentional_frame_mask: torch.Tensor | None = None,
        attentional_frame_steps: tuple[int, ...] | None = None,
        operation_metadata: torch.Tensor | None = None,
        operation_steps: tuple[int, ...] | None = None,
        adaptive_operator_teacher_targets: torch.Tensor | None = None,
        adaptive_operator_candidate_mask: torch.Tensor | None = None,
        adaptive_operator_execution_mask: torch.Tensor | None = None,
        adaptive_operator_steps: tuple[int, ...] | None = None,
        adaptive_operator_teacher_steps: tuple[int, ...] | None = None,
        workspace_sparse_active_steps: tuple[int, ...] | None = None,
        parallel_scan_allowed: bool = True,
        adaptive_operator_teacher_weight: float = 0.0,
        event_token_window: torch.Tensor | None = None,
        collect_kv_records: bool = False,
    ):
        """Process time-major specialists ``(B,T,E,D)`` sequentially."""
        outputs: list[torch.Tensor] = []
        kv_records: list[torch.Tensor] = []
        kv_commit_masks: list[torch.Tensor] = []
        self._last_semantic_state_predictions = []
        self._last_semantic_query_predictions = []
        self._last_semantic_pair_commits = []
        self._last_nth_farthest_vector_predictions = []
        self._last_nth_farthest_query_predictions = []
        self._last_retrieval_value_predictions = []
        self._last_retrieval_query_predictions = []
        self._last_key_value_predictions = []
        self._last_attentional_cue_predictions = []
        self._last_attentional_frame_predictions = []
        self._last_operation_diagnostics = []
        self._last_adaptive_v3_route_steps: list[tuple[int, torch.Tensor]] = []
        if self.adaptive_v3 is not None:
            self.adaptive_v3.begin_sequence()
            self.adaptive_v3.eval_bypass = bool(self.adaptive_v3_eval_bypass)
        step_diags: list[dict[str, torch.Tensor]] | None = [] if self.diagnostics_enabled else None
        state_observer = getattr(self, "_initium_recurrent_state_observer", None)
        smoothed_prediction_error = None
        projected_write_keys = None
        projected_write_values = None
        projected_read_queries = None
        time_major_deltas = None
        time_major_route_indices = None
        time_major_route_weights = None
        time_major_selected_deltas = None
        time_major_entity_write_mask = None
        if self.semantic_entity_addressing:
            if entity_ids is None or entity_write_mask is None:
                raise ValueError(
                    "semantic entity addressing requires entity_ids and entity_write_mask"
                )
            expected_shape = specialist_deltas.shape[:2]
            if entity_ids.shape != expected_shape or entity_write_mask.shape != expected_shape:
                raise ValueError(
                    "entity_ids and entity_write_mask must match the specialist (batch, time) axes"
                )
            if entity_ids.dtype not in (torch.int32, torch.int64):
                raise TypeError("entity_ids must use an integer tensor dtype")
            if entity_write_mask.dtype != torch.bool:
                raise TypeError("entity_write_mask must use torch.bool")
        elif entity_ids is not None or entity_write_mask is not None:
            raise ValueError(
                "entity metadata is only accepted when semantic entity addressing is enabled"
            )
        if self.adaptive_v3 is not None and self.adaptive_v3.use_backbone_context:
            if backbone_context is None or backbone_context.shape != (
                specialist_deltas.shape[0],
                specialist_deltas.shape[1],
                self.d_model,
            ):
                raise ValueError(
                    "adaptive V3 backbone context must have shape (batch, time, d_model)"
                )
            time_major_backbone_context = backbone_context.transpose(0, 1).contiguous()
        else:
            time_major_backbone_context = None
        time_major_event_tokens = (
            event_token_window.transpose(0, 1).contiguous()
            if event_token_window is not None
            else None
        )
        if key_value_entity_ids is not None or key_value_mask is not None:
            expected_value_prefix = specialist_deltas.shape[:2]
            if (
                not self.key_value_readout
                or key_value_entity_ids is None
                or key_value_mask is None
                or key_value_entity_ids.ndim != 3
                or key_value_entity_ids.shape[:2] != expected_value_prefix
                or key_value_entity_ids.shape[-1] < 4
                or key_value_mask.shape != key_value_entity_ids.shape
            ):
                raise ValueError(
                    "key-value read metadata requires the enabled readout and shape "
                    "(batch, time, operands)"
                )
            if key_value_entity_ids.dtype not in (torch.int32, torch.int64):
                raise TypeError("key-value entity IDs must be integer tensors")
            if key_value_mask.dtype != torch.bool:
                raise TypeError("key-value read mask must be torch.bool")
            key_value_steps = tuple(sorted(set(key_value_steps or ())))
            if any(step < 0 or step >= specialist_deltas.shape[1] for step in key_value_steps):
                raise ValueError("key-value read step is outside the recurrent sequence")
        elif key_value_steps:
            raise ValueError("key-value read steps require key-value read metadata")
        cue_values = (
            attentional_cue_color_ids,
            attentional_cue_shape_ids,
            attentional_cue_query_step_ids,
        )
        if self.attentional_cue_readout_enabled:
            if any(
                value is None or value.shape != (specialist_deltas.shape[0],)
                for value in cue_values
            ):
                raise ValueError("attentional cue metadata must contain three (batch,) tensors")
            if any(
                value is not None and value.dtype not in (torch.int32, torch.int64)
                for value in cue_values
            ):
                raise TypeError("attentional cue metadata must use integer tensors")
            attentional_cue_readout_steps = tuple(sorted(set(attentional_cue_readout_steps or ())))
            if any(
                step < 0 or step >= specialist_deltas.shape[1]
                for step in attentional_cue_readout_steps
            ):
                raise ValueError("attentional cue read step is outside the recurrent sequence")
        elif any(value is not None for value in cue_values) or attentional_cue_readout_steps:
            raise ValueError("attentional cue metadata requires attentional cue readout mode")
        frame_values = (attentional_frame_entity_ids, attentional_frame_mask)
        if self.attentional_cue_readout_enabled:
            expected_frame_shape = specialist_deltas.shape[:2]
            if any(value is None or value.shape != expected_frame_shape for value in frame_values):
                raise ValueError(
                    "attentional frame metadata must contain (batch,time) IDs and mask"
                )
            assert attentional_frame_entity_ids is not None
            assert attentional_frame_mask is not None
            if attentional_frame_entity_ids.dtype not in (torch.int32, torch.int64):
                raise TypeError("attentional frame entity IDs must be integer tensors")
            if attentional_frame_mask.dtype != torch.bool:
                raise TypeError("attentional frame mask must use torch.bool")
            attentional_frame_steps = tuple(sorted(set(attentional_frame_steps or ())))
            if any(
                step < 0 or step >= specialist_deltas.shape[1] for step in attentional_frame_steps
            ):
                raise ValueError("attentional frame step is outside the recurrent sequence")
        elif any(value is not None for value in frame_values) or attentional_frame_steps:
            raise ValueError("attentional frame metadata requires attentional cue readout mode")
        if operation_metadata is not None or operation_steps:
            if (
                not self.operation_executor
                or operation_metadata is None
                or operation_metadata.shape != (*specialist_deltas.shape[:2], 7)
                or operation_metadata.dtype not in (torch.int32, torch.int64)
            ):
                raise ValueError(
                    "operation execution requires enabled mode and integer metadata "
                    "with shape (batch,time,7)"
                )
            operation_steps = tuple(sorted(set(operation_steps or ())))
            if any(step < 0 or step >= specialist_deltas.shape[1] for step in operation_steps):
                raise ValueError("operation step is outside the recurrent sequence")
        elif self.operation_executor:
            raise ValueError("enabled workspace operation executor requires operation metadata")
        operation_steps = tuple(operation_steps or ())
        operation_step_set = set(operation_steps)
        key_value_step_set = set(key_value_steps or ())
        pair_swap_step_set = set(pair_swap_steps or ())
        permutation_query_step_set = set(permutation_query_steps or ())
        state_supervision_step_set = set(state_supervision_steps or ())
        nth_farthest_vector_step_set = set(nth_farthest_vector_steps or ())
        nth_farthest_query_step_set = set(nth_farthest_query_steps or ())
        retrieval_value_step_set = set(retrieval_value_steps or ())
        retrieval_query_step_set = set(retrieval_query_steps or ())
        attentional_cue_readout_step_set = set(attentional_cue_readout_steps or ())
        attentional_frame_step_set = set(attentional_frame_steps or ())
        adaptive_operator_step_set: set[int] = set()
        adaptive_operator_teacher_step_set: set[int] = set()
        if self.adaptive_v3 is not None:
            expected_adaptive_shape = specialist_deltas.shape[:2]
            if (
                adaptive_operator_candidate_mask is None
                or adaptive_operator_execution_mask is None
                or adaptive_operator_candidate_mask.shape != expected_adaptive_shape
                or adaptive_operator_execution_mask.shape != expected_adaptive_shape
                or adaptive_operator_candidate_mask.dtype != torch.bool
                or adaptive_operator_execution_mask.dtype != torch.bool
                or (
                    adaptive_operator_teacher_targets is not None
                    and adaptive_operator_teacher_targets.shape
                    != (*expected_adaptive_shape, getattr(self.adaptive_v3, "teacher_width", 12))
                )
            ):
                raise ValueError(
                    "adaptive V3 requires candidate/execution masks and optional (B,T,11) teacher targets"
                )
            adaptive_operator_steps = tuple(sorted(set(adaptive_operator_steps or ())))
            adaptive_operator_step_set = set(adaptive_operator_steps)
            if any(
                step < 0 or step >= specialist_deltas.shape[1] for step in adaptive_operator_steps
            ):
                raise ValueError("adaptive V3 candidate step is outside the recurrent sequence")
            adaptive_operator_teacher_steps = tuple(
                sorted(set(adaptive_operator_teacher_steps or ()))
            )
            if any(
                step < 0 or step >= specialist_deltas.shape[1]
                for step in adaptive_operator_teacher_steps
            ):
                raise ValueError("adaptive V3 teacher step is outside the recurrent sequence")
            adaptive_operator_teacher_step_set = set(adaptive_operator_teacher_steps)
        elif (
            any(
                value is not None
                for value in (
                    adaptive_operator_teacher_targets,
                    adaptive_operator_candidate_mask,
                    adaptive_operator_execution_mask,
                )
            )
            or adaptive_operator_steps
        ):
            raise ValueError("adaptive V3 metadata requires the V3 operator bank")
        if self.permutation_transactional:
            expected_pair_shape = (*specialist_deltas.shape[:2], 2)
            expected_metadata_shape = specialist_deltas.shape[:2]
            if (
                pair_swap_entity_ids is None
                or pair_swap_mask is None
                or pair_swap_entity_ids.shape != expected_pair_shape
                or pair_swap_mask.shape != expected_metadata_shape
            ):
                raise ValueError(
                    "transactional permutation mode requires pair swap IDs/mask "
                    "with shapes (batch,time,2) and (batch,time)"
                )
            if (
                permutation_query_kind is None
                or permutation_query_ids is None
                or permutation_query_kind.shape != expected_metadata_shape
                or permutation_query_ids.shape != expected_metadata_shape
            ):
                raise ValueError(
                    "transactional permutation mode requires query kind/ID tensors "
                    "with shape (batch,time)"
                )
            if pair_swap_entity_ids.dtype not in (torch.int32, torch.int64):
                raise TypeError("pair swap entity IDs must use an integer tensor dtype")
            if pair_swap_mask.dtype != torch.bool:
                raise TypeError("pair swap mask must use torch.bool")
            if permutation_query_kind.dtype not in (torch.int32, torch.int64):
                raise TypeError("permutation query kinds must use an integer tensor dtype")
            if permutation_query_ids.dtype not in (torch.int32, torch.int64):
                raise TypeError("permutation query IDs must use an integer tensor dtype")
            pair_swap_steps = tuple(sorted(set(pair_swap_steps or ())))
            permutation_query_steps = tuple(sorted(set(permutation_query_steps or ())))
            max_steps = specialist_deltas.shape[1]
            if any(step < 0 or step >= max_steps for step in pair_swap_steps):
                raise ValueError("pair swap step is outside the current sequence")
            if any(step < 0 or step >= max_steps for step in permutation_query_steps):
                raise ValueError("permutation query step is outside the current sequence")
        elif any(
            value is not None
            for value in (
                pair_swap_entity_ids,
                pair_swap_mask,
                pair_swap_steps,
                permutation_query_kind,
                permutation_query_ids,
                permutation_query_steps,
            )
        ):
            raise ValueError("transactional metadata requires permutation_transactional mode")
        if state_supervision_entity_ids is not None or state_supervision_mask is not None:
            if not self.semantic_entity_addressing:
                raise ValueError("state supervision requires semantic entity addressing")
            expected = (specialist_deltas.shape[0], specialist_deltas.shape[1], 16)
            if (
                state_supervision_entity_ids is None
                or state_supervision_mask is None
                or state_supervision_entity_ids.shape != expected
                or state_supervision_mask.shape != expected
            ):
                raise ValueError("state supervision IDs and mask must have shape (batch, time, 16)")
            if state_supervision_entity_ids.dtype not in (torch.int32, torch.int64):
                raise TypeError("state supervision entity IDs must use an integer tensor dtype")
            if state_supervision_mask.dtype != torch.bool:
                raise TypeError("state supervision mask must use torch.bool")
            state_supervision_steps = tuple(sorted(set(state_supervision_steps or ())))
            if any(
                step < 0 or step >= specialist_deltas.shape[1] for step in state_supervision_steps
            ):
                raise ValueError("state supervision step is outside the current sequence")
        elif state_supervision_steps:
            raise ValueError("state supervision steps require state supervision IDs and mask")
        if self.nth_farthest_exact_readout:
            expected_ids = (*specialist_deltas.shape[:2], 16)
            expected_vectors = (*specialist_deltas.shape[:2], 6)
            if (
                nth_farthest_vector_entity_ids is None
                or nth_farthest_vector_mask is None
                or nth_farthest_query_candidate_ids is None
                or nth_farthest_query_candidate_mask is None
                or nth_farthest_query_vectors is None
                or nth_farthest_query_ranks is None
            ):
                raise ValueError(
                    "Nth-farthest exact readout requires complete supervision/query metadata"
                )
            if (
                nth_farthest_vector_entity_ids.shape != expected_ids
                or nth_farthest_vector_mask.shape != expected_ids
                or nth_farthest_query_candidate_ids.shape != expected_ids
                or nth_farthest_query_candidate_mask.shape != expected_ids
                or nth_farthest_query_vectors.shape != expected_vectors
                or nth_farthest_query_ranks.shape != specialist_deltas.shape[:2]
            ):
                raise ValueError("Nth-farthest metadata shapes must match (batch,time,16[,6])")
            if (
                nth_farthest_vector_mask.dtype != torch.bool
                or nth_farthest_query_candidate_mask.dtype != torch.bool
            ):
                raise TypeError("Nth-farthest candidate masks must use bool dtype")
            integer_tensors = (
                nth_farthest_vector_entity_ids,
                nth_farthest_query_candidate_ids,
                nth_farthest_query_vectors,
                nth_farthest_query_ranks,
            )
            if any(value.dtype not in (torch.int32, torch.int64) for value in integer_tensors):
                raise TypeError("Nth-farthest IDs, coordinates, and ranks must use integer tensors")
            nth_farthest_vector_steps = tuple(sorted(set(nth_farthest_vector_steps or ())))
            nth_farthest_query_steps = tuple(sorted(set(nth_farthest_query_steps or ())))
            max_steps = specialist_deltas.shape[1]
            if any(
                step < 0 or step >= max_steps
                for step in (*nth_farthest_vector_steps, *nth_farthest_query_steps)
            ):
                raise ValueError("Nth-farthest event step is outside the current sequence")
        elif any(
            value is not None
            for value in (
                nth_farthest_vector_entity_ids,
                nth_farthest_vector_mask,
                nth_farthest_vector_steps,
                nth_farthest_query_candidate_ids,
                nth_farthest_query_candidate_mask,
                nth_farthest_query_vectors,
                nth_farthest_query_ranks,
                nth_farthest_query_steps,
            )
        ):
            raise ValueError("Nth-farthest metadata requires nth_farthest_exact_readout mode")
        if self.retrieval_exact_readout:
            expected_query_shape = (*specialist_deltas.shape[:2], 8)
            if (
                retrieval_value_entity_ids is None
                or retrieval_value_mask is None
                or retrieval_query_entity_ids is None
                or retrieval_query_mask is None
                or retrieval_query_operation is None
                or retrieval_query_entity_ids.shape != expected_query_shape
                or retrieval_query_mask.shape != expected_query_shape
                or retrieval_query_operation.shape != specialist_deltas.shape[:2]
                or retrieval_value_entity_ids.shape != specialist_deltas.shape[:2]
                or retrieval_value_mask.shape != specialist_deltas.shape[:2]
            ):
                raise ValueError(
                    "retrieval exact readout requires query IDs/mask shaped (batch,time,8) "
                    "and operations shaped (batch,time)"
                )
            if retrieval_query_mask.dtype != torch.bool or retrieval_value_mask.dtype != torch.bool:
                raise TypeError("retrieval masks must use torch.bool")
            if any(
                value.dtype not in (torch.int32, torch.int64)
                for value in (
                    retrieval_value_entity_ids,
                    retrieval_query_entity_ids,
                    retrieval_query_operation,
                )
            ):
                raise TypeError("retrieval query IDs and operations must be integer tensors")
            retrieval_value_steps = tuple(sorted(set(retrieval_value_steps or ())))
            retrieval_query_steps = tuple(sorted(set(retrieval_query_steps or ())))
            max_steps = specialist_deltas.shape[1]
            if any(
                step < 0 or step >= max_steps
                for step in (*retrieval_value_steps, *retrieval_query_steps)
            ):
                raise ValueError("retrieval event/query step is outside the current sequence")
        elif any(
            value is not None
            for value in (
                retrieval_value_steps,
                retrieval_value_entity_ids,
                retrieval_value_mask,
                retrieval_query_entity_ids,
                retrieval_query_mask,
                retrieval_query_operation,
                retrieval_query_steps,
            )
        ):
            raise ValueError("retrieval metadata requires retrieval_exact_readout mode")
        if self.num_slots > 0 and not self.write_gate_closed:
            # These projections depend only on this token's routed expert
            # outputs, so batch them over time before the causal slot loop.
            # The recurrence itself remains sequential and uses the exact
            # per-token state-dependent query, proposal, gate, and update.
            # Use time-major contiguous tensors for recurrent slicing. The
            # batch stride of ``x[:, step]`` depends on total sequence length;
            # changing curriculum lengths would otherwise produce a new
            # Dynamo stride guard/compiled variant for the same recurrence.
            time_major_deltas = specialist_deltas.transpose(0, 1).contiguous()
            time_major_route_indices = route_indices.transpose(0, 1).contiguous()
            time_major_route_weights = route_weights.transpose(0, 1).contiguous()
            time_major_entity_write_mask = (
                entity_write_mask.transpose(0, 1).contiguous()
                if entity_write_mask is not None
                else None
            )
            selected_deltas = (
                time_major_deltas
                if selected_specialists_only
                else time_major_deltas.gather(
                    2,
                    time_major_route_indices.unsqueeze(-1).expand(-1, -1, -1, self.d_model),
                )
            )
            time_major_selected_deltas = selected_deltas
            write_candidates = time_major_deltas if no_selection else selected_deltas
            projection_context = (
                torch.autocast(device_type="cuda", enabled=False)
                if specialist_deltas.is_cuda
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with projection_context:
                if self.entity_keyed_writes:
                    assert self.address_read is not None
                    if self.semantic_entity_addressing:
                        assert entity_ids is not None
                        entity_ids_time_major = entity_ids.transpose(0, 1).contiguous()
                        safe_entity_ids = entity_ids_time_major.clamp(
                            min=0, max=self._SEMANTIC_ENTITY_COUNT - 1
                        )
                        identity_keys_time_major = F.one_hot(
                            safe_entity_ids, num_classes=self._SEMANTIC_ENTITY_COUNT
                        ).to(dtype=torch.float32)
                        # Keep the batch stride of each time slice stable as
                        # the curriculum changes sequence length. The expert
                        # axis remains a zero-copy expansion.
                        identity_keys_time_major = identity_keys_time_major * (
                            entity_ids_time_major.ge(0).unsqueeze(-1)
                        )
                        projected_write_keys = identity_keys_time_major.unsqueeze(2).expand(
                            -1, -1, write_candidates.shape[2], -1
                        )
                    else:
                        assert self.address_write is not None
                        projected_write_keys = self.address_write(
                            _condition_address_input(write_candidates.float())
                        )
                    if not bypass_broadcast:
                        learned_queries = self.address_read(
                            _condition_address_input(selected_deltas.float())
                        )
                        if self.semantic_entity_addressing:
                            assert entity_ids is not None
                            # The read projection remains d_model-wide because
                            # non-entity tokens use learned queries. Keep that
                            # interface while storing recurrent semantic keys
                            # compactly at _address_dim.
                            direct_queries = (
                                F.pad(
                                    identity_keys_time_major,
                                    (0, self.d_model - self._address_dim),
                                )
                                .unsqueeze(2)
                                .expand(-1, -1, selected_deltas.shape[2], -1)
                            )
                            semantic_query_mask = entity_ids.ge(0).transpose(0, 1)[:, :, None, None]
                            projected_read_queries = torch.where(
                                semantic_query_mask, direct_queries, learned_queries
                            )
                        else:
                            projected_read_queries = learned_queries
                else:
                    projected_write_keys = self.key(write_candidates.float())
                    if not bypass_broadcast:
                        projected_read_queries = self.query(selected_deltas.float())
                projected_write_values = self.value(write_candidates.float()).contiguous()
                if projected_read_queries is not None:
                    # Canonicalize the time-major read tensor before the
                    # recurrent compiler sees one token slice at a time. Its
                    # per-step batch strides must not depend on sequence length.
                    projected_read_queries = projected_read_queries.contiguous()
        compiled_step = None
        # The fused recurrence is a training optimization. Curriculum and
        # periodic evaluations also use different batch sizes, so keep those
        # paths eager and reserve shape specialization for training. Within
        # training, segment bucketing can still vary the leading row count;
        # torch.compile uses automatic dynamic-shape generalization for it.
        if (
            self.compile_recurrence
            and self.training
            and torch.is_grad_enabled()
            and not shuffle_readback_across_batch
            and not self._compiled_recurrence_failed
        ):
            if not specialist_deltas.is_cuda:
                raise RuntimeError("--workspace-compile-recurrence requires a CUDA device")
            if no_selection or not selected_specialists_only or self.bistable_gate is not None:
                raise RuntimeError(
                    "compiled workspace recurrence supports routed writes with the "
                    "continuous gate, reconsideration, and prediction-error write salience; "
                    "random-write and bistable modes require the eager path"
                )
            if (
                self.reconsideration_enabled
                and self.reconsideration_trigger_mode.startswith("prediction_error")
                and prediction_error is None
            ):
                raise ValueError(
                    "prediction-error reconsideration requires a per-step prediction_error"
                )
            if self.prediction_error_to_write_gate is not None and prediction_error is None:
                raise ValueError("workspace prediction-error salience requires prediction_error")
            if bypass_broadcast or self.write_gate_closed:
                if not self._compiled_fallback_warned:
                    warnings.warn(
                        "compiled workspace recurrence is bypassed for this forward; "
                        "using the eager workspace path",
                        stacklevel=2,
                    )
                    self._compiled_fallback_warned = True
            else:
                compiled_step = self._get_compiled_recurrence_step()
        compiled_zero_reconsideration_error = None
        compiled_zero_reconsideration_scores = None
        if compiled_step is not None:
            compiled_zero_reconsideration_error = state.new_zeros(
                (state.shape[0],), dtype=torch.float32
            )
            compiled_zero_reconsideration_scores = state.new_zeros(
                state.shape[:2], dtype=torch.float32
            )
        v4_parse = {}
        if (
            self.adaptive_v4 is not None
            and adaptive_operator_step_set
            and time_major_event_tokens is not None
        ):
            _ps = sorted(adaptive_operator_step_set)
            _pre = self.adaptive_v4.parse_steps(time_major_event_tokens[_ps])
            v4_parse = {s: self.adaptive_v4.pick_parse(_pre, i) for i, s in enumerate(_ps)}
        parallel_ineligible = []
        if self.parallel_scan_enabled:
            if not parallel_scan_allowed:
                parallel_ineligible.append("allocator routing or workspace-to-KV bridge is active")
            if not (self.semantic_entity_addressing and self.entity_keyed_writes):
                parallel_ineligible.append("semantic entity-keyed addressing is disabled")
            if no_selection or not selected_specialists_only:
                parallel_ineligible.append("routed top-k writes are unavailable")
            if reset_each_step or bypass_broadcast or shuffle_readback_across_batch:
                parallel_ineligible.append("reset, bypass, or shuffled readback is active")
            if self.bistable_gate is not None or self.reconsideration_enabled:
                parallel_ineligible.append("bistable gating or reconsideration is active")
            if self.prediction_error_to_write_gate is not None or prediction_error is not None:
                parallel_ineligible.append("prediction-error write control is active")
            if self.bptt_horizon or self.adaptive_v3 is not None or self.adaptive_v4 is not None:
                parallel_ineligible.append("truncated BPTT or adaptive V3/V4 is active")
            if self.operation_executor or self.permutation_transactional:
                parallel_ineligible.append(
                    "operation execution or pair-swap transactions are active"
                )
            if collect_kv_records or self.diagnostics_enabled or state_observer is not None:
                parallel_ineligible.append(
                    "KV collection, diagnostics, or state observation is active"
                )
            if any(
                (
                    operation_step_set,
                    pair_swap_step_set,
                    permutation_query_step_set,
                    state_supervision_step_set,
                    nth_farthest_vector_step_set,
                    nth_farthest_query_step_set,
                    retrieval_value_step_set,
                    retrieval_query_step_set,
                    attentional_cue_readout_step_set,
                    attentional_frame_step_set,
                    adaptive_operator_step_set,
                )
            ):
                parallel_ineligible.append("a non-key-value auxiliary workspace read is active")
            if (
                route_indices.shape[-1] != 1
                or projected_write_values is None
                or projected_read_queries is None
                or time_major_selected_deltas is None
                or time_major_route_weights is None
                or time_major_entity_write_mask is None
            ):
                parallel_ineligible.append(
                    "the fast-path projections are unavailable or top-k is not 1"
                )
            if self.write_gate_closed:
                parallel_ineligible.append("the workspace write gate is closed")
            if not parallel_ineligible:
                assert (
                    time_major_selected_deltas is not None
                    and time_major_route_weights is not None
                    and projected_read_queries is not None
                    and projected_write_values is not None
                    and entity_ids is not None
                    and time_major_entity_write_mask is not None
                )
                with (
                    torch.autocast(device_type="cuda", enabled=False)
                    if specialist_deltas.is_cuda
                    else torch.autocast(device_type="cpu", enabled=False)
                ):
                    parallel_outputs, parallel_state = self._parallel_semantic_scan(
                        time_major_selected_deltas,
                        time_major_route_weights,
                        projected_read_queries,
                        projected_write_values,
                        entity_ids.transpose(0, 1).contiguous(),
                        time_major_entity_write_mask,
                        state.float(),
                        key_value_entity_ids.transpose(0, 1).contiguous()
                        if key_value_entity_ids is not None
                        else None,
                        key_value_mask.transpose(0, 1).contiguous()
                        if key_value_mask is not None
                        else None,
                        key_value_step_set,
                    )
                return parallel_outputs, parallel_state
            if self.training and not self._parallel_scan_fallback_warned:
                warnings.warn(
                    "workspace parallel semantic scan is enabled but this forward "
                    "uses the sequential recurrence: " + "; ".join(parallel_ineligible),
                    stacklevel=2,
                )
                self._parallel_scan_fallback_warned = True

        sparse_active_steps: set[int] = set()
        sparse_recurrence = bool(
            self.sparse_recurrence_enabled
            and self.semantic_entity_addressing
            and self.entity_keyed_writes
            and selected_specialists_only
            and not no_selection
            and not reset_each_step
            and not bypass_broadcast
            and not shuffle_readback_across_batch
            and not self.reconsideration_enabled
            and self.prediction_error_to_write_gate is None
            and prediction_error is None
            and self.bistable_gate is None
            and not self.bptt_horizon
            and not collect_kv_records
            and not self.diagnostics_enabled
            and state_observer is None
            and time_major_entity_write_mask is not None
            and projected_read_queries is not None
            and time_major_selected_deltas is not None
        )
        if sparse_recurrence:
            assert time_major_entity_write_mask is not None
            # A single device-to-host sync builds the sparse event index. The
            # loop then runs the full recurrent transition only where an input
            # event can change state or a side-channel read must be emitted.
            # Dense batches do not amortize the sync/index overhead and get no
            # useful work reduction, so leave those on the regular path.
            if workspace_sparse_active_steps is not None:
                sparse_active_steps.update(int(index) for index in workspace_sparse_active_steps)
            else:
                sparse_active_steps.update(
                    int(index)
                    for index in time_major_entity_write_mask.any(dim=1)
                    .nonzero()
                    .flatten()
                    .tolist()
                )
            for steps in (
                operation_steps,
                pair_swap_steps,
                key_value_steps,
                permutation_query_steps,
                state_supervision_steps,
                nth_farthest_vector_steps,
                nth_farthest_query_steps,
                retrieval_value_steps,
                retrieval_query_steps,
                attentional_frame_steps,
                attentional_cue_readout_steps,
                adaptive_operator_steps if self.adaptive_v3 is not None else (),
            ):
                sparse_active_steps.update(int(index) for index in (steps or ()))
            sequence_length = specialist_deltas.shape[1]
            max_sparse_steps = int(sequence_length * self._SPARSE_RECURRENCE_MAX_ACTIVE_FRACTION)
            if len(sparse_active_steps) > max_sparse_steps:
                if self.training and not self._sparse_recurrence_density_warned:
                    active_fraction = len(sparse_active_steps) / max(sequence_length, 1)
                    warnings.warn(
                        "workspace sparse recurrence fell back to the ordinary "
                        f"loop: {len(sparse_active_steps)}/{sequence_length} sequence "
                        f"positions are state-changing ({active_fraction:.1%}; "
                        f"limit {self._SPARSE_RECURRENCE_MAX_ACTIVE_FRACTION:.0%}).",
                        stacklevel=2,
                    )
                    self._sparse_recurrence_density_warned = True
                sparse_recurrence = False
                sparse_active_steps.clear()
        if sparse_recurrence:
            next_active_step = [sequence_length] * sequence_length
            following = sequence_length
            for index in range(sequence_length - 1, -1, -1):
                next_active_step[index] = following
                if index in sparse_active_steps:
                    following = index
        else:
            next_active_step = []
        sparse_skip_until = 0
        for step in range(specialist_deltas.shape[1]):
            if sparse_recurrence and step < sparse_skip_until:
                continue
            if sparse_recurrence and step not in sparse_active_steps:
                end_step = next_active_step[step]
                if end_step > step:
                    assert time_major_selected_deltas is not None
                    assert time_major_route_weights is not None
                    assert projected_read_queries is not None
                    with (
                        torch.autocast(device_type="cuda", enabled=False)
                        if specialist_deltas.is_cuda
                        else torch.autocast(device_type="cpu", enabled=False)
                    ):
                        read_only_output = self._semantic_read_only_sequence(
                            time_major_selected_deltas[step:end_step].float(),
                            time_major_route_weights[step:end_step].float(),
                            projected_read_queries[step:end_step].float(),
                            state.float(),
                        )
                    outputs.extend(read_only_output.unbind(0))
                    sparse_skip_until = end_step
                    continue
            # Truncate only the gradient carried by persistent slots. Detach
            # preserves the exact forward state and therefore the full write /
            # read trajectory; zero keeps the historical full-sequence BPTT.
            if self.bptt_horizon and step and step % self.bptt_horizon == 0:
                state = state.detach()
            state_before_step = torch.zeros_like(state) if reset_each_step else state
            step_prediction_error = (
                prediction_error[:, step] if prediction_error is not None else None
            )
            step_entity_write_mask = (
                time_major_entity_write_mask[step]
                if time_major_entity_write_mask is not None
                else None
            )
            if step_prediction_error is not None:
                current_error = step_prediction_error.float().detach().clamp(0.0, 1.0)
                if smoothed_prediction_error is None:
                    smoothed_prediction_error = current_error
                else:
                    decay = self._RECONSIDERATION_ERROR_EMA_DECAY
                    smoothed_prediction_error = (
                        decay * smoothed_prediction_error + (1.0 - decay) * current_error
                    )
            reconsideration_random_scores = None
            if compiled_step is not None:
                if reset_each_step:
                    state = torch.zeros_like(state)
                # The first workspace state is usually a fresh zero tensor
                # with requires_grad=False; subsequent recurrent states
                # require gradients through the slot update. Dynamo guards
                # on this property and otherwise recompiles the fullgraph at
                # the first transition (and after each BPTT detach/reset).
                if self.training and torch.is_grad_enabled() and not state.requires_grad:
                    state = state.detach().requires_grad_(True)
                if self.reconsideration_enabled:
                    # The eager path advances RNG once per token even for a
                    # deterministic innovation trigger. Keep that draw outside
                    # the graph and pass the random tape into the recurrence.
                    reconsideration_random_scores = torch.rand_like(
                        state[..., 0], memory_format=torch.contiguous_format
                    )
                else:
                    reconsideration_random_scores = compiled_zero_reconsideration_scores
                compiled_reconsideration_error = (
                    smoothed_prediction_error
                    if smoothed_prediction_error is not None
                    else compiled_zero_reconsideration_error
                )
                compiled_prediction_error = (
                    step_prediction_error
                    if step_prediction_error is not None
                    else compiled_zero_reconsideration_error
                )
                previous_state = state
                assert time_major_deltas is not None
                assert time_major_route_weights is not None
                assert time_major_route_indices is not None
                assert projected_write_keys is not None
                assert projected_write_values is not None
                assert projected_read_queries is not None
                assert compiled_prediction_error is not None
                assert compiled_reconsideration_error is not None
                assert reconsideration_random_scores is not None
                try:
                    with torch.autocast(device_type="cuda", enabled=False):
                        (
                            out,
                            state,
                            compiled_update,
                            compiled_broadcast,
                            compiled_eligible,
                            compiled_surprise,
                            compiled_trigger,
                            compiled_address_match_frac,
                            compiled_address_allocation_frac,
                            compiled_address_capacity_overflow_frac,
                            compiled_address_occupied_frac,
                        ) = compiled_step(
                            time_major_deltas[step].float(),
                            time_major_route_weights[step].float(),
                            time_major_route_indices[step],
                            projected_write_keys[step].float(),
                            projected_write_values[step].float(),
                            projected_read_queries[step].float(),
                            state.float(),
                            compiled_prediction_error.float(),
                            compiled_reconsideration_error.float(),
                            reconsideration_random_scores,
                            step_entity_write_mask,
                        )
                except Exception as exc:
                    compile_error_names = {
                        "BackendCompilerFailed",
                        "InductorError",
                        "SubprocException",
                        "TritonError",
                        # Full-graph Dynamo raises these when a legal shape
                        # variation exhausts specialization limits. This is a
                        # compile-path failure, not a failed workspace update;
                        # the pre-drawn random tape lets eager replay the same
                        # mathematically equivalent transition.
                        "FailOnRecompileLimitHit",
                        "Unsupported",
                    }
                    cause: BaseException | None = exc
                    is_compile_error = False
                    while cause is not None:
                        if type(cause).__name__ in compile_error_names:
                            is_compile_error = True
                            break
                        cause = cause.__cause__ or cause.__context__
                    if not is_compile_error:
                        raise
                    self._compiled_recurrence_failed = True
                    self._compiled_recurrence_step = None
                    compiled_step = None
                    compiler_details = []
                    cause = exc
                    seen_exceptions = set()
                    while cause is not None and id(cause) not in seen_exceptions:
                        seen_exceptions.add(id(cause))
                        message_lines = [
                            line.strip() for line in str(cause).splitlines() if line.strip()
                        ]
                        diagnostic_lines = [
                            line
                            for line in message_lines
                            if "Name=" in line
                            or "RuntimeError:" in line
                            or "error:" in line.lower()
                        ]
                        summary_lines = diagnostic_lines[-3:] or message_lines[-1:]
                        detail = " | ".join(summary_lines)
                        if detail:
                            compiler_details.append(f"{type(cause).__name__}: {detail[:700]}")
                        cause = cause.__cause__ or cause.__context__
                    detail_text = " <- ".join(compiler_details)
                    warnings.warn(
                        "torch.compile could not build the workspace recurrence "
                        f"({type(exc).__name__}: {str(exc).splitlines()[0]}; "
                        f"compiler chain: {detail_text or 'details unavailable'}). "
                        "Disabling the compiled path for this model and continuing "
                        "with the mathematically equivalent eager recurrence.",
                        stacklevel=2,
                    )
            if compiled_step is None:
                # A backend compile failure is safe to recover from here: the
                # recurrence is pure, the parameters/state have not been
                # mutated, and the same pre-drawn RNG tape is reused by eager.
                out, state = self.forward_step(
                    specialist_deltas[:, step],
                    route_indices[:, step],
                    route_weights[:, step],
                    state,
                    no_selection=no_selection,
                    reset_each_step=reset_each_step,
                    bypass_broadcast=bypass_broadcast,
                    shuffle_readback_across_batch=shuffle_readback_across_batch,
                    bistable_noise_scale=bistable_noise_scale,
                    bistable_selection_scale=bistable_selection_scale,
                    deterministic_gate=deterministic_gate,
                    prediction_error=step_prediction_error,
                    reconsideration_error=smoothed_prediction_error,
                    reconsideration_random_scores=reconsideration_random_scores,
                    selected_specialists_only=selected_specialists_only,
                    projected_write_keys=(
                        projected_write_keys[step] if projected_write_keys is not None else None
                    ),
                    projected_write_values=(
                        projected_write_values[step] if projected_write_values is not None else None
                    ),
                    projected_read_queries=(
                        projected_read_queries[step] if projected_read_queries is not None else None
                    ),
                    entity_write_mask=step_entity_write_mask,
                )
                observer = self._initium_address_assignment_observer
                assignments = self._last_address_assignment_indices
                if observer is not None and assignments is not None:
                    observer(step, assignments.detach())
            else:
                if self.diagnostics_enabled:
                    assert time_major_route_weights is not None
                    assert time_major_route_indices is not None
                    assert time_major_deltas is not None
                    step_weights = time_major_route_weights[step].detach().float()
                    step_routes = time_major_route_indices[step]
                    write_mass = step_weights.sum(dim=-1).mean()
                    active_write_frac = (step_weights.sum(dim=-1) > 0).float().mean()
                    write_gate_mean = compiled_update.detach().float().mean()
                    diagnostic_state = (
                        torch.split(state, [self._address_dim, self.d_model], dim=-1)[1]
                        if self.entity_keyed_writes
                        else state
                    )
                    slot_rms = diagnostic_state.detach().float().square().mean().sqrt()
                    broadcast_rms = (
                        (
                            torch.sigmoid(self.read_gate.detach()).float()
                            * compiled_broadcast.detach().float()
                        )
                        .square()
                        .mean()
                        .sqrt()
                    )
                    specialist_rms = time_major_deltas[step].detach().float().square().mean().sqrt()
                    writer_frequency = torch.zeros(
                        self.num_experts,
                        device=step_routes.device,
                        dtype=torch.float32,
                    ).scatter_add_(
                        0,
                        step_routes.reshape(-1),
                        step_weights.reshape(-1),
                    ) / max(step_routes.shape[0], 1)
                    self._last_step_diag = {
                        "write_mass": write_mass,
                        "active_write_frac": active_write_frac,
                        "write_gate_mean": write_gate_mean,
                        "slot_rms": slot_rms,
                        "broadcast_rms": broadcast_rms,
                        "specialist_rms": specialist_rms,
                        "writer_frequency": writer_frequency,
                    }
                    if self.entity_keyed_writes:
                        self._last_step_diag.update(
                            {
                                "address_match_frac": compiled_address_match_frac,
                                "address_allocation_frac": compiled_address_allocation_frac,
                                "address_capacity_overflow_frac": (
                                    compiled_address_capacity_overflow_frac
                                ),
                                "address_occupied_frac": compiled_address_occupied_frac,
                            }
                        )
                    if self.reconsideration_enabled:
                        eligible = compiled_eligible.detach()
                        surprise = compiled_surprise.detach()
                        trigger = compiled_trigger.detach()
                        eligible_count_raw = eligible.sum().float()
                        eligible_count = eligible_count_raw.clamp_min(1.0)
                        trigger_count = trigger.sum().float()
                        surprise_mean = (surprise * eligible).sum() / eligible_count
                        if self.entity_keyed_writes:
                            state_content = torch.split(
                                state, [self._address_dim, self.d_model], dim=-1
                            )[1]
                            previous_content = torch.split(
                                previous_state, [self._address_dim, self.d_model], dim=-1
                            )[1]
                            actual_change = state_content.detach() - previous_content.detach()
                        else:
                            actual_change = state.detach() - previous_state.detach()
                        actual_change = actual_change.float()
                        actual_change = actual_change.square().sum(dim=-1).sqrt()
                        changed_count = (trigger & (actual_change > 1e-6)).sum().float()
                        state_delta_sq_sum = (actual_change * trigger).square().sum()
                        eligible_frac = eligible.float().mean()
                        trigger_frac = trigger_count / eligible_count
                        changed_frac = changed_count / trigger_count.clamp_min(1.0)
                        state_delta_rms = (state_delta_sq_sum / trigger_count.clamp_min(1.0)).sqrt()
                        self._last_step_diag.update(
                            {
                                "reconsideration_eligible_frac": eligible_frac,
                                "reconsideration_eligible_count": eligible_count_raw,
                                "reconsideration_trigger_count": trigger_count,
                                "reconsideration_surprise_mean": surprise_mean,
                                "reconsideration_trigger_frac": trigger_frac,
                                "reconsideration_prediction_error_mean": surprise_mean,
                                "reconsideration_changed_frac": changed_frac,
                                "reconsideration_changed_count": changed_count,
                                "reconsideration_state_delta_sq_sum": state_delta_sq_sum,
                                "reconsideration_state_delta_rms": state_delta_rms,
                            }
                        )
                    if self.prediction_error_to_write_gate is not None:
                        assert compiled_prediction_error is not None
                        error_mean = compiled_prediction_error.detach().float().mean()
                        write_scale_rms = (
                            self.prediction_error_to_write_gate.weight.detach()
                            .float()
                            .square()
                            .mean()
                            .sqrt()
                        )
                        self._last_step_diag.update(
                            {
                                "prediction_error_mean": error_mean,
                                "prediction_error_write_scale_rms": write_scale_rms,
                            }
                        )
                else:
                    self._last_step_diag = {}
            if (
                self.adaptive_v3 is not None
                and step in adaptive_operator_step_set
                and not bypass_broadcast
            ):
                assert adaptive_operator_candidate_mask is not None
                assert adaptive_operator_execution_mask is not None
                assert time_major_selected_deltas is not None
                assert time_major_route_weights is not None
                assert self.semantic_value_decoder is not None
                assert time_major_event_tokens is not None
                routed_context = (
                    time_major_selected_deltas[step].float()
                    * time_major_route_weights[step].float().unsqueeze(-1)
                ).sum(dim=1)
                state_content = (
                    torch.split(state.float(), [self._address_dim, self.d_model], dim=-1)[1]
                    if self.entity_keyed_writes
                    else state.float()
                )
                adaptive_context = torch.cat((routed_context, state_content.mean(dim=1)), dim=-1)
                adaptive_backbone_context = (
                    time_major_backbone_context[step].float()
                    if time_major_backbone_context is not None
                    else None
                )
                state = self.adaptive_v3.step(
                    state=state.float(),
                    context=adaptive_context,
                    backbone_context=adaptive_backbone_context,
                    event_tokens=time_major_event_tokens[step],
                    semantic_value_decoder=self.semantic_value_decoder,
                    active_mask=adaptive_operator_candidate_mask[:, step],
                    execution_mask=adaptive_operator_execution_mask[:, step],
                    teacher_targets=(
                        adaptive_operator_teacher_targets[:, step]
                        if adaptive_operator_teacher_targets is not None
                        and step in adaptive_operator_teacher_step_set
                        else None
                    ),
                    teacher_weight=(
                        adaptive_operator_teacher_weight
                        if step in adaptive_operator_teacher_step_set
                        else 0.0
                    ),
                    step_index=step,
                    **({"parsed": v4_parse[step]} if v4_parse else {}),
                )
            if operation_step_set and step in operation_step_set:
                assert operation_metadata is not None
                operand_state = state
                if bypass_broadcast:
                    # A bypass must remove the executor's access to stored
                    # operands as well as the specialists' broadcast input.
                    continue_operations = False
                else:
                    continue_operations = True
                    if shuffle_readback_across_batch and state.shape[0] > 1:
                        operand_state = state.roll(1, dims=0)
                if continue_operations:
                    state = self._execute_workspace_operation_step(
                        state,
                        operation_metadata[:, step],
                        step=step,
                        operand_state=operand_state,
                    )
            if self.permutation_transactional and step in pair_swap_step_set:
                assert pair_swap_entity_ids is not None and pair_swap_mask is not None
                state, committed = self._apply_semantic_pair_swap(
                    state,
                    pair_swap_entity_ids[:, step],
                    pair_swap_mask[:, step],
                )
                if not self.training:
                    self._last_semantic_pair_commits.append((step, committed))
            if collect_kv_records:
                old_content = (
                    torch.split(state_before_step, [self._address_dim, self.d_model], dim=-1)[1]
                    if self.entity_keyed_writes
                    else state_before_step
                )
                new_content = (
                    torch.split(state, [self._address_dim, self.d_model], dim=-1)[1]
                    if self.entity_keyed_writes
                    else state
                )
                change = torch.linalg.vector_norm(
                    (new_content - old_content).float(), dim=-1
                ).detach()
                accepted = change > 1e-6
                weights = change * accepted.to(change.dtype)
                if self.entity_keyed_writes and self.semantic_entity_addressing:
                    record_address, record_content = torch.split(
                        state, [self._address_dim, self.d_model], dim=-1
                    )
                    record_payload = torch.cat(
                        (
                            F.pad(record_address, (0, self.d_model - self._address_dim)),
                            record_content,
                        ),
                        dim=-1,
                    )
                else:
                    record_payload = state if self.entity_keyed_writes else new_content
                record_count = min(2, record_payload.shape[1])
                top_weights, top_slots = weights.topk(record_count, dim=1)
                record = record_payload.gather(
                    1,
                    top_slots.unsqueeze(-1).expand(-1, -1, record_payload.shape[-1]),
                )
                kv_records.append(record.to(dtype=specialist_deltas.dtype))
                kv_commit_masks.append(top_weights > 1e-6)
            if state_observer is not None:
                state_observer(state, call_index=step)
            if step in key_value_step_set:
                assert key_value_entity_ids is not None and key_value_mask is not None
                value_state = state
                if bypass_broadcast:
                    value_state = torch.zeros_like(state)
                elif shuffle_readback_across_batch and state.shape[0] > 1:
                    value_state = state.roll(1, dims=0)
                self._last_key_value_predictions.append(
                    (
                        step,
                        self._semantic_value_logits(
                            value_state,
                            key_value_entity_ids[:, step],
                            key_value_mask[:, step],
                        ),
                    )
                )
            if (
                self.permutation_transactional
                and permutation_query_steps
                and step in permutation_query_step_set
            ):
                assert permutation_query_kind is not None and permutation_query_ids is not None
                position_logits, entity_logits = self._semantic_query_class_logits(
                    state,
                    permutation_query_kind[:, step],
                    permutation_query_ids[:, step],
                )
                self._last_semantic_query_predictions.append(
                    (
                        step,
                        position_logits,
                        entity_logits,
                        permutation_query_kind[:, step],
                        permutation_query_ids[:, step],
                    )
                )
            if (
                state_supervision_steps
                and step in state_supervision_step_set
                and state_supervision_entity_ids is not None
                and state_supervision_mask is not None
            ):
                self._last_semantic_state_predictions.append(
                    (
                        step,
                        self._semantic_state_logits(
                            state,
                            state_supervision_entity_ids[:, step],
                            state_supervision_mask[:, step],
                        ),
                    )
                )
            if (
                nth_farthest_vector_steps
                and step in nth_farthest_vector_step_set
                and nth_farthest_vector_entity_ids is not None
                and nth_farthest_vector_mask is not None
            ):
                self._last_nth_farthest_vector_predictions.append(
                    (
                        step,
                        self._semantic_vector_logits(
                            state,
                            nth_farthest_vector_entity_ids[:, step],
                            nth_farthest_vector_mask[:, step],
                        ),
                    )
                )
            if step in nth_farthest_query_step_set:
                assert nth_farthest_query_candidate_ids is not None
                assert nth_farthest_query_candidate_mask is not None
                assert nth_farthest_query_vectors is not None
                assert nth_farthest_query_ranks is not None
                query_logits, selected_entities, _distances, active_queries = (
                    self._nth_farthest_query_logits(
                        state,
                        nth_farthest_query_candidate_ids[:, step],
                        nth_farthest_query_candidate_mask[:, step],
                        nth_farthest_query_vectors[:, step],
                        nth_farthest_query_ranks[:, step],
                    )
                )
                self._last_nth_farthest_query_predictions.append(
                    (step, query_logits, selected_entities, active_queries)
                )
            if step in retrieval_value_step_set:
                assert retrieval_value_entity_ids is not None and retrieval_value_mask is not None
                value_logits, found = self._semantic_retrieval_value_logits(
                    state,
                    retrieval_value_entity_ids[:, step, None],
                    retrieval_value_mask[:, step, None],
                )
                self._last_retrieval_value_predictions.append(
                    (step, value_logits.squeeze(1), found.squeeze(1))
                )
            if step in retrieval_query_step_set:
                assert retrieval_query_entity_ids is not None
                assert retrieval_query_mask is not None
                query_logits, found = self._semantic_retrieval_value_logits(
                    state,
                    retrieval_query_entity_ids[:, step],
                    retrieval_query_mask[:, step],
                )
                self._last_retrieval_query_predictions.append(
                    (
                        step,
                        query_logits.detach(),
                        found.detach(),
                        retrieval_query_mask[:, step].detach(),
                    )
                )
            if step in attentional_cue_readout_step_set:
                assert attentional_cue_color_ids is not None
                assert attentional_cue_shape_ids is not None
                assert attentional_cue_query_step_ids is not None
                cue_state = state
                if bypass_broadcast:
                    cue_state = torch.zeros_like(state)
                elif shuffle_readback_across_batch and state.shape[0] > 1:
                    cue_state = state.roll(1, dims=0)
                first_logits, second_logits, active_rows = self._attentional_cue_value_logits(
                    cue_state,
                    attentional_cue_color_ids,
                    attentional_cue_shape_ids,
                    attentional_cue_query_step_ids.eq(step),
                )
                self._last_attentional_cue_predictions.append(
                    (step, first_logits, second_logits, active_rows)
                )
            if step in attentional_frame_step_set:
                assert attentional_frame_entity_ids is not None
                assert attentional_frame_mask is not None
                color_logits, shape_logits, found = self._attentional_frame_field_logits(
                    state,
                    attentional_frame_entity_ids[:, step],
                    attentional_frame_mask[:, step],
                )
                self._last_attentional_frame_predictions.append(
                    (step, color_logits, shape_logits, found)
                )
            outputs.append(out)
            if step_diags is not None:
                step_diags.append(self._last_step_diag)
        if step_diags:
            self._last_diag = {}
            candidate_counts = None
            if "gate_candidate_count" in step_diags[0]:
                candidate_counts = torch.stack(
                    [diag["gate_candidate_count"] for diag in step_diags]
                )
                candidate_weights = candidate_counts / candidate_counts.sum().clamp_min(1.0)
            for key in step_diags[0]:
                values = torch.stack([diag[key] for diag in step_diags])
                if key.endswith("_count") or key.endswith("_sq_sum"):
                    aggregate = values.sum()
                elif key.endswith("_min"):
                    aggregate = values.min()
                elif key.endswith("_max") or key.endswith("_absmax"):
                    aggregate = values.max()
                elif key.startswith("debug_") and candidate_counts is not None:
                    aggregate = (values * candidate_weights).sum()
                else:
                    aggregate = values.mean()
                self._last_diag[key] = aggregate.detach()
            if "reconsideration_eligible_count" in self._last_diag:
                eligible_count = self._last_diag["reconsideration_eligible_count"]
                triggered_count = self._last_diag["reconsideration_trigger_count"]
                changed_count = self._last_diag.get(
                    "reconsideration_changed_count", triggered_count.new_zeros(())
                )
                self._last_diag["reconsideration_trigger_frac"] = (
                    triggered_count / eligible_count.clamp_min(1.0)
                ).detach()
                self._last_diag["reconsideration_changed_frac"] = (
                    changed_count / triggered_count.clamp_min(1.0)
                ).detach()
                if "reconsideration_state_delta_sq_sum" in self._last_diag:
                    self._last_diag["reconsideration_state_delta_rms"] = (
                        (
                            self._last_diag["reconsideration_state_delta_sq_sum"]
                            / triggered_count.clamp_min(1.0)
                        )
                        .sqrt()
                        .detach()
                    )
            self._last_diag["read_gate"] = torch.sigmoid(self.read_gate.detach()).float()
            self._last_diag["broadcast_to_specialist_ratio"] = self._last_diag[
                "broadcast_rms"
            ] / self._last_diag["specialist_rms"].clamp_min(1e-8)
            if "writer_frequency" in step_diags[0]:
                self._last_diag["writer_frequency"] = (
                    torch.stack([diag["writer_frequency"] for diag in step_diags])
                    .mean(dim=0)
                    .detach()
                )
            if "gate_candidate_count" in step_diags[0]:
                candidate_counts = torch.stack(
                    [diag["gate_candidate_count"] for diag in step_diags]
                )
                candidate_total = candidate_counts.sum()
                candidate_denom = candidate_total.clamp_min(1.0)
                self._last_diag["gate_candidate_count"] = candidate_total.detach()
                for key in (
                    "gate_probability_mean",
                    "gate_low_frac",
                    "gate_mid_frac",
                    "gate_high_frac",
                    "write_frequency",
                    "selection_strength_mean",
                ):
                    values = torch.stack([diag[key] for diag in step_diags])
                    self._last_diag[key] = (
                        (values * candidate_counts).sum() / candidate_denom
                    ).detach()
                histograms = torch.stack([diag["gate_histogram"] for diag in step_diags])
                self._last_diag["gate_histogram"] = (
                    (histograms * candidate_counts.unsqueeze(-1)).sum(dim=0) / candidate_denom
                ).detach()
            self._accumulate_bistable_diagnostics(self._last_diag)
        result = (torch.stack(outputs, dim=1), state)
        if collect_kv_records:
            records = (
                torch.stack(kv_records, dim=1)
                if kv_records
                else specialist_deltas.new_zeros(
                    specialist_deltas.shape[0],
                    0,
                    min(2, self.num_slots),
                    self.d_model * (2 if self.entity_keyed_writes else 1),
                )
            )
            commit_mask = (
                torch.stack(kv_commit_masks, dim=1)
                if kv_commit_masks
                else torch.zeros(
                    specialist_deltas.shape[0],
                    0,
                    min(2, self.num_slots),
                    device=specialist_deltas.device,
                    dtype=torch.bool,
                )
            )
            return (*result, records, commit_mask)
        return result

    def last_diagnostics(self) -> dict[str, torch.Tensor]:
        """Detached activity metrics for the most recent sequence pass."""
        return dict(self._last_diag)

    def set_diagnostics_enabled(self, enabled: bool) -> None:
        """Enable or skip optional per-timestep workspace health reductions."""
        self.diagnostics_enabled = bool(enabled)
        if not self.diagnostics_enabled:
            self._last_step_diag = {}
            self._last_diag = {}
            self.reset_bistable_diagnostics()

    def _accumulate_bistable_diagnostics(self, diagnostics: dict[str, torch.Tensor]) -> None:
        if "gate_histogram" not in diagnostics:
            return
        candidate_count = diagnostics.get("gate_candidate_count")
        if candidate_count is None:
            return
        keys = (
            "gate_probability_mean",
            "gate_histogram",
            "gate_low_frac",
            "gate_mid_frac",
            "gate_high_frac",
            "write_frequency",
            "selection_strength_mean",
            "writer_frequency",
        )
        for key in keys:
            value = diagnostics.get(key)
            if value is not None:
                weight = (
                    candidate_count / self.num_slots
                    if key == "writer_frequency" or key == "selection_strength_mean"
                    else candidate_count
                )
                self._bistable_diagnostic_totals[key] = (
                    self._bistable_diagnostic_totals[key] + value.detach() * weight
                    if key in self._bistable_diagnostic_totals
                    else value.detach().clone() * weight
                )
        self._bistable_diagnostic_totals["gate_candidate_count"] = (
            self._bistable_diagnostic_totals.get(
                "gate_candidate_count", candidate_count.detach().new_zeros(())
            )
            + candidate_count.detach()
        )
        self._bistable_diagnostic_calls += 1

    def consume_bistable_diagnostics(self) -> dict[str, torch.Tensor]:
        """Return candidate diagnostics averaged across forwards since reset."""
        if self._bistable_diagnostic_calls == 0:
            return {}
        candidate_count = self._bistable_diagnostic_totals["gate_candidate_count"]
        denominator = candidate_count.clamp_min(1.0)
        result = {
            key: value
            / (
                denominator / self.num_slots
                if key in ("writer_frequency", "selection_strength_mean")
                else denominator
            )
            for key, value in self._bistable_diagnostic_totals.items()
            if key != "gate_candidate_count"
        }
        result["gate_candidate_count"] = candidate_count
        self.reset_bistable_diagnostics()
        return result

    def reset_bistable_diagnostics(self) -> None:
        self._bistable_diagnostic_totals.clear()
        self._bistable_diagnostic_calls = 0

    def bistable_gate_parameters(self):
        """Return experimental gate parameters, or an empty iterator."""
        if self.bistable_gate is None:
            return iter(())
        return self.bistable_gate.parameters()
