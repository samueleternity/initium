"""Model assembly and causal language adapter for the selected architecture."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from initium.data.language.config import ArchitectureConfig
from initium.data.language.heads import LanguageObjectiveHeads, WorkspaceKVAnswerHead
from initium.mamba_controller.split_graph_dnc import SplitGraphDNC


@dataclass
class LanguageModelOutput:
    logits: torch.Tensor
    hidden: torch.Tensor
    state: object


class LanguageWorldModel(nn.Module):
    """Split-graph Mamba language model with the requested parallel workspace."""

    def __init__(
        self,
        vocab_size: int,
        *,
        hidden_size: int = 512,
        architecture: ArchitectureConfig | None = None,
        action_vocab_size: int | None = None,
        pad_token_id: int = 0,
        workspace_kv_direct_answer_head: bool = False,
    ):
        super().__init__()
        architecture = architecture or ArchitectureConfig()
        if vocab_size < 320:
            raise ValueError("vocabulary must be at least 320 for token-ID input")
        if not architecture.split_graph or architecture.split_graph_variant != "mamba1":
            raise ValueError("this language model assembly requires split-graph Mamba1")
        self.vocab_size = vocab_size
        self.pad_token_id = int(pad_token_id)
        self.carry_chunks = 1
        self.backbone = SplitGraphDNC(
            input_size=vocab_size,
            hidden_size=hidden_size,
            nr_cells=256,
            cell_size=64,
            read_heads=4,
            num_backbone_blocks=architecture.split_graph_num_blocks,
            mamba_variant=architecture.split_graph_variant,
            mamba_d_state=architecture.mamba_d_state,
            mamba_d_conv=architecture.mamba_d_conv,
            mamba_expand=architecture.mamba_expand,
            activation_checkpointing=architecture.split_graph_activation_checkpointing,
            dnc_enabled=False,
            memory_type=architecture.memory_type,
            memory_heads=architecture.memory_heads,
            memory_dk=architecture.memory_dk,
            memory_dv=architecture.memory_dv,
            memory_read_lag=architecture.memory_read_lag,
            memory_inter_layer_read=architecture.memory_inter_layer_read,
            memory_inter_layer_read_every_block=architecture.memory_inter_layer_read_every_block,
            memory_inter_layer_read_scale=architecture.memory_inter_layer_read_scale,
            memory_topk=architecture.memory_topk,
            memory_position=architecture.memory_position,
            memory_chunked_recompute=architecture.memory_chunked_recompute,
            memory_attention_chunk_size=architecture.memory_attention_chunk_size,
            workspace_write_to_kv=architecture.workspace_write_to_kv,
            workspace_kv_read_scale=architecture.workspace_kv_read_scale,
            workspace_token_id_input=architecture.workspace_token_id_input,
            workspace_parallel_dense=architecture.workspace_parallel_dense,
            workspace_block_index=architecture.workspace_block_index,
            workspace_num_slots=architecture.workspace_num_slots,
            workspace_key_dim=architecture.workspace_key_dim,
            workspace_scan_chunk=architecture.workspace_scan_chunk,
            workspace_write_topk=architecture.workspace_write_topk,
            workspace_moe_broadcast_blocks=architecture.workspace_moe_broadcast_blocks,
            workspace_moe_update_mode=architecture.workspace_moe_update_mode,
            workspace_moe_compile_recurrence=architecture.workspace_moe_compile_recurrence,
            workspace_moe_training_diagnostics=architecture.workspace_moe_training_diagnostics,
            moe_num_experts=architecture.workspace_moe_num_experts,
            moe_top_k=architecture.workspace_moe_top_k,
            moe_capacity_factor=architecture.workspace_moe_capacity_factor,
            moe_load_balance_alpha=architecture.workspace_moe_load_balance_alpha,
            moe_backbone_residual_scale=architecture.workspace_moe_residual_scale,
            workspace_readback_prediction_lambda=(
                architecture.workspace_readback_prediction_lambda
            ),
            workspace_read_before_write=architecture.workspace_read_before_write,
            workspace_retrieval_lambda=architecture.workspace_retrieval_lambda,
            workspace_retrieval_mode=architecture.workspace_retrieval_mode,
            workspace_retrieval_min_lag=architecture.workspace_retrieval_min_lag,
            workspace_retrieval_max_lag=architecture.workspace_retrieval_max_lag,
            workspace_retrieval_queries=architecture.workspace_retrieval_queries,
            workspace_retrieval_negatives=architecture.workspace_retrieval_negatives,
            workspace_retrieval_temperature=architecture.workspace_retrieval_temperature,
            workspace_ignition=architecture.workspace_ignition,
            workspace_ignition_rate=architecture.workspace_ignition_rate,
            workspace_ignition_lambda=architecture.workspace_ignition_lambda,
            workspace_recurrent_feedback=architecture.workspace_recurrent_feedback,
            workspace_feedback_broadcast_blocks=(
                architecture.workspace_feedback_broadcast_blocks
                or architecture.workspace_broadcast_blocks
            ),
            workspace_ignition_feedback_only=architecture.workspace_ignition_feedback_only,
            workspace_reader_conditioned_ignition=(
                architecture.workspace_reader_conditioned_ignition
            ),
            workspace_competition=architecture.workspace_competition,
            workspace_competition_blocks=architecture.workspace_competition_blocks,
            workspace_competition_top_k=architecture.workspace_competition_top_k,
            workspace_intermediate_write_stages=(architecture.workspace_intermediate_write_stages),
            workspace_broadcast_blocks=architecture.workspace_broadcast_blocks,
            modulation_enabled=architecture.modulation,
            modulation_targets=architecture.modulation_targets,
            modulation_blocks=architecture.modulation_blocks,
            modulation_interlayer_refresh=architecture.modulation_interlayer_refresh,
            modulation_source=architecture.modulation_source,
            modulation_rank=architecture.modulation_rank,
            modulation_alphas=architecture.modulation_alphas,
            modulation_lambda=architecture.modulation_lambda,
            modulation_temporal_lambda=architecture.modulation_temporal_lambda,
            modulation_responsiveness_max_log_gain=(
                architecture.modulation_responsiveness_max_log_gain
            ),
            modulation_responsiveness_lambda=architecture.modulation_responsiveness_lambda,
            modulation_meta_responsiveness="responsiveness" in architecture.effective_neuromod_arms,
        )
        token_adapter = getattr(self.backbone.backbone, "in_adapter", None)
        if (
            not isinstance(token_adapter, nn.Linear)
            or token_adapter.in_features != vocab_size
            or token_adapter.out_features != hidden_size
        ):
            raise ValueError(
                "tied language embeddings require a vocab-to-hidden linear input adapter"
            )
        nn.init.normal_(token_adapter.weight, std=0.02)
        self.objective_heads = LanguageObjectiveHeads(hidden_size, action_vocab_size or vocab_size)
        rng_state = torch.random.get_rng_state()
        self.workspace_kv_answer_head = (
            WorkspaceKVAnswerHead(hidden_size) if workspace_kv_direct_answer_head else None
        )
        torch.random.set_rng_state(rng_state)

    def encode(self, token_ids: torch.Tensor, *, reset_state: bool = True):
        if token_ids.ndim != 2:
            raise ValueError("token ids must have shape (batch, time)")
        requested_chunks = int(self.carry_chunks)
        if requested_chunks < 1:
            raise ValueError("carry_chunks must be positive")
        # Objective streams can contain sequences shorter than the configured
        # text window. Treat carry_chunks as a maximum and use as many chunks
        # as fit while keeping each recurrent segment at least 64 tokens long.
        chunks = min(requested_chunks, token_ids.size(1) // 64)
        if chunks < 2:
            chunks = 1
        if chunks > 1:
            if (
                getattr(self.backbone, "parallel_workspace", None) is None
                and getattr(getattr(self.backbone, "backbone", None), "workspace_broadcast", None)
                is None
            ):
                raise ValueError("carry_chunks > 1 requires an active workspace state to carry")
            hiddens = []
            workspace_aux_losses = []
            workspace_diagnostics = []
            workspace_retrieval_readouts = []
            workspace_retrieval_hiddens = []
            workspace_token_diagnostics = []
            moe_workspace_diagnostics = []
            carry = None
            memory_carry = None
            state = None
            workspace = getattr(self.backbone, "parallel_workspace", None)
            requested_query_positions = (
                getattr(workspace, "token_diagnostic_query_positions", None)
                if workspace is not None
                else None
            )
            piece_start = 0
            for piece in token_ids.chunk(chunks, dim=1):
                if workspace is not None and requested_query_positions is not None:
                    workspace.token_diagnostic_query_positions = [
                        int(position) - piece_start for position in requested_query_positions
                    ]
                valid = piece.ne(self.pad_token_id)
                time_major, state = self.backbone(
                    piece,
                    (carry, memory_carry, None),
                    reset_experience=reset_state if carry is None else False,
                    sequence_valid_mask=valid,
                    prediction_valid_mask=valid,
                )
                carry = state[0]
                memory_carry = state[1]
                if carry is None:
                    raise RuntimeError("workspace state was not returned for chunk carry")
                hiddens.append(time_major.transpose(0, 1))
                workspace = getattr(self.backbone, "parallel_workspace", None)
                if workspace is not None:
                    if workspace.last_retrieval_readout is not None:
                        workspace_retrieval_readouts.append(workspace.last_retrieval_readout)
                    if workspace.last_retrieval_hidden is not None:
                        workspace_retrieval_hiddens.append(workspace.last_retrieval_hidden)
                    token_diagnostics = getattr(workspace, "last_token_diagnostics", None)
                    if token_diagnostics:
                        workspace_token_diagnostics.append(dict(token_diagnostics))
                    aux_loss = workspace.pop_aux_loss()
                    if aux_loss is not None:
                        workspace_aux_losses.append(aux_loss)
                    diagnostics = getattr(workspace, "last_diag", None)
                    if diagnostics:
                        workspace_diagnostics.append(dict(diagnostics))
                parallel_backbone = getattr(self.backbone, "backbone", None)
                moe_diagnostics = getattr(
                    parallel_backbone, "last_workspace_broadcast_diagnostics", None
                )
                if moe_diagnostics:
                    moe_workspace_diagnostics.append(dict(moe_diagnostics))
                piece_start += piece.shape[1]
            self._chunk_workspace_aux_loss = (
                sum(workspace_aux_losses[1:], workspace_aux_losses[0]) / len(workspace_aux_losses)
                if workspace_aux_losses
                else None
            )
            if workspace is not None:
                workspace.last_retrieval_readout = (
                    torch.cat(workspace_retrieval_readouts, dim=1)
                    if len(workspace_retrieval_readouts) == chunks
                    else None
                )
                workspace.last_retrieval_hidden = (
                    torch.cat(workspace_retrieval_hiddens, dim=1)
                    if len(workspace_retrieval_hiddens) == chunks
                    else None
                )
                workspace.last_token_diagnostics = (
                    {
                        **{
                            key: torch.cat(
                                [item[key] for item in workspace_token_diagnostics], dim=1
                            )
                            for key in set.intersection(
                                *(set(item) for item in workspace_token_diagnostics)
                            )
                            if key not in {"query_slot_states", "query_slot_mask"}
                        },
                        **(
                            {
                                "query_slot_states": sum(
                                    (
                                        item["query_slot_states"]
                                        for item in workspace_token_diagnostics
                                        if "query_slot_states" in item
                                    ),
                                    torch.zeros_like(
                                        next(
                                            item["query_slot_states"]
                                            for item in workspace_token_diagnostics
                                            if "query_slot_states" in item
                                        )
                                    ),
                                ),
                                "query_slot_mask": torch.stack(
                                    [
                                        item["query_slot_mask"]
                                        for item in workspace_token_diagnostics
                                        if "query_slot_mask" in item
                                    ]
                                ).any(0),
                            }
                            if any(
                                "query_slot_states" in item for item in workspace_token_diagnostics
                            )
                            else {}
                        ),
                    }
                    if len(workspace_token_diagnostics) == chunks
                    else None
                )
                if requested_query_positions is not None:
                    workspace.token_diagnostic_query_positions = requested_query_positions
            if workspace is not None and workspace_diagnostics:
                keys = set.intersection(*(set(item) for item in workspace_diagnostics))
                workspace.last_diag = {
                    key: torch.stack([item[key] for item in workspace_diagnostics]).mean()
                    for key in keys
                }
            if parallel_backbone is not None and moe_workspace_diagnostics:
                keys = set.intersection(*(set(item) for item in moe_workspace_diagnostics))
                parallel_backbone.last_workspace_broadcast_diagnostics = {
                    key: torch.stack([item[key] for item in moe_workspace_diagnostics]).mean()
                    for key in keys
                }
            return torch.cat(hiddens, dim=1), state
        self._chunk_workspace_aux_loss = None
        valid = token_ids.ne(self.pad_token_id)
        time_major, state = self.backbone(
            token_ids,
            (None, None, None),
            reset_experience=reset_state,
            sequence_valid_mask=valid,
            prediction_valid_mask=valid,
        )
        return time_major.transpose(0, 1), state

    def forward(self, token_ids: torch.Tensor, *, reset_state: bool = True) -> LanguageModelOutput:
        hidden, state = self.encode(token_ids, reset_state=reset_state)
        logits = torch.nn.functional.linear(hidden, self.output_weight())
        return LanguageModelOutput(logits, hidden, state)

    def output_weight(self) -> torch.Tensor:
        """Return the transposed input embedding matrix for tied vocabulary logits."""
        return self.backbone.backbone.in_adapter.weight.t()

    def pop_modulation_aux_loss(self):
        head = getattr(self.backbone, "modulation_head", None)
        modulation_loss = head.pop_aux_loss() if head is not None else None
        workspace = getattr(self.backbone, "parallel_workspace", None)
        workspace_loss = workspace.pop_aux_loss() if workspace is not None else None
        chunk_workspace_loss = getattr(self, "_chunk_workspace_aux_loss", None)
        self._chunk_workspace_aux_loss = None
        if chunk_workspace_loss is not None:
            workspace_loss = (
                chunk_workspace_loss
                if workspace_loss is None
                else (chunk_workspace_loss + workspace_loss) / 2
            )
        if workspace is not None:
            workspace.last_retrieval_readout = None
            workspace.last_retrieval_hidden = None
        # The split-graph keeps forward auxiliaries for diagnostics. They may
        # contain autograd tensors; the language adapter has consumed them by
        # this point, so release those references before the next optimizer step.
        if hasattr(self.backbone, "_ws_aux"):
            self.backbone._ws_aux = {}
        moe_losses = []
        parallel_backbone = getattr(self.backbone, "backbone", None)
        for block in getattr(parallel_backbone, "moe_blocks", ()) or ():
            pop_loss = getattr(block, "pop_aux_loss", None)
            if callable(pop_loss):
                loss = pop_loss()
                if loss is not None:
                    moe_losses.append(loss)
        losses = [
            loss for loss in (modulation_loss, workspace_loss, *moe_losses) if loss is not None
        ]
        return sum(losses[1:], losses[0]) if losses else None


def pool_sequence(hidden: torch.Tensor, attention_mask: torch.Tensor | None = None):
    """Masked mean pool token features into a state representation."""
    if attention_mask is None:
        return hidden.mean(dim=1)
    mask = attention_mask.to(hidden.dtype).unsqueeze(-1)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
