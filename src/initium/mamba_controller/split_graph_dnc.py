"""
file: split_graph_dnc.py

Alternate Phase 3, Step 2, Option 5 -- "A genuine, higher-payoff Idea
candidate: split the compute graph, don't try to parallelize the addressing
itself" (see Experiment-Roadmap.md, Idea 5 and its failure-mode table).

DISABLED BY DEFAULT AT EVERY LEVEL (module has no global toggle of its own
-- it's simply not constructed unless the training script's
SPLIT_GRAPH_ENABLED / --split-graph is explicitly set). The roadmap
explicitly flags this mechanism as having NO corpus-established failure
mode yet ("Honesty check first... there is no corpus-established failure
mode for this option yet") and requiring its own isolated ablation before
being trusted -- treat every run of this module as an open experiment, not
a validated component.

--- Design (mirrors the roadmap's own description of Idea 5) -------------
Two halves, matching "(a) the Mamba backbone's own token-level state
updates, which have no dependency on M_{t-1} and can run through the
standard parallel scan" and "(b) a genuinely sequential, but much smaller
and cheaper, memory read/write/addressing step layered on top, consuming
the backbone's parallel output as an input stream":

  (a) self.backbone (MambaBackboneParallel, see mamba_backbone_parallel.py)
      processes the RAW input sequence X -- never concatenated with a read
      vector -- in ONE call, using mamba_ssm's own whole-sequence
      forward(). This is what makes it parallel: it has no dependency on
      any memory state, by construction, so there is nothing forcing a
      Python loop.

  (b) A per-timestep loop that: (i) combines this timestep's backbone
      output h_t with the PREVIOUS timestep's read vector read_{t-1} via a
      small Linear ("combiner") to produce the interface vector xi_t fed
      into Memory, then (ii) calls the existing dnc.memory.Memory exactly
      the same way every other controller in this project already does.
      This is the "read now, decide next hop immediately" loop the
      roadmap's own diagnosis of DEER's and chunking's failures both
      center on -- it is preserved exactly, per-step, sequential, never
      frozen for a window. The ONLY thing removed from the sequential
      critical path is the backbone's own internal computation; Memory
      itself was already the sequential part in every prior architecture
      this project has built, so this doesn't add a new bottleneck, it
      just stops making the (much more expensive) backbone share it.

The split graph can compose with the existing external MoE blocks. The
optional shared workspace is a separate Phase 0 feature and requires those
MoE specialists; it operates on the final parallel-backbone MoE bank while
leaving earlier MoE blocks unchanged.

--- Built-in ablation for the roadmap's own required verification --------
"Verify [the design] preserves the exact 'read now, decide next hop
immediately' dependency, not just an approximation of it... treat as an
open risk requiring its own isolated ablation before adoption." The
combiner can be disabled entirely (combine_reads=False), which makes
xi_t = h_t for every t -- i.e. addressing becomes a pure function of the
backbone output and NEVER sees any read vector at all. Comparing
combine_reads=True vs. False on the SAME architecture is the cheapest
possible direct test of whether that dependency actually matters here,
rather than assuming it does because the roadmap says so.

--- Functional-usage check (LB-9 / Concept 6) is inherited, not special-
cased here. This module implements the SAME `pass_through_memory` kwarg
contract every other controller in this project's forward() already
honors, so the training script's existing standing verification step
(evaluate_traversal(..., ablate_memory=True), wired into
Alter_PHASE3_mamba.py's run() at every EVAL_EVERY cadence, logged to
run_{run_id}_memory_dependency.csv) applies to this controller with ZERO
additional code -- see the "elif pass_through_memory is False" branch in
forward() below.

--- API-compatibility notes (why this is written the way it is) ----------
This does NOT subclass dnc.DNC or MambaDNC -- the whole point of Option 5
is that the forward pass's control flow is fundamentally different (one
parallel backbone call, THEN a sequential loop, instead of one interleaved
step per timestep), so there's no meaningful DNC.forward() to defer to.
Instead this file reproduces, by hand, every piece of the surrounding
project's expected surface area that other files depend on:
  - self.memories: a plain python list (NOT nn.ModuleList) holding one
    dnc.memory.Memory, matching MambaDNC's exact convention, because
    dynamic_memory_resize.resize_memory() does `model.memories[layer] =
    new_memory` and link_matrix_ablation.patch_link_matrix() iterates
    `model.memories` -- both assume this exact shape regardless of
    controller class.
  - setattr(self, "rnn_layer_memory_shared", self.memories[0]): the ONLY
    reason the Memory instance is also a genuine, autograd-registered
    submodule (needed for install_stochastic_write_heads()'s
    named_modules() walk in stochastic_write_head_v2.py, and for
    resize_memory()'s "find the attribute name pointing at old_memory"
    swap in dynamic_memory_resize.py). Same convention MambaDNC uses.
  - forward(input, hx=(chx, mhx, last_read), reset_experience,
    pass_through_memory) -> (output, (chx, mhx, last_read)), with output
    shaped (T, B, input_size) -- matching the (T, B, C) convention the
    rest of this project's training/eval code already expects from
    rnn(...)'s output (see the .transpose(0,1) calls immediately after
    every rnn(...) call in Alter_PHASE3_mamba.py), and mhx wrapped as a
    single-entry list (`mhx = [mem_state]`) so Dynamic-N's existing
    `mem_hidden[0] if isinstance(mem_hidden, list) else mem_hidden` read
    of hidden[1]["usage_vector"] keeps working unmodified.

ASSUMPTION FLAGGED FOR VERIFICATION: this file calls
`self.memories[0](xi_t, mem_state)` expecting it to return
`(read_vectors, updated_mem_state)`, inferred from this project's existing
usage of dnc.memory.Memory (`.reset()`, `write_vector_transform` swapped
inside install_stochastic_write_heads()) rather than from having the
literal pytorch-dnc source in hand. Run one batch through this module and
confirm read_vectors.shape == (B, read_heads*cell_size) before trusting a
full run -- if the installed library's Memory.forward returns the pair in
the opposite order, this is the one line to fix.
"""

from __future__ import annotations

import math
import weakref
from typing import Any

import torch
import torch.nn as nn

from initium.data.common.causal_prediction import (
    CausalInputPredictionHead,
    causal_input_prediction_error,
)
from initium.data.surprise_recall.next_token_prediction import (
    prediction_error_signal,
)
from initium.LNN_controller.cfc_backbone_parallel import (
    build_parallel_backbone,
    collect_backbone_moe_layers,
)
from initium.LNN_controller.cfc_controller import CfCControllerWrapper
from initium.LNN_controller.hybrid_controller import (  # v15: hybrid combiner
    build_hybrid_controller,
    is_hybrid_rnn_type,
)
from initium.mamba_controller.mamba2_controller import Mamba2ControllerWrapper
from initium.mamba_controller.mamba3_controller import Mamba3ControllerWrapper
from initium.mamba_controller.mamba_controller import MambaControllerWrapper
from initium.memory_manipulation.dnc_mechanisms import build_memory
from initium.memory_manipulation.sequence_memories import CausalKVMemory, GatedDeltaMemory
from initium.workspace.adaptive import AdaptiveWorkspaceSkills
from initium.workspace.adaptive_v2 import AdaptiveWorkspaceSkillsV2
from initium.workspace.allocator import KeyAllocator
from initium.workspace.broadcast import WorkspaceBroadcast
from initium.workspace.kv_bridge import WorkspaceKVBridge, WorkspaceKVState
from initium.workspace.parallel_workspace import ParallelWorkspace


def _detach_state_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach()
    if isinstance(value, dict):
        return {key: _detach_state_tree(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_detach_state_tree(child) for child in value]
    if isinstance(value, tuple):
        children = tuple(_detach_state_tree(child) for child in value)
        return type(value)(*children) if hasattr(value, "_fields") else children
    return value


class _ModelCapacityMetadata:
    """Legacy trainer/checkpoint capacity metadata without DNC state."""

    def __init__(self, nr_cells: int):
        self.nr_cells = int(nr_cells)

    def begin_stage_diagnostics(self) -> None:
        pass

    def finish_stage_diagnostics(self) -> dict[str, float]:
        return {}


class SplitGraphDNC(nn.Module):
    """Alternate Phase 3, Step 2, Option 5 controller+memory assembly.
    See module docstring for the full design rationale and the explicit
    "not validated yet" framing.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        nr_cells: int = 256,
        cell_size: int = 64,
        read_heads: int = 4,
        num_backbone_blocks: int = 2,
        mamba_variant: str = "mamba1",
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 2,
        cfc_kwargs: dict
        | None = None,  # v14: CfC hyperparameters for variants containing "cfc" (None -> defaults)
        mamba_headdim: int = 64,  # mamba2-only
        combine_reads: bool = True,  # built-in ablation switch, see module docstring
        # v11: combiner mechanism for the sequential addressing step. This is
        # ORTHOGONAL to the backbone (mamba_variant above, still parallel,
        # unchanged) -- it only changes how xi_t is produced from (h_t,
        # read_{t-1}) inside the per-timestep loop.
        #   "linear" (default): the original plain nn.Linear combiner --
        #       stateless, one matmul per timestep. This is the config that
        #       produced the "marvelous efficiency" mamba1-backbone result;
        #       leaving this as default means every existing call site is
        #       byte-for-byte unaffected.
        #   "controller": xi_t is instead produced by a real interleaved
        #       controller cell (MambaControllerWrapper for
        #       combiner_variant="mamba1", Mamba2ControllerWrapper for
        #       "mamba2") carrying its own (conv_state, ssm_state) across
        #       the whole episode -- i.e. the sequential step gets genuine
        #       recurrent SSM capacity instead of a stateless projection,
        #       while the backbone stays exactly as parallel as before.
        combiner_mode: str = "linear",
        combiner_variant: str = "mamba1",  # "mamba1" | "mamba2", only used when combiner_mode="controller"
        combiner_num_blocks: int = 1,  # kept small on purpose -- see module docstring's
        # "much smaller and cheaper" framing of this step
        combiner_d_state: int | None = None,  # None -> variant's own paper default (16 / 64)
        combiner_d_conv: int = 4,
        combiner_expand: int = 2,
        combiner_headdim: int = 64,  # mamba2 combiner_variant only
        combiner_ngroups: int = 1,  # mamba2 combiner_variant only
        independent_linears: bool = True,
        dnc_enabled: bool = True,
        memory_type: str = "dnc",
        memory_heads: int = 4,
        memory_dk: int = 64,
        memory_dv: int = 64,
        memory_read_lag: int = 1,
        memory_inter_layer_read: bool = False,
        memory_inter_layer_read_every_block: bool = False,
        memory_inter_layer_read_scale: float = 1.0,
        memory_topk: int | None = None,
        memory_position: str = "none",
        memory_chunked_recompute: bool = False,
        memory_attention_chunk_size: int = 128,
        delta_gate: bool = True,
        delta_chunk: int = 64,
        delta_use_fla: bool = False,
        device: torch.device | None = None,
        moe_enabled: bool = False,
        moe_placement: str = "all",
        moe_backbone_block_isolation: int | None = None,
        moe_num_experts: int = 8,
        moe_expert_dim: int | None = None,
        moe_top_k: int = 1,
        moe_capacity_factor: float = 1.5,
        moe_load_balance_alpha: float = 0.01,
        moe_backbone_residual_scale: float = 1.0,
        # When combiner_variant == "cfc" (standalone, not part of a hybrid
        # combiner chain) and moe_enabled, route the combiner's two natural
        # inputs -- backbone output h_t and the previous read vector --
        # through per-source specialized experts (see
        # cfc_controller.CfCControllerWrapper's moe_source_dims) instead of
        # a single pre-concatenated MoE pass. True is the recommended
        # default per this project's own CfC-property requirement; set
        # False to fall back to plain per-block MoE on the pre-concatenated
        # input, for direct A/B comparison.
        moe_cfc_multi_source: bool = True,
        dnc_read_variant: str = "cosine",
        dnc_read_residual_scale: float = 1.0,
        dnc_read_residual_max_ratio: float = 0.5,
        dnc_write_variant: str = "learned",
        dnc_write_observation_variance: float = 1.0,
        dnc_link_sharpness: float = 1.0,
        dnc_allocation_topk: int | None = None,
        dnc_implementation: str = "base",
        workspace_enabled: bool = False,
        workspace_num_slots: int = 5,
        workspace_adaptive_enabled: bool = False,
        workspace_adaptive_v2_enabled: bool = False,
        workspace_adaptive_v2_num_skills: int = 8,
        workspace_adaptive_v2_mi_weight: float = 0.01,
        workspace_adaptive_v3_enabled: bool = False,
        workspace_adaptive_v3_rank: int = 32,
        workspace_adaptive_v3_usage_floor_weight: float = 0.0,
        workspace_adaptive_v3_readback_consistency_weight: float = 0.0,
        workspace_adaptive_v3_attention_temperature: float = 12.0,
        workspace_adaptive_v3_temperature_enabled: bool = False,
        workspace_adaptive_v3_straight_through_binding: bool = False,
        workspace_adaptive_v3_entity_destinations: bool = False,
        workspace_adaptive_v3_split_context_norm: bool = False,
        workspace_adaptive_v3_use_backbone_context: bool = False,
        workspace_adaptive_v3_teacher_forced_operator_outputs: bool = False,
        workspace_adaptive_v3_class_balanced_operator_loss: bool = False,
        workspace_adaptive_v3_compile_operators: bool = False,
        workspace_adaptive_v4_enabled: bool = False,
        workspace_compile_recurrence: bool = False,
        workspace_sparse_recurrence: bool = False,
        workspace_parallel_scan: bool = False,
        workspace_entity_keyed_writes: bool = False,
        workspace_semantic_entity_addressing: bool = False,
        workspace_permutation_transactional: bool = False,
        workspace_nth_farthest_exact_readout: bool = False,
        workspace_retrieval_exact_readout: bool = False,
        workspace_key_value_readout: bool = False,
        workspace_operation_executor: bool = False,
        workspace_operation_diagnostics: bool = False,
        workspace_exact_value_comparison: bool = False,
        workspace_exact_selection: bool = False,
        workspace_attentional_item_memory: bool = False,
        workspace_attentional_cue_readout: bool = False,
        workspace_rule_feedback_update: bool = False,
        workspace_no_report_confidence_readout: bool = False,
        workspace_masked_prime_trace: bool = False,
        workspace_key_match_threshold: float = 0.5,
        workspace_no_selection: bool = False,
        workspace_reset_each_step: bool = False,
        workspace_train_mode: str = "coadapted",
        workspace_gate_variant: str = "continuous",
        workspace_bistable_selection_scale: float = 1.0,
        workspace_bistable_noise_scale: float = 0.75,
        workspace_bistable_gradient_mode: str = "truncated",
        workspace_bptt_horizon: int = 0,
        workspace_reconsideration_enabled: bool = False,
        workspace_reconsideration_surprise_threshold: float = 0.5,
        workspace_reconsideration_trigger_mode: str = "innovation",
        workspace_write_to_kv: bool = False,
        workspace_kv_read_scale: float = 0.1,
        workspace_token_id_input: bool = False,
        workspace_slot_readout: bool = False,
        workspace_semantic_entity_count: int = 64,
        workspace_allocator: bool = False,
        workspace_parallel_dense: bool = False,
        workspace_block_index: int = 1,
        workspace_key_dim: int = 64,
        workspace_scan_chunk: int = 32,
        workspace_write_topk: int = 0,
        workspace_moe_broadcast_blocks: tuple[int, ...] = (),
        workspace_moe_update_mode: str = "recurrent",
        workspace_moe_compile_recurrence: bool = False,
        workspace_moe_training_diagnostics: bool = False,
        workspace_readback_prediction_lambda: float = 0.0,
        workspace_read_before_write: bool = False,
        workspace_retrieval_lambda: float = 0.0,
        workspace_retrieval_mode: str = "lag",
        workspace_retrieval_min_lag: int = 8,
        workspace_retrieval_max_lag: int = 128,
        workspace_retrieval_queries: int = 8,
        workspace_retrieval_negatives: int = 31,
        workspace_retrieval_temperature: float = 0.1,
        workspace_parallel_moe_feed: bool = False,
        workspace_ignition: bool = False,
        workspace_ignition_rate: float = 0.1,
        workspace_ignition_lambda: float = 0.1,
        workspace_recurrent_feedback: bool = False,
        workspace_feedback_broadcast_blocks: tuple = (),
        workspace_ignition_feedback_only: bool = False,
        workspace_reader_conditioned_ignition: bool = False,
        workspace_competition: bool = False,
        workspace_competition_blocks: tuple = (),
        workspace_competition_top_k: int = 0,
        workspace_intermediate_write_stages: tuple = (),
        workspace_broadcast_blocks: tuple = (),
        modulation_route_code: bool = False,
        modulation_enabled: bool = False,
        modulation_targets: tuple = ("dt",),
        modulation_blocks: tuple = (3,),
        modulation_interlayer_refresh: bool = False,
        modulation_source: str = "workspace",
        modulation_rank: int = 32,
        modulation_alphas: dict | None = None,
        modulation_lambda: float = 0.0,
        modulation_temporal_lambda: float = 0.0,
        modulation_meta_responsiveness: bool = False,
        modulation_responsiveness_max_log_gain: float = 0.5,
        modulation_responsiveness_lambda: float = 0.0,
        activation_checkpointing: bool = False,
        sgr_write_salience_enabled: bool = False,
        sgr_workspace_salience_enabled: bool = False,
    ):
        super().__init__()
        if dnc_enabled and not independent_linears:
            raise ValueError(
                "SplitGraphDNC requires independent_linears=True, same "
                "requirement as install_stochastic_write_heads() (Phase 1) "
                "-- it needs Memory to expose a standalone "
                "write_vector_transform Linear to swap out."
            )

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = hidden_size
        self.output: nn.Linear | None = None
        self.nr_cells = nr_cells
        self.cell_size = cell_size
        self.read_heads = read_heads
        self.w = cell_size
        self.r = read_heads
        self.read_vectors_size = read_heads * cell_size
        if memory_type not in {"none", "dnc", "kv", "delta"}:
            raise ValueError("memory_type must be one of none, dnc, kv, delta")
        if memory_read_lag not in (0, 1):
            raise ValueError("memory_read_lag must be 0 or 1")
        inter_layer_memory_enabled = memory_inter_layer_read or memory_inter_layer_read_every_block
        if inter_layer_memory_enabled and memory_type not in {"kv", "delta"}:
            raise ValueError("inter-layer memory reads require KV or delta sequence memory")
        if inter_layer_memory_enabled and (mamba_variant != "mamba1" or num_backbone_blocks < 2):
            raise ValueError(
                "inter-layer memory reads require at least two Mamba-1 backbone blocks"
            )
        if memory_type == "kv" and memory_topk is not None and memory_topk <= 0:
            raise ValueError("memory_topk must be positive")
        if memory_position not in {"none", "rope"}:
            raise ValueError("memory_position must be 'none' or 'rope'")
        if memory_position != "none" and memory_type != "kv":
            raise ValueError("memory_position is only supported by KV memory")
        self.memory_type = memory_type
        self.memory_read_lag = int(memory_read_lag)
        self.memory_chunked_recompute = bool(memory_chunked_recompute)
        self.memory_attention_chunk_size = int(memory_attention_chunk_size)
        if self.memory_attention_chunk_size < 1:
            raise ValueError("memory_attention_chunk_size must be positive")
        if self.memory_chunked_recompute and memory_type != "kv":
            raise ValueError("chunked KV attention requires memory_type='kv'")
        self.memory_inter_layer_read = bool(inter_layer_memory_enabled)
        self.memory_inter_layer_read_every_block = bool(memory_inter_layer_read_every_block)
        if not math.isfinite(memory_inter_layer_read_scale) or memory_inter_layer_read_scale < 0:
            raise ValueError("memory_inter_layer_read_scale must be finite and >= 0")
        self.memory_inter_layer_read_scale = float(memory_inter_layer_read_scale)
        self.workspace_write_to_kv = bool(workspace_write_to_kv)
        if not math.isfinite(workspace_kv_read_scale) or workspace_kv_read_scale < 0:
            raise ValueError("workspace_kv_read_scale must be finite and >= 0")
        self.workspace_kv_read_scale = float(workspace_kv_read_scale)
        if self.workspace_write_to_kv and not (
            (workspace_enabled or workspace_parallel_dense)
            and workspace_num_slots > 0
            and memory_type == "kv"
            and inter_layer_memory_enabled
            and memory_inter_layer_read_every_block
        ):
            raise ValueError(
                "workspace-to-KV writes require workspace, KV memory, and "
                "--memory-inter-layer-read-every-block"
            )
        self.sequence_memory: CausalKVMemory | GatedDeltaMemory | None = None
        if memory_type in {"kv", "delta"}:
            rng_state = torch.random.get_rng_state()
            try:
                if memory_type == "kv":
                    self.sequence_memory = CausalKVMemory(
                        hidden_size,
                        memory_heads,
                        memory_dk,
                        memory_dv,
                        topk=memory_topk,
                        position_mode=memory_position,
                        chunked_recompute=self.memory_chunked_recompute,
                        attention_chunk_size=self.memory_attention_chunk_size,
                    )
                else:
                    self.sequence_memory = GatedDeltaMemory(
                        hidden_size,
                        memory_heads,
                        memory_dk,
                        memory_dv,
                        chunk_size=delta_chunk,
                        gate=delta_gate,
                        use_fla=delta_use_fla,
                    )
            finally:
                torch.random.set_rng_state(rng_state)
        self.workspace_kv_memory = None
        self.workspace_kv_diagnostics: dict[str, torch.Tensor] = {}
        self.dnc_enabled = bool(dnc_enabled and memory_type in {"dnc", "none"})
        if memory_type == "none":
            self.dnc_enabled = False
        self.sequence_memory_enabled = self.sequence_memory is not None
        if self.sequence_memory is not None:
            # Trainer/checkpoint metadata historically reports this field for
            # every configured memory, although sequence memories do not use
            # a cell capacity.
            self.sequence_memory.nr_cells = int(nr_cells)
        self.nn_output_size = (
            hidden_size + self.read_vectors_size if self.dnc_enabled else hidden_size
        )
        self.device = device
        self.mamba_variant = mamba_variant
        self.combine_reads = combine_reads
        self.dnc_read_variant = dnc_read_variant
        self.dnc_read_residual_scale = dnc_read_residual_scale
        self.dnc_read_residual_max_ratio = dnc_read_residual_max_ratio
        self.dnc_write_variant = dnc_write_variant
        self.dnc_write_observation_variance = dnc_write_observation_variance
        self.dnc_link_sharpness = dnc_link_sharpness
        self.dnc_allocation_topk = dnc_allocation_topk
        if dnc_implementation not in ("base", "optimized"):
            raise ValueError("dnc_implementation must be 'base' or 'optimized'")
        self.dnc_implementation = dnc_implementation
        self.moe_backbone_residual_scale = moe_backbone_residual_scale
        if moe_placement not in ("all", "backbone", "combiner"):
            raise ValueError("moe_placement must be 'all', 'backbone', or 'combiner'")
        if not self.dnc_enabled and moe_placement == "combiner":
            raise ValueError("MoE placement 'combiner' requires the DNC sequential combiner")
        workspace_moe_broadcast_blocks = tuple(int(i) for i in workspace_moe_broadcast_blocks)
        if any(i < 0 or i >= num_backbone_blocks for i in workspace_moe_broadcast_blocks):
            raise ValueError("workspace MoE broadcast block index is outside the backbone")
        backbone_moe_enabled = (moe_enabled and moe_placement in ("all", "backbone")) or bool(
            workspace_moe_broadcast_blocks
        )
        combiner_moe_enabled = (
            self.dnc_enabled and moe_enabled and moe_placement in ("all", "combiner")
        )
        if moe_backbone_block_isolation is not None and not backbone_moe_enabled:
            raise ValueError(
                "moe_backbone_block_isolation requires active backbone MoE "
                "(moe_enabled=True and moe_placement='backbone')"
            )
        if workspace_enabled and not backbone_moe_enabled:
            raise ValueError(
                "--workspace requires backbone MoE because it broadcasts to backbone specialists"
            )
        if workspace_train_mode not in ("coadapted", "frozen"):
            raise ValueError("workspace_train_mode must be 'coadapted' or 'frozen'")
        if workspace_enabled and workspace_train_mode == "frozen" and workspace_num_slots == 0:
            raise ValueError("frozen workspace training requires workspace_num_slots > 0")
        if workspace_semantic_entity_addressing and not (
            workspace_enabled and workspace_entity_keyed_writes
        ):
            raise ValueError("semantic entity addressing requires an active entity-keyed workspace")
        if workspace_permutation_transactional and not (
            workspace_enabled and workspace_semantic_entity_addressing
        ):
            raise ValueError(
                "transactional permutation commits require semantic entity-addressed workspace"
            )
        self.workspace_enabled = workspace_enabled
        self.workspace_token_id_input = bool(workspace_token_id_input)
        self.workspace_slot_readout_enabled = bool(workspace_slot_readout)
        if self.workspace_token_id_input and not (mamba_variant == "mamba1" and input_size >= 320):
            raise ValueError(
                "token-ID input is currently supported only for the 320-token "
                "workspace-capability vocabulary with Mamba-1"
            )
        self.workspace_num_slots = workspace_num_slots
        self.workspace_entity_keyed_writes = bool(workspace_entity_keyed_writes)
        self.workspace_semantic_entity_addressing = bool(workspace_semantic_entity_addressing)
        self.workspace_permutation_transactional = bool(workspace_permutation_transactional)
        self.workspace_nth_farthest_exact_readout = bool(workspace_nth_farthest_exact_readout)
        self.workspace_retrieval_exact_readout = bool(workspace_retrieval_exact_readout)
        self.workspace_key_value_readout_enabled = bool(workspace_key_value_readout)
        self.workspace_operation_executor_enabled = bool(workspace_operation_executor)
        self.workspace_adaptive_v3_enabled = bool(workspace_adaptive_v3_enabled)
        self.workspace_adaptive_v3_logit_diagnostics_enabled: bool = False
        self.workspace_adaptive_v3_eval_episodes_per_track: int = 0
        self.workspace_adaptive_v3_feature_off_tracks: tuple[str, ...] = ()
        self.workspace_adaptive_v3_holdout_tracks: tuple[str, ...] = ()
        self.workspace_operation_diagnostics_enabled = bool(workspace_operation_diagnostics)
        self.workspace_exact_value_comparison_enabled = bool(workspace_exact_value_comparison)
        self.workspace_exact_selection_enabled = bool(workspace_exact_selection)
        self.workspace_attentional_item_memory_enabled = bool(
            workspace_attentional_item_memory or workspace_attentional_cue_readout
        )
        self.workspace_attentional_cue_readout_enabled = bool(workspace_attentional_cue_readout)
        self.workspace_rule_feedback_update_enabled = bool(workspace_rule_feedback_update)
        self.workspace_no_report_confidence_readout_enabled = bool(
            workspace_no_report_confidence_readout
        )
        self.workspace_masked_prime_trace_enabled = bool(workspace_masked_prime_trace)
        if (
            self.workspace_no_report_confidence_readout_enabled
            or self.workspace_masked_prime_trace_enabled
        ) and not (
            workspace_enabled
            and workspace_entity_keyed_writes
            and workspace_semantic_entity_addressing
            and workspace_key_value_readout
        ):
            raise ValueError(
                "GNW-specific workspace readouts require entity-keyed semantic "
                "workspace addressing and key-value readout"
            )
        self.workspace_sparse_recurrence_enabled = bool(workspace_sparse_recurrence)
        if self.workspace_sparse_recurrence_enabled and not (
            self.workspace_entity_keyed_writes and self.workspace_semantic_entity_addressing
        ):
            raise ValueError(
                "workspace sparse recurrence requires entity-keyed semantic addressing"
            )
        self.workspace_parallel_scan_enabled = bool(workspace_parallel_scan)
        if self.workspace_parallel_scan_enabled and not (
            workspace_enabled
            and workspace_entity_keyed_writes
            and workspace_semantic_entity_addressing
            and workspace_key_value_readout
        ):
            raise ValueError(
                "workspace parallel scan requires entity-keyed semantic addressing "
                "and key-value readout"
            )
        if (
            self.workspace_operation_executor_enabled
            and not self.workspace_key_value_readout_enabled
        ):
            raise ValueError("workspace operation executor requires key-value readout")
        if (
            self.workspace_operation_diagnostics_enabled
            and not self.workspace_operation_executor_enabled
        ):
            raise ValueError("workspace operation diagnostics require the operation executor")
        self.workspace_key_match_threshold = float(workspace_key_match_threshold)
        self.workspace_no_selection = workspace_no_selection
        self.workspace_reset_each_step = workspace_reset_each_step
        self.workspace_train_mode = workspace_train_mode
        self.workspace_bistable_noise_scale = float(workspace_bistable_noise_scale)
        self.workspace_bistable_gradient_mode = workspace_bistable_gradient_mode
        self.workspace_bistable_selection_scale = float(workspace_bistable_selection_scale)
        self.workspace_bptt_horizon = int(workspace_bptt_horizon)
        self.workspace_reconsideration_enabled = bool(workspace_reconsideration_enabled)
        self.workspace_reconsideration_surprise_threshold = float(
            workspace_reconsideration_surprise_threshold
        )
        self.workspace_reconsideration_trigger_mode = workspace_reconsideration_trigger_mode
        self.sgr_write_salience_enabled = bool(sgr_write_salience_enabled)
        self.sgr_workspace_salience_enabled = bool(sgr_workspace_salience_enabled)
        self.sgr_error_signal_mode = "excess-surprise"
        self._sgr_prediction_decoder_ref = None
        self.last_sgr_signal_diagnostics: dict[str, torch.Tensor] = {}
        self.workspace_bistable_deterministic = False
        # Runtime-only counterfactual for evaluation. It is deliberately not
        # part of checkpoint config/state so a saved model can be scored with
        # and without workspace readback using identical learned weights.
        self.workspace_eval_bypass = False
        self.workspace_eval_shuffle_readback = False
        self.workspace_eval_permute_readback = False

        # Mamba bookkeeping, for checkpoint self-description -- same
        # rationale/convention as MambaDNC (mamba_controller.py).
        self.mamba_d_state = mamba_d_state
        self.mamba_d_conv = mamba_d_conv
        self.mamba_expand = mamba_expand
        self.mamba_headdim = mamba_headdim

        self.backbone = build_parallel_backbone(
            in_dim=input_size,
            d_model=hidden_size,
            num_blocks=num_backbone_blocks,
            variant=mamba_variant,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
            headdim=mamba_headdim,
            cfc_kwargs=cfc_kwargs,
            moe_enabled=backbone_moe_enabled,
            moe_num_experts=moe_num_experts,
            moe_expert_dim=moe_expert_dim,
            moe_top_k=moe_top_k,
            moe_capacity_factor=moe_capacity_factor,
            moe_load_balance_alpha=moe_load_balance_alpha,
            moe_residual_scale=moe_backbone_residual_scale,
            moe_block_isolation=moe_backbone_block_isolation,
            moe_active_blocks=(workspace_moe_broadcast_blocks or None),
            workspace_broadcast_blocks=workspace_moe_broadcast_blocks,
            workspace_broadcast_update_mode=workspace_moe_update_mode,
            workspace_broadcast_slots=(
                workspace_num_slots if workspace_moe_broadcast_blocks else 0
            ),
            workspace_broadcast_key_dim=workspace_key_dim,
            workspace_broadcast_chunk=workspace_scan_chunk,
            workspace_broadcast_write_topk=workspace_write_topk,
            workspace_broadcast_compile_recurrence=workspace_moe_compile_recurrence,
            workspace_broadcast_training_diagnostics=workspace_moe_training_diagnostics,
            activation_checkpointing=activation_checkpointing,
            device=device,
        )

        if not self.dnc_enabled:
            if combiner_mode != "linear":
                raise ValueError("A controller combiner requires the DNC sequential path")
            combine_reads = False
        if combiner_mode not in ("linear", "controller"):
            raise ValueError(
                f"SplitGraphDNC: unknown combiner_mode {combiner_mode!r}, "
                "expected 'linear' or 'controller'."
            )
        self.combiner_mode = combiner_mode
        self.combiner_variant = combiner_variant
        self.combiner = None
        # These wrappers share the runtime interface but have unrelated
        # concrete classes (and the hybrid wrapper is composed dynamically).
        # Keep the heterogeneous dispatch boundary dynamic; type their
        # component classes independently at construction sites.
        self.combiner_wrapper: Any = None

        if combiner_mode == "linear":
            if combine_reads:
                self.combiner = nn.Linear(
                    hidden_size + self.read_vectors_size, hidden_size, device=device
                )
                # Zero-init: at step 0 of training, xi_t == h_t exactly (the
                # split model starts by ignoring the previous read vector
                # entirely and has to learn to use it). Same "start equal to
                # the simpler/prior baseline" philosophy already used
                # elsewhere in this project (StochasticWriteHead's zero-init
                # logvar head, mu_transform copied from the original Linear --
                # stochastic_write_head_v2.py).
                nn.init.zeros_(self.combiner.weight)
                nn.init.zeros_(self.combiner.bias)
        else:  # combiner_mode == "controller"
            # v11: real interleaved cell as the combiner. combine_reads is
            # implicitly True here -- a controller combiner is read-
            # dependent by construction (its whole input is [h_t, read_{t-1}]
            # every step), so there is no meaningful "ablated" variant of
            # this mode the way the Linear combiner has combine_reads=False.
            # Use combiner_mode="linear", combine_reads=False for that check
            # instead (unchanged, still available).
            if combiner_variant == "mamba2":
                print(
                    "[SplitGraphDNC] WARNING: combiner_mode='controller' with "
                    "combiner_variant='mamba2' constructs a genuine per-timestep "
                    "interleaved Mamba-2 cell for the addressing step. This is "
                    "known to be inefficient (same reason standalone "
                    "--controller mamba2 runs aren't being pursued) and is wired "
                    "here only for completeness/future comparison -- "
                    "combiner_variant='mamba1' is the configuration expected to "
                    "actually be used."
                )
            _d_state = (
                combiner_d_state
                if combiner_d_state is not None
                else (64 if combiner_variant in ("mamba2", "mamba3") else 16)
            )
            combiner_in_dim = hidden_size + self.read_vectors_size
            if combiner_variant == "mamba2":
                self.combiner_wrapper = Mamba2ControllerWrapper(
                    in_dim=combiner_in_dim,
                    d_model=hidden_size,
                    num_blocks=combiner_num_blocks,
                    d_state=_d_state,
                    d_conv=combiner_d_conv,
                    expand=combiner_expand,
                    headdim=combiner_headdim,
                    ngroups=combiner_ngroups,
                    moe_enabled=combiner_moe_enabled,
                    moe_num_experts=moe_num_experts,
                    moe_expert_dim=moe_expert_dim,
                    moe_top_k=moe_top_k,
                    moe_capacity_factor=moe_capacity_factor,
                    moe_load_balance_alpha=moe_load_balance_alpha,
                    device=device,
                )
            elif combiner_variant == "mamba3":
                self.combiner_wrapper = Mamba3ControllerWrapper(
                    in_dim=combiner_in_dim,
                    d_model=hidden_size,
                    num_blocks=combiner_num_blocks,
                    d_state=_d_state,
                    expand=combiner_expand,
                    headdim=combiner_headdim,
                    moe_enabled=combiner_moe_enabled,
                    moe_num_experts=moe_num_experts,
                    moe_expert_dim=moe_expert_dim,
                    moe_top_k=moe_top_k,
                    moe_capacity_factor=moe_capacity_factor,
                    moe_load_balance_alpha=moe_load_balance_alpha,
                    device=device,
                )
            elif is_hybrid_rnn_type(
                combiner_variant
            ):  # v15: e.g. "mamba+cfc" (hybrid_controller kind names: mamba, not mamba1)
                self.combiner_wrapper = build_hybrid_controller(
                    combiner_variant.lower(),
                    in_dim=combiner_in_dim,
                    d_model=hidden_size,
                    blocks_per_kind={
                        k: combiner_num_blocks for k in ("mamba", "mamba2", "mamba3", "cfc")
                    },
                    kwargs_per_kind={
                        "mamba": dict(
                            d_state=16,
                            d_conv=combiner_d_conv,
                            expand=combiner_expand,
                            moe_enabled=combiner_moe_enabled,
                            moe_num_experts=moe_num_experts,
                            moe_expert_dim=moe_expert_dim,
                            moe_top_k=moe_top_k,
                            moe_capacity_factor=moe_capacity_factor,
                            moe_load_balance_alpha=moe_load_balance_alpha,
                        ),
                        "mamba2": dict(
                            d_state=64,
                            d_conv=combiner_d_conv,
                            expand=combiner_expand,
                            headdim=combiner_headdim,
                            ngroups=combiner_ngroups,
                            moe_enabled=combiner_moe_enabled,
                            moe_num_experts=moe_num_experts,
                            moe_expert_dim=moe_expert_dim,
                            moe_top_k=moe_top_k,
                            moe_capacity_factor=moe_capacity_factor,
                            moe_load_balance_alpha=moe_load_balance_alpha,
                        ),
                        "mamba3": dict(
                            d_state=64,
                            expand=combiner_expand,
                            headdim=combiner_headdim,
                            moe_enabled=combiner_moe_enabled,
                            moe_num_experts=moe_num_experts,
                            moe_expert_dim=moe_expert_dim,
                            moe_top_k=moe_top_k,
                            moe_capacity_factor=moe_capacity_factor,
                            moe_load_balance_alpha=moe_load_balance_alpha,
                        ),
                        "cfc": dict(cfc_kwargs or {}),
                    },
                    device=device,
                )
            elif combiner_variant == "cfc":
                self.combiner_wrapper = CfCControllerWrapper(
                    in_dim=combiner_in_dim,
                    d_model=hidden_size,
                    num_blocks=combiner_num_blocks,
                    # SplitGraphDNC applies the outer backbone residual
                    # below (xi_t = h_t + xi_out). The CfC stack must emit
                    # the update, rather than adding its adapter input as a
                    # second residual path and amplifying large fp16 values.
                    residual=False,
                    moe_enabled=combiner_moe_enabled,
                    moe_num_experts=moe_num_experts,
                    moe_expert_dim=moe_expert_dim,
                    moe_top_k=moe_top_k,
                    moe_capacity_factor=moe_capacity_factor,
                    moe_load_balance_alpha=moe_load_balance_alpha,
                    # Preserve CfC's "distinct input sources" property: the
                    # combiner's two natural sources are backbone output
                    # (hidden_size) and the previous read vector
                    # (read_vectors_size), routed by a shared source-aware
                    # Top-K expert bank rather than a single flattened
                    # concat -- see moe_layer.MultiSourceMoEBlock.
                    moe_source_dims=(
                        [hidden_size, self.read_vectors_size]
                        if (combiner_moe_enabled and moe_cfc_multi_source)
                        else None
                    ),
                    device=device,
                )
            elif combiner_variant == "mamba1":
                self.combiner_wrapper = MambaControllerWrapper(
                    in_dim=combiner_in_dim,
                    d_model=hidden_size,
                    num_blocks=combiner_num_blocks,
                    d_state=_d_state,
                    d_conv=combiner_d_conv,
                    expand=combiner_expand,
                    moe_enabled=combiner_moe_enabled,
                    moe_num_experts=moe_num_experts,
                    moe_expert_dim=moe_expert_dim,
                    moe_top_k=moe_top_k,
                    moe_capacity_factor=moe_capacity_factor,
                    moe_load_balance_alpha=moe_load_balance_alpha,
                    device=device,
                )
            else:
                raise ValueError(
                    f"SplitGraphDNC: unknown combiner_variant {combiner_variant!r}, "
                    "expected 'mamba1' or 'mamba2'."
                )

            _ad = (
                self.combiner_wrapper.in_adapter
            )  # read-vector columns start at 0, like the zero-init linear combiner
            if isinstance(_ad, nn.Linear):
                with torch.no_grad():
                    _ad.weight[:, hidden_size:].zero_()

        if self.dnc_enabled:
            self.memories = [
                build_memory(
                    input_size=self.output_size,
                    nr_cells=self.nr_cells,
                    cell_size=self.w,
                    read_heads=self.r,
                    device=self.device,
                    independent_linears=independent_linears,
                    read_variant=dnc_read_variant,
                    write_variant=dnc_write_variant,
                    read_residual_scale=dnc_read_residual_scale,
                    read_residual_max_ratio=dnc_read_residual_max_ratio,
                    observation_variance=dnc_write_observation_variance,
                    link_sharpness=dnc_link_sharpness,
                    allocation_topk=dnc_allocation_topk,
                    dnc_implementation=dnc_implementation,
                    sgr_write_salience_enabled=sgr_write_salience_enabled,
                )
            ]
            # The memory is a registered submodule so optimizers, checkpoint
            # state, and stochastic write-head installation can discover it.
            self.rnn_layer_memory_shared = self.memories[0]
            self.output = nn.Linear(self.nn_output_size, self.input_size, device=device)
            torch.nn.init.kaiming_uniform_(self.output.weight)
        elif self.sequence_memory_enabled:
            self.memories = [self.sequence_memory]
            self.output = None
        else:
            # This non-module metadata preserves generic trainer reporting;
            # it owns no DNC state, parameters, or forward computation.
            self.memories = [_ModelCapacityMetadata(self.nr_cells)]
            self.output = None
        if workspace_num_slots < 0:
            raise ValueError("workspace_num_slots must be >= 0")
        if workspace_adaptive_enabled and workspace_adaptive_v2_enabled:
            raise ValueError("choose either workspace adaptive v1 or v2, not both")
        if workspace_adaptive_enabled and not (workspace_enabled and workspace_num_slots > 0):
            raise ValueError(
                "adaptive workspace skills require an active workspace with at least one slot"
            )
        if workspace_adaptive_v2_enabled and not (workspace_enabled and workspace_num_slots > 0):
            raise ValueError(
                "adaptive workspace v2 requires an active workspace with at least one slot"
            )
        if workspace_compile_recurrence and (not workspace_enabled or workspace_num_slots < 1):
            raise ValueError(
                "compiled workspace recurrence requires workspace_enabled=True "
                "and workspace_num_slots >= 1"
            )
        if workspace_compile_recurrence and (
            workspace_gate_variant != "continuous" or workspace_no_selection
        ):
            raise ValueError(
                "compiled workspace recurrence currently supports the continuous "
                "gate with routed writes, reconsideration, and workspace write salience; "
                "bistable gating and random writes are unsupported"
            )
        # Build the optional module last so enabling it leaves the existing
        # backbone, combiner, DNC, and output-projection initializations and
        # subsequent global RNG stream intact for matched-seed controls.
        workspace_rng_state = (
            torch.random.get_rng_state() if workspace_enabled and workspace_num_slots > 0 else None
        )
        self.workspace = (
            WorkspaceBroadcast(
                hidden_size,
                moe_num_experts,
                workspace_num_slots,
                gate_variant=workspace_gate_variant,
                bistable_selection_scale=workspace_bistable_selection_scale,
                bistable_noise_scale=workspace_bistable_noise_scale,
                bistable_gradient_mode=workspace_bistable_gradient_mode,
                bptt_horizon=workspace_bptt_horizon,
                reconsideration_enabled=workspace_reconsideration_enabled,
                reconsideration_surprise_threshold=(workspace_reconsideration_surprise_threshold),
                reconsideration_trigger_mode=(workspace_reconsideration_trigger_mode),
                prediction_error_salience_enabled=sgr_workspace_salience_enabled,
                compile_recurrence=workspace_compile_recurrence,
                entity_keyed_writes=workspace_entity_keyed_writes,
                semantic_entity_addressing=workspace_semantic_entity_addressing,
                permutation_transactional=workspace_permutation_transactional,
                nth_farthest_exact_readout=workspace_nth_farthest_exact_readout,
                retrieval_exact_readout=workspace_retrieval_exact_readout,
                key_value_readout=workspace_key_value_readout,
                value_vocab_size=input_size,
                operation_executor=workspace_operation_executor,
                operation_diagnostics=workspace_operation_diagnostics,
                adaptive_v3_enabled=workspace_adaptive_v3_enabled,
                adaptive_v3_rank=workspace_adaptive_v3_rank,
                adaptive_v3_usage_floor_weight=workspace_adaptive_v3_usage_floor_weight,
                adaptive_v3_readback_consistency_weight=(
                    workspace_adaptive_v3_readback_consistency_weight
                ),
                adaptive_v3_attention_temperature=workspace_adaptive_v3_attention_temperature,
                adaptive_v3_temperature_enabled=workspace_adaptive_v3_temperature_enabled,
                adaptive_v3_straight_through_binding=workspace_adaptive_v3_straight_through_binding,
                adaptive_v3_entity_destinations=workspace_adaptive_v3_entity_destinations,
                adaptive_v3_split_context_norm=workspace_adaptive_v3_split_context_norm,
                adaptive_v3_use_backbone_context=workspace_adaptive_v3_use_backbone_context,
                adaptive_v3_teacher_forced_operator_outputs=(
                    workspace_adaptive_v3_teacher_forced_operator_outputs
                ),
                adaptive_v3_class_balanced_operator_loss=(
                    workspace_adaptive_v3_class_balanced_operator_loss
                ),
                adaptive_v3_compile_operators=workspace_adaptive_v3_compile_operators,
                adaptive_v4_enabled=workspace_adaptive_v4_enabled,
                sparse_recurrence=workspace_sparse_recurrence,
                parallel_scan=workspace_parallel_scan,
                slot_readout=workspace_slot_readout,
                semantic_entity_count=workspace_semantic_entity_count,
                attentional_cue_readout=workspace_attentional_cue_readout,
                key_match_threshold=workspace_key_match_threshold,
            )
            if workspace_enabled and workspace_num_slots > 0
            else None
        )
        if workspace_rng_state is not None:
            torch.random.set_rng_state(workspace_rng_state)
        self.workspace_adaptive: AdaptiveWorkspaceSkills | AdaptiveWorkspaceSkillsV2 | None = None
        self.workspace_block_index = int(workspace_block_index)
        self.modulation_interlayer_refresh = bool(modulation_interlayer_refresh)
        self.parallel_workspace: ParallelWorkspace | None = None
        self.modulation_head = None
        self.eval_modulation_mode = "checkpoint"  # runtime only: checkpoint | off | shuffle
        self.eval_modulation_bypass_targets: set[str] = set()
        if modulation_enabled and not (workspace_parallel_dense or workspace_moe_broadcast_blocks):
            raise ValueError("modulation requires a parallel or MoE-broadcast workspace")
        if workspace_parallel_dense:
            if workspace_enabled or mamba_variant != "mamba1":
                raise ValueError(
                    "parallel workspace requires mamba1 and excludes the sequential workspace"
                )
            if workspace_parallel_moe_feed and not backbone_moe_enabled:
                raise ValueError("--workspace-parallel-moe-feed requires active backbone MoE")
            if workspace_parallel_moe_feed and moe_backbone_block_isolation not in (
                None,
                workspace_block_index,
            ):
                raise ValueError(
                    "MoE block isolation must equal the workspace block for the MoE feed"
                )
            if modulation_route_code and not workspace_parallel_moe_feed:
                raise ValueError("route-code modulation requires the MoE feed")
            if not 0 <= self.workspace_block_index < num_backbone_blocks or workspace_num_slots < 1:
                raise ValueError("invalid parallel workspace block index or slot count")
            _pw_rng = torch.random.get_rng_state()
            self.parallel_workspace = ParallelWorkspace(
                hidden_size,
                workspace_num_slots,
                workspace_key_dim,
                workspace_scan_chunk,
                write_topk=workspace_write_topk,
                moe_feed=workspace_parallel_moe_feed,
                readback_prediction_lambda=workspace_readback_prediction_lambda,
                read_before_write=workspace_read_before_write,
                retrieval_lambda=workspace_retrieval_lambda,
                retrieval_mode=workspace_retrieval_mode,
                retrieval_min_lag=workspace_retrieval_min_lag,
                retrieval_max_lag=workspace_retrieval_max_lag,
                retrieval_queries=workspace_retrieval_queries,
                retrieval_negatives=workspace_retrieval_negatives,
                retrieval_temperature=workspace_retrieval_temperature,
                ignition=workspace_ignition,
                ignition_rate=workspace_ignition_rate,
                ignition_lambda=workspace_ignition_lambda,
                broadcast_blocks=tuple(workspace_broadcast_blocks),
                recurrent_feedback=workspace_recurrent_feedback,
                feedback_broadcast_blocks=(
                    tuple(workspace_feedback_broadcast_blocks)
                    if workspace_feedback_broadcast_blocks
                    else None
                ),
                ignition_feedback_only=workspace_ignition_feedback_only,
                reader_conditioned_ignition=workspace_reader_conditioned_ignition,
                competition_blocks=(
                    tuple(workspace_competition_blocks) if workspace_competition else ()
                ),
                competition_topk=workspace_competition_top_k,
                intermediate_write_stages=(
                    tuple(tuple(stage) for stage in workspace_intermediate_write_stages)
                ),
            )
            torch.random.set_rng_state(_pw_rng)
            if modulation_enabled:
                from initium.workspace.modulation import ModulationHead

                if not (
                    min(modulation_blocks) > self.workspace_block_index
                    and max(modulation_blocks) < num_backbone_blocks
                ):
                    raise ValueError(
                        "modulation blocks must lie in (workspace_block_index, num_blocks)"
                    )
                _mx = self.backbone.blocks[0].mixer
                _mod_rng = torch.random.get_rng_state()
                self.modulation_head = ModulationHead(
                    hidden_size,
                    _mx.d_inner,
                    _mx.d_state,
                    modulation_blocks,
                    modulation_targets,
                    source=modulation_source,
                    rank=modulation_rank,
                    alphas=modulation_alphas,
                    lam=modulation_lambda,
                    temporal_lam=modulation_temporal_lambda,
                    route_dim=(moe_num_experts if modulation_route_code else 0),
                    meta_responsiveness=modulation_meta_responsiveness,
                    responsiveness_max_log_gain=modulation_responsiveness_max_log_gain,
                    responsiveness_lambda=modulation_responsiveness_lambda,
                )
                torch.random.set_rng_state(_mod_rng)
        if modulation_enabled and self.modulation_head is None:
            if not self.modulation_interlayer_refresh:
                raise ValueError(
                    "MoE-broadcast modulation without the dense workspace requires "
                    "modulation_interlayer_refresh=True"
                )
            from initium.workspace.modulation import ModulationHead

            _mx = self.backbone.blocks[0].mixer
            self.modulation_head = ModulationHead(
                hidden_size,
                _mx.d_inner,
                _mx.d_state,
                modulation_blocks,
                modulation_targets,
                source=modulation_source,
                rank=modulation_rank,
                alphas=modulation_alphas,
                lam=modulation_lambda,
                temporal_lam=modulation_temporal_lambda,
                route_dim=(moe_num_experts if modulation_route_code else 0),
                meta_responsiveness=modulation_meta_responsiveness,
                responsiveness_max_log_gain=modulation_responsiveness_max_log_gain,
                responsiveness_lambda=modulation_responsiveness_lambda,
            )
        if workspace_adaptive_enabled or workspace_adaptive_v2_enabled:
            adaptive_rng_state = torch.random.get_rng_state()
            if workspace_adaptive_v2_enabled:
                self.workspace_adaptive = AdaptiveWorkspaceSkillsV2(
                    hidden_size,
                    moe_num_experts,
                    num_skills=workspace_adaptive_v2_num_skills,
                    mutual_information_loss_weight=workspace_adaptive_v2_mi_weight,
                )
            else:
                self.workspace_adaptive = AdaptiveWorkspaceSkills(hidden_size, moe_num_experts)
            torch.random.set_rng_state(adaptive_rng_state)
        self.workspace_adaptive_eval_bypass = False
        self._initium_carry: list = []
        self._carry_out = None
        self.allocator_use_prob = 0.0
        self.allocator_stats: dict = {}
        self._alloc_loss = None
        self.allocator = None
        if workspace_allocator:
            if (
                self.workspace is None
                or not (self.workspace_token_id_input and workspace_semantic_entity_addressing)
                or num_backbone_blocks < 2
            ):
                raise ValueError(
                    "allocator requires workspace + semantic addressing + token-ID input + >=2 backbone blocks"
                )
            _rs = torch.random.get_rng_state()
            self.allocator = KeyAllocator(hidden_size, self.workspace._address_dim)
            torch.random.set_rng_state(_rs)
        self.workspace_adaptive_v3_eval_bypass = False
        if self.workspace_write_to_kv:
            # Keep this optional sidecar from changing the random stream used
            # by existing modules or matched-seed controls.
            rng_state = torch.random.get_rng_state()
            self.workspace_kv_memory = WorkspaceKVBridge(
                hidden_size,
                memory_heads,
                memory_dk,
                memory_dv,
                position_mode=memory_position,
                record_size=hidden_size * (2 if workspace_entity_keyed_writes else 1),
                records_per_token=min(2, workspace_num_slots),
                chunked_recompute=self.memory_chunked_recompute,
                attention_chunk_size=self.memory_attention_chunk_size,
            )
            torch.random.set_rng_state(rng_state)

        # Keep a flat list of every active MoE block so the training loop can
        # collect auxiliary losses and routing diagnostics uniformly.
        self.moe_enabled = backbone_moe_enabled or combiner_moe_enabled
        self.moe_placement = moe_placement
        self.moe_cfc_multi_source = moe_cfc_multi_source
        # Flat list every pop_total_moe_aux_loss() call sums over: the
        # backbone's own per-block MoE sublayers, PLUS the combiner's (a
        # single MultiSourceMoEBlock for a standalone cfc combiner, a
        # ChainedControllerWrapper's own aggregated moe_blocks for a hybrid
        # combiner, or a per-block list for any other controller combiner).
        self.moe_layers = collect_backbone_moe_layers(self.backbone)
        if self.combiner_wrapper is not None and getattr(
            self.combiner_wrapper, "moe_enabled", False
        ):
            assert self.combiner_wrapper.moe_blocks is not None
            self.moe_layers.extend(list(self.combiner_wrapper.moe_blocks))

        if self.device is not None and getattr(self.device, "type", None) == "cuda":
            self.to(self.device)

    def _modulation_fn(self, valid_mask):
        head = self.modulation_head
        if head is None or self.workspace_eval_bypass or self.eval_modulation_mode == "off":
            return None
        shuffle = self.eval_modulation_mode == "shuffle"
        auxiliary_terms = []

        def fn(h, aux):
            mod = head(h, aux.get("readout"), valid_mask, aux.get("route_code"))
            if head._aux is not None:
                auxiliary_terms.append(head._aux)
                head._aux = torch.stack(auxiliary_terms).mean()
            disabled_targets = self.eval_modulation_bypass_targets
            if disabled_targets:
                mod = {
                    block: {
                        target: value
                        for target, value in values.items()
                        if target not in disabled_targets
                    }
                    for block, values in mod.items()
                }
                if not any(values for values in mod.values()):
                    return None
            if shuffle and h.shape[0] > 1:
                mod = {b: {t: v.roll(1, 0) for t, v in d.items()} for b, d in mod.items()}
            return mod

        return fn

    def apply_slot_readout(
        self,
        logits,
        features,
        state,
        answer_mask,
        *,
        copy_source_token_ids=None,
        copy_source_mask=None,
    ):
        """Add slot-pointer word logits at answer positions; honours bypass/shuffle ablations."""
        ws = self.workspace
        chx = state[0] if isinstance(state, tuple) else None
        if ws is None or ws.slot_pointer is None or not isinstance(chx, dict):
            return logits
        slots = chx["_initium_workspace_state"]
        if self.workspace_eval_bypass:
            slots = torch.zeros_like(slots)
        elif self.workspace_eval_shuffle_readback and slots.shape[0] > 1:
            slots = slots.roll(1, 0)
        match_features = chx.get("_initium_workspace_match_keys")
        out = ws.slot_readout_logits(features, slots, match_features=match_features)
        copy_delta = None
        if (
            not self.workspace_eval_bypass
            and copy_source_token_ids is not None
            and copy_source_mask is not None
            and ws.context_copy_query is not None
        ):
            source_mask = copy_source_mask.to(device=features.device, dtype=torch.bool)
            source_ids = copy_source_token_ids.to(device=features.device, dtype=torch.long).clamp(
                0, logits.shape[-1] - 1
            )
            adapter = getattr(self.backbone, "in_adapter", None)
            if not isinstance(adapter, nn.Linear) or adapter.weight.shape[0] != features.shape[-1]:
                raise RuntimeError("context copy requires a token-ID input embedding adapter")
            source_features = torch.nn.functional.embedding(source_ids, adapter.weight.T)
            pointer = ws.context_copy_logits(features, source_features, source_mask).softmax(-1)
            copy_vocab = torch.zeros_like(logits, dtype=torch.float32)
            copy_vocab.scatter_add_(
                -1,
                source_ids.unsqueeze(1).expand(-1, pointer.shape[1], -1),
                pointer.float(),
            )
            source_count = source_mask.sum(-1).clamp_min(1).to(pointer.dtype)
            chance = source_count.reciprocal().unsqueeze(-1)
            confidence = copy_vocab.amax(-1).to(pointer.dtype)
            gate = ((confidence - chance) / (0.5 - chance).clamp_min(1e-6)).clamp(0.0, 1.0)
            copy_delta = copy_vocab * 8.0 * gate.unsqueeze(-1)
        if ws.slot_text_cols is None:
            delta = out.to(logits.dtype)
            result = logits + delta * answer_mask.to(
                device=logits.device, dtype=logits.dtype
            ).unsqueeze(-1)
            if copy_delta is not None:
                result = result + copy_delta.to(dtype=result.dtype) * answer_mask.to(
                    device=result.device, dtype=result.dtype
                ).unsqueeze(-1)
            return result
        sel = answer_mask.to(logits.device).bool()
        if not sel.any():
            return logits
        rows = logits[sel]
        adapter = getattr(self.backbone, "in_adapter", None)
        if isinstance(adapter, nn.Linear) and adapter.weight.shape[0] == out.shape[-1]:
            # Copy logits share the input token embeddings. A token unseen as a
            # slot-head target can still be emitted when its input embedding
            # has been learned.
            slot_logits = (
                ws.slot_readout_scale * (out[sel] @ adapter.weight[:, ws.slot_text_cols])
            ).to(rows.dtype)
        else:
            if ws.slot_text_head is None:
                raise RuntimeError("slot-text copy requires a compatible token input embedding")
            slot_logits = (ws.slot_readout_scale * ws.slot_text_head(out[sel])).to(rows.dtype)

        # Let the backbone handle words that are absent from memory or whose
        # pointer is still uncertain. Slot values are useful as a grounded
        # residual once the pointer has confidence, but overwriting these logits
        # makes early training depend entirely on randomly initialized slots.
        address, _content = torch.split(slots.float(), [ws._address_dim, ws.d_model], dim=-1)
        occupied = address.square().sum(-1) > 1e-12
        slot_ids = address.argmax(-1)
        present = torch.zeros(
            address.shape[0], ws._SEMANTIC_ENTITY_COUNT, dtype=torch.int32, device=address.device
        )
        present.scatter_add_(1, slot_ids, occupied.to(torch.int32))
        present = present > 0
        pointer = ws.slot_pointer_logits(features, match_features, present).softmax(-1)
        pointer_on_occupied = pointer.gather(
            -1, slot_ids.unsqueeze(1).expand(-1, pointer.shape[1], -1)
        ) * occupied.unsqueeze(1).to(pointer.dtype)
        confidence = pointer_on_occupied.amax(dim=-1)[sel]
        chance = 1.0 / max(int(ws.slot_pointer.out_features), 1)
        # Confidence ramps from chance-level to full slot influence. This keeps
        # the backbone path available while answer-time pointer supervision is
        # still learning.
        slot_gate = ((confidence - chance) / max(0.75 - chance, 1e-6)).clamp(0.0, 1.0)
        cols = ws.slot_text_cols
        base_logits = rows[:, cols]
        gate = slot_gate.to(rows.dtype).unsqueeze(-1)
        rows[:, cols] = base_logits + gate * (slot_logits - base_logits)
        result = logits.clone()
        result[sel] = rows
        if copy_delta is not None:
            result = result + copy_delta.to(dtype=result.dtype) * answer_mask.to(
                device=result.device, dtype=result.dtype
            ).unsqueeze(-1)
        return result

    def apply_slot_readout_sparse(
        self,
        logits,
        features,
        state,
        batch_indices,
        time_indices,
        answer_positions,
        *,
        copy_source_token_ids=None,
        copy_source_mask=None,
    ):
        """Apply the ordinary slot/copy readout to already-gathered positions."""
        if logits.ndim != 2 or features.ndim != 2:
            raise ValueError(
                "sparse slot readout expects [positions,vocab] logits and [positions,hidden] features"
            )
        if logits.shape[0] == 0:
            return logits
        if self.workspace is None or self.workspace.slot_pointer is None:
            return logits
        chx = state[0] if isinstance(state, tuple) else None
        if not isinstance(chx, dict) or "_initium_workspace_state" not in chx:
            return logits
        rows = batch_indices.to(device=features.device, dtype=torch.long)
        batch_slots = chx["_initium_workspace_state"]
        if self.workspace_eval_bypass:
            batch_slots = torch.zeros_like(batch_slots)
        elif self.workspace_eval_shuffle_readback and batch_slots.shape[0] > 1:
            batch_slots = batch_slots.roll(1, 0)
        slots = batch_slots.index_select(0, rows)
        match_features = chx.get("_initium_workspace_match_keys")
        sparse_match_features = (
            match_features.index_select(0, rows) if match_features is not None else None
        )
        sparse_answer = answer_positions.to(device=logits.device, dtype=logits.dtype)
        out = self.workspace.slot_readout_logits(
            features.unsqueeze(1), slots, match_features=sparse_match_features
        )
        result = logits
        if self.workspace.slot_text_cols is None:
            result = logits + out[:, 0].to(logits.dtype) * sparse_answer.unsqueeze(-1)
        else:
            adapter = getattr(self.backbone, "in_adapter", None)
            if isinstance(adapter, nn.Linear) and adapter.weight.shape[0] == out.shape[-1]:
                slot_logits = (
                    self.workspace.slot_readout_scale
                    * (out[:, 0] @ adapter.weight[:, self.workspace.slot_text_cols])
                ).to(logits.dtype)
            else:
                if self.workspace.slot_text_head is None:
                    raise RuntimeError("slot-text copy requires a compatible token input embedding")
                slot_logits = (
                    self.workspace.slot_readout_scale * self.workspace.slot_text_head(out[:, 0])
                ).to(logits.dtype)
            address, _content = torch.split(
                slots.float(), [self.workspace._address_dim, self.workspace.d_model], dim=-1
            )
            occupied = address.square().sum(-1) > 1e-12
            slot_ids = address.argmax(-1)
            present = (
                torch.zeros(
                    address.shape[0],
                    self.workspace._SEMANTIC_ENTITY_COUNT,
                    dtype=torch.int32,
                    device=address.device,
                ).scatter_add_(1, slot_ids, occupied.to(torch.int32))
                > 0
            )
            pointer = self.workspace.slot_pointer_logits(
                features.unsqueeze(1), sparse_match_features, present
            ).softmax(-1)
            pointer_on_occupied = pointer.gather(
                -1, slot_ids.unsqueeze(1).expand(-1, pointer.shape[1], -1)
            ) * occupied.unsqueeze(1).to(pointer.dtype)
            confidence = pointer_on_occupied.amax(dim=-1)[:, 0]
            chance = 1.0 / max(int(self.workspace.slot_pointer.out_features), 1)
            slot_gate = ((confidence - chance) / max(0.75 - chance, 1e-6)).clamp(0.0, 1.0)
            slot_gate = slot_gate.to(logits.dtype) * sparse_answer
            cols = self.workspace.slot_text_cols
            result = logits.clone()
            result[:, cols] = logits[:, cols] + slot_gate.unsqueeze(-1) * (
                slot_logits - logits[:, cols]
            )

        sparse_copy_ids = (
            copy_source_token_ids.index_select(0, rows)
            if copy_source_token_ids is not None
            else None
        )
        sparse_copy_mask = (
            copy_source_mask.index_select(0, rows) if copy_source_mask is not None else None
        )
        if (
            not self.workspace_eval_bypass
            and sparse_copy_ids is not None
            and sparse_copy_mask is not None
            and self.workspace.context_copy_query is not None
        ):
            source_ids = sparse_copy_ids.to(device=features.device, dtype=torch.long).clamp(
                0, logits.shape[-1] - 1
            )
            source_mask = sparse_copy_mask.to(device=features.device, dtype=torch.bool)
            adapter = getattr(self.backbone, "in_adapter", None)
            if not isinstance(adapter, nn.Linear) or adapter.weight.shape[0] != features.shape[-1]:
                raise RuntimeError("context copy requires a token-ID input embedding adapter")
            source_features = torch.nn.functional.embedding(source_ids, adapter.weight.T)
            copy_pointer = self.workspace.context_copy_logits(
                features.unsqueeze(1), source_features, source_mask
            ).softmax(-1)[:, 0]
            copy_vocab = torch.zeros_like(result, dtype=torch.float32)
            copy_vocab.scatter_add_(1, source_ids, copy_pointer.float())
            source_count = source_mask.sum(-1).clamp_min(1).to(copy_pointer.dtype)
            chance = source_count.reciprocal()
            confidence = copy_vocab.amax(-1).to(copy_pointer.dtype)
            copy_gate = ((confidence - chance) / (0.5 - chance).clamp_min(1e-6)).clamp(0.0, 1.0)
            result = result + (
                copy_vocab.to(result.dtype)
                * (8.0 * copy_gate.to(result.dtype) * sparse_answer).unsqueeze(-1)
            )
        return result

    def _allocate(self, feats, state, ids, wm, valid):
        a = self.allocator
        out = a(feats.float(), state.float())
        if self.training:
            loss, st = a.loss(out, ids, wm, valid)
            self._alloc_loss = loss
            e = self.allocator_stats
            self.allocator_stats = (
                st if not e else {k: 0.99 * e[k] + 0.01 * v for k, v in st.items()}
            )
        if self.allocator_use_prob > 0.0:
            pid, pw, confidence = a.predict(out)
            use = (
                (torch.rand(ids.shape, device=ids.device) < self.allocator_use_prob)
                & confidence.ge(0.2)
                & ids.ge(0)
            )
            ids, wm = torch.where(use, pid, ids), torch.where(use, pw, wm)
        return ids, wm

    def pop_allocator_loss(self):
        loss, self._alloc_loss = self._alloc_loss, None
        return loss

    def set_sgr_prediction_decoder(self, decoder: nn.Module | None, signal_mode: str) -> None:
        object.__setattr__(
            self,
            "_sgr_prediction_decoder_ref",
            weakref.ref(decoder) if decoder is not None else None,
        )
        self.sgr_error_signal_mode = signal_mode

    def forward(
        self,
        input: torch.Tensor,
        hx=(None, None, None),
        reset_experience: bool = False,
        pass_through_memory: bool = True,
        combiner_skip_stages=None,
        start_step: int = 0,  # v20: resume the sequential loop mid-sequence (inference caching)
        sequence_valid_mask: torch.Tensor | None = None,
        prediction_valid_mask: torch.Tensor | None = None,
        entity_ids: torch.Tensor | None = None,
        entity_write_mask: torch.Tensor | None = None,
        workspace_match_entity_ids: torch.Tensor | None = None,
        workspace_match_write_mask: torch.Tensor | None = None,
        pair_swap_entity_ids: torch.Tensor | None = None,
        pair_swap_mask: torch.Tensor | None = None,
        pair_swap_steps: tuple[int, ...] | None = None,
        permutation_query_kind: torch.Tensor | None = None,
        permutation_query_ids: torch.Tensor | None = None,
        permutation_query_steps: tuple[int, ...] | None = None,
        state_supervision_entity_ids: torch.Tensor | None = None,
        state_supervision_mask: torch.Tensor | None = None,
        state_supervision_steps: tuple[int, ...] | None = None,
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
        adaptive_operator_teacher_weight: float = 0.0,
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
        timespans: torch.Tensor | None = None,
        return_backbone_features: bool = False,
        return_prediction_logits: bool = False,
        _workspace_kv_replay_records: tuple[torch.Tensor, torch.Tensor] | None = None,
        _workspace_kv_base_state: WorkspaceKVState | None = None,
    ):
        """
        input: (B, T, input_size) one-hot or (B, T) token IDs when the
            opt-in workspace token-ID input path is enabled -- batch-first
            whole padded episode
            at once (this project always calls rnn(input_seq, ...) with the
            full sequence already assembled -- see Alter_PHASE3_mamba.py's
            training loop and evaluate_traversal()).
        hx: (chx, mhx, last_read). chx normally carries the workspace slot
            state; when workspace-to-KV is enabled it also carries the
            separate workspace KV sidecar state. Sequence-memory mhx is a
            list of recurrent states;
            repeated inter-layer reads keep one independent state per
            inter-block boundary to preserve causal sequence order.
        pass_through_memory: when False, skips Memory read AND write for
            EVERY timestep and substitutes zero read-vectors -- this is
            the functional-usage ablation check
            (evaluate_traversal(..., ablate_memory=True)) already wired
            into this project's training loop; see module docstring.
        sequence_valid_mask: optional (B, T) mask forwarded to backbone MoE
            banks for valid-versus-padding routing diagnostics. It does not
            mask backbone computation, MoE dispatch, or memory execution.
        timespans: optional CfC elapsed-time deltas with shape (B, T),
            (1, T), or (T,). Forwarded to CfC backbone stages; other stages
            ignore it. Omitted spans retain ncps' unit-step behavior.

        Returns (output, (chx, mhx, last_read)) with output shaped
        (T, B, input_size) -- see module docstring for why this shape,
        not (B, T, input_size).
        """
        original_hx = hx
        chx, mhx, last_read = hx
        eval_memory_override = getattr(self, "_initium_eval_pass_through_memory", None)
        if eval_memory_override is not None:
            pass_through_memory = bool(eval_memory_override)
        if (
            self._initium_carry
        ):  # segment-carry: recurrent stores survive after old tokens are dropped
            _c = self._initium_carry.pop(0)
            if _c is not None:
                if "chx" in _c:
                    chx = _c["chx"]
                    mhx = _c.get("mhx", mhx)
                    last_read = _c.get("last_read", last_read)
                else:  # compatibility with workspace-only carry payloads
                    chx = _c
                reset_experience = False
        if self.workspace_token_id_input:
            if input.ndim != 2 or input.dtype not in (torch.int32, torch.int64):
                raise ValueError(
                    "workspace token-ID input requires integer input shaped (batch,time)"
                )
            B, T = input.shape
            input_token_ids = input.to(dtype=torch.long)
            input_valid_mask = input_token_ids.ne(0)
            recurrent_state_dtype = torch.float32
        else:
            if input.ndim != 3 or input.shape[-1] != self.input_size:
                raise ValueError("split-graph input must have shape (batch,time,input_size)")
            B, T, _ = input.shape
            input_token_ids = None
            input_valid_mask = None
            recurrent_state_dtype = input.dtype
        if self.workspace_semantic_entity_addressing:
            if entity_ids is None or entity_write_mask is None:
                raise ValueError(
                    "semantic workspace addressing requires entity_ids and entity_write_mask"
                )
            if entity_ids.shape != (B, T) or entity_write_mask.shape != (B, T):
                raise ValueError(
                    "entity_ids and entity_write_mask must match the model batch/time axes"
                )
        if state_supervision_entity_ids is not None or state_supervision_mask is not None:
            if not self.workspace_semantic_entity_addressing:
                raise ValueError("workspace state supervision requires semantic entity addressing")
            expected_state_shape = (B, T, 16)
            if (
                state_supervision_entity_ids is None
                or state_supervision_mask is None
                or state_supervision_entity_ids.shape != expected_state_shape
                or state_supervision_mask.shape != expected_state_shape
            ):
                raise ValueError(
                    "workspace state supervision metadata must have shape (batch, time, 16)"
                )
        combiner_hx_in = chx
        workspace_state = None
        workspace_kv_state = None
        workspace_kv_replay_state = None
        workspace_kv_query_start = 0
        workspace_kv_read_rms: list[torch.Tensor] = []
        if self.workspace_kv_memory is not None:
            if isinstance(chx, dict):
                workspace_kv_state = chx.get("_initium_workspace_kv_state")
            if workspace_kv_state is None or reset_experience:
                workspace_kv_state = self.workspace_kv_memory.reset_state(
                    B, device=input.device, dtype=recurrent_state_dtype
                )
            if _workspace_kv_base_state is not None:
                workspace_kv_state = _workspace_kv_base_state
            if _workspace_kv_replay_records is not None:
                replay_records, replay_commit_mask = _workspace_kv_replay_records
                if not pass_through_memory:
                    replay_commit_mask = torch.zeros_like(replay_commit_mask)
                workspace_kv_query_start = workspace_kv_state.keys.shape[-2]
                workspace_kv_replay_state = self.workspace_kv_memory.append(
                    replay_records, replay_commit_mask, workspace_kv_state
                )
        workspace_kv_write_records = None
        if self.workspace_kv_memory is not None:
            self.workspace_kv_diagnostics = {}
        if self.workspace is not None:
            if isinstance(chx, dict) and "_initium_workspace_state" in chx:
                workspace_state = chx["_initium_workspace_state"]
                combiner_hx_in = chx.get("_initium_combiner_state")
            if start_step > 0 and workspace_state is None:
                raise ValueError("workspace-enabled start_step>0 requires workspace state in hx[0]")
            if workspace_state is None or reset_experience:
                workspace_state = self.workspace.init_state(
                    B, device=input.device, dtype=recurrent_state_dtype
                )
        workspace_match_keys = None
        if self.workspace is not None and self.workspace.slot_pointer is not None:
            if isinstance(chx, dict) and not reset_experience:
                workspace_match_keys = chx.get("_initium_workspace_match_keys")
            if workspace_match_keys is None or reset_experience:
                workspace_match_keys = torch.zeros(
                    (B, self.workspace._SEMANTIC_ENTITY_COUNT, self.workspace.d_model),
                    device=input.device,
                    dtype=recurrent_state_dtype,
                )
        if start_step:
            if not (0 < start_step < T):
                raise ValueError(f"start_step={start_step} must be in (0, T={T})")
            if (self.dnc_enabled or self.sequence_memory_enabled) and mhx is None:
                # The DNC path skips the sequential memory loop before this
                # index and therefore requires its saved memory state.
                raise ValueError("start_step>0 requires a resumed hx=(chx, mhx, last_read)")
        device = input.device

        # Runtime-only overrides let paired evaluation compare final-layer,
        # single inter-layer, and repeated inter-layer paths on the same
        # episodes/checkpoint. Training arms use the saved configuration.
        eval_inter_layer_override = getattr(self, "_initium_eval_inter_layer_read", None)
        inter_layer_memory_enabled = bool(
            self.memory_inter_layer_read
            if eval_inter_layer_override is None
            else eval_inter_layer_override
        )
        eval_inter_layer_every_block_override = getattr(
            self, "_initium_eval_inter_layer_read_every_block", None
        )
        inter_layer_memory_every_block = bool(
            self.memory_inter_layer_read_every_block
            if eval_inter_layer_every_block_override is None
            else eval_inter_layer_every_block_override
        )
        inter_layer_memory_read_done = False
        inter_layer_memory_states: list[Any] | None = None
        inter_layer_memory_read = None

        if inter_layer_memory_enabled:
            if not self.sequence_memory_enabled or self.sequence_memory is None:
                raise ValueError("inter-layer reads require KV/delta sequence memory")
            memory_path_count = (
                len(self.backbone.blocks) - 1 if inter_layer_memory_every_block else 1
            )
            prior_memory_states = (
                mhx if not reset_experience and isinstance(mhx, list | tuple) else ()
            )
            inter_layer_memory_states = []
            for path_index in range(memory_path_count):
                prior_state = (
                    prior_memory_states[path_index]
                    if path_index < len(prior_memory_states)
                    else None
                )
                inter_layer_memory_states.append(
                    prior_state
                    if prior_state is not None
                    else self.sequence_memory.reset_state(B, device=device)
                )

        def inject_inter_layer_read(features: torch.Tensor, block_index: int = 0) -> torch.Tensor:
            nonlocal inter_layer_memory_read
            if inter_layer_memory_states is None:
                raise RuntimeError("inter-layer memory state was not initialized")
            memory_path_index = block_index if inter_layer_memory_every_block else 0
            memory_state = inter_layer_memory_states[memory_path_index]
            memory_features = features[:, start_step:]
            if pass_through_memory:
                assert self.sequence_memory is not None
                inter_layer_memory_read, memory_state, _aux = self.sequence_memory(
                    memory_features,
                    state=memory_state,
                    lag=self.memory_read_lag,
                )
                inter_layer_memory_states[memory_path_index] = memory_state
            else:
                inter_layer_memory_read = torch.zeros_like(memory_features)
            enriched = features.clone()
            enriched[:, start_step:] = (
                enriched[:, start_step:]
                + self.memory_inter_layer_read_scale * inter_layer_memory_read
            )
            if (
                pass_through_memory
                and workspace_kv_replay_state is not None
                and self.workspace_kv_memory is not None
            ):
                workspace_read = self.workspace_kv_memory.read_prior(
                    memory_features,
                    workspace_kv_replay_state,
                    query_start_position=workspace_kv_query_start,
                )
                enriched[:, start_step:] = (
                    enriched[:, start_step:] + self.workspace_kv_read_scale * workspace_read
                )
                workspace_kv_read_rms.append(workspace_read.detach().float().square().mean().sqrt())
                observe_tensor("workspace_kv.read", workspace_read)
            return enriched

        def observe_tensor(label: str, value: torch.Tensor) -> None:
            observer = getattr(self, "_initium_segment_observer", None)
            if observer is not None:
                observer(label, value)

        numeric_observer = getattr(self, "_initium_forward_numeric_observer", None)
        numeric_context = getattr(self, "_initium_forward_numeric_context", None)
        if numeric_context is not None and not numeric_context.active:
            numeric_observer = None

        def observe_numeric_tree(label: str, value) -> None:
            if numeric_observer is None:
                return
            if isinstance(value, torch.Tensor):
                numeric_observer(label, value)
            elif isinstance(value, dict):
                for key, child in value.items():
                    observe_numeric_tree(f"{label}.{key}", child)
            elif isinstance(value, tuple | list):
                for index, child in enumerate(value):
                    observe_numeric_tree(f"{label}.{index}", child)

        def run_backbone_stage(stage: nn.Module, stage_input: torch.Tensor) -> torch.Tensor:
            stage_kwargs = {"token_mask": sequence_valid_mask}
            if timespans is not None and getattr(stage, "supports_timespans", False):
                stage_kwargs["timespans"] = timespans
            if input_token_ids is not None and stage_input.ndim == 2:
                stage_kwargs["input_token_ids"] = input_token_ids
                stage_kwargs["input_valid_mask"] = input_valid_mask
            return stage(stage_input, **stage_kwargs)

        # ---- (a) PARALLEL BACKBONE ------------------------------------
        # Single call, whole sequence, zero dependency on memory state.
        # This is the entire "removed from the sequential critical path"
        # half of Option 5.
        prediction_features = None
        prediction_logits = None
        prediction_error = None
        workspace_error_consumer = self.sgr_workspace_salience_enabled or (
            self.workspace_reconsideration_trigger_mode.startswith("prediction_error")
        )
        decoder_ref = self._sgr_prediction_decoder_ref
        sgr_decoder = decoder_ref() if decoder_ref is not None else None

        def compute_prediction_error(features):
            nonlocal prediction_logits, prediction_error
            if sgr_decoder is None:
                return
            input_vectors = (
                input
                if input.ndim == 3
                else torch.nn.functional.one_hot(
                    input.to(dtype=torch.long), num_classes=self.input_size
                ).to(dtype=torch.float32)
            )
            if isinstance(sgr_decoder, CausalInputPredictionHead):
                prediction_logits = sgr_decoder(features[:, :-1]).float()
                valid_mask = prediction_valid_mask
                if valid_mask is None:
                    valid_mask = input.ne(0) if input.ndim == 2 else input.ne(0).any(dim=-1)
                prediction_error = causal_input_prediction_error(
                    prediction_logits, input_vectors, valid_mask
                )
                stream_mask = valid_mask.bool()
            else:
                prediction_error, prediction_logits = prediction_error_signal(
                    features,
                    input_vectors,
                    sgr_decoder,
                    signal_mode=self.sgr_error_signal_mode,
                )
                token_ids = input if input.ndim == 2 else input.argmax(dim=-1)
                positions = torch.arange(token_ids.shape[1], device=input.device).unsqueeze(0)
                stream_lengths = torch.where(token_ids.eq(20), positions, token_ids.shape[1]).amin(
                    dim=1
                )
                stream_mask = positions < stream_lengths.unsqueeze(1)
            detached_signal = prediction_error.detach()
            valid_signal = detached_signal[stream_mask]
            valid_count = stream_mask.sum().clamp_min(1)
            self.last_sgr_signal_diagnostics = {
                "mean": valid_signal.sum() / valid_count,
                "abs_mean": valid_signal.abs().sum() / valid_count,
                "positive_frac": valid_signal.gt(0).float().sum() / valid_count,
            }

        def observe_prediction_features(features):
            nonlocal prediction_features
            prediction_features = features
            compute_prediction_error(features)

        moe_workspace_states = None
        if (
            self.parallel_workspace is not None
            or getattr(self.backbone, "workspace_broadcast", None) is not None
        ):
            if start_step:
                raise ValueError("parallel workspace paths do not support start_step>0")
            ws_state = None
            if (
                self.parallel_workspace is not None
                and isinstance(chx, dict)
                and not reset_experience
            ):
                ws_state = chx.get("_initium_workspace_state")
            if self.parallel_workspace is not None and ws_state is None:
                ws_state = self.parallel_workspace.init_state(B, device=input.device)
            if isinstance(chx, dict) and not reset_experience:
                moe_workspace_states = chx.get("_initium_moe_workspace_states")
            if moe_workspace_states is None:
                moe_workspace_states = {}
            ws_valid = input_valid_mask if input_valid_mask is not None else input.ne(0).any(-1)
            H, workspace_state, self._ws_aux, moe_workspace_states = (
                self.backbone.forward_with_parallel_workspace(
                    input,
                    workspace=self.parallel_workspace,
                    ws_block=self.workspace_block_index,
                    ws_state=ws_state,
                    moe_workspace_states=moe_workspace_states,
                    token_mask=sequence_valid_mask,
                    input_token_ids=input_token_ids,
                    input_valid_mask=ws_valid,
                    bypass=self.workspace_eval_bypass,
                    shuffle_readback=self.workspace_eval_shuffle_readback,
                    permute_readback=self.workspace_eval_permute_readback,
                    modulation_fn=self._modulation_fn(ws_valid),
                    mod_blocks=tuple(self.modulation_head.mod_blocks)
                    if self.modulation_head is not None
                    else (),
                    interlayer_modulation_refresh=self.modulation_interlayer_refresh,
                    inter_layer_read=(
                        inject_inter_layer_read if inter_layer_memory_enabled else None
                    ),
                    inter_layer_read_every_block=inter_layer_memory_every_block,
                    collect_workspace_kv_records=self.workspace_kv_memory is not None,
                )
            )
            if inter_layer_memory_enabled:
                inter_layer_memory_read_done = True
            if self.workspace_kv_memory is not None:
                kv_records = self._ws_aux.get("kv_records")
                kv_commit_mask = self._ws_aux.get("kv_commit_mask")
                if kv_records is None or kv_commit_mask is None:
                    raise RuntimeError("parallel workspace did not return KV write records")
                workspace_kv_write_records = (kv_records, kv_commit_mask)
        elif self.workspace is not None:
            backbone_stages = (
                list(self.backbone) if isinstance(self.backbone, nn.Sequential) else [self.backbone]
            )
            stage_input = input
            for stage_index, stage in enumerate(backbone_stages[:-1]):
                stage_input = run_backbone_stage(stage, stage_input)
                if stage_index == 0:
                    prediction_features = stage_input
                    if (
                        return_backbone_features
                        or self.sgr_write_salience_enabled
                        or workspace_error_consumer
                    ):
                        compute_prediction_error(prediction_features)
            final_stage = backbone_stages[-1]
            forward_with_specialists = getattr(final_stage, "forward_with_specialists", None)
            if not callable(forward_with_specialists):
                raise RuntimeError(
                    "workspace requires the final parallel-backbone stage to expose its MoE specialists"
                )
            specialist_kwargs: dict[str, Any] = {
                "token_mask": sequence_valid_mask,
                "intermediate_observer": (
                    observe_prediction_features
                    if return_backbone_features
                    or self.sgr_write_salience_enabled
                    or workspace_error_consumer
                    else None
                ),
            }
            if input_token_ids is not None and stage_input.ndim == 2:
                specialist_kwargs["input_token_ids"] = input_token_ids
                specialist_kwargs["input_valid_mask"] = input_valid_mask
            if timespans is not None and getattr(final_stage, "supports_timespans", False):
                specialist_kwargs["timespans"] = timespans
            if inter_layer_memory_enabled:
                if not callable(getattr(final_stage, "forward_with_specialists", None)):
                    raise ValueError(
                        "inter-layer workspace reads require a parallel backbone "
                        "with workspace specialist support"
                    )
                specialist_kwargs["inter_layer_read"] = inject_inter_layer_read
                specialist_kwargs["inter_layer_read_every_block"] = inter_layer_memory_every_block
            selected_specialists_only = not self.workspace_no_selection
            specialist_kwargs["selected_specialists_only"] = selected_specialists_only
            base, specialists, route_indices, route_weights = forward_with_specialists(
                stage_input, **specialist_kwargs
            )
            if (
                workspace_match_keys is not None
                and workspace_match_entity_ids is not None
                and workspace_match_write_mask is not None
            ):
                match_ids = workspace_match_entity_ids[:, start_step:]
                match_mask = workspace_match_write_mask[:, start_step:] & match_ids.ge(0)
                positions = torch.arange(match_ids.shape[1], device=input.device).expand_as(
                    match_ids
                )
                src = torch.where(match_mask, positions, torch.full_like(positions, -1))
                latest = torch.full_like(workspace_match_keys[:, :, 0], -1, dtype=torch.long)
                latest.scatter_reduce_(
                    1,
                    match_ids.clamp(0, self.workspace._SEMANTIC_ENTITY_COUNT - 1),
                    src,
                    reduce="amax",
                    include_self=True,
                )
                observed = base[:, start_step:]
                gathered = observed.gather(
                    1, latest.clamp_min(0).unsqueeze(-1).expand(-1, -1, observed.shape[-1])
                )
                workspace_match_keys = torch.where(
                    latest.ge(0).unsqueeze(-1), gathered, workspace_match_keys
                )
            if self.allocator is not None and entity_ids is not None:
                # Use the final contextual backbone representation. The old
                # block-0 side pass added a full extra backbone execution and
                # gave the allocator less context for coreference decisions.
                entity_ids, entity_write_mask = self._allocate(
                    base.detach(), workspace_state, entity_ids, entity_write_mask, input_valid_mask
                )
            if inter_layer_memory_enabled:
                inter_layer_memory_read_done = True
            # Workspace mode bypasses MoEBlock's ordinary residual add, so
            # apply its configured residual scale to specialist candidates
            # before they are used for slot writes or workspace readback.
            # Scaling only broadcast_delta below leaves the recurrent slot
            # state exposed to unscaled expert outputs and defeats this
            # stability control on the write path.
            specialists = specialists[:, start_step:] * self.moe_backbone_residual_scale
            event_window = None
            if self.workspace_adaptive_v3_enabled:
                _ids = input_token_ids if input_token_ids is not None else input.argmax(dim=-1)
                event_window = torch.nn.functional.pad(_ids, (11, 0)).unfold(1, 12, 1)[
                    :, start_step:
                ]
            self.workspace.adaptive_v3_eval_bypass = bool(self.workspace_adaptive_v3_eval_bypass)
            workspace_result = self.workspace(
                specialists,
                route_indices[:, start_step:],
                route_weights[:, start_step:],
                workspace_state,
                no_selection=self.workspace_no_selection,
                reset_each_step=self.workspace_reset_each_step,
                bypass_broadcast=self.workspace_eval_bypass,
                shuffle_readback_across_batch=self.workspace_eval_shuffle_readback,
                bistable_noise_scale=self.workspace_bistable_noise_scale,
                bistable_selection_scale=self.workspace_bistable_selection_scale,
                deterministic_gate=self.workspace_bistable_deterministic,
                prediction_error=(
                    prediction_error[:, start_step:]
                    if prediction_error is not None and workspace_error_consumer
                    else None
                ),
                backbone_context=(
                    base[:, start_step:] if self.workspace_adaptive_v3_enabled else None
                ),
                selected_specialists_only=selected_specialists_only,
                entity_ids=(entity_ids[:, start_step:] if entity_ids is not None else None),
                entity_write_mask=(
                    entity_write_mask[:, start_step:] if entity_write_mask is not None else None
                ),
                pair_swap_entity_ids=(
                    pair_swap_entity_ids[:, start_step:]
                    if pair_swap_entity_ids is not None
                    else None
                ),
                pair_swap_mask=(
                    pair_swap_mask[:, start_step:] if pair_swap_mask is not None else None
                ),
                pair_swap_steps=(
                    tuple(
                        step - start_step for step in (pair_swap_steps or ()) if step >= start_step
                    )
                    if pair_swap_entity_ids is not None
                    else None
                ),
                permutation_query_kind=(
                    permutation_query_kind[:, start_step:]
                    if permutation_query_kind is not None
                    else None
                ),
                permutation_query_ids=(
                    permutation_query_ids[:, start_step:]
                    if permutation_query_ids is not None
                    else None
                ),
                permutation_query_steps=(
                    tuple(
                        step - start_step
                        for step in (permutation_query_steps or ())
                        if step >= start_step
                    )
                    if permutation_query_kind is not None
                    else None
                ),
                state_supervision_entity_ids=(
                    state_supervision_entity_ids[:, start_step:]
                    if state_supervision_entity_ids is not None
                    else None
                ),
                state_supervision_mask=(
                    state_supervision_mask[:, start_step:]
                    if state_supervision_mask is not None
                    else None
                ),
                state_supervision_steps=(
                    tuple(
                        step - start_step
                        for step in (state_supervision_steps or ())
                        if step >= start_step
                    )
                    if state_supervision_entity_ids is not None
                    else None
                ),
                key_value_entity_ids=(
                    key_value_entity_ids[:, start_step:]
                    if key_value_entity_ids is not None
                    else None
                ),
                key_value_mask=(
                    key_value_mask[:, start_step:] if key_value_mask is not None else None
                ),
                key_value_steps=(
                    tuple(
                        step - start_step for step in (key_value_steps or ()) if step >= start_step
                    )
                    if key_value_entity_ids is not None
                    else None
                ),
                attentional_cue_color_ids=attentional_cue_color_ids,
                attentional_cue_shape_ids=attentional_cue_shape_ids,
                attentional_cue_query_step_ids=(
                    torch.where(
                        attentional_cue_query_step_ids >= start_step,
                        attentional_cue_query_step_ids - start_step,
                        torch.full_like(attentional_cue_query_step_ids, -1),
                    )
                    if attentional_cue_query_step_ids is not None
                    else None
                ),
                attentional_cue_readout_steps=(
                    tuple(
                        step - start_step
                        for step in (attentional_cue_readout_steps or ())
                        if step >= start_step
                    )
                    if attentional_cue_query_step_ids is not None
                    else None
                ),
                attentional_frame_entity_ids=(
                    attentional_frame_entity_ids[:, start_step:]
                    if attentional_frame_entity_ids is not None
                    else None
                ),
                attentional_frame_mask=(
                    attentional_frame_mask[:, start_step:]
                    if attentional_frame_mask is not None
                    else None
                ),
                attentional_frame_steps=(
                    tuple(
                        step - start_step
                        for step in (attentional_frame_steps or ())
                        if step >= start_step
                    )
                    if attentional_frame_entity_ids is not None
                    else None
                ),
                operation_metadata=(
                    operation_metadata[:, start_step:] if operation_metadata is not None else None
                ),
                operation_steps=(
                    tuple(
                        step - start_step for step in (operation_steps or ()) if step >= start_step
                    )
                    if operation_metadata is not None
                    else None
                ),
                adaptive_operator_teacher_targets=(
                    adaptive_operator_teacher_targets[:, start_step:]
                    if adaptive_operator_teacher_targets is not None
                    else None
                ),
                adaptive_operator_candidate_mask=(
                    adaptive_operator_candidate_mask[:, start_step:]
                    if adaptive_operator_candidate_mask is not None
                    else None
                ),
                adaptive_operator_execution_mask=(
                    adaptive_operator_execution_mask[:, start_step:]
                    if adaptive_operator_execution_mask is not None
                    else None
                ),
                adaptive_operator_steps=(
                    tuple(
                        step - start_step
                        for step in (adaptive_operator_steps or ())
                        if step >= start_step
                    )
                    if adaptive_operator_candidate_mask is not None
                    else None
                ),
                adaptive_operator_teacher_steps=(
                    tuple(
                        step - start_step
                        for step in (adaptive_operator_teacher_steps or ())
                        if step >= start_step
                    )
                    if adaptive_operator_candidate_mask is not None
                    else None
                ),
                workspace_sparse_active_steps=(
                    tuple(
                        step - start_step
                        for step in (workspace_sparse_active_steps or ())
                        if step >= start_step
                    )
                    if entity_write_mask is not None
                    else None
                ),
                adaptive_operator_teacher_weight=adaptive_operator_teacher_weight,
                event_token_window=event_window,
                nth_farthest_vector_entity_ids=(
                    nth_farthest_vector_entity_ids[:, start_step:]
                    if nth_farthest_vector_entity_ids is not None
                    else None
                ),
                nth_farthest_vector_mask=(
                    nth_farthest_vector_mask[:, start_step:]
                    if nth_farthest_vector_mask is not None
                    else None
                ),
                nth_farthest_vector_steps=(
                    tuple(
                        step - start_step
                        for step in (nth_farthest_vector_steps or ())
                        if step >= start_step
                    )
                    if nth_farthest_vector_entity_ids is not None
                    else None
                ),
                nth_farthest_query_candidate_ids=(
                    nth_farthest_query_candidate_ids[:, start_step:]
                    if nth_farthest_query_candidate_ids is not None
                    else None
                ),
                nth_farthest_query_candidate_mask=(
                    nth_farthest_query_candidate_mask[:, start_step:]
                    if nth_farthest_query_candidate_mask is not None
                    else None
                ),
                nth_farthest_query_vectors=(
                    nth_farthest_query_vectors[:, start_step:]
                    if nth_farthest_query_vectors is not None
                    else None
                ),
                nth_farthest_query_ranks=(
                    nth_farthest_query_ranks[:, start_step:]
                    if nth_farthest_query_ranks is not None
                    else None
                ),
                nth_farthest_query_steps=(
                    tuple(
                        step - start_step
                        for step in (nth_farthest_query_steps or ())
                        if step >= start_step
                    )
                    if nth_farthest_query_candidate_ids is not None
                    else None
                ),
                retrieval_value_steps=(
                    tuple(
                        step - start_step
                        for step in (retrieval_value_steps or ())
                        if step >= start_step
                    )
                    if retrieval_value_entity_ids is not None
                    else None
                ),
                retrieval_value_entity_ids=(
                    retrieval_value_entity_ids[:, start_step:]
                    if retrieval_value_entity_ids is not None
                    else None
                ),
                retrieval_value_mask=(
                    retrieval_value_mask[:, start_step:]
                    if retrieval_value_mask is not None
                    else None
                ),
                retrieval_query_entity_ids=(
                    retrieval_query_entity_ids[:, start_step:]
                    if retrieval_query_entity_ids is not None
                    else None
                ),
                retrieval_query_mask=(
                    retrieval_query_mask[:, start_step:]
                    if retrieval_query_mask is not None
                    else None
                ),
                retrieval_query_operation=(
                    retrieval_query_operation[:, start_step:]
                    if retrieval_query_operation is not None
                    else None
                ),
                retrieval_query_steps=(
                    tuple(
                        step - start_step
                        for step in (retrieval_query_steps or ())
                        if step >= start_step
                    )
                    if retrieval_query_entity_ids is not None
                    else None
                ),
                collect_kv_records=self.workspace_kv_memory is not None,
                parallel_scan_allowed=(
                    (self.allocator is None or self.allocator_use_prob <= 0.0)
                    and self.workspace_kv_memory is None
                ),
            )
            if self.workspace_kv_memory is not None:
                (
                    broadcast_delta,
                    workspace_state,
                    workspace_kv_write_records,
                    workspace_kv_write_mask,
                ) = workspace_result
                workspace_kv_write_records = (
                    workspace_kv_write_records,
                    workspace_kv_write_mask,
                )
            else:
                broadcast_delta, workspace_state = workspace_result
            H = base.clone()
            # The workspace returns a selected, broadcast-enriched MoE delta
            # whose candidate inputs have already been residual-scaled, just
            # like the ordinary final MoE block's routed delta.
            if self.workspace_adaptive is not None:
                self.workspace_adaptive.eval_bypass = self.workspace_adaptive_eval_bypass
                adaptive_delta = self.workspace_adaptive(
                    base[:, start_step:],
                    specialists,
                    route_indices[:, start_step:],
                    route_weights[:, start_step:],
                    broadcast_delta,
                    valid_mask=(
                        sequence_valid_mask[:, start_step:]
                        if sequence_valid_mask is not None
                        else None
                    ),
                    selected_specialists_only=selected_specialists_only,
                )
                H[:, start_step:] = base[:, start_step:] + broadcast_delta + adaptive_delta
            else:
                H[:, start_step:] = base[:, start_step:] + broadcast_delta
            normalize_backbone_output = getattr(final_stage, "normalize_output", None)
            if callable(normalize_backbone_output):
                # forward_with_specialists exposes the pre-normalized final
                # residual stream so the workspace delta is combined in the
                # same feature space. Normalize only after that combination,
                # matching the ordinary backbone forward path.
                H = normalize_backbone_output(H)
            observe_tensor("split_graph.h_after_workspace", H)
            observe_numeric_tree("backbone.workspace_output", H)
        else:
            needs_prediction_features = (
                return_backbone_features
                or self.sgr_write_salience_enabled
                or workspace_error_consumer
            )
            forward_with_intermediate = getattr(self.backbone, "forward_with_intermediate", None)
            if inter_layer_memory_enabled:
                if not callable(getattr(self.backbone, "forward_with_inter_layer_memory", None)):
                    raise ValueError(
                        "inter-layer reads require KV/delta memory and a supported parallel backbone"
                    )
                H = self.backbone.forward_with_inter_layer_memory(
                    input,
                    inter_layer_read=inject_inter_layer_read,
                    inter_layer_read_every_block=inter_layer_memory_every_block,
                    token_mask=sequence_valid_mask,
                    intermediate_observer=(
                        observe_prediction_features if needs_prediction_features else None
                    ),
                    input_token_ids=input_token_ids,
                    input_valid_mask=input_valid_mask,
                )
                inter_layer_memory_read_done = True
            elif needs_prediction_features and callable(forward_with_intermediate):
                H = forward_with_intermediate(
                    input,
                    token_mask=sequence_valid_mask,
                    intermediate_observer=observe_prediction_features,
                    input_token_ids=input_token_ids,
                    input_valid_mask=input_valid_mask,
                )
            else:
                if not needs_prediction_features and not isinstance(self.backbone, nn.Sequential):
                    H = run_backbone_stage(self.backbone, input)
                else:
                    backbone_stages = (
                        list(self.backbone)
                        if isinstance(self.backbone, nn.Sequential)
                        else [self.backbone]
                    )
                    H = input
                    for stage_index, stage in enumerate(backbone_stages):
                        H = run_backbone_stage(stage, H)
                        if stage_index == 0 and needs_prediction_features:
                            prediction_features = H
                            compute_prediction_error(prediction_features)

        # The Phase 1 prediction head is intended to read block 0 so its
        # signal can later be injected between parallel backbone blocks.
        # Capture that stage output without changing the default return API.
        backbone_features = None
        if return_backbone_features:
            # With a single stage, its output is also the final backbone
            # representation. Otherwise use block 0's output, the planned
            # inter-layer source for the later error-injection phase.
            backbone_features = prediction_features if prediction_features is not None else H

        state: tuple[Any, Any, Any]
        if self.sequence_memory_enabled:
            assert self.sequence_memory is not None
            if inter_layer_memory_read_done:
                memory_states = inter_layer_memory_states
                memory_read = inter_layer_memory_read
            else:
                memory_state = None
                if mhx is not None and len(mhx) > 0:
                    memory_state = mhx[0]
                if memory_state is None or reset_experience:
                    memory_state = self.sequence_memory.reset_state(B, device=device)
                memory_features = H[:, start_step:]
                if pass_through_memory:
                    memory_read, memory_state, _aux = self.sequence_memory(
                        memory_features, state=memory_state, lag=self.memory_read_lag
                    )
                else:
                    memory_read = torch.zeros_like(memory_features)
                memory_states = [memory_state]
            assert memory_read is not None
            # The adapter in each sequence memory is zero-initialized, so the
            # initial output is exactly the backbone-only path. Reads are
            # applied after the parallel controller and never fed back into
            # its timestep recurrence.
            if inter_layer_memory_read_done:
                output = H[:, start_step:].transpose(0, 1)
            else:
                output = (memory_features + memory_read).transpose(0, 1)
            last_read = memory_read[:, -1] if memory_read.shape[1] else None
            if self.workspace_kv_memory is not None:
                if _workspace_kv_replay_records is None:
                    if workspace_kv_write_records is None:
                        raise RuntimeError(
                            "workspace-to-KV path did not receive committed workspace records"
                        )
                    # Warm-up pass records the causal workspace transitions.
                    # Replay the original episode from its original state so
                    # the ordinary KV histories are not double-written. The
                    # replay's lag-1 workspace channel exposes only earlier
                    # warm-up records to each token at every block boundary.
                    return self.forward(
                        input,
                        hx=original_hx,
                        reset_experience=reset_experience,
                        pass_through_memory=pass_through_memory,
                        combiner_skip_stages=combiner_skip_stages,
                        start_step=start_step,
                        sequence_valid_mask=sequence_valid_mask,
                        prediction_valid_mask=prediction_valid_mask,
                        entity_ids=entity_ids,
                        entity_write_mask=entity_write_mask,
                        workspace_match_entity_ids=workspace_match_entity_ids,
                        workspace_match_write_mask=workspace_match_write_mask,
                        pair_swap_entity_ids=pair_swap_entity_ids,
                        pair_swap_mask=pair_swap_mask,
                        pair_swap_steps=pair_swap_steps,
                        permutation_query_kind=permutation_query_kind,
                        permutation_query_ids=permutation_query_ids,
                        permutation_query_steps=permutation_query_steps,
                        state_supervision_entity_ids=state_supervision_entity_ids,
                        state_supervision_mask=state_supervision_mask,
                        state_supervision_steps=state_supervision_steps,
                        nth_farthest_vector_entity_ids=nth_farthest_vector_entity_ids,
                        nth_farthest_vector_mask=nth_farthest_vector_mask,
                        nth_farthest_vector_steps=nth_farthest_vector_steps,
                        nth_farthest_query_candidate_ids=nth_farthest_query_candidate_ids,
                        nth_farthest_query_candidate_mask=nth_farthest_query_candidate_mask,
                        nth_farthest_query_vectors=nth_farthest_query_vectors,
                        nth_farthest_query_ranks=nth_farthest_query_ranks,
                        nth_farthest_query_steps=nth_farthest_query_steps,
                        retrieval_value_steps=retrieval_value_steps,
                        retrieval_value_entity_ids=retrieval_value_entity_ids,
                        retrieval_value_mask=retrieval_value_mask,
                        retrieval_query_entity_ids=retrieval_query_entity_ids,
                        retrieval_query_mask=retrieval_query_mask,
                        retrieval_query_operation=retrieval_query_operation,
                        retrieval_query_steps=retrieval_query_steps,
                        timespans=timespans,
                        return_backbone_features=return_backbone_features,
                        return_prediction_logits=return_prediction_logits,
                        _workspace_kv_replay_records=workspace_kv_write_records,
                        _workspace_kv_base_state=workspace_kv_state,
                    )
                if workspace_kv_write_records is None:
                    raise RuntimeError("workspace-to-KV replay failed to collect committed records")
                records, commit_mask = workspace_kv_write_records
                if pass_through_memory:
                    workspace_kv_state = self.workspace_kv_memory.append(
                        records, commit_mask, workspace_kv_state
                    )
                else:
                    commit_mask = torch.zeros_like(commit_mask)
                committed_count = commit_mask.sum().float()
                commit_fraction = (
                    commit_mask.float().mean() if commit_mask.numel() else committed_count
                )
                assert workspace_kv_state is not None
                history_records = workspace_kv_state.valid.sum(dim=-1).float().mean()
                read_rms = (
                    torch.stack(workspace_kv_read_rms).mean()
                    if workspace_kv_read_rms
                    else records.new_zeros((), dtype=torch.float32)
                )
                self.workspace_kv_diagnostics = {
                    "workspace_kv_commit_fraction": commit_fraction.detach(),
                    "workspace_kv_committed_records": committed_count.detach(),
                    "workspace_kv_history_records": history_records.detach(),
                    "workspace_kv_read_rms": read_rms.detach(),
                }
            if self.workspace is not None:
                chx = {"_initium_workspace_state": workspace_state}
                if workspace_match_keys is not None:
                    chx["_initium_workspace_match_keys"] = workspace_match_keys
                if self.workspace_kv_memory is not None:
                    chx["_initium_workspace_kv_state"] = workspace_kv_state
            state = (chx, memory_states, last_read)
            self._carry_out = _detach_state_tree(
                {"chx": chx, "mhx": memory_states, "last_read": last_read}
            )
            if return_backbone_features:
                assert backbone_features is not None
                if return_prediction_logits:
                    return output, state, backbone_features, prediction_logits
                return output, state, backbone_features
            if return_prediction_logits:
                return output, state, prediction_logits
            return output, state

        if not self.dnc_enabled:
            # General-purpose split-graph backbone mode: the parallel
            # backbone (and optional MoE/workspace path above) is the model.
            # There is no memory reset, combiner, read/write loop, or DNC
            # output projection on this path.
            if not self.sequence_memory_enabled:
                output = H[:, start_step:].transpose(0, 1)
            if self.workspace is not None:
                chx = {"_initium_workspace_state": workspace_state}
                if workspace_match_keys is not None:
                    chx["_initium_workspace_match_keys"] = workspace_match_keys
                if self.workspace_kv_memory is not None:
                    chx["_initium_workspace_kv_state"] = workspace_kv_state
            elif self.parallel_workspace is not None:
                chx = {"_initium_workspace_state": workspace_state}
                if self.workspace_kv_memory is not None:
                    chx["_initium_workspace_kv_state"] = workspace_kv_state
                if moe_workspace_states:
                    chx["_initium_moe_workspace_states"] = moe_workspace_states
            elif moe_workspace_states:
                chx = {"_initium_moe_workspace_states": moe_workspace_states}
            else:
                chx = None
            state = (
                chx,
                memory_states if self.sequence_memory_enabled else None,
                last_read if self.sequence_memory_enabled else None,
            )
            self._carry_out = _detach_state_tree(
                {"chx": chx, "mhx": state[1], "last_read": last_read}
            )
            if return_backbone_features:
                assert backbone_features is not None
                if return_prediction_logits:
                    return output, state, backbone_features, prediction_logits
                return output, state, backbone_features
            if return_prediction_logits:
                return output, state, prediction_logits
            return output, state

        # ---- memory hidden-state init (byte-identical convention to
        # dnc.DNC._init_hidden / MambaDNC._init_hidden's memory branch) ---
        if mhx is None:
            mhx = [self.memories[0].reset(B, erase=reset_experience)]
        else:
            if len(mhx) == 0 or mhx[0] is None:
                mhx = [self.memories[0].reset(B, erase=reset_experience)]
            else:
                mhx = [self.memories[0].reset(B, mhx[0], erase=reset_experience)]
        mem_state = mhx[0]
        observe_numeric_tree("memory.state.initial", mem_state)

        if last_read is None:
            read_vec = torch.zeros(B, self.w * self.r, device=device, dtype=H.dtype)
        else:
            read_vec = last_read

        # ---- (b) SEQUENTIAL ADDRESSING STEP ----------------------------
        # The only sequential part left: a cheap per-timestep combine
        # (h_t, read_{t-1}) -> xi_t, followed by the existing
        # Memory.forward() call (already-sequential, already-cheap
        # relative to a full backbone block -- this project never made
        # Memory itself parallel, it only ever removed the BACKBONE from
        # the sequential critical path). Preserves the "read now, decide
        # next hop immediately" loop exactly, per-step.
        # v11: local per-episode state for the controller combiner, if
        # active -- analogous to mem_state above, NOT threaded through chx
        # (chx stays "unused, pass through untouched" per this class's
        # existing convention, since every call site in this project
        # constructs fresh episodes with reset_experience=True). If chx was
        # given (e.g. a future caller that does want continuity), reuse it
        # as the starting state instead of a fresh zero-init.
        combiner_hx = None
        if self.combiner_mode == "controller":
            assert self.combiner_wrapper is not None
            combiner_hx = (
                combiner_hx_in
                if combiner_hx_in is not None
                else self.combiner_wrapper.init_state(B, device=device, dtype=H.dtype)
            )

        outputs = []
        for t in range(start_step, T):
            if numeric_context is not None:
                numeric_context.set_time_index(t)
            h_t = H[:, t, :]  # (B, hidden_size)
            observe_numeric_tree("backbone.timestep", h_t)
            observe_numeric_tree("memory.read.previous", read_vec)
            observe_tensor("split_graph.backbone_source", h_t)
            observe_tensor("split_graph.read_source", read_vec)

            if self.combiner_mode == "controller":
                assert self.combiner_wrapper is not None
                _cfc_multi_source = (
                    self.combiner_variant == "cfc"
                    and getattr(self.combiner_wrapper, "moe_source_dims", None) is not None
                )
                if _cfc_multi_source:
                    # Call the nn.Module entry point so registered segment
                    # diagnostics observe the CfC combiner boundary.
                    xi_out, combiner_hx = self.combiner_wrapper([h_t, read_vec], combiner_hx)
                else:
                    combiner_in = torch.cat([h_t, read_vec], dim=-1).unsqueeze(
                        1
                    )  # (B, 1, hidden+read)
                    observe_numeric_tree("controller.input.concatenated", combiner_in)
                    if combiner_skip_stages is not None:
                        xi_out, combiner_hx = self.combiner_wrapper(
                            combiner_in, combiner_hx, skip_stages=combiner_skip_stages
                        )
                    else:
                        xi_out, combiner_hx = self.combiner_wrapper(combiner_in, combiner_hx)
                # Accumulate the single graph-level residual in fp32. The
                # backbone and controller may run under autocast; adding two
                # near-limit fp16 activations here can overflow before the
                # DNC's fp32 memory path gets a chance to process the input.
                xi_t = h_t.float() + xi_out.squeeze(1).float()
                observe_numeric_tree("controller.output.residual", xi_out)
                observe_numeric_tree("memory.input.xi_t", xi_t)
            elif self.combine_reads:
                assert self.combiner is not None
                xi_t = h_t + self.combiner(torch.cat([h_t, read_vec], dim=-1))
            else:
                # Built-in ablation (see module docstring): addressing
                # never sees any read vector at all.
                xi_t = h_t

            if pass_through_memory:
                observe_tensor("split_graph.dnc_input", xi_t)
                if prediction_error is not None and self.sgr_write_salience_enabled:
                    read_vec, mem_state = self.memories[0].forward_with_prediction_error(
                        xi_t, mem_state, prediction_error[:, t]
                    )
                else:
                    read_vec, mem_state = self.memories[0](xi_t, mem_state)
                observe_numeric_tree("memory.state.output", mem_state)
                observe_numeric_tree("memory.read.output", read_vec)
                read_vec = read_vec.reshape(
                    B, -1
                )  # dnc.memory.Memory returns (B, r, w) unflattened
            else:
                # LB-9/Concept 6 functional-usage check: skip memory read
                # AND write for this timestep, matching every other
                # controller's ablate_memory contract in this project.
                read_vec = torch.zeros(B, self.w * self.r, device=device, dtype=H.dtype)

            assert self.output is not None
            step_out = self.output(torch.cat([xi_t, read_vec], dim=-1))  # (B, input_size)
            observe_numeric_tree("model.step_output", step_out)
            outputs.append(step_out)

        if self.combiner_mode == "controller":
            chx = combiner_hx  # v11: expose the controller combiner's final state, same
            # convention as mem_state -> mhx just above

        if self.workspace is not None:
            chx = {
                "_initium_workspace_state": workspace_state,
                "_initium_combiner_state": (
                    combiner_hx if self.combiner_mode == "controller" else combiner_hx_in
                ),
            }
            if workspace_match_keys is not None:
                chx["_initium_workspace_match_keys"] = workspace_match_keys

        mhx = [mem_state]
        output = torch.stack(outputs, dim=0)  # (T, B, input_size)

        state = (chx, mhx, read_vec)
        if return_backbone_features:
            assert backbone_features is not None
            if return_prediction_logits:
                return output, state, backbone_features, prediction_logits
            return output, state, backbone_features
        if return_prediction_logits:
            return output, state, prediction_logits
        return output, state
