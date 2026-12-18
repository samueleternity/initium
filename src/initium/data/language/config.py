"""Explicit, serializable configuration for the language/world-state run."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class LossWeights:
    text: float = 1.0
    same_state: float = 0.1
    transition: float = 0.1
    logic: float = 0.1
    dialogue: float = 0.25
    workspace_kv: float = 0.0

    def __post_init__(self):
        values = asdict(self)
        if any(not math.isfinite(value) or value < 0 for value in values.values()):
            raise ValueError("loss weights must be finite and nonnegative")
        if not any(value > 0 for value in values.values()):
            raise ValueError("at least one objective loss weight must be positive")


@dataclass(frozen=True)
class ArchitectureConfig:
    """The requested split-graph Mamba1 + parallel dense workspace candidate."""

    split_graph: bool = True
    split_graph_variant: str = "mamba1"
    split_graph_num_blocks: int = 4
    split_graph_activation_checkpointing: bool = False
    mamba_d_state: int = 16
    mamba_d_conv: int = 4
    mamba_expand: int = 2
    memory_type: str = "none"
    memory_heads: int = 4
    memory_dk: int = 64
    memory_dv: int = 64
    memory_read_lag: int = 1
    memory_inter_layer_read: bool = False
    memory_inter_layer_read_every_block: bool = False
    memory_inter_layer_read_scale: float = 0.1
    memory_topk: int | None = None
    memory_position: str = "none"
    memory_chunked_recompute: bool = False
    memory_attention_chunk_size: int = 128
    workspace_write_to_kv: bool = False
    workspace_kv_read_scale: float = 0.1
    workspace_token_id_input: bool = True
    workspace_parallel_dense: bool = True
    workspace_block_index: int = 1
    workspace_num_slots: int = 128
    workspace_write_topk: int = 2
    workspace_moe_broadcast_blocks: tuple[int, ...] = ()
    workspace_moe_update_mode: str = "recurrent"
    workspace_moe_compile_recurrence: bool = False
    workspace_moe_training_diagnostics: bool = False
    workspace_moe_num_experts: int = 8
    workspace_moe_top_k: int = 1
    workspace_moe_capacity_factor: float = 1.5
    workspace_moe_load_balance_alpha: float = 0.01
    workspace_moe_residual_scale: float = 1.0
    modulation_interlayer_refresh: bool = False
    workspace_key_dim: int = 64
    workspace_scan_chunk: int = 32
    workspace_readback_prediction_lambda: float = 0.0
    workspace_read_before_write: bool = False
    workspace_retrieval_lambda: float = 0.0
    workspace_retrieval_mode: str = "lag"
    workspace_retrieval_min_lag: int = 8
    workspace_retrieval_max_lag: int = 128
    workspace_retrieval_queries: int = 8
    workspace_retrieval_negatives: int = 31
    workspace_retrieval_temperature: float = 0.1
    workspace_ignition: bool = False
    workspace_ignition_rate: float = 0.1
    workspace_ignition_lambda: float = 0.1
    workspace_recurrent_feedback: bool = False
    workspace_ignition_feedback_only: bool = False
    workspace_reader_conditioned_ignition: bool = False
    workspace_feedback_broadcast_blocks: tuple[int, ...] = ()
    workspace_competition: bool = False
    workspace_competition_blocks: tuple[int, ...] = ()
    workspace_competition_top_k: int = 0
    workspace_intermediate_write_stages: tuple[tuple[int, ...], ...] = ()
    workspace_broadcast_blocks: tuple[int, ...] = ()
    modulation: bool = True
    modulation_targets: tuple[str, ...] = ("dt",)
    modulation_blocks: tuple[int, ...] = (3,)
    modulation_source: str = "workspace"
    modulation_rank: int = 32
    modulation_alphas: dict[str, float] = field(
        default_factory=lambda: {
            "dt": 0.5,
            "a": 0.5,
            "B": 0.3,
            "C": 0.3,
            "D": 0.3,
        }
    )
    modulation_lambda: float = 0.0
    modulation_temporal_lambda: float = 0.0
    modulation_lr_scale: float = 1.0
    modulation_responsiveness_max_log_gain: float = 0.5
    modulation_responsiveness_lambda: float = 0.0
    modulation_alpha_warmup_steps: int = 3000
    neuromod_combine: tuple[str, ...] = ("plasticity", "gate", "consolidation", "responsiveness")
    neuromod: str = "off"
    neuromod_groups: tuple[str, ...] = ("backbone", "moe", "workspace", "modulation", "task_head")
    neuromod_retention_control: bool = True
    neuromod_loss_outlier_gating: bool = True
    neuromod_consolidation_lambda: float = 0.1
    neuromod_range: float = 2.0
    neuromod_every: int = 50
    neuromod_slew: float = 0.05
    neuromod_clip_rate_threshold: float = 0.95
    neuromod_seed: int = 0
    neuromod_gate_kappa: float = 2.0
    fp32: bool = True
    total_steps: int = 130_000
    checkpoint_every: int = 5_000
    consolidation_anchor_every: int = 5_000
    seed: int = 0

    def __post_init__(self):
        if not self.split_graph or self.split_graph_variant != "mamba1":
            raise ValueError("the language model assembly requires split-graph Mamba1")
        if self.split_graph_num_blocks < 1 or self.workspace_block_index < 0:
            raise ValueError(
                "split-graph block count must be positive and workspace block nonnegative"
            )
        if (
            self.workspace_parallel_dense
            and self.split_graph_num_blocks <= self.workspace_block_index + 1
        ):
            raise ValueError("parallel workspace requires blocks after workspace_block_index")
        if min(self.workspace_num_slots, self.workspace_key_dim, self.workspace_scan_chunk) < 1:
            raise ValueError("workspace dimensions and scan chunk must be positive")
        if not 0 <= self.workspace_write_topk <= self.workspace_num_slots:
            raise ValueError("workspace write top-k must be between zero and the slot count")
        if (
            min(self.workspace_moe_num_experts, self.workspace_moe_top_k) < 1
            or self.workspace_moe_num_experts < 4
            or self.workspace_moe_top_k > self.workspace_moe_num_experts
            or not math.isfinite(self.workspace_moe_capacity_factor)
            or self.workspace_moe_capacity_factor <= 0
            or not math.isfinite(self.workspace_moe_load_balance_alpha)
            or self.workspace_moe_load_balance_alpha < 0
            or not math.isfinite(self.workspace_moe_residual_scale)
            or self.workspace_moe_residual_scale < 0
        ):
            raise ValueError("invalid MoE workspace expert/routing configuration")
        if any(
            index < 0 or index >= self.split_graph_num_blocks
            for index in self.workspace_moe_broadcast_blocks
        ):
            raise ValueError("MoE workspace broadcast blocks must be inside the backbone")
        if self.workspace_moe_broadcast_blocks and not self.workspace_num_slots:
            raise ValueError("MoE workspace broadcast requires positive workspace slots")
        if self.workspace_moe_compile_recurrence and not self.workspace_moe_broadcast_blocks:
            raise ValueError("compiled recurrence requires MoE workspace broadcast blocks")
        if self.workspace_moe_update_mode not in ("recurrent", "parallel_affine"):
            raise ValueError("MoE workspace update mode must be recurrent or parallel_affine")
        if self.workspace_moe_compile_recurrence and self.workspace_moe_update_mode != "recurrent":
            raise ValueError("compiled recurrence is only available with recurrent MoE workspace")
        if (
            self.workspace_parallel_dense
            and self.workspace_block_index in self.workspace_moe_broadcast_blocks
        ):
            raise ValueError("the dense workspace block cannot also be a MoE broadcast block")
        if (
            not math.isfinite(self.workspace_readback_prediction_lambda)
            or self.workspace_readback_prediction_lambda < 0
        ):
            raise ValueError("workspace readback prediction weight must be finite and nonnegative")
        if (
            not math.isfinite(self.workspace_retrieval_lambda)
            or self.workspace_retrieval_lambda < 0
            or self.workspace_retrieval_mode not in {"lag", "content", "key_value"}
            or min(
                self.workspace_retrieval_min_lag,
                self.workspace_retrieval_queries,
                self.workspace_retrieval_negatives,
            )
            < 1
            or self.workspace_retrieval_max_lag <= self.workspace_retrieval_min_lag
            or not math.isfinite(self.workspace_retrieval_temperature)
            or self.workspace_retrieval_temperature <= 0
        ):
            raise ValueError("invalid workspace retrieval objective settings")
        if (
            any(
                b <= self.workspace_block_index or b >= self.split_graph_num_blocks
                for b in self.workspace_broadcast_blocks
            )
            or not 0.0 < self.workspace_ignition_rate < 1.0
            or self.workspace_ignition_lambda < 0
            or (
                (self.workspace_broadcast_blocks or self.workspace_ignition)
                and not self.workspace_parallel_dense
            )
        ):
            raise ValueError("invalid workspace ignition/broadcast settings")
        if self.workspace_recurrent_feedback and (
            not self.workspace_ignition
            or not self.workspace_broadcast_blocks
            or self.workspace_moe_broadcast_blocks
        ):
            raise ValueError(
                "recurrent workspace feedback requires ignition and dense readers, "
                "and is not compatible with MoE workspace broadcasting"
            )
        if self.workspace_ignition_feedback_only and not self.workspace_recurrent_feedback:
            raise ValueError("feedback-only ignition requires recurrent workspace feedback")
        if self.workspace_reader_conditioned_ignition and (
            not self.workspace_ignition_feedback_only
            or not self.workspace_recurrent_feedback
            or not self.workspace_ignition
        ):
            raise ValueError(
                "reader-conditioned ignition requires ignition with recurrent feedback-only gating"
            )
        if self.workspace_feedback_broadcast_blocks and (
            not self.workspace_recurrent_feedback
            or len(set(self.workspace_feedback_broadcast_blocks))
            != len(self.workspace_feedback_broadcast_blocks)
            or any(
                b not in self.workspace_broadcast_blocks
                for b in self.workspace_feedback_broadcast_blocks
            )
        ):
            raise ValueError(
                "feedback broadcast blocks must be unique dense readers and require "
                "recurrent workspace feedback"
            )
        if not self.workspace_competition and self.workspace_competition_blocks:
            raise ValueError(
                "workspace competition source blocks require competition to be enabled"
            )
        if self.workspace_competition and (
            not self.workspace_parallel_dense
            or len(self.workspace_competition_blocks) < 2
            or len(set(self.workspace_competition_blocks)) != len(self.workspace_competition_blocks)
            or any(
                b < 0 or b > self.workspace_block_index for b in self.workspace_competition_blocks
            )
            or not 0 <= self.workspace_competition_top_k <= len(self.workspace_competition_blocks)
        ):
            raise ValueError("invalid dense writer competition settings")
        previous_stage_end = self.workspace_block_index
        seen_stage_blocks = set(self.workspace_competition_blocks)
        for stage in self.workspace_intermediate_write_stages:
            if (
                not self.workspace_competition
                or not self.workspace_parallel_dense
                or len(stage) < 2
                or len(set(stage)) != len(stage)
                or any(b <= previous_stage_end or b >= self.split_graph_num_blocks for b in stage)
                or any(b in seen_stage_blocks for b in stage)
                or (
                    self.workspace_competition_top_k
                    and self.workspace_competition_top_k > len(stage)
                )
            ):
                raise ValueError("invalid intermediate workspace writer stage")
            stage_end = max(stage)
            if not any(
                previous_stage_end < b <= stage_end for b in self.workspace_broadcast_blocks
            ):
                raise ValueError(
                    "each intermediate writer stage must follow a reader of the prior workspace"
                )
            if not any(b > stage_end for b in self.workspace_broadcast_blocks):
                raise ValueError("each intermediate writer stage needs a later workspace reader")
            previous_stage_end = stage_end
            seen_stage_blocks.update(stage)
        if self.workspace_intermediate_write_stages and (
            self.workspace_ignition or self.workspace_recurrent_feedback
        ):
            raise ValueError(
                "intermediate writer stages are currently evaluated without ignition feedback"
            )
        if self.memory_type not in {"none", "kv"}:
            raise ValueError("language training supports memory_type none or kv")
        if min(self.memory_heads, self.memory_dk, self.memory_dv) < 1:
            raise ValueError("KV memory dimensions must be positive")
        if self.memory_read_lag not in (0, 1):
            raise ValueError("KV memory read lag must be 0 or 1")
        if self.memory_topk is not None and self.memory_topk < 1:
            raise ValueError("KV memory top-k must be positive")
        if self.memory_attention_chunk_size < 1:
            raise ValueError("memory attention chunk size must be positive")
        if self.memory_chunked_recompute and self.memory_type != "kv":
            raise ValueError("chunked KV attention requires memory_type='kv'")
        if self.memory_position not in {"none", "rope"}:
            raise ValueError("KV memory position must be none or rope")
        if self.memory_position == "rope" and self.memory_type != "kv":
            raise ValueError("RoPE memory positions require memory_type='kv'")
        if self.memory_topk is not None and self.memory_type != "kv":
            raise ValueError("KV memory top-k requires memory_type='kv'")
        interlayer_memory_enabled = (
            self.memory_inter_layer_read or self.memory_inter_layer_read_every_block
        )
        if self.memory_inter_layer_read and self.memory_inter_layer_read_every_block:
            raise ValueError("choose single-boundary or every-block KV reads, not both")
        if interlayer_memory_enabled and self.memory_type != "kv":
            raise ValueError("inter-layer memory reads require memory_type='kv'")
        if interlayer_memory_enabled and self.split_graph_num_blocks < 2:
            raise ValueError("inter-layer KV reads require at least two backbone blocks")
        if (
            not math.isfinite(self.memory_inter_layer_read_scale)
            or self.memory_inter_layer_read_scale < 0
        ):
            raise ValueError("inter-layer KV read scale must be finite and nonnegative")
        if not math.isfinite(self.workspace_kv_read_scale) or self.workspace_kv_read_scale < 0:
            raise ValueError("workspace KV read scale must be finite and nonnegative")
        if self.workspace_write_to_kv and not (
            self.workspace_parallel_dense
            and self.memory_type == "kv"
            and self.memory_inter_layer_read_every_block
            and bool(self.workspace_broadcast_blocks)
        ):
            raise ValueError(
                "workspace-to-KV requires parallel dense workspace, KV memory, and "
                "inter-layer reads after every block with at least one configured reader"
            )
        if not self.workspace_token_id_input:
            raise ValueError("language model assembly requires workspace token-ID input")
        if not self.fp32:
            raise ValueError("the standalone language trainer currently supports FP32 only")
        if self.modulation and not (
            self.workspace_parallel_dense or self.workspace_moe_broadcast_blocks
        ):
            raise ValueError("modulation requires a parallel dense or MoE broadcast workspace")
        if self.modulation and not self.modulation_targets:
            raise ValueError("enabled modulation requires at least one target")
        if (
            min(
                self.total_steps,
                self.checkpoint_every,
                self.consolidation_anchor_every,
                self.neuromod_every,
            )
            < 1
        ):
            raise ValueError(
                "training/checkpoint/consolidation/neuromodulator intervals must be positive"
            )
        if (
            not math.isfinite(self.neuromod_range)
            or self.neuromod_range < 1
            or not math.isfinite(self.neuromod_slew)
            or self.neuromod_slew < 0
        ):
            raise ValueError("neuromodulator range must be >=1 and slew nonnegative")
        if (
            not math.isfinite(self.neuromod_clip_rate_threshold)
            or not 0.0 <= self.neuromod_clip_rate_threshold <= 1.0
        ):
            raise ValueError("neuromodulator clipped-rate threshold must be in [0, 1]")
        if self.neuromod_consolidation_lambda < 0:
            raise ValueError("consolidation lambda must be nonnegative")
        valid_arms = {"lr", "plasticity", "gate", "consolidation", "responsiveness", "random"}
        unknown = set(self.neuromod_combine) - valid_arms
        if unknown:
            raise ValueError(f"unknown neuromodulation arms: {sorted(unknown)}")
        if "random" in self.neuromod_combine and len(self.neuromod_combine) > 1:
            raise ValueError("random neuromodulation cannot be combined with signal-driven arms")
        effective_arms = set(self.neuromod_combine)
        if self.neuromod != "off":
            effective_arms.add(self.neuromod)
        if "random" in effective_arms and len(effective_arms) > 1:
            raise ValueError("random neuromodulation cannot be combined with signal-driven arms")
        if self.neuromod_retention_control and "plasticity" not in effective_arms:
            raise ValueError("retention control requires the plasticity arm")
        if "responsiveness" in effective_arms and not self.modulation:
            raise ValueError("neuromod responsiveness requires modulation")
        if min(self.mamba_d_state, self.mamba_d_conv, self.mamba_expand, self.modulation_rank) < 1:
            raise ValueError(
                "Mamba state/convolution/expansion and modulation rank must be positive"
            )
        if self.modulation_alpha_warmup_steps < 0:
            raise ValueError("modulation alpha warmup steps must be nonnegative")
        if self.modulation_source not in ("workspace", "backbone", "static"):
            raise ValueError("unsupported modulation source")
        if any(target not in ("dt", "a", "B", "C", "D") for target in self.modulation_targets):
            raise ValueError("unsupported modulation target")
        if self.modulation and (
            not self.modulation_blocks
            or max(self.modulation_blocks) >= self.split_graph_num_blocks
            or (
                not self.modulation_interlayer_refresh
                and min(self.modulation_blocks) <= self.workspace_block_index
            )
        ):
            raise ValueError("modulation blocks must be after workspace block and inside backbone")
        if self.neuromod not in {
            "off",
            "lr",
            "plasticity",
            "gate",
            "responsiveness",
            "consolidation",
            "random",
        }:
            raise ValueError("unsupported neuromodulator mode")
        if (
            not math.isfinite(self.neuromod_gate_kappa)
            or self.neuromod_gate_kappa <= 0
            or not math.isfinite(self.modulation_lr_scale)
            or self.modulation_lr_scale <= 0
        ):
            raise ValueError("neuromodulator gate kappa and modulation LR scale must be positive")
        if (
            not math.isfinite(self.modulation_responsiveness_max_log_gain)
            or self.modulation_responsiveness_max_log_gain <= 0
            or not math.isfinite(self.modulation_responsiveness_lambda)
            or self.modulation_responsiveness_lambda < 0
        ):
            raise ValueError("responsiveness gain must be positive and its penalty nonnegative")
        valid_groups = {"backbone", "moe", "workspace", "modulation", "task_head"}
        if not self.neuromod_groups or set(self.neuromod_groups) - valid_groups:
            raise ValueError("unknown neuromodulator parameter group")
        if any(not math.isfinite(value) or value < 0 for value in self.modulation_alphas.values()):
            raise ValueError("modulation alpha values must be nonnegative")
        if any(self.modulation_alphas.get(target, 0.3) > 0.5 for target in ("B", "C", "D")):
            raise ValueError("B/C/D modulation alphas must be <= 0.5 to keep 1+delta positive")
        if (
            any(
                not math.isfinite(value)
                for value in (self.modulation_lambda, self.modulation_temporal_lambda)
            )
            or min(self.modulation_lambda, self.modulation_temporal_lambda) < 0
        ):
            raise ValueError("modulation regularization weights must be nonnegative")

    @property
    def effective_neuromod_arms(self) -> tuple[str, ...]:
        arms = set(self.neuromod_combine)
        if self.neuromod != "off":
            arms.add(self.neuromod)
        return tuple(sorted(arms))


@dataclass(frozen=True)
class LanguageRunConfig:
    schema_version: int = 1
    tokenizer_path: str = "tokenizer/tokenizer.json"
    vocab_size: int = 32_000
    max_sequence_tokens: int = 2_048
    shard_tokens: int = 1_000_000
    seed: int = 0
    hidden_size: int = 512
    batch_size: int = 16
    learning_rate: float = 3e-4
    minimum_learning_rate: float = 3e-5
    lr_schedule: str = "warmup_stable_decay"
    lr_decay_steps: int = 10_000
    lr_decay_start_step: int | None = None
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    accum_steps: int = 1
    weight_decay: float = 0.1
    warmup_steps: int = 1_000
    evaluate_every: int = 1_000
    evaluation_batches: int = 8
    max_grad_norm: float = 3.0
    adaptive_grad_clip_factor: float | None = None
    log_every: int = 20
    fixed_evaluation_batches: int = 128
    workspace_diagnostic_every: int = 5_000
    best_min_improvement: float = 0.005
    ema_decay: float = 0.999
    workspace_kv_retrieval_weight: float = 0.1
    workspace_kv_candidate_answer_weight: float = 0.0
    workspace_kv_direct_answer_weight: float = 0.0
    objective_sampling_weights: dict[str, float] = field(
        default_factory=lambda: {
            "text": 0.70,
            "same_state": 0.10,
            "transition": 0.10,
            "logic": 0.05,
            "dialogue": 0.05,
            "workspace_kv": 0.0,
        }
    )
    loss_weights: LossWeights = field(default_factory=LossWeights)
    architecture: ArchitectureConfig = field(default_factory=ArchitectureConfig)

    def __post_init__(self):
        if self.vocab_size < 320 or self.max_sequence_tokens < 2 or self.shard_tokens < 2:
            raise ValueError("vocab_size, max_sequence_tokens, and shard_tokens are too small")
        if (
            min(
                self.hidden_size,
                self.batch_size,
                self.evaluate_every,
                self.evaluation_batches,
                self.fixed_evaluation_batches,
                self.workspace_diagnostic_every,
                self.log_every,
            )
            < 1
        ):
            raise ValueError("model, batch, evaluation, and logging dimensions must be positive")
        if (
            not math.isfinite(self.learning_rate)
            or not math.isfinite(self.minimum_learning_rate)
            or not math.isfinite(self.weight_decay)
            or not math.isfinite(self.max_grad_norm)
            or min(self.learning_rate, self.minimum_learning_rate) <= 0
            or self.minimum_learning_rate > self.learning_rate
            or self.weight_decay < 0
            or self.max_grad_norm <= 0
            or self.warmup_steps < 0
        ):
            raise ValueError("learning rates must be positive and weight decay nonnegative")
        if self.lr_schedule not in ("cosine", "warmup_stable_decay"):
            raise ValueError("lr_schedule must be cosine or warmup_stable_decay")
        if self.lr_decay_steps < 1 or (
            self.lr_decay_start_step is not None and self.lr_decay_start_step < 0
        ):
            raise ValueError("LR decay steps must be positive and its start nonnegative")
        if self.lr_decay_start_step is not None and self.lr_decay_start_step < self.warmup_steps:
            raise ValueError("LR decay cannot start before warmup completes")
        if self.adaptive_grad_clip_factor is not None and (
            not math.isfinite(self.adaptive_grad_clip_factor) or self.adaptive_grad_clip_factor <= 0
        ):
            raise ValueError("adaptive gradient clip factor must be positive")
        if (
            not math.isfinite(self.best_min_improvement)
            or self.best_min_improvement < 0
            or not math.isfinite(self.ema_decay)
            or not 0 <= self.ema_decay < 1
        ):
            raise ValueError("best improvement must be nonnegative and EMA decay in [0, 1)")
        if (
            not 0.0 <= self.adam_beta1 < 1.0
            or not 0.0 <= self.adam_beta2 < 1.0
            or self.accum_steps < 1
        ):
            raise ValueError("Adam betas must be in [0, 1) and accum_steps must be positive")
        if any(
            not math.isfinite(value) or value < 0
            for value in self.objective_sampling_weights.values()
        ):
            raise ValueError("objective sampling weights must be nonnegative")
        if (
            not math.isfinite(self.workspace_kv_retrieval_weight)
            or self.workspace_kv_retrieval_weight < 0
        ):
            raise ValueError("workspace key/value retrieval weight must be finite and nonnegative")
        if (
            not math.isfinite(self.workspace_kv_candidate_answer_weight)
            or self.workspace_kv_candidate_answer_weight < 0
        ):
            raise ValueError(
                "workspace key/value candidate answer weight must be finite and nonnegative"
            )
        if (
            not math.isfinite(self.workspace_kv_direct_answer_weight)
            or self.workspace_kv_direct_answer_weight < 0
        ):
            raise ValueError(
                "workspace key/value direct answer weight must be finite and nonnegative"
            )
        if self.loss_weights.workspace_kv > 0:
            if not self.architecture.workspace_parallel_dense:
                raise ValueError("workspace key/value task requires the parallel dense workspace")
            if not self.architecture.workspace_read_before_write:
                raise ValueError("workspace key/value task requires workspace_read_before_write")
        if self.workspace_kv_direct_answer_weight > 0:
            if self.loss_weights.workspace_kv <= 0:
                raise ValueError("direct workspace answer head requires the workspace_kv objective")
            if (
                not self.architecture.workspace_parallel_dense
                or not self.architecture.workspace_read_before_write
            ):
                raise ValueError(
                    "direct workspace answer head requires the causal parallel dense workspace"
                )

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> LanguageRunConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        # Config files predating the stable-then-decay schedule used cosine.
        raw.setdefault("lr_schedule", "cosine")
        weights = LossWeights(**raw.pop("loss_weights", {}))
        architecture_raw = raw.pop("architecture", {})
        for key in (
            "neuromod_combine",
            "neuromod_groups",
            "modulation_targets",
            "modulation_blocks",
            "workspace_moe_broadcast_blocks",
            "workspace_broadcast_blocks",
            "workspace_competition_blocks",
        ):
            if key in architecture_raw:
                architecture_raw[key] = tuple(architecture_raw[key])
        if "workspace_intermediate_write_stages" in architecture_raw:
            architecture_raw["workspace_intermediate_write_stages"] = tuple(
                tuple(stage) for stage in architecture_raw["workspace_intermediate_write_stages"]
            )
        architecture = ArchitectureConfig(**architecture_raw)
        return cls(**raw, loss_weights=weights, architecture=architecture)


def core_training_args(config: ArchitectureConfig | None = None) -> list[str]:
    """Return the verified architecture flags for ``core_training``.

    Data/objective training is provided by this package's multimodal loop
    interfaces; the legacy ``core_training`` CLI only knows the episodic
    dataset contract, so this helper intentionally emits architecture flags
    only and does not invent a ``dataset-type``/track pairing.
    """
    cfg = config or ArchitectureConfig()
    args = [
        "--split-graph",
        "--split-graph-variant",
        cfg.split_graph_variant,
        "--split-graph-num-blocks",
        str(cfg.split_graph_num_blocks),
        "--memory-type",
        cfg.memory_type,
        "--workspace-token-id-input",
        "--workspace-parallel-dense",
        "--workspace-block-index",
        str(cfg.workspace_block_index),
        "--workspace-num-slots",
        str(cfg.workspace_num_slots),
        "--workspace-key-dim",
        str(cfg.workspace_key_dim),
        "--workspace-scan-chunk",
        str(cfg.workspace_scan_chunk),
        "--neuromod-combine",
        *cfg.neuromod_combine,
        "--neuromod-consolidation-lambda",
        str(cfg.neuromod_consolidation_lambda),
        "--neuromod-range",
        str(cfg.neuromod_range),
        "--neuromod-every",
        str(cfg.neuromod_every),
        "--neuromod-slew",
        str(cfg.neuromod_slew),
        "--neuromod-clip-rate-threshold",
        str(cfg.neuromod_clip_rate_threshold),
        "--mod-responsiveness-max-log-gain",
        str(cfg.modulation_responsiveness_max_log_gain),
        "--mod-responsiveness-lambda",
        str(cfg.modulation_responsiveness_lambda),
        "--total-steps",
        str(cfg.total_steps),
        "--checkpoint-every",
        str(cfg.checkpoint_every),
        "--seed",
        str(cfg.seed),
        "--fp32",
        "--no-segment-diagnostics",
    ]
    if cfg.memory_inter_layer_read:
        args.append("--memory-inter-layer-read")
    if cfg.memory_inter_layer_read_every_block:
        args.append("--memory-inter-layer-read-every-block")
    if cfg.memory_inter_layer_read or cfg.memory_inter_layer_read_every_block:
        args.extend(("--memory-inter-layer-read-scale", str(cfg.memory_inter_layer_read_scale)))
    if cfg.memory_type == "kv":
        args.extend(
            (
                "--memory-heads",
                str(cfg.memory_heads),
                "--memory-dk",
                str(cfg.memory_dk),
                "--memory-dv",
                str(cfg.memory_dv),
                "--memory-read-lag",
                str(cfg.memory_read_lag),
                "--memory-position",
                cfg.memory_position,
            )
        )
        if cfg.memory_topk is not None:
            args.extend(("--memory-topk", str(cfg.memory_topk)))
    if cfg.memory_chunked_recompute:
        args.extend(
            (
                "--memory-chunked-recompute",
                "--memory-attention-chunk-size",
                str(cfg.memory_attention_chunk_size),
            )
        )
    if cfg.workspace_write_to_kv:
        args.extend(
            (
                "--workspace-write-to-kv",
                "--workspace-kv-read-scale",
                str(cfg.workspace_kv_read_scale),
            )
        )
    if cfg.modulation:
        args.append("--modulation")
    if cfg.neuromod_loss_outlier_gating:
        args.append("--neuromod-loss-outlier-gating")
    if not cfg.fp32:
        args.remove("--fp32")
    return args
