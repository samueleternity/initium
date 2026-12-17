"""Runnable standalone trainer for the broad text + learned world-state model."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import replace
from pathlib import Path

import torch

from initium.data.language.batch_stream import JsonlBatchStream
from initium.data.language.checkpoint import (
    file_sha256,
    load_checkpoint,
    save_checkpoint,
    save_model_snapshot,
)
from initium.data.language.collators import LanguageCollator
from initium.data.language.config import LanguageRunConfig
from initium.data.language.dialogue import Dialogue, DialogueTurn, encode_dialogue
from initium.data.language.model import LanguageWorldModel, pool_sequence
from initium.data.language.objectives import (
    LossBundle,
    causal_lm_loss,
    chunked_lm_loss,
    chunked_lm_token_losses,
    logic_state_loss,
    same_state_loss,
    transition_loss,
)
from initium.data.language.packed_stream import PackedTokenBatchStream
from initium.data.language.tokenizer import load_tokenizer
from initium.data.language.trainer import (
    AccumulatedBatches,
    ExponentialMovingAverage,
    InterleavedTrainer,
)
from initium.data.language.workspace_key_value import (
    answer_accuracy as workspace_kv_answer_accuracy,
)
from initium.data.language.workspace_key_value import (
    candidate_answer_metrics as workspace_kv_candidate_answer_metrics,
)
from initium.data.language.workspace_key_value import (
    direct_answer_logits as workspace_kv_direct_answer_logits,
)
from initium.data.language.workspace_key_value import (
    direct_answer_metrics as workspace_kv_direct_answer_metrics,
)
from initium.data.language.workspace_key_value import (
    key_value_retrieval_loss,
)
from initium.training.neuromodulator import Neuromodulator


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("data/language/run_config.json"))
    parser.add_argument(
        "--corpus-manifest",
        type=Path,
        required=True,
        help="corpus_manifest.json produced by build_language_corpus.py",
    )
    parser.add_argument(
        "--world-data-dir",
        type=Path,
        help="directory containing state_views.jsonl, transitions.jsonl, logic.jsonl",
    )
    parser.add_argument(
        "--dialogue-jsonl",
        type=Path,
        nargs="+",
        default=[],
        help="one or more licensed multi-turn dialogue JSONL shards",
    )
    parser.add_argument(
        "--workspace-kv-data-dir",
        type=Path,
        help="directory with train/validation/test JSONL(.gz) from build_workspace_key_value.py",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/language/runs/candidate"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--accum-steps",
        type=int,
        help="text microbatches per optimizer step; each microbatch backpropagates separately",
    )
    parser.add_argument("--hidden-size", type=int)
    parser.add_argument("--learning-rate", "--lr", dest="learning_rate", type=float)
    parser.add_argument(
        "--minimum-learning-rate", "--lr-min", dest="minimum_learning_rate", type=float
    )
    parser.add_argument("--lr-schedule", choices=("cosine", "warmup_stable_decay"))
    parser.add_argument("--lr-decay-steps", type=int)
    parser.add_argument(
        "--lr-decay-start-step",
        type=int,
        help="absolute optimizer step when warmup-stable-decay begins",
    )
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--adam-beta1", type=float)
    parser.add_argument("--adam-beta2", type=float)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--evaluate-every", type=int)
    parser.add_argument("--evaluation-batches", type=int)
    parser.add_argument(
        "--fixed-evaluation-batches",
        type=int,
        help="seeded text windows reused for comparable text and workspace scores",
    )
    parser.add_argument(
        "--workspace-diagnostic-every",
        type=int,
        help="optimizer-step interval for the multi-pass workspace diagnostics",
    )
    parser.add_argument("--best-min-improvement", type=float)
    parser.add_argument("--ema-decay", type=float)
    parser.add_argument(
        "--evaluation-log-every",
        type=int,
        help="write evaluation metrics this often; must be a multiple of --evaluate-every",
    )
    parser.add_argument(
        "--evaluation-logging",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="print and append evaluation reports without changing evaluation-driven updates",
    )
    parser.add_argument(
        "--diagnostics-jsonl",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="write per-step diagnostic records to diagnostics.jsonl",
    )
    parser.add_argument(
        "--workspace-dependency-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="compare validation bypass/shuffle loss and aggregate fixed-batch workspace usage diagnostics",
    )
    parser.add_argument(
        "--workspace-ignition-controls",
        action="store_true",
        help="at completion, compare salience-ranked, random, low-salience, open, and closed ignition gates",
    )
    parser.add_argument(
        "--workspace-ignition-eval-rate",
        type=float,
        help="fixed valid-token firing budget for salience/random ignition controls at completion",
    )
    parser.add_argument(
        "--modulation-pathway-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="evaluate each active modulation target bypassed individually and all together",
    )
    parser.add_argument(
        "--context-use-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="compare workspace full/bypass text loss on repeated-token and position buckets",
    )
    parser.add_argument(
        "--context-diagnostic-batches",
        type=int,
        help="fixed validation batches used by context-use diagnostics; defaults to evaluation-batches",
    )
    parser.add_argument("--max-grad-norm", type=float)
    parser.add_argument(
        "--adaptive-grad-clip-factor",
        type=float,
        help="clip at this multiple of the running gradient-norm EMA",
    )
    parser.add_argument("--log-every", type=int)
    parser.add_argument(
        "--collapse-diagnostics-every",
        type=int,
        default=0,
        help="capture workspace parameter/gradient/update diagnostics every N optimizer steps; 0 disables",
    )
    parser.add_argument(
        "--profile-steps",
        type=int,
        default=0,
        help="capture this many optimizer steps with torch.profiler; 0 disables",
    )
    parser.add_argument(
        "--profile-warmup-steps",
        type=int,
        default=5,
        help="unrecorded optimizer steps before the profiler capture",
    )
    parser.add_argument(
        "--profile-dir", type=Path, help="trace output directory; defaults to OUTPUT_DIR/profiles"
    )
    parser.add_argument("--total-steps", type=int)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument(
        "--consolidation-anchor-every",
        type=int,
        help="fixed consolidation interval; independent of checkpoint save cadence",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--fp32", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--tokenizer-path", type=str)
    parser.add_argument("--vocab-size", type=int)
    parser.add_argument("--max-sequence-tokens", type=int)
    parser.add_argument(
        "--workspace-null",
        action="store_true",
        help="train with workspace readout forced to zero (matched null control)",
    )
    parser.add_argument(
        "--single-doc-windows",
        action="store_true",
        help="sample text windows that lie inside a single document",
    )
    parser.add_argument(
        "--carry-chunks",
        type=int,
        default=1,
        help="maximum sequence chunks; only workspace state carries between chunks",
    )

    # Split-graph Mamba1 knobs. The parallel dense workspace currently requires
    # this variant, so incompatible variants fail at argparse/config validation.
    parser.add_argument("--split-graph", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--split-graph-variant", choices=("mamba1",))
    parser.add_argument("--split-graph-num-blocks", type=int)
    parser.add_argument(
        "--split-graph-activation-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--split-graph-mamba-d-state", type=int)
    parser.add_argument("--split-graph-mamba-d-conv", type=int)
    parser.add_argument("--split-graph-mamba-expand", type=int)
    parser.add_argument("--memory-type", choices=("none", "kv"))
    parser.add_argument("--memory-heads", type=int)
    parser.add_argument("--memory-dk", type=int)
    parser.add_argument("--memory-dv", type=int)
    parser.add_argument("--memory-read-lag", type=int, choices=(0, 1))
    parser.add_argument(
        "--memory-inter-layer-read", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--memory-inter-layer-read-every-block", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--memory-inter-layer-read-scale", type=float)
    parser.add_argument("--memory-topk", type=int)
    parser.add_argument("--memory-position", choices=("none", "rope"))
    parser.add_argument(
        "--memory-chunked-recompute",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="chunk KV attention queries and recompute each chunk in backward",
    )
    parser.add_argument(
        "--memory-attention-chunk-size",
        type=int,
        help="query tokens per recomputed KV attention chunk (default: 128)",
    )
    parser.add_argument(
        "--workspace-write-to-kv",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="store dense workspace slot writes in the causal KV sidecar",
    )
    parser.add_argument("--workspace-kv-read-scale", type=float)
    parser.add_argument(
        "--workspace-token-id-input", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--workspace-parallel-dense", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--workspace-block-index", type=int)
    parser.add_argument("--workspace-num-slots", type=int)
    parser.add_argument(
        "--workspace-write-topk",
        type=int,
        help="slots receiving write mass per token; 0 uses dense soft writes",
    )
    parser.add_argument(
        "--workspace-moe-broadcast-blocks",
        nargs="+",
        type=int,
        help="Mamba block indices with sparse MoE specialists and shared-slot broadcast",
    )
    parser.add_argument("--workspace-moe-num-experts", type=int)
    parser.add_argument("--workspace-moe-top-k", type=int)
    parser.add_argument("--workspace-moe-capacity-factor", type=float)
    parser.add_argument("--workspace-moe-load-balance-alpha", type=float)
    parser.add_argument("--workspace-moe-residual-scale", type=float)
    parser.add_argument(
        "--workspace-moe-update-mode",
        choices=("recurrent", "parallel_affine"),
        help="recurrent state-dependent writes or sequence-parallel affine slot updates",
    )
    parser.add_argument(
        "--workspace-moe-compile-recurrence",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="compile and prewarm the recurrent MoE workspace transition on CUDA",
    )
    parser.add_argument(
        "--workspace-moe-training-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="collect expensive per-token MoE workspace diagnostics during training",
    )
    parser.add_argument("--workspace-key-dim", type=int)
    parser.add_argument("--workspace-scan-chunk", type=int)
    parser.add_argument(
        "--workspace-readback-prediction-lambda",
        type=float,
        help="weight causal next-step prediction from workspace readback; 0 disables it",
    )
    parser.add_argument(
        "--workspace-read-before-write",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="broadcast the cue-conditioned read from prior slots before writing the current token",
    )
    parser.add_argument(
        "--workspace-retrieval-lambda",
        type=float,
        help="weight the selected contrastive workspace retrieval objective; 0 disables it",
    )
    parser.add_argument(
        "--workspace-retrieval-mode",
        choices=("lag", "content", "key_value"),
        help="retrieval task: lag-conditioned recall, content-cued past-state retrieval, or explicit key/value retrieval",
    )
    parser.add_argument("--workspace-retrieval-min-lag", type=int)
    parser.add_argument("--workspace-retrieval-max-lag", type=int)
    parser.add_argument(
        "--workspace-retrieval-queries",
        type=int,
        help="number of anchor positions sampled per sequence and optimizer step",
    )
    parser.add_argument(
        "--workspace-retrieval-negatives",
        type=int,
        help="number of prior hidden-state negatives per retrieval query",
    )
    parser.add_argument("--workspace-retrieval-temperature", type=float)
    parser.add_argument("--workspace-ignition", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--workspace-ignition-rate", type=float)
    parser.add_argument("--workspace-ignition-lambda", type=float)
    parser.add_argument(
        "--workspace-recurrent-feedback",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="run one bounded reader-feedback refinement and rebroadcast pass",
    )
    parser.add_argument(
        "--workspace-ignition-feedback-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "leave the initial workspace read and broadcasts open; apply the ignition "
            "gate only to the single feedback refinement and rebroadcast"
        ),
    )
    parser.add_argument(
        "--workspace-reader-conditioned-ignition",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "derive second-pass ignition from each selected reader's local input, "
            "workspace message, and response; also enables feedback-only ignition"
        ),
    )
    parser.add_argument(
        "--workspace-feedback-broadcast-blocks",
        nargs="+",
        type=int,
        help="readers receiving the second feedback broadcast (default: all configured readers)",
    )
    parser.add_argument(
        "--workspace-competition",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable dense layer-source competition for workspace writes",
    )
    parser.add_argument(
        "--workspace-competition-blocks",
        nargs="+",
        type=int,
        help="backbone block outputs competing as workspace write sources",
    )
    parser.add_argument(
        "--workspace-competition-top-k",
        type=int,
        help="0 uses soft competition; 1 selects one source with a straight-through estimator",
    )
    parser.add_argument(
        "--workspace-intermediate-write-stage",
        dest="workspace_intermediate_write_stages",
        nargs="+",
        type=int,
        action="append",
        default=None,
        help=(
            "additional competing writer blocks after the initial workspace update; "
            "repeat the option for ordered stages, e.g. --workspace-intermediate-write-stage 4 5"
        ),
    )
    parser.add_argument("--workspace-broadcast-blocks", nargs="+", type=int)
    parser.add_argument(
        "--workspace-kv-retrieval-weight",
        type=float,
        help="contrastive readback-to-value loss weight for explicit synthetic key/value examples",
    )
    parser.add_argument(
        "--workspace-kv-candidate-answer-weight",
        type=float,
        help="weight for candidate-restricted CE on the language model's own answer logits",
    )
    parser.add_argument(
        "--workspace-kv-direct-answer-weight",
        type=float,
        help="weight for a separate answer-time head conditioned on query state and workspace readout",
    )
    parser.add_argument(
        "--workspace-kv-dependency-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="evaluate synthetic key/value answer/retrieval with full, bypassed, and shuffled workspace readback",
    )
    parser.add_argument(
        "--workspace-kv-test-examples",
        type=int,
        help="exact number of held-out KV examples scored after training; defaults to evaluation-batches × batch-size",
    )
    parser.add_argument(
        "--workspace-kv-train-diagnostics",
        action="store_true",
        help="also score a fixed subset of KV training examples after training (for overfit sanity checks)",
    )
    parser.add_argument(
        "--workspace-kv-train-examples",
        type=int,
        default=128,
        help="number of KV training examples to score when --workspace-kv-train-diagnostics is enabled",
    )

    parser.add_argument("--modulation", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mod-targets", nargs="+", choices=("dt", "a", "B", "C", "D"))
    for target in ("dt", "a", "B", "C", "D"):
        parser.add_argument(
            f"--modulate-{target.lower()}",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=f"enable/disable {target} modulation in addition to --mod-targets",
        )
    parser.add_argument("--mod-blocks", nargs="+", type=int)
    parser.add_argument(
        "--mod-interlayer-refresh",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="refresh modulation from each layer's post-broadcast representation",
    )
    parser.add_argument("--mod-source", choices=("workspace", "backbone", "static"))
    parser.add_argument("--mod-rank", type=int)
    for key in ("dt", "a", "B", "C", "D"):
        parser.add_argument(f"--mod-alpha-{key}", type=float)
    parser.add_argument("--mod-lambda", type=float)
    parser.add_argument("--mod-temporal-lambda", type=float)
    parser.add_argument("--mod-lr-scale", type=float)
    parser.add_argument(
        "--mod-responsiveness-max-log-gain",
        type=float,
        help="maximum absolute log gain for learned modulation responsiveness",
    )
    parser.add_argument(
        "--mod-responsiveness-lambda",
        type=float,
        help="L2 penalty on the learned log responsiveness gain",
    )
    parser.add_argument("--mod-alpha-warmup-steps", type=int)

    parser.add_argument(
        "--neuromod",
        choices=("off", "lr", "plasticity", "gate", "responsiveness", "consolidation", "random"),
    )
    parser.add_argument(
        "--neuromod-combine",
        nargs="+",
        choices=("lr", "plasticity", "gate", "responsiveness", "consolidation"),
        help="select arms; use responsiveness alone to keep forward modulation while disabling LR control",
    )
    parser.add_argument(
        "--no-neuromod-combine",
        action="store_true",
        help="disable all configured neuromodulation arms, including update gating and retention control",
    )
    parser.add_argument(
        "--neuromod-groups",
        nargs="+",
        choices=("backbone", "moe", "workspace", "modulation", "task_head"),
    )
    parser.add_argument("--neuromod-range", type=float)
    parser.add_argument("--neuromod-every", type=int)
    parser.add_argument("--neuromod-slew", type=float)
    parser.add_argument(
        "--neuromod-clip-rate-threshold",
        type=float,
        help="clipped-step EMA above which LR control treats training as unstable",
    )
    parser.add_argument("--neuromod-seed", type=int)
    parser.add_argument("--neuromod-gate-kappa", type=float)
    parser.add_argument("--neuromod-consolidation-lambda", type=float)
    parser.add_argument(
        "--neuromod-retention-control", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--neuromod-loss-outlier-gating", action=argparse.BooleanOptionalAction, default=None
    )

    for name in ("text", "same-state", "transition", "logic", "dialogue", "workspace-kv"):
        dest = name.replace("-", "_")
        parser.add_argument(f"--{name}-loss-weight", dest=f"{dest}_loss_weight", type=float)
        parser.add_argument(f"--{name}-sampling-weight", dest=f"{dest}_sampling_weight", type=float)
    return parser.parse_args()


def _batches(paths, batch_size, seed, state=None, split="train"):
    return JsonlBatchStream(paths, batch_size=batch_size, seed=seed, state=state, split=split)


def _fixed_example_batches(stream, example_count: int):
    """Take exactly ``example_count`` rows without changing the stream cursor."""
    if example_count < 1:
        raise ValueError("fixed evaluation example count must be positive")
    available = getattr(stream, "split_row_count", None)
    if available is not None and example_count > available:
        raise ValueError(
            f"requested {example_count} fixed examples, but split contains only {available}"
        )
    state = stream.state_dict()
    batches = []
    remaining = example_count
    try:
        while remaining:
            rows = stream.next_batch()
            take = min(remaining, len(rows))
            batches.append(rows[:take])
            remaining -= take
    finally:
        stream.load_state_dict(state)
    return batches


def _text_batches(path, token_count, batch_size, sequence_length, seed, state=None, eos_id=None):
    return PackedTokenBatchStream(
        path,
        token_count=token_count,
        batch_size=batch_size,
        sequence_length=sequence_length,
        seed=seed,
        state=state,
        eos_id=eos_id,
    )


def _optimizer_groups(model, weight_decay, modulation_lr_scale=1.0):
    grouped = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        group = InterleavedTrainer._parameter_group(name)
        decay = (
            weight_decay
            if parameter.ndim >= 2 and not name.endswith(("embedding.weight", "in_adapter.weight"))
            else 0.0
        )
        grouped.setdefault((group, decay), []).append(parameter)
    return [
        {
            "params": params,
            "nm_group": group,
            "weight_decay": decay,
            "lr_multiplier": (
                modulation_lr_scale
                if group == "modulation"
                else 0.3
                if group == "workspace"
                else 1.0
            ),
        }
        for (group, decay), params in grouped.items()
    ]


def _apply_cli_overrides(config, args):
    arch_fields = {
        "split_graph": "split_graph",
        "split_graph_variant": "split_graph_variant",
        "split_graph_num_blocks": "split_graph_num_blocks",
        "split_graph_activation_checkpointing": "split_graph_activation_checkpointing",
        "split_graph_mamba_d_state": "mamba_d_state",
        "split_graph_mamba_d_conv": "mamba_d_conv",
        "split_graph_mamba_expand": "mamba_expand",
        "memory_type": "memory_type",
        "memory_heads": "memory_heads",
        "memory_dk": "memory_dk",
        "memory_dv": "memory_dv",
        "memory_read_lag": "memory_read_lag",
        "memory_inter_layer_read": "memory_inter_layer_read",
        "memory_inter_layer_read_every_block": "memory_inter_layer_read_every_block",
        "memory_inter_layer_read_scale": "memory_inter_layer_read_scale",
        "memory_topk": "memory_topk",
        "memory_position": "memory_position",
        "memory_chunked_recompute": "memory_chunked_recompute",
        "memory_attention_chunk_size": "memory_attention_chunk_size",
        "workspace_write_to_kv": "workspace_write_to_kv",
        "workspace_kv_read_scale": "workspace_kv_read_scale",
        "workspace_token_id_input": "workspace_token_id_input",
        "workspace_parallel_dense": "workspace_parallel_dense",
        "workspace_block_index": "workspace_block_index",
        "workspace_num_slots": "workspace_num_slots",
        "workspace_write_topk": "workspace_write_topk",
        "workspace_moe_compile_recurrence": "workspace_moe_compile_recurrence",
        "workspace_moe_update_mode": "workspace_moe_update_mode",
        "workspace_moe_training_diagnostics": "workspace_moe_training_diagnostics",
        "workspace_moe_num_experts": "workspace_moe_num_experts",
        "workspace_moe_top_k": "workspace_moe_top_k",
        "workspace_moe_capacity_factor": "workspace_moe_capacity_factor",
        "workspace_moe_load_balance_alpha": "workspace_moe_load_balance_alpha",
        "workspace_moe_residual_scale": "workspace_moe_residual_scale",
        "workspace_key_dim": "workspace_key_dim",
        "workspace_scan_chunk": "workspace_scan_chunk",
        "workspace_readback_prediction_lambda": "workspace_readback_prediction_lambda",
        "workspace_read_before_write": "workspace_read_before_write",
        "workspace_retrieval_lambda": "workspace_retrieval_lambda",
        "workspace_retrieval_mode": "workspace_retrieval_mode",
        "workspace_retrieval_min_lag": "workspace_retrieval_min_lag",
        "workspace_retrieval_max_lag": "workspace_retrieval_max_lag",
        "workspace_retrieval_queries": "workspace_retrieval_queries",
        "workspace_retrieval_negatives": "workspace_retrieval_negatives",
        "workspace_retrieval_temperature": "workspace_retrieval_temperature",
        "workspace_ignition": "workspace_ignition",
        "workspace_ignition_rate": "workspace_ignition_rate",
        "workspace_ignition_lambda": "workspace_ignition_lambda",
        "workspace_recurrent_feedback": "workspace_recurrent_feedback",
        "workspace_ignition_feedback_only": "workspace_ignition_feedback_only",
        "workspace_reader_conditioned_ignition": "workspace_reader_conditioned_ignition",
        "workspace_feedback_broadcast_blocks": "workspace_feedback_broadcast_blocks",
        "workspace_competition": "workspace_competition",
        "workspace_competition_top_k": "workspace_competition_top_k",
        "modulation": "modulation",
        "mod_interlayer_refresh": "modulation_interlayer_refresh",
        "mod_source": "modulation_source",
        "mod_rank": "modulation_rank",
        "mod_lambda": "modulation_lambda",
        "mod_temporal_lambda": "modulation_temporal_lambda",
        "mod_lr_scale": "modulation_lr_scale",
        "mod_responsiveness_max_log_gain": "modulation_responsiveness_max_log_gain",
        "mod_responsiveness_lambda": "modulation_responsiveness_lambda",
        "mod_alpha_warmup_steps": "modulation_alpha_warmup_steps",
        "neuromod": "neuromod",
        "neuromod_groups": "neuromod_groups",
        "neuromod_range": "neuromod_range",
        "neuromod_every": "neuromod_every",
        "neuromod_slew": "neuromod_slew",
        "neuromod_clip_rate_threshold": "neuromod_clip_rate_threshold",
        "neuromod_seed": "neuromod_seed",
        "neuromod_gate_kappa": "neuromod_gate_kappa",
        "neuromod_consolidation_lambda": "neuromod_consolidation_lambda",
        "neuromod_retention_control": "neuromod_retention_control",
        "neuromod_loss_outlier_gating": "neuromod_loss_outlier_gating",
        "fp32": "fp32",
        "total_steps": "total_steps",
        "checkpoint_every": "checkpoint_every",
        "consolidation_anchor_every": "consolidation_anchor_every",
        "seed": "seed",
    }
    arch_values = {
        field: getattr(args, arg)
        for arg, field in arch_fields.items()
        if getattr(args, arg) is not None
    }
    if args.workspace_ignition_feedback_only:
        arch_values["workspace_recurrent_feedback"] = True
    if args.workspace_reader_conditioned_ignition:
        arch_values["workspace_ignition"] = True
        arch_values["workspace_recurrent_feedback"] = True
        arch_values["workspace_ignition_feedback_only"] = True
    if args.workspace_kv_data_dir is not None and args.workspace_read_before_write is None:
        arch_values["workspace_read_before_write"] = True
    if args.neuromod_combine is not None and args.no_neuromod_combine:
        raise SystemExit("use either --neuromod-combine or --no-neuromod-combine")
    if args.neuromod_combine is not None:
        arch_values["neuromod_combine"] = tuple(args.neuromod_combine)
        selected_arms = set(args.neuromod_combine)
        if args.neuromod not in (None, "off"):
            selected_arms.add(args.neuromod)
        if "plasticity" not in selected_arms:
            arch_values["neuromod_retention_control"] = False
        if "gate" not in selected_arms:
            arch_values["neuromod_loss_outlier_gating"] = False
    elif args.no_neuromod_combine:
        arch_values["neuromod_combine"] = ()
        if args.neuromod not in (None, "off"):
            raise SystemExit(
                "--no-neuromod-combine cannot be paired with an active --neuromod mode"
            )
        arch_values["neuromod"] = "off"
        arch_values["neuromod_retention_control"] = False
        arch_values["neuromod_loss_outlier_gating"] = False
    target_set = set(
        args.mod_targets if args.mod_targets is not None else config.architecture.modulation_targets
    )
    target_controls = {
        "dt": args.modulate_dt,
        "a": args.modulate_a,
        "B": args.modulate_b,
        "C": args.modulate_c,
        "D": args.modulate_d,
    }
    for target, enabled in target_controls.items():
        if enabled is True:
            target_set.add(target)
        elif enabled is False:
            target_set.discard(target)
    if args.mod_targets is not None or any(value is not None for value in target_controls.values()):
        arch_values["modulation_targets"] = tuple(
            target for target in ("dt", "a", "B", "C", "D") if target in target_set
        )
    if args.mod_blocks is not None:
        arch_values["modulation_blocks"] = tuple(args.mod_blocks)
    if args.workspace_moe_broadcast_blocks is not None:
        arch_values["workspace_moe_broadcast_blocks"] = tuple(args.workspace_moe_broadcast_blocks)
    if args.workspace_broadcast_blocks is not None:
        arch_values["workspace_broadcast_blocks"] = tuple(args.workspace_broadcast_blocks)
    if args.workspace_feedback_broadcast_blocks is not None:
        arch_values["workspace_feedback_broadcast_blocks"] = tuple(
            args.workspace_feedback_broadcast_blocks
        )
    if args.workspace_competition_blocks is not None:
        arch_values["workspace_competition_blocks"] = tuple(args.workspace_competition_blocks)
        if args.workspace_competition is None:
            arch_values["workspace_competition"] = True
    elif args.workspace_competition is False:
        arch_values["workspace_competition_blocks"] = ()
    if args.workspace_intermediate_write_stages is not None:
        arch_values["workspace_intermediate_write_stages"] = tuple(
            tuple(stage) for stage in args.workspace_intermediate_write_stages
        )
    alpha_fields = {
        "dt": args.mod_alpha_dt,
        "a": args.mod_alpha_a,
        "B": args.mod_alpha_B,
        "C": args.mod_alpha_C,
        "D": args.mod_alpha_D,
    }
    if any(value is not None for value in alpha_fields.values()):
        alphas = dict(config.architecture.modulation_alphas)
        alphas.update({key: value for key, value in alpha_fields.items() if value is not None})
        arch_values["modulation_alphas"] = alphas

    root_fields = {
        "tokenizer_path": "tokenizer_path",
        "vocab_size": "vocab_size",
        "hidden_size": "hidden_size",
        "batch_size": "batch_size",
        "learning_rate": "learning_rate",
        "minimum_learning_rate": "minimum_learning_rate",
        "lr_schedule": "lr_schedule",
        "lr_decay_steps": "lr_decay_steps",
        "lr_decay_start_step": "lr_decay_start_step",
        "weight_decay": "weight_decay",
        "adam_beta1": "adam_beta1",
        "adam_beta2": "adam_beta2",
        "accum_steps": "accum_steps",
        "warmup_steps": "warmup_steps",
        "evaluate_every": "evaluate_every",
        "evaluation_batches": "evaluation_batches",
        "fixed_evaluation_batches": "fixed_evaluation_batches",
        "workspace_diagnostic_every": "workspace_diagnostic_every",
        "best_min_improvement": "best_min_improvement",
        "ema_decay": "ema_decay",
        "max_grad_norm": "max_grad_norm",
        "adaptive_grad_clip_factor": "adaptive_grad_clip_factor",
        "log_every": "log_every",
        "max_sequence_tokens": "max_sequence_tokens",
        "workspace_kv_retrieval_weight": "workspace_kv_retrieval_weight",
        "workspace_kv_candidate_answer_weight": "workspace_kv_candidate_answer_weight",
        "workspace_kv_direct_answer_weight": "workspace_kv_direct_answer_weight",
    }
    root_values = {
        field: getattr(args, arg)
        for arg, field in root_fields.items()
        if getattr(args, arg) is not None
    }
    if args.seed is not None:
        root_values["seed"] = args.seed
    weight_fields = {
        name: getattr(args, f"{name}_loss_weight")
        for name in ("text", "same_state", "transition", "logic", "dialogue", "workspace_kv")
    }
    if any(value is not None for value in weight_fields.values()):
        root_values["loss_weights"] = replace(
            config.loss_weights,
            **{name: value for name, value in weight_fields.items() if value is not None},
        )
    sampling = dict(config.objective_sampling_weights)
    for name in ("text", "same_state", "transition", "logic", "dialogue", "workspace_kv"):
        value = getattr(args, f"{name}_sampling_weight")
        if value is not None:
            sampling[name] = value
    if any(
        getattr(args, f"{name}_sampling_weight") is not None
        for name in ("text", "same_state", "transition", "logic", "dialogue", "workspace_kv")
    ):
        root_values["objective_sampling_weights"] = sampling
    if "seed" in root_values:
        arch_values["seed"] = root_values["seed"]
    architecture = replace(config.architecture, **arch_values)
    return replace(config, architecture=architecture, **root_values)


def _make_dialogues(rows, tokenizer, max_length, *, split="train"):
    encoded = []
    for row in rows:
        if row.get("split", "train") != split:
            continue
        dialogue = Dialogue(
            str(row["conversation_id"]),
            tuple(DialogueTurn(str(turn["role"]), str(turn["content"])) for turn in row["turns"]),
            split,
            row.get("metadata", {}),
        )
        encoded.append(encode_dialogue(dialogue, tokenizer))
    return encoded


def _sum_auxiliary_losses(*losses):
    present = [loss for loss in losses if loss is not None]
    return sum(present[1:], present[0]) if present else None


def _forward_loss(model, collator, tokenizer, device, objective, rows, *, split="train"):
    if objective == "text":
        batch = collator.text(rows)
        ids, labels = batch["input_ids"].to(device), batch["labels"].to(device)
        hidden, _ = model.encode(ids)
        auxiliary = model.pop_modulation_aux_loss()
        return LossBundle(
            text=chunked_lm_loss(hidden, model.output_weight(), labels), auxiliary=auxiliary
        )
    if objective == "same_state":
        batch = collator.same_state(rows)
        first, _ = model.encode(batch["first_ids"].to(device))
        first_aux = model.pop_modulation_aux_loss()
        second, _ = model.encode(batch["second_ids"].to(device))
        second_aux = model.pop_modulation_aux_loss()
        a = model.objective_heads.state(pool_sequence(first, batch["first_mask"].to(device)))
        b = model.objective_heads.state(pool_sequence(second, batch["second_mask"].to(device)))
        return LossBundle(
            same_state=same_state_loss(a, b), auxiliary=_sum_auxiliary_losses(first_aux, second_aux)
        )
    if objective == "transition":
        batch = collator.transition(rows)
        before, _ = model.encode(batch["before_ids"].to(device))
        before_aux = model.pop_modulation_aux_loss()
        after, _ = model.encode(batch["after_ids"].to(device))
        after_aux = model.pop_modulation_aux_loss()
        before_state = model.objective_heads.state(
            pool_sequence(before, batch["before_mask"].to(device))
        )
        future_state = model.objective_heads.state(
            pool_sequence(after, batch["after_mask"].to(device))
        ).detach()
        prediction = model.objective_heads.transition(before_state, batch["action_ids"].to(device))
        valid = batch["valid"].to(device)
        if valid.any():
            loss = transition_loss(prediction[valid], future_state[valid])
        else:
            loss = prediction.sum() * 0.0
        return LossBundle(transition=loss, auxiliary=_sum_auxiliary_losses(before_aux, after_aux))
    if objective == "logic":
        batch = collator.logic(rows)
        output = model(batch["input_ids"].to(device))
        auxiliary = model.pop_modulation_aux_loss()
        pooled = pool_sequence(output.hidden, batch["attention_mask"].to(device))
        logits = model.objective_heads.logic(pooled)
        return LossBundle(
            logic=logic_state_loss(logits, batch["labels"].to(device)), auxiliary=auxiliary
        )
    if objective == "dialogue":
        encoded = _make_dialogues(rows, tokenizer, collator.max_length, split=split)
        if not encoded:
            raise ValueError("dialogue batch contains no training-split conversations")
        batch = collator.dialogue(encoded)
        ids, labels = batch["input_ids"].to(device), batch["labels"].to(device)
        hidden, _ = model.encode(ids)
        auxiliary = model.pop_modulation_aux_loss()
        return LossBundle(
            dialogue=chunked_lm_loss(hidden, model.output_weight(), labels), auxiliary=auxiliary
        )
    if objective == "workspace_kv":
        batch = collator.workspace_key_value(rows)
        ids = batch["input_ids"].to(device)
        output = model(ids)
        workspace = getattr(model.backbone, "parallel_workspace", None)
        if workspace is None:
            raise RuntimeError("workspace key/value examples require an active parallel workspace")
        retrieval_loss, retrieval_accuracy, _ = key_value_retrieval_loss(
            workspace.last_retrieval_readout,
            workspace.last_retrieval_hidden,
            batch,
            temperature=workspace.retrieval_temperature,
        )
        answer_acc = workspace_kv_answer_accuracy(output.logits, batch)
        workspace.last_diag["explicit_kv_retrieval_loss"] = retrieval_loss.detach()
        workspace.last_diag["explicit_kv_retrieval_accuracy"] = retrieval_accuracy.detach()
        workspace.last_diag["explicit_kv_answer_accuracy"] = answer_acc.detach()
        answer_loss = causal_lm_loss(output.logits, batch["labels"].to(device))
        candidate_answer_loss, candidate_answer_accuracy, candidate_answer_margin = (
            workspace_kv_candidate_answer_metrics(output.logits, batch)
        )
        workspace.last_diag["explicit_kv_candidate_answer_loss"] = candidate_answer_loss.detach()
        workspace.last_diag["explicit_kv_candidate_answer_accuracy"] = (
            candidate_answer_accuracy.detach()
        )
        workspace.last_diag["explicit_kv_candidate_answer_margin"] = (
            candidate_answer_margin.detach()
        )
        direct_answer_loss = None
        if model.workspace_kv_answer_head is not None:
            direct_logits = workspace_kv_direct_answer_logits(
                model.workspace_kv_answer_head,
                workspace.last_retrieval_hidden,
                workspace.last_retrieval_readout,
                model.output_weight(),
                batch,
            )
            direct_answer_loss, direct_answer_accuracy, direct_answer_margin = (
                workspace_kv_direct_answer_metrics(direct_logits, batch)
            )
            workspace.last_diag["explicit_kv_direct_answer_loss"] = direct_answer_loss.detach()
            workspace.last_diag["explicit_kv_direct_answer_accuracy"] = (
                direct_answer_accuracy.detach()
            )
            workspace.last_diag["explicit_kv_direct_answer_margin"] = direct_answer_margin.detach()
        auxiliary = _sum_auxiliary_losses(model.pop_modulation_aux_loss())
        task_loss = (
            answer_loss
            + collator.workspace_kv_retrieval_weight * retrieval_loss
            + collator.workspace_kv_candidate_answer_weight * candidate_answer_loss
            + collator.workspace_kv_direct_answer_weight
            * (direct_answer_loss if direct_answer_loss is not None else 0.0)
        )
        return LossBundle(workspace_kv=task_loss, auxiliary=auxiliary)
    raise ValueError(f"unknown objective {objective!r}")


def _evaluate_fixed_text_loss(model, rows_by_batch, collator, device):
    """Return token-weighted loss over an unchanged panel of text windows."""
    was_training = model.training
    total_loss, total_tokens = 0.0, 0
    try:
        model.eval()
        with torch.inference_mode():
            for rows in rows_by_batch:
                batch = collator.text(rows)
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                token_count = int(labels[:, 1:].ne(-100).sum().item())
                if token_count == 0:
                    continue
                hidden, _ = model.encode(input_ids)
                loss = chunked_lm_loss(hidden, model.output_weight(), labels)
                model.pop_modulation_aux_loss()
                total_loss += float(loss) * token_count
                total_tokens += token_count
    finally:
        model.train(was_training)
    if total_tokens == 0:
        raise ValueError("fixed text validation panel contains no scored next-token targets")
    return total_loss / max(total_tokens, 1), total_tokens


def _evaluate_objectives(
    model, streams, collator, tokenizer, device, batches: int, fixed_text_rows=None
):
    was_training = model.training
    model.eval()
    metrics = {}
    if fixed_text_rows is not None:
        text_loss, text_tokens = _evaluate_fixed_text_loss(model, fixed_text_rows, collator, device)
        metrics["text_loss"] = text_loss
        metrics["text_loss_tokens"] = text_tokens
    try:
        with torch.inference_mode():
            for objective, stream in streams.items():
                if objective == "text" and fixed_text_rows is not None:
                    continue
                values = []
                task_diagnostics = []
                for _ in range(batches):
                    rows = stream.next_batch()
                    bundle = _forward_loss(
                        model, collator, tokenizer, device, objective, rows, split="validation"
                    )
                    value = getattr(bundle, objective)
                    if value is not None:
                        values.append(float(value))
                        if objective == "workspace_kv":
                            task_diagnostics.append(
                                _module_diagnostics(
                                    getattr(model.backbone.parallel_workspace, "last_diag", {})
                                )
                            )
                metrics[f"{objective}_loss"] = sum(values) / max(len(values), 1)
                if task_diagnostics:
                    names = set().union(*(row.keys() for row in task_diagnostics))
                    for name in names:
                        observed = [row[name] for row in task_diagnostics if name in row]
                        if observed:
                            metrics[name] = sum(observed) / len(observed)
    finally:
        model.train(was_training)
    return metrics


def _update_best_snapshot(
    path,
    model,
    *,
    score,
    best_score,
    min_improvement,
    step,
    config,
    tokenizer_path,
    validation_metrics,
    weight_kind,
    ema=None,
):
    if not math.isfinite(float(score)):
        return best_score, False
    if score >= best_score - min_improvement:
        return best_score, False
    if ema is None:
        save_model_snapshot(
            path,
            model=model,
            step=step,
            config=config,
            tokenizer_path=tokenizer_path,
            validation_metrics=validation_metrics,
            weight_kind=weight_kind,
        )
    else:
        with ema.average_parameters(model):
            save_model_snapshot(
                path,
                model=model,
                step=step,
                config=config,
                tokenizer_path=tokenizer_path,
                validation_metrics=validation_metrics,
                weight_kind=weight_kind,
            )
    return float(score), True


def _evaluate_validation(
    model,
    validation_streams,
    collator,
    tokenizer,
    device,
    *,
    evaluation_batches,
    fixed_text_rows,
    workspace_task_rows,
    workspace_diagnostics,
    workspace_kv_rows,
    ema,
    loss_weights=None,
):
    metrics = _evaluate_objectives(
        model,
        validation_streams,
        collator,
        tokenizer,
        device,
        evaluation_batches,
        fixed_text_rows=fixed_text_rows,
    )
    if workspace_diagnostics and workspace_task_rows is not None:
        metrics.update(
            _evaluate_workspace_dependency(
                model,
                workspace_task_rows,
                collator,
                tokenizer,
                device,
                loss_weights=loss_weights,
            )
        )
    if workspace_kv_rows is not None:
        metrics.update(
            _evaluate_workspace_kv_dependency(model, workspace_kv_rows, collator, tokenizer, device)
        )
    if ema is not None and fixed_text_rows is not None:
        with ema.average_parameters(model):
            ema_loss, ema_tokens = _evaluate_fixed_text_loss(
                model, fixed_text_rows, collator, device
            )
        metrics["ema_text_loss"] = ema_loss
        metrics["ema_text_loss_tokens"] = ema_tokens
    return metrics


def _evaluate_workspace_dependency(
    model, rows_by_objective, collator, tokenizer, device, *, loss_weights=None
):
    """Measure fixed-panel task loss changes when workspace readback is removed/shuffled."""
    backbone = model.backbone
    parallel_workspace = getattr(backbone, "parallel_workspace", None)
    workspace_broadcast = getattr(getattr(backbone, "backbone", None), "workspace_broadcast", None)
    if parallel_workspace is None and workspace_broadcast is None:
        return {}
    cpu_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    old_bypass = backbone.workspace_eval_bypass
    old_shuffle = backbone.workspace_eval_shuffle_readback
    old_memory_override = getattr(backbone, "_initium_eval_pass_through_memory", None)
    was_training = model.training
    values = {}
    full_workspace_diagnostics = []
    try:
        model.eval()
        # A workspace-null run must remain null in its "full" condition. For
        # an active workspace, retain the usual full/bypass/shuffle comparison.
        conditions = (
            (("full", True, False), ("bypass", True, False), ("shuffle", True, False))
            if old_bypass
            else (("full", False, False), ("bypass", True, False), ("shuffle", False, True))
        )
        for label, bypass, shuffle in conditions:
            backbone.workspace_eval_bypass = bypass
            backbone.workspace_eval_shuffle_readback = shuffle
            for objective, rows_by_batch in rows_by_objective.items():
                total_loss, total_weight = 0.0, 0.0
                with torch.inference_mode():
                    for rows in rows_by_batch:
                        bundle = _forward_loss(
                            model,
                            collator,
                            tokenizer,
                            device,
                            objective,
                            rows,
                            split="validation",
                        )
                        loss = getattr(bundle, objective)
                        if loss is None:
                            continue
                        if objective == "text":
                            batch = collator.text(rows)
                            weight = int(batch["labels"][:, 1:].ne(-100).sum().item())
                        elif objective == "dialogue":
                            encoded = _make_dialogues(
                                rows, tokenizer, collator.max_length, split="validation"
                            )
                            batch = collator.dialogue(encoded)
                            weight = int(batch["labels"][:, 1:].ne(-100).sum().item())
                        elif objective == "workspace_kv":
                            batch = collator.workspace_key_value(rows)
                            weight = int(batch["labels"][:, 1:].ne(-100).sum().item())
                        elif objective == "transition":
                            weight = int(collator.transition(rows)["valid"].sum().item())
                        else:
                            weight = len(rows)
                        if weight:
                            total_loss += float(loss) * weight
                            total_weight += weight
                        if label == "full":
                            diagnostics = dict(getattr(parallel_workspace, "last_diag", {}))
                            broadcast_diagnostics = getattr(
                                getattr(backbone.backbone, "workspace_broadcast", None),
                                "last_diagnostics",
                                lambda: {},
                            )()
                            diagnostics.update(
                                {
                                    f"moe_{key}": value
                                    for key, value in broadcast_diagnostics.items()
                                }
                            )
                            full_workspace_diagnostics.append(_module_diagnostics(diagnostics))
                values[f"workspace_{label}_{objective}_loss"] = total_loss / max(total_weight, 1)
        if getattr(backbone, "sequence_memory_enabled", False):
            # Hold the workspace in its normal/full condition and ablate only
            # the causal sequence KV path. Both scores use these exact rows.
            backbone.workspace_eval_bypass = old_bypass
            backbone.workspace_eval_shuffle_readback = False
            for label, pass_memory in (("full", True), ("bypass", False)):
                backbone._initium_eval_pass_through_memory = pass_memory
                for objective, rows_by_batch in rows_by_objective.items():
                    total_loss, total_weight = 0.0, 0.0
                    with torch.inference_mode():
                        for rows in rows_by_batch:
                            bundle = _forward_loss(
                                model,
                                collator,
                                tokenizer,
                                device,
                                objective,
                                rows,
                                split="validation",
                            )
                            loss = getattr(bundle, objective)
                            if loss is None:
                                continue
                            if objective in {"text", "dialogue", "workspace_kv"}:
                                if objective == "text":
                                    batch = collator.text(rows)
                                elif objective == "dialogue":
                                    encoded = _make_dialogues(
                                        rows,
                                        tokenizer,
                                        collator.max_length,
                                        split="validation",
                                    )
                                    batch = collator.dialogue(encoded)
                                else:
                                    batch = collator.workspace_key_value(rows)
                                weight = int(batch["labels"][:, 1:].ne(-100).sum().item())
                            elif objective == "transition":
                                weight = int(collator.transition(rows)["valid"].sum().item())
                            else:
                                weight = len(rows)
                            if weight:
                                total_loss += float(loss) * weight
                                total_weight += weight
                    values[f"memory_{label}_{objective}_loss"] = total_loss / max(total_weight, 1)
    finally:
        backbone.workspace_eval_bypass = old_bypass
        backbone.workspace_eval_shuffle_readback = old_shuffle
        backbone._initium_eval_pass_through_memory = old_memory_override
        model.train(was_training)
        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
    active_weights = {
        objective: float(getattr(loss_weights, objective, 1.0)) for objective in rows_by_objective
    }
    for objective in rows_by_objective:
        full = values[f"workspace_full_{objective}_loss"]
        bypass_delta = values[f"workspace_bypass_{objective}_loss"] - full
        shuffle_delta = values[f"workspace_shuffle_{objective}_loss"] - full
        values[f"workspace_{objective}_bypass_loss_delta"] = bypass_delta
        values[f"workspace_{objective}_shuffle_loss_delta"] = shuffle_delta
        values[f"workspace_{objective}_dependency_drop"] = bypass_delta / max(abs(full), 1e-8)
        values[f"workspace_{objective}_shuffle_dependency_drop"] = shuffle_delta / max(
            abs(full), 1e-8
        )
        if getattr(backbone, "sequence_memory_enabled", False):
            memory_full = values[f"memory_full_{objective}_loss"]
            memory_bypass_delta = values[f"memory_bypass_{objective}_loss"] - memory_full
            values[f"memory_{objective}_bypass_loss_delta"] = memory_bypass_delta
            values[f"memory_{objective}_dependency_drop"] = memory_bypass_delta / max(
                abs(memory_full), 1e-8
            )
    # Keep the original text-only metric names for existing log consumers.
    if "text" in rows_by_objective:
        values["workspace_bypass_loss_delta"] = values["workspace_text_bypass_loss_delta"]
        values["workspace_shuffle_loss_delta"] = values["workspace_text_shuffle_loss_delta"]
        values["workspace_dependency_drop"] = values["workspace_text_dependency_drop"]
        values["workspace_shuffle_dependency_drop"] = values[
            "workspace_text_shuffle_dependency_drop"
        ]
        if getattr(backbone, "sequence_memory_enabled", False):
            values["memory_bypass_loss_delta"] = values["memory_text_bypass_loss_delta"]
            values["memory_dependency_drop"] = values["memory_text_dependency_drop"]
    total_weight = sum(weight for weight in active_weights.values() if weight > 0)
    if total_weight > 0:
        for label in ("full", "bypass", "shuffle"):
            values[f"workspace_total_{label}_loss"] = (
                sum(
                    active_weights[obj] * values[f"workspace_{label}_{obj}_loss"]
                    for obj in rows_by_objective
                    if active_weights[obj] > 0
                )
                / total_weight
            )
        values["workspace_total_bypass_loss_delta"] = (
            values["workspace_total_bypass_loss"] - values["workspace_total_full_loss"]
        )
        values["workspace_total_shuffle_loss_delta"] = (
            values["workspace_total_shuffle_loss"] - values["workspace_total_full_loss"]
        )
        values["workspace_total_dependency_drop"] = values[
            "workspace_total_bypass_loss_delta"
        ] / max(abs(values["workspace_total_full_loss"]), 1e-8)
        values["workspace_total_shuffle_dependency_drop"] = values[
            "workspace_total_shuffle_loss_delta"
        ] / max(abs(values["workspace_total_full_loss"]), 1e-8)
        if getattr(backbone, "sequence_memory_enabled", False):
            for label in ("full", "bypass"):
                values[f"memory_total_{label}_loss"] = (
                    sum(
                        active_weights[obj] * values[f"memory_{label}_{obj}_loss"]
                        for obj in rows_by_objective
                        if active_weights[obj] > 0
                    )
                    / total_weight
                )
            values["memory_total_bypass_loss_delta"] = (
                values["memory_total_bypass_loss"] - values["memory_total_full_loss"]
            )
            values["memory_total_dependency_drop"] = values["memory_total_bypass_loss_delta"] / max(
                abs(values["memory_total_full_loss"]), 1e-8
            )
    diagnostic_names = set().union(*(row.keys() for row in full_workspace_diagnostics))
    for name in diagnostic_names:
        observed = [row[name] for row in full_workspace_diagnostics if name in row]
        if observed:
            values[f"workspace_{name}"] = sum(observed) / len(observed)
    return values


def _evaluate_workspace_kv_dependency(model, rows_by_batch, collator, tokenizer, device):
    """Measure explicit key/value answer and recall dependence on shared readback."""
    backbone = model.backbone
    workspace = getattr(backbone, "parallel_workspace", None)
    if workspace is None or not rows_by_batch:
        return {}
    old_bypass = backbone.workspace_eval_bypass
    old_shuffle = backbone.workspace_eval_shuffle_readback
    old_permute = backbone.workspace_eval_permute_readback
    was_training = model.training
    values = {}
    # A null-control checkpoint must stay null during evaluation. In
    # particular, do not switch its workspace back on for the condition named
    # "full"; that condition means its trained, bypassed behavior.
    conditions = (
        ("full", old_bypass, False, False),
        ("bypass", True, False, False),
        ("shuffle", old_bypass, not old_bypass, False),
        # This permutes the completed, cue-conditioned readout after the model
        # has produced it. Unlike slot shuffling, it also breaks the alignment
        # between this example's query readout and its candidate values.
        ("readout_permute", old_bypass, False, False),
        # This counterfactual permutes the workspace readout before it reaches
        # the residual stream and downstream workspace broadcast blocks.
        ("answer_readout_permute", old_bypass, False, True),
    )
    try:
        model.eval()
        for label, bypass, shuffle, permute in conditions:
            backbone.workspace_eval_bypass = bypass
            backbone.workspace_eval_shuffle_readback = shuffle
            backbone.workspace_eval_permute_readback = permute
            reports = []
            with torch.inference_mode():
                for rows in rows_by_batch:
                    batch = collator.workspace_key_value(rows)
                    output = model(batch["input_ids"].to(device))
                    readout = workspace.last_retrieval_readout
                    candidate_hidden = workspace.last_retrieval_hidden
                    if readout is None or candidate_hidden is None:
                        raise RuntimeError(
                            "workspace KV readout is unavailable during dependency evaluation"
                        )
                    if label == "readout_permute":
                        if readout.shape[0] < 2:
                            raise ValueError(
                                "readout permutation diagnostic requires evaluation batch size >= 2"
                            )
                        readout = readout.roll(1, dims=0)
                    retrieval_loss, retrieval_accuracy, _ = key_value_retrieval_loss(
                        readout,
                        candidate_hidden,
                        batch,
                        temperature=workspace.retrieval_temperature,
                    )
                    answer_accuracy = workspace_kv_answer_accuracy(output.logits, batch)
                    answer_candidate_loss, answer_candidate_accuracy, answer_candidate_margin = (
                        workspace_kv_candidate_answer_metrics(output.logits, batch)
                    )
                    workspace.last_diag["explicit_kv_retrieval_loss"] = retrieval_loss.detach()
                    workspace.last_diag["explicit_kv_retrieval_accuracy"] = (
                        retrieval_accuracy.detach()
                    )
                    workspace.last_diag["explicit_kv_answer_accuracy"] = answer_accuracy.detach()
                    report = _module_diagnostics(workspace.last_diag)
                    report["candidate_answer_loss"] = float(answer_candidate_loss)
                    report["candidate_answer_accuracy"] = float(answer_candidate_accuracy)
                    report["candidate_answer_margin"] = float(answer_candidate_margin)
                    if model.workspace_kv_answer_head is not None:
                        direct_readout = workspace.last_retrieval_readout
                        if label == "readout_permute":
                            if direct_readout.shape[0] < 2:
                                raise ValueError(
                                    "direct answer readout permutation requires evaluation batch size >= 2"
                                )
                            direct_readout = direct_readout.roll(1, dims=0)
                        direct_logits = workspace_kv_direct_answer_logits(
                            model.workspace_kv_answer_head,
                            workspace.last_retrieval_hidden,
                            direct_readout,
                            model.output_weight(),
                            batch,
                        )
                        direct_loss, direct_accuracy, direct_margin = (
                            workspace_kv_direct_answer_metrics(direct_logits, batch)
                        )
                        report["direct_answer_candidate_loss"] = float(direct_loss)
                        report["direct_answer_candidate_accuracy"] = float(direct_accuracy)
                        report["direct_answer_candidate_margin"] = float(direct_margin)
                    reports.append(report)
                    model.pop_modulation_aux_loss()
            metrics = (
                ("explicit_kv_retrieval_accuracy", "explicit_kv_retrieval_loss")
                if label == "readout_permute"
                else (
                    "candidate_answer_accuracy",
                    "candidate_answer_loss",
                    "candidate_answer_margin",
                )
                if label == "answer_readout_permute"
                else (
                    "explicit_kv_answer_accuracy",
                    "explicit_kv_retrieval_accuracy",
                    "explicit_kv_retrieval_loss",
                    "candidate_answer_accuracy",
                    "candidate_answer_loss",
                    "candidate_answer_margin",
                )
            )
            for metric in metrics:
                observed = [report[metric] for report in reports if metric in report]
                if observed:
                    metric_name = metric.removeprefix("explicit_kv_")
                    values[f"workspace_kv_{label}_{metric_name}"] = sum(observed) / len(observed)
            for metric in (
                "direct_answer_candidate_accuracy",
                "direct_answer_candidate_loss",
                "direct_answer_candidate_margin",
            ):
                observed = [report[metric] for report in reports if metric in report]
                if observed:
                    metric_name = metric.removeprefix("direct_answer_candidate_")
                    values[f"workspace_kv_direct_answer_{label}_{metric_name}"] = sum(
                        observed
                    ) / len(observed)
    finally:
        backbone.workspace_eval_bypass = old_bypass
        backbone.workspace_eval_shuffle_readback = old_shuffle
        backbone.workspace_eval_permute_readback = old_permute
        model.train(was_training)
    return values


def _evaluate_modulation_pathways(model, stream, collator, device, batches: int, fixed_rows=None):
    """Compare full modulation against one-target and all-target bypasses.

    Every condition uses identical validation windows. Runtime bypass controls
    are restored afterward and never participate in training or checkpoint state.
    """
    backbone = model.backbone
    head = getattr(backbone, "modulation_head", None)
    if head is None or not head.targets:
        return {}
    targets = tuple(head.targets)
    stream_state = stream.state_dict()
    cpu_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    rows_by_batch = fixed_rows or [stream.next_batch() for _ in range(batches)]
    old_mode = backbone.eval_modulation_mode
    old_bypass_targets = set(backbone.eval_modulation_bypass_targets)
    was_training = model.training
    values = {}
    conditions: list[tuple[str, set[str]]] = [("full", set())]
    conditions.extend((f"without_{target}", {target}) for target in targets)
    conditions.append(("without_all", set(targets)))
    try:
        model.eval()
        for label, disabled in conditions:
            backbone.eval_modulation_mode = "off" if label == "without_all" else "checkpoint"
            backbone.eval_modulation_bypass_targets = disabled
            losses = []
            with torch.inference_mode():
                for rows in rows_by_batch:
                    batch = collator.text(rows)
                    output = model(batch["input_ids"].to(device))
                    losses.append(float(causal_lm_loss(output.logits, batch["labels"].to(device))))
            values[f"modulation_{label}_text_loss"] = sum(losses) / max(len(losses), 1)
    finally:
        backbone.eval_modulation_mode = old_mode
        backbone.eval_modulation_bypass_targets = old_bypass_targets
        model.train(was_training)
        stream.load_state_dict(stream_state)
        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
    full = values["modulation_full_text_loss"]
    for target in targets:
        values[f"modulation_{target}_bypass_loss_delta"] = (
            values[f"modulation_without_{target}_text_loss"] - full
        )
    values["modulation_all_bypass_loss_delta"] = values["modulation_without_all_text_loss"] - full
    return values


def _module_diagnostics(module) -> dict[str, float]:
    if not module:
        return {}
    result = {}
    for name, value in module.items():
        if torch.is_tensor(value) and value.numel() == 1:
            result[name] = float(value.detach().float().cpu())
        elif isinstance(value, float | int):
            result[name] = float(value)
    return result


def _evaluate_workspace_ignition_controls(
    model,
    rows_by_batch,
    collator,
    device,
    *,
    evaluation_rate: float | None = None,
):
    """Compare ignition selection against matched-rate and open/closed controls."""
    backbone = model.backbone
    workspace = getattr(backbone, "parallel_workspace", None)
    if workspace is None or workspace.Ws is None:
        raise ValueError("workspace ignition controls require an ignition-enabled dense workspace")
    if not rows_by_batch:
        raise ValueError("workspace ignition controls require fixed text evaluation batches")

    modes = ("salience_topk", "random_topk", "lowest_salience", "always_open", "always_closed")
    old_mode = workspace.ignition_eval_mode
    old_rate = workspace.ignition_eval_rate
    old_seed = workspace._ignition_eval_random_seed
    old_counter = workspace._ignition_eval_random_counter
    old_bypass = backbone.workspace_eval_bypass
    old_shuffle = backbone.workspace_eval_shuffle_readback
    was_training = model.training
    results = {}
    try:
        model.eval()
        backbone.workspace_eval_bypass = False
        backbone.workspace_eval_shuffle_readback = False
        workspace.ignition_eval_rate = evaluation_rate
        for mode in modes:
            workspace.ignition_eval_mode = mode
            workspace._ignition_eval_random_seed = 1701
            workspace._ignition_eval_random_counter = 0
            total_loss, total_tokens, diagnostics = 0.0, 0, []
            with torch.inference_mode():
                for rows in rows_by_batch:
                    batch = collator.text(rows)
                    output = model(batch["input_ids"].to(device))
                    labels = batch["labels"].to(device)
                    token_count = int(labels[:, 1:].ne(-100).sum().item())
                    if token_count:
                        total_loss += float(causal_lm_loss(output.logits, labels)) * token_count
                        total_tokens += token_count
                    diagnostics.append(_module_diagnostics(workspace.last_diag))
            diagnostic_names = set().union(*(row.keys() for row in diagnostics))
            results[mode] = {
                "text_loss": total_loss / max(total_tokens, 1),
                "text_loss_tokens": total_tokens,
                "examples": sum(len(rows) for rows in rows_by_batch),
                "diagnostics": {
                    name: sum(row[name] for row in diagnostics if name in row)
                    / max(sum(name in row for row in diagnostics), 1)
                    for name in sorted(diagnostic_names)
                },
            }
    finally:
        workspace.ignition_eval_mode = old_mode
        workspace.ignition_eval_rate = old_rate
        workspace._ignition_eval_random_seed = old_seed
        workspace._ignition_eval_random_counter = old_counter
        backbone.workspace_eval_bypass = old_bypass
        backbone.workspace_eval_shuffle_readback = old_shuffle
        model.train(was_training)
    return {"evaluation_rate": evaluation_rate, "modes": results}


def _runtime_diagnostics(model, trainer, device) -> dict:
    backbone = model.backbone
    modulation = getattr(backbone, "modulation_head", None)
    pws = getattr(backbone, "parallel_workspace", None)
    broadcast_diag = getattr(
        getattr(backbone, "backbone", None), "last_workspace_broadcast_diagnostics", {}
    )
    moe_blocks = getattr(getattr(backbone, "backbone", None), "moe_blocks", None)
    moe_routing_diag = {}
    for index, block in enumerate(moe_blocks or ()):
        last_diagnostics = getattr(block, "last_diagnostics", None)
        if callable(last_diagnostics):
            moe_routing_diag.update(
                {f"block{index}_{name}": value for name, value in last_diagnostics().items()}
            )
    ssm = getattr(backbone.backbone, "last_modulation_stats", {})
    learning_rates = {}
    for group in trainer.optimizer.param_groups:
        learning_rates[group.get("nm_group", "backbone")] = float(group["lr"])
    report = {
        "neuromodulator": (trainer.neuromodulator.diagnostics() if trainer.neuromodulator else {}),
        "neuromodulator_multipliers": (
            trainer.neuromodulator.multipliers() if trainer.neuromodulator else {}
        ),
        "gradient_group_norms": _module_diagnostics(
            getattr(trainer, "last_gradient_group_norms", {})
        ),
        "workspace_parameter_diagnostics": getattr(
            trainer, "last_workspace_parameter_diagnostics", {}
        ),
        "optimizer_group_settings": [
            {
                "group": group.get("nm_group", "backbone"),
                "learning_rate": float(group["lr"]),
                "weight_decay": float(group.get("weight_decay", 0.0)),
                "parameter_count": sum(parameter.numel() for parameter in group["params"]),
            }
            for group in trainer.optimizer.param_groups
        ],
        "learning_rates": learning_rates,
        "parallel_workspace": (
            _module_diagnostics(getattr(pws, "last_diag", {}))
            | ({"write_topk": float(pws.write_topk)} if pws is not None else {})
            | _module_diagnostics(broadcast_diag)
            | _module_diagnostics(getattr(model.backbone, "workspace_kv_diagnostics", {}))
        ),
        "moe_routing": _module_diagnostics(moe_routing_diag),
        "modulation": _module_diagnostics(getattr(modulation, "last_diagnostics", {})),
        "modulation_ssm": _module_diagnostics(ssm),
        "modulation_alpha_scale": (
            float(modulation.alpha_scale) if modulation is not None else None
        ),
    }
    if device.type == "cuda":
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        report["cuda_memory_mb"] = {
            "allocated": torch.cuda.memory_allocated(device) / 1e6,
            "reserved": torch.cuda.memory_reserved(device) / 1e6,
            "peak_allocated": torch.cuda.max_memory_allocated(device) / 1e6,
            "peak_reserved": torch.cuda.max_memory_reserved(device) / 1e6,
            "free": free_bytes / 1e6,
            "total": total_bytes / 1e6,
        }
    return report


@torch.inference_mode()
def _context_use_report(model, rows_by_batch, collator, device):
    """Measure next-token NLL by prior token reuse and sequence position."""
    categories = ("seen", "new", "pos<128", "pos>=1024")
    totals = {name: [0.0, 0] for name in categories}
    was_training = model.training
    model.eval()
    try:
        for rows in rows_by_batch:
            batch = collator.text(rows)
            ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            hidden, _ = model.encode(ids)
            model.pop_modulation_aux_loss()
            nll = chunked_lm_token_losses(hidden, model.output_weight(), labels)
            target = labels[:, 1:]
            valid = target.ne(-100)
            positions = torch.arange(target.size(1), device=device).expand_as(target)
            causal = torch.ones(
                target.size(1), target.size(1), dtype=torch.bool, device=device
            ).tril()
            prior_match = target.unsqueeze(-1) == ids[:, :-1].unsqueeze(1)
            prior_match &= causal.unsqueeze(0)
            seen = prior_match.any(-1) & valid
            masks = {
                "seen": seen,
                "new": valid & ~seen,
                "pos<128": valid & (positions < 128),
                "pos>=1024": valid & (positions >= 1024),
            }
            for name, mask in masks.items():
                totals[name][0] += float(nll[mask].sum().float().cpu())
                totals[name][1] += int(mask.sum().item())
    finally:
        model.train(was_training)
    return {name: round(total / max(count, 1), 5) for name, (total, count) in totals.items()} | {
        f"{name}_tokens": count for name, (_, count) in totals.items()
    }


def main():
    args = _parse_args()
    config = _apply_cli_overrides(LanguageRunConfig.load(args.config), args)
    architecture = config.architecture
    for name in (
        "batch_size",
        "hidden_size",
        "learning_rate",
        "minimum_learning_rate",
        "lr_schedule",
        "lr_decay_steps",
        "lr_decay_start_step",
        "adam_beta1",
        "adam_beta2",
        "accum_steps",
        "weight_decay",
        "warmup_steps",
        "evaluate_every",
        "evaluation_batches",
        "fixed_evaluation_batches",
        "workspace_diagnostic_every",
        "best_min_improvement",
        "ema_decay",
        "max_grad_norm",
        "adaptive_grad_clip_factor",
        "log_every",
        "max_sequence_tokens",
    ):
        setattr(args, name, getattr(config, name))
    if (
        args.batch_size < 1
        or args.accum_steps < 1
        or args.evaluate_every < 1
        or args.evaluation_batches < 1
        or args.fixed_evaluation_batches < 1
    ):
        raise SystemExit("batch size, accumulation, and evaluation intervals must be positive")
    if args.profile_steps < 0 or args.profile_warmup_steps < 0:
        raise SystemExit("profiler steps and warmup steps must be nonnegative")
    if args.workspace_ignition_eval_rate is not None and (
        not math.isfinite(args.workspace_ignition_eval_rate)
        or not 0.0 <= args.workspace_ignition_eval_rate <= 1.0
    ):
        raise SystemExit("--workspace-ignition-eval-rate must be between 0 and 1")
    if args.context_diagnostic_batches is None:
        args.context_diagnostic_batches = args.evaluation_batches
    if args.context_diagnostic_batches < 1:
        raise SystemExit("--context-diagnostic-batches must be positive")
    if args.collapse_diagnostics_every < 0:
        raise SystemExit("--collapse-diagnostics-every must be >= 0")
    if args.workspace_kv_test_examples is not None and args.workspace_kv_test_examples < 1:
        raise SystemExit("--workspace-kv-test-examples must be positive")
    if args.workspace_kv_train_examples < 1:
        raise SystemExit("--workspace-kv-train-examples must be positive")
    if args.carry_chunks < 1:
        raise SystemExit("--carry-chunks must be positive")
    if args.carry_chunks > 1:
        if not (
            architecture.workspace_parallel_dense or architecture.workspace_moe_broadcast_blocks
        ):
            raise SystemExit("--carry-chunks > 1 requires an active dense or MoE workspace")
    if args.evaluation_log_every is None:
        args.evaluation_log_every = args.evaluate_every
    if args.evaluation_log_every < 1 or args.evaluation_log_every % args.evaluate_every:
        raise SystemExit("--evaluation-log-every must be a positive multiple of --evaluate-every")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    device = torch.device(args.device)
    manifest_path = args.corpus_manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    corpus_root = manifest_path.parent
    tokenizer_metadata = manifest.get("tokenizer", {})
    manifest_tokenizer_path = manifest.get("tokenizer_path") or tokenizer_metadata.get("path")
    if args.tokenizer_path is None and manifest_tokenizer_path:
        candidate = Path(manifest_tokenizer_path)
        if not candidate.is_absolute():
            candidate = corpus_root / candidate
        config = replace(config, tokenizer_path=str(candidate.resolve()))
    if args.vocab_size is None and tokenizer_metadata.get("vocab_size"):
        config = replace(config, vocab_size=int(tokenizer_metadata["vocab_size"]))
    token_format = manifest.get("token_format", "jsonl")
    if token_format == "uint16-little-endian-flat-v1":
        packed_paths = manifest.get("packed_tokens", {})
        train_shards = [corpus_root / packed_paths["train"]] if "train" in packed_paths else []
        validation_shards = (
            [corpus_root / packed_paths["validation"]] if "validation" in packed_paths else []
        )
        text_token_counts = manifest.get("token_counts", {})
    elif token_format == "jsonl":
        train_shards = [corpus_root / p for p in manifest.get("shards", {}).get("train", [])]
        validation_shards = [
            corpus_root / p for p in manifest.get("shards", {}).get("validation", [])
        ]
        text_token_counts = manifest.get("token_counts", {})
    else:
        raise SystemExit(f"unsupported corpus token format {token_format!r}")
    train_corpus_tokens = int(text_token_counts.get("train_tokens", 0) or 0)
    if not train_shards or not validation_shards:
        raise SystemExit("corpus manifest must contain train and validation token data")
    tokenizer_path = Path(config.tokenizer_path)
    if not tokenizer_path.is_absolute():
        tokenizer_path = Path.cwd() / tokenizer_path
    tokenizer_path = tokenizer_path.resolve()
    tokenizer = load_tokenizer(tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size != config.vocab_size:
        raise SystemExit(f"config vocab_size={config.vocab_size} but tokenizer has {vocab_size}")
    collator = LanguageCollator(tokenizer, max_length=config.max_sequence_tokens)
    collator.workspace_kv_retrieval_weight = config.workspace_kv_retrieval_weight
    collator.workspace_kv_candidate_answer_weight = config.workspace_kv_candidate_answer_weight
    collator.workspace_kv_direct_answer_weight = config.workspace_kv_direct_answer_weight
    eos_id = collator.eos_id if args.single_doc_windows else None

    sources = {"text": train_shards}
    world_root = args.world_data_dir.resolve() if args.world_data_dir else None
    workspace_kv_root = args.workspace_kv_data_dir.resolve() if args.workspace_kv_data_dir else None
    sources.update(
        {
            "same_state": [world_root / "state_views.jsonl"] if world_root else [],
            "transition": [world_root / "transitions.jsonl"] if world_root else [],
            "logic": [world_root / "logic.jsonl"] if world_root else [],
            "dialogue": [path.resolve() for path in args.dialogue_jsonl],
            "workspace_kv": ([workspace_kv_root / "train.jsonl.gz"] if workspace_kv_root else []),
        }
    )
    weights = config.loss_weights
    for objective in ("text", "same_state", "transition", "logic", "dialogue", "workspace_kv"):
        if getattr(weights, objective) > 0 and (
            not sources[objective] or not all(Path(p).is_file() for p in sources[objective])
        ):
            raise SystemExit(f"enabled objective {objective!r} is missing its data file(s)")

    available = [
        name
        for name, paths in sources.items()
        if getattr(weights, name) > 0 and paths and all(Path(p).is_file() for p in paths)
    ]
    if "text" not in available:
        raise SystemExit("language training requires an enabled text objective")
    sampling = {name: float(config.objective_sampling_weights.get(name, 0.0)) for name in available}
    if any(value < 0 for value in sampling.values()) or sum(sampling.values()) <= 0:
        raise SystemExit("active objectives need nonnegative sampling weights with positive total")
    for name, value in sampling.items():
        if value <= 0:
            raise SystemExit(f"active objective {name!r} needs a positive sampling weight")

    model = LanguageWorldModel(
        vocab_size,
        hidden_size=config.hidden_size,
        architecture=architecture,
        pad_token_id=tokenizer.token_to_id("<pad>"),
        workspace_kv_direct_answer_head=config.workspace_kv_direct_answer_weight > 0,
    ).to(device=device, dtype=torch.float32)
    model.carry_chunks = args.carry_chunks
    model.backbone.workspace_eval_bypass = args.workspace_null
    if architecture.workspace_moe_compile_recurrence:
        workspace_broadcast = getattr(model.backbone.backbone, "workspace_broadcast", None)
        if workspace_broadcast is None:
            raise SystemExit("compiled MoE recurrence was requested but no MoE workspace was built")
        if device.type == "cuda":
            print(
                "precompiling MoE workspace recurrence; first run may take several minutes",
                flush=True,
            )
            workspace_broadcast.precompile_recurrence(config.batch_size, device=device)
            if not workspace_broadcast._compiled_recurrence_failed:
                print("MoE workspace recurrence precompile complete", flush=True)
        else:
            print("CUDA unavailable; MoE workspace recurrence will use eager execution", flush=True)
    optimizer = torch.optim.AdamW(
        _optimizer_groups(model, args.weight_decay, architecture.modulation_lr_scale),
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
    )
    nm_arms = set(architecture.effective_neuromod_arms)
    nm_mode = (
        "plasticity"
        if "plasticity" in nm_arms
        else (
            "lr"
            if "lr" in nm_arms
            else "consolidation"
            if "consolidation" in nm_arms
            else "random"
            if "random" in nm_arms
            else "off"
        )
    )
    nm_groups = list(architecture.neuromod_groups)
    neuromodulator = Neuromodulator(
        groups=nm_groups,
        r=architecture.neuromod_range,
        update_every=architecture.neuromod_every,
        slew=architecture.neuromod_slew,
        clipped_rate_threshold=architecture.neuromod_clip_rate_threshold,
        mode=nm_mode,
        seed=config.seed if architecture.neuromod_seed == 0 else architecture.neuromod_seed,
    )
    trainer = InterleavedTrainer(
        model,
        optimizer,
        weights=weights,
        grad_clip=args.max_grad_norm,
        neuromodulator=neuromodulator,
        base_lr=args.learning_rate,
        min_lr=args.minimum_learning_rate,
        total_steps=architecture.total_steps,
        warmup_steps=args.warmup_steps,
        lr_schedule=args.lr_schedule,
        lr_decay_steps=args.lr_decay_steps,
        lr_decay_start_step=args.lr_decay_start_step,
        adaptive_clip_factor=args.adaptive_grad_clip_factor,
        loss_outlier_gating=(architecture.neuromod_loss_outlier_gating and "gate" in nm_arms),
        gate_kappa=architecture.neuromod_gate_kappa,
        consolidation_lambda=architecture.neuromod_consolidation_lambda,
        consolidation_enabled="consolidation" in nm_arms,
        gradient_gating="gate" in nm_arms,
        modulation_alpha_warmup_steps=architecture.modulation_alpha_warmup_steps,
        workspace_diagnostics_every=args.collapse_diagnostics_every,
    )
    ema = ExponentialMovingAverage(model, decay=args.ema_decay)
    if architecture.total_steps < 1 or architecture.checkpoint_every < 1:
        raise SystemExit("total_steps and checkpoint_every in the run config must be positive")
    input_hashes = {
        name: [file_sha256(path) for path in paths]
        for name, paths in sources.items()
        if paths and all(Path(path).is_file() for path in paths)
    }
    workspace_kv_test_path = (
        workspace_kv_root / "test.jsonl.gz"
        if workspace_kv_root and (workspace_kv_root / "test.jsonl.gz").is_file()
        else None
    )
    if workspace_kv_test_path is not None:
        input_hashes["workspace_kv_test"] = [file_sha256(workspace_kv_test_path)]
    run_config = config.to_dict() | {
        "corpus_manifest_sha256": file_sha256(manifest_path),
        "input_hashes": input_hashes,
        "validation_text_hashes": [file_sha256(path) for path in validation_shards],
        "fixed_text_validation_seed": config.seed + 909 + available.index("text") * 41,
        "batch_size": args.batch_size,
        "hidden_size": args.hidden_size,
        "learning_rate": args.learning_rate,
        "minimum_learning_rate": args.minimum_learning_rate,
        "lr_schedule": args.lr_schedule,
        "lr_decay_steps": args.lr_decay_steps,
        "lr_decay_start_step": args.lr_decay_start_step,
        "resolved_lr_decay_start_step": trainer.lr_decay_start_step,
        "adam_betas": [args.adam_beta1, args.adam_beta2],
        "accum_steps": args.accum_steps,
        "warmup_steps": args.warmup_steps,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "adaptive_grad_clip_factor": args.adaptive_grad_clip_factor,
        "evaluate_every": args.evaluate_every,
        "evaluation_batches": args.evaluation_batches,
        "fixed_evaluation_batches": args.fixed_evaluation_batches,
        "workspace_diagnostic_every": args.workspace_diagnostic_every,
        "best_min_improvement": args.best_min_improvement,
        "ema_decay": args.ema_decay,
        "device": str(device),
        "workspace_null": args.workspace_null,
        "carry_chunks": args.carry_chunks,
        "single_doc_windows": args.single_doc_windows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_path = args.output_dir / "diagnostics.jsonl"
    (args.output_dir / "diagnostics_config.json").write_text(
        json.dumps(
            {
                "workspace_dependency_diagnostics": args.workspace_dependency_diagnostics,
                "modulation_pathway_diagnostics": args.modulation_pathway_diagnostics,
                "context_use_diagnostics": args.context_use_diagnostics,
                "context_diagnostic_batches": args.context_diagnostic_batches,
                "evaluation_batches": args.evaluation_batches,
                "fixed_evaluation_batches": args.fixed_evaluation_batches,
                "workspace_diagnostic_every": args.workspace_diagnostic_every,
                "best_min_improvement": args.best_min_improvement,
                "ema_decay": args.ema_decay,
                "log_every": args.log_every,
                "evaluation_log_every": args.evaluation_log_every,
                "evaluation_logging": args.evaluation_logging,
                "diagnostics_jsonl": args.diagnostics_jsonl,
                "collapse_diagnostics_every": args.collapse_diagnostics_every,
                "profile_steps": args.profile_steps,
                "profile_warmup_steps": args.profile_warmup_steps,
                "profile_dir": str(args.profile_dir or (args.output_dir / "profiles")),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "resolved_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )
    if not args.resume:
        (args.output_dir / "evaluations.jsonl").write_text("", encoding="utf-8")
        diagnostics_path.write_text("", encoding="utf-8")
    checkpoint_path = args.output_dir / "latest.pt"
    best_checkpoint_path = args.output_dir / "best.pt"
    best_ema_checkpoint_path = args.output_dir / "best_ema.pt"
    saved_data_state = {}
    prior_validation = None
    pending_retention_drop = 0.0
    pending_lesson_event = False
    text_tokens_seen = 0
    text_token_history_complete = True
    best_raw_validation = float("inf")
    best_ema_validation = float("inf")
    if args.resume:
        resume = load_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            config=run_config,
            tokenizer_path=tokenizer_path,
            map_location="cpu",
        )
        extra_state = resume["extra_state"]
        trainer.load_state_dict(extra_state["trainer"])
        saved_data_state = resume["data_state"]
        prior_validation = extra_state.get("validation_loss")
        saved_sampler_state = extra_state.get("sampler_rng")
        pending_retention_drop = float(extra_state.get("pending_retention_drop", 0.0))
        pending_lesson_event = bool(extra_state.get("pending_lesson_event", False))
        saved_text_tokens_seen = extra_state.get("text_tokens_seen")
        if saved_text_tokens_seen is None:
            saved_text_stream = saved_data_state.get("text", {})
            sampled_windows = saved_text_stream.get("windows_sampled")
            text_token_history_complete = sampled_windows is not None
            saved_text_tokens_seen = (
                int(sampled_windows) * config.max_sequence_tokens
                if token_format == "uint16-little-endian-flat-v1" and sampled_windows is not None
                else 0
            )
        text_tokens_seen = int(saved_text_tokens_seen)
        text_token_history_complete = bool(
            extra_state.get("text_token_history_complete", text_token_history_complete)
        )
        if extra_state.get("ema") is not None:
            ema.load_state_dict(extra_state["ema"])
        else:
            ema.reset(model)
        if best_checkpoint_path.is_file():
            best_snapshot = torch.load(best_checkpoint_path, map_location="cpu", weights_only=False)
            best_raw_validation = float(
                best_snapshot.get("validation_metrics", {}).get("text_loss", float("inf"))
            )
        if best_ema_checkpoint_path.is_file():
            best_ema_snapshot = torch.load(
                best_ema_checkpoint_path, map_location="cpu", weights_only=False
            )
            best_ema_validation = float(
                best_ema_snapshot.get("validation_metrics", {}).get("ema_text_loss", float("inf"))
            )
    else:
        saved_sampler_state = None

    streams = {}
    for i, (name, paths) in enumerate(sources.items()):
        if name not in available:
            continue
        if name == "text" and token_format == "uint16-little-endian-flat-v1":
            streams[name] = _text_batches(
                paths[0],
                int(text_token_counts["train_tokens"]),
                args.batch_size,
                config.max_sequence_tokens,
                config.seed + i * 37,
                saved_data_state.get(name),
                eos_id=eos_id,
            )
        else:
            streams[name] = _batches(
                paths, args.batch_size, config.seed + i * 37, saved_data_state.get(name)
            )
    validation_paths = {
        "text": validation_shards,
        "same_state": [world_root / "state_views.jsonl"] if world_root else [],
        "transition": [world_root / "transitions.jsonl"] if world_root else [],
        "logic": [world_root / "logic.jsonl"] if world_root else [],
        "dialogue": [path.resolve() for path in args.dialogue_jsonl],
        "workspace_kv": ([workspace_kv_root / "validation.jsonl.gz"] if workspace_kv_root else []),
    }
    validation_streams = {}
    validation_seeds = {}
    for i, name in enumerate(available):
        validation_seed = config.seed + 909 + i * 41
        validation_seeds[name] = validation_seed
        if name == "text" and token_format == "uint16-little-endian-flat-v1":
            validation_streams[name] = _text_batches(
                validation_paths[name][0],
                int(text_token_counts["validation_tokens"]),
                args.batch_size,
                config.max_sequence_tokens,
                validation_seed,
                saved_data_state.get("validation_text"),
                eos_id=eos_id,
            )
        else:
            validation_streams[name] = _batches(
                validation_paths[name],
                args.batch_size,
                validation_seed,
                saved_data_state.get(f"validation_{name}"),
                split="validation",
            )
    fixed_text_rows = None
    if "text" in validation_streams:
        text_validation_seed = validation_seeds["text"]
        if token_format == "uint16-little-endian-flat-v1":
            fixed_text_stream = _text_batches(
                validation_paths["text"][0],
                int(text_token_counts["validation_tokens"]),
                args.batch_size,
                config.max_sequence_tokens,
                text_validation_seed,
                eos_id=eos_id,
            )
        else:
            fixed_text_stream = _batches(
                validation_paths["text"],
                args.batch_size,
                text_validation_seed,
                split="validation",
            )
        fixed_text_rows = [
            fixed_text_stream.next_batch() for _ in range(args.fixed_evaluation_batches)
        ]
    workspace_diagnostic_rows = None
    workspace_dependency_rows = None
    if "text" in validation_streams and (
        args.workspace_dependency_diagnostics
        or args.modulation_pathway_diagnostics
        or args.context_use_diagnostics
    ):
        workspace_diagnostic_rows = fixed_text_rows
    if args.workspace_dependency_diagnostics and workspace_diagnostic_rows is not None:
        workspace_dependency_rows = {"text": fixed_text_rows}
        for objective in available:
            if objective == "text":
                continue
            fixed_stream = _batches(
                validation_paths[objective],
                args.batch_size,
                validation_seeds[objective],
                split="validation",
            )
            workspace_dependency_rows[objective] = [
                fixed_stream.next_batch() for _ in range(args.fixed_evaluation_batches)
            ]
    workspace_kv_diagnostic_rows = None
    if args.workspace_kv_dependency_diagnostics and "workspace_kv" in validation_streams:
        kv_validation_stream = validation_streams["workspace_kv"]
        validation_state = kv_validation_stream.state_dict()
        workspace_kv_diagnostic_rows = [
            kv_validation_stream.next_batch() for _ in range(args.evaluation_batches)
        ]
        kv_validation_stream.load_state_dict(validation_state)
    sampler_rng = random.Random(config.seed + trainer.step_index)
    if saved_sampler_state is not None:
        sampler_rng.setstate(saved_sampler_state)
    print(
        f"device={device} vocab={vocab_size} objectives={','.join(available)} "
        f"steps={architecture.total_steps} start={trainer.step_index}",
        flush=True,
    )

    window_started = time.perf_counter()
    window_eval_seconds = 0.0
    window_steps = 0
    window_text_tokens = 0
    last_evaluated_step = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    profiler = None
    profiler_finished = False
    profiler_optimizer_steps = 0
    profile_dir = args.profile_dir or (args.output_dir / "profiles")
    if args.profile_steps:
        profile_dir.mkdir(parents=True, exist_ok=True)

        def save_profile_trace(trace):
            trace_path = profile_dir / f"train_step_{trace.step_num}.json"
            trace.export_chrome_trace(str(trace_path))
            print(f"profiler trace written to {trace_path}", flush=True)

        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        profiler = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(
                wait=0,
                warmup=args.profile_warmup_steps,
                active=args.profile_steps,
                repeat=1,
            ),
            on_trace_ready=save_profile_trace,
            record_shapes=True,
            profile_memory=True,
        )
        profiler.start()
        print(
            f"profiling optimizer steps={args.profile_steps} warmup={args.profile_warmup_steps} "
            f"trace_dir={profile_dir}",
            flush=True,
        )

    while trainer.step_index < architecture.total_steps:
        names = list(streams)
        objective = sampler_rng.choices(names, weights=[sampling[name] for name in names], k=1)[0]
        rows = streams[objective].next_batch()
        if objective == "text" and args.accum_steps > 1:
            microbatches = [rows]
            microbatches.extend(
                streams[objective].next_batch() for _ in range(args.accum_steps - 1)
            )
            rows = AccumulatedBatches(tuple(microbatches))
        if objective == "dialogue":
            rows = [row for row in rows if row.get("split", "train") == "train"]
            if not rows:
                continue
        eval_signals = {}
        if pending_lesson_event:
            eval_signals["retention_drop"] = pending_retention_drop
        result = trainer.step(
            {objective: rows},
            lambda name, batch: _forward_loss(model, collator, tokenizer, device, name, batch),
            lesson_event=pending_lesson_event,
            eval_signals=eval_signals,
        )
        ema.update(model)
        pending_retention_drop, pending_lesson_event = 0.0, False
        window_steps += 1
        if objective == "text":
            text_microbatches = rows.batches if isinstance(rows, AccumulatedBatches) else (rows,)
            observed_text_tokens = sum(
                len(row["input_ids"]) for microbatch in text_microbatches for row in microbatch
            )
            window_text_tokens += observed_text_tokens
            text_tokens_seen += observed_text_tokens
        if result.step % args.log_every == 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = max(time.perf_counter() - window_started - window_eval_seconds, 1e-9)
            runtime_diag = _runtime_diagnostics(model, trainer, device)
            memory = runtime_diag.get("cuda_memory_mb", {})
            steps_per_second = window_steps / elapsed
            eta_hours = (
                max(architecture.total_steps - result.step, 0) / max(steps_per_second, 1e-9) / 3600
            )
            corpus_pass_summary = (
                f" train_corpus_passes={text_tokens_seen / train_corpus_tokens:.4f}"
                if train_corpus_tokens and text_token_history_complete
                else ""
            )
            rate_summary = (
                f" optimizer_steps/s={steps_per_second:.2f}"
                f" text_tokens/s={window_text_tokens / elapsed:.0f}"
                f" text_tokens_seen={text_tokens_seen}{corpus_pass_summary}"
                f" token_history_complete={int(text_token_history_complete)}"
                f" ETA_hours={eta_hours:.1f}"
            )
            components = " ".join(
                f"{name}={value:.4f}" for name, value in result.components.items()
            )
            diag_parts = [
                f"grad_norm={result.grad_norm:.4g}",
                f"clipped={int(result.clipped)}",
                f"clip_limit={result.clip_threshold if result.clip_threshold is not None else 0:.4g}",
                f"clip_scale={result.clip_scale:.4g}",
                f"grad_gate={int(result.gradient_gate_applied)}",
                f"loss_gate={int(result.loss_gate_applied)}",
            ]
            if runtime_diag["modulation_alpha_scale"] is not None:
                diag_parts.append(f"mod_alpha_scale={runtime_diag['modulation_alpha_scale']:.3f}")
            if memory:
                diag_parts.append(
                    "cuda_mb="
                    f"alloc:{memory['allocated']:.0f}/peak:{memory['peak_allocated']:.0f} "
                    f"reserved:{memory['reserved']:.0f}/peak:{memory['peak_reserved']:.0f} "
                    f"free:{memory['free']:.0f}/{memory['total']:.0f}"
                )
            if runtime_diag["neuromodulator_multipliers"]:
                mults = runtime_diag["neuromodulator_multipliers"]
                nm_state = runtime_diag["neuromodulator"]
                diag_parts.append(
                    "neuromod="
                    + ",".join(f"{k}:{v:.3f}" for k, v in sorted(mults.items()))
                    + f" loss_ema:{nm_state.get('loss_fast') or 0:.4g}"
                    + f"/{nm_state.get('loss_slow') or 0:.4g}"
                    + f" grad_ema:{nm_state.get('gn_ema') or 0:.4g}"
                    + f" clipped_ema:{nm_state.get('clipped_ema') or 0:.3f}"
                    + f" clip_rate_limit:{nm_state.get('clipped_rate_threshold', 0.95):.3f}"
                )
            if runtime_diag["gradient_group_norms"]:
                diag_parts.append(
                    "grad_groups="
                    + ",".join(
                        f"{k}:{v:.3g}"
                        for k, v in sorted(runtime_diag["gradient_group_norms"].items())
                    )
                )
            parameter_diagnostics = runtime_diag["workspace_parameter_diagnostics"]
            if parameter_diagnostics:
                probe_names = (
                    "Wo.weight",
                    "Wk.weight",
                    "Wv.weight",
                    "Wu.weight",
                    "Wq.weight",
                    "retrieval_query.weight",
                    "retrieval_value.weight",
                )
                probes = []
                for probe_name in probe_names:
                    item = parameter_diagnostics.get(probe_name)
                    if item is None:
                        continue
                    grad_preclip = item["gradient_rms_preclip"]
                    grad_postclip = item["gradient_rms_postclip"]
                    grad_preclip = float("nan") if grad_preclip is None else grad_preclip
                    grad_postclip = float("nan") if grad_postclip is None else grad_postclip
                    probes.append(
                        f"{probe_name}:p={item['parameter_rms_before']:.2g}"
                        f",g={grad_preclip:.2g}->{grad_postclip:.2g}"
                        f",u/p={item['update_to_parameter_rms']:.2g}"
                    )
                if probes:
                    diag_parts.append("workspace_params=" + ";".join(probes))
            diag_parts.append(
                "lr="
                + ",".join(
                    f"{k}:{v:.2e}" for k, v in sorted(runtime_diag["learning_rates"].items())
                )
            )
            for label in ("parallel_workspace", "modulation", "modulation_ssm"):
                metrics = runtime_diag[label]
                if metrics:
                    diag_parts.append(
                        label + "=" + ",".join(f"{k}:{v:.3g}" for k, v in sorted(metrics.items()))
                    )
            print(
                f"step={result.step} loss={result.loss:.5f} objective={objective} {components}"
                f"{rate_summary} " + " ".join(diag_parts),
                flush=True,
            )
            if args.diagnostics_jsonl:
                with diagnostics_path.open("a", encoding="utf-8") as report:
                    report.write(
                        json.dumps(
                            {
                                "step": result.step,
                                "objective": objective,
                                "loss": result.loss,
                                "components": result.components,
                                "optimizer_steps_per_second": steps_per_second,
                                "text_token_positions_per_second": window_text_tokens / elapsed,
                                "text_tokens_seen": text_tokens_seen,
                                "text_token_history_complete": text_token_history_complete,
                                "train_corpus_tokens": train_corpus_tokens or None,
                                "train_corpus_passes": (
                                    text_tokens_seen / train_corpus_tokens
                                    if train_corpus_tokens and text_token_history_complete
                                    else None
                                ),
                                "gradient_norm": result.grad_norm,
                                "clipped": result.clipped,
                                "clip_threshold": result.clip_threshold,
                                "clip_scale": result.clip_scale,
                                "gradient_gate_applied": result.gradient_gate_applied,
                                "loss_gate_applied": result.loss_gate_applied,
                                **runtime_diag,
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )
            window_started = time.perf_counter()
            window_eval_seconds = 0.0
            window_steps = 0
            window_text_tokens = 0
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
        evaluate_now = result.step % args.evaluate_every == 0
        if evaluate_now:
            last_evaluated_step = result.step
            eval_started = time.perf_counter()
            diagnostics_now = (
                args.workspace_dependency_diagnostics or args.modulation_pathway_diagnostics
            ) and result.step % args.workspace_diagnostic_every == 0
            validation_metrics = _evaluate_validation(
                model,
                validation_streams,
                collator,
                tokenizer,
                device,
                evaluation_batches=args.evaluation_batches,
                fixed_text_rows=fixed_text_rows,
                workspace_task_rows=workspace_dependency_rows,
                workspace_diagnostics=(args.workspace_dependency_diagnostics and diagnostics_now),
                workspace_kv_rows=workspace_kv_diagnostic_rows,
                ema=ema,
                loss_weights=config.loss_weights,
            )
            validation_metrics["text_tokens_seen"] = text_tokens_seen
            validation_metrics["text_token_history_complete"] = text_token_history_complete
            validation_metrics["train_corpus_tokens"] = train_corpus_tokens or None
            validation_metrics["train_corpus_passes"] = (
                text_tokens_seen / train_corpus_tokens
                if train_corpus_tokens and text_token_history_complete
                else None
            )
            best_raw_validation, raw_best_updated = _update_best_snapshot(
                best_checkpoint_path,
                model,
                score=validation_metrics["text_loss"],
                best_score=best_raw_validation,
                min_improvement=args.best_min_improvement,
                step=result.step,
                config=run_config,
                tokenizer_path=tokenizer_path,
                validation_metrics=validation_metrics,
                weight_kind="raw",
            )
            best_ema_validation, ema_best_updated = _update_best_snapshot(
                best_ema_checkpoint_path,
                model,
                score=validation_metrics["ema_text_loss"],
                best_score=best_ema_validation,
                min_improvement=args.best_min_improvement,
                step=result.step,
                config=run_config,
                tokenizer_path=tokenizer_path,
                validation_metrics=validation_metrics,
                weight_kind="ema",
                ema=ema,
            )
            validation_metrics["best_raw_checkpoint_updated"] = raw_best_updated
            validation_metrics["best_ema_checkpoint_updated"] = ema_best_updated
            validation_metrics["best_raw_text_loss"] = best_raw_validation
            validation_metrics["best_ema_text_loss"] = best_ema_validation
            validation_loss = validation_metrics.get("text_loss")
            if validation_loss is not None:
                retention_drop = (
                    max(0.0, (validation_loss - prior_validation) / max(prior_validation, 1e-8))
                    if prior_validation is not None
                    else 0.0
                )
                prior_validation = validation_loss
                pending_retention_drop = retention_drop
                pending_lesson_event = architecture.neuromod_retention_control
            else:
                # Retention control is driven by text validation. KV-only (or
                # other non-text) runs have no such signal, so skip the lesson
                # event instead of indexing a missing text_loss metric.
                retention_drop = 0.0
                pending_retention_drop = 0.0
                pending_lesson_event = False
            if args.evaluation_logging and result.step % args.evaluation_log_every == 0:
                if (
                    args.modulation_pathway_diagnostics
                    and diagnostics_now
                    and "text" in validation_streams
                ):
                    validation_metrics.update(
                        _evaluate_modulation_pathways(
                            model,
                            validation_streams["text"],
                            collator,
                            device,
                            len(workspace_diagnostic_rows or ()),
                            fixed_rows=workspace_diagnostic_rows,
                        )
                    )
                print(
                    f"step={result.step} validation={json.dumps(validation_metrics, sort_keys=True)} "
                    f"retention_drop={retention_drop:.5f}",
                    flush=True,
                )
                with (args.output_dir / "evaluations.jsonl").open("a", encoding="utf-8") as report:
                    report.write(json.dumps({"step": result.step, **validation_metrics}) + "\n")
                if args.diagnostics_jsonl:
                    with diagnostics_path.open("a", encoding="utf-8") as report:
                        report.write(
                            json.dumps(
                                {
                                    "step": result.step,
                                    "event": "evaluation",
                                    "validation": validation_metrics,
                                    "retention_drop": retention_drop,
                                    "text_tokens_seen": text_tokens_seen,
                                    "text_token_history_complete": text_token_history_complete,
                                    "train_corpus_tokens": train_corpus_tokens or None,
                                    "train_corpus_passes": (
                                        text_tokens_seen / train_corpus_tokens
                                        if train_corpus_tokens and text_token_history_complete
                                        else None
                                    ),
                                },
                                sort_keys=True,
                            )
                            + "\n"
                        )
            window_eval_seconds += time.perf_counter() - eval_started
        if (
            trainer.consolidation_enabled
            and result.step % architecture.consolidation_anchor_every == 0
        ):
            trainer.refresh_consolidation_anchor()
        checkpoint_now = result.step % architecture.checkpoint_every == 0
        if checkpoint_now:
            data_state = {name: stream.state_dict() for name, stream in streams.items()}
            data_state.update(
                {
                    f"validation_{name}": stream.state_dict()
                    for name, stream in validation_streams.items()
                }
            )
            save_checkpoint(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                step=result.step,
                config=run_config,
                tokenizer_path=tokenizer_path,
                data_state=data_state,
                extra_state={
                    "trainer": trainer.state_dict(),
                    "validation_loss": prior_validation,
                    "sampler_rng": sampler_rng.getstate(),
                    "pending_retention_drop": pending_retention_drop,
                    "pending_lesson_event": pending_lesson_event,
                    "text_tokens_seen": text_tokens_seen,
                    "text_token_history_complete": text_token_history_complete,
                    "best_raw_validation": best_raw_validation,
                    "best_ema_validation": best_ema_validation,
                    "ema": ema.state_dict(),
                },
            )
        if profiler is not None and not profiler_finished:
            profiler.step()
            profiler_optimizer_steps += 1
            if profiler_optimizer_steps >= args.profile_warmup_steps + args.profile_steps:
                profiler.stop()
                profiler_finished = True

    if profiler is not None and not profiler_finished:
        profiler.stop()
        profiler_finished = True
        if profiler_optimizer_steps < args.profile_warmup_steps + args.profile_steps:
            print("training ended before the requested profiler window completed", flush=True)

    # A resumed run may already be at total_steps. Still evaluate that
    # checkpoint so inference-only changes can be measured without another
    # optimizer update.
    final_diagnostic_due = (
        args.workspace_dependency_diagnostics or args.modulation_pathway_diagnostics
    ) and trainer.step_index % args.workspace_diagnostic_every != 0
    if trainer.step_index > 0 and (
        last_evaluated_step != trainer.step_index or final_diagnostic_due
    ):
        validation_metrics = _evaluate_validation(
            model,
            validation_streams,
            collator,
            tokenizer,
            device,
            evaluation_batches=args.evaluation_batches,
            fixed_text_rows=fixed_text_rows,
            workspace_task_rows=workspace_dependency_rows,
            workspace_diagnostics=args.workspace_dependency_diagnostics,
            workspace_kv_rows=workspace_kv_diagnostic_rows,
            ema=ema,
            loss_weights=config.loss_weights,
        )
        best_raw_validation, raw_best_updated = _update_best_snapshot(
            best_checkpoint_path,
            model,
            score=validation_metrics["text_loss"],
            best_score=best_raw_validation,
            min_improvement=args.best_min_improvement,
            step=trainer.step_index,
            config=run_config,
            tokenizer_path=tokenizer_path,
            validation_metrics=validation_metrics,
            weight_kind="raw",
        )
        best_ema_validation, ema_best_updated = _update_best_snapshot(
            best_ema_checkpoint_path,
            model,
            score=validation_metrics["ema_text_loss"],
            best_score=best_ema_validation,
            min_improvement=args.best_min_improvement,
            step=trainer.step_index,
            config=run_config,
            tokenizer_path=tokenizer_path,
            validation_metrics=validation_metrics,
            weight_kind="ema",
            ema=ema,
        )
        validation_metrics["best_raw_checkpoint_updated"] = raw_best_updated
        validation_metrics["best_ema_checkpoint_updated"] = ema_best_updated
        validation_metrics["best_raw_text_loss"] = best_raw_validation
        validation_metrics["best_ema_text_loss"] = best_ema_validation
        validation_metrics["text_tokens_seen"] = text_tokens_seen
        validation_metrics["text_token_history_complete"] = text_token_history_complete
        validation_metrics["train_corpus_tokens"] = train_corpus_tokens or None
        validation_metrics["train_corpus_passes"] = (
            text_tokens_seen / train_corpus_tokens
            if train_corpus_tokens and text_token_history_complete
            else None
        )
        print(
            f"step={trainer.step_index} final_validation="
            f"{json.dumps(validation_metrics, sort_keys=True)}",
            flush=True,
        )
        if args.evaluation_logging:
            with (args.output_dir / "evaluations.jsonl").open("a", encoding="utf-8") as report:
                report.write(
                    json.dumps(
                        {
                            "step": trainer.step_index,
                            **validation_metrics,
                            "final_evaluation": True,
                        }
                    )
                    + "\n"
                )
        if args.diagnostics_jsonl:
            with diagnostics_path.open("a", encoding="utf-8") as report:
                report.write(
                    json.dumps(
                        {
                            "step": trainer.step_index,
                            "event": "final_evaluation",
                            "validation": validation_metrics,
                            "text_tokens_seen": text_tokens_seen,
                            "text_token_history_complete": text_token_history_complete,
                            "train_corpus_tokens": train_corpus_tokens or None,
                            "train_corpus_passes": (
                                text_tokens_seen / train_corpus_tokens
                                if train_corpus_tokens and text_token_history_complete
                                else None
                            ),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
    if args.workspace_ignition_controls:
        control_rows = workspace_diagnostic_rows
        if control_rows is None:
            text_stream = validation_streams.get("text")
            if text_stream is None:
                raise ValueError("ignition controls require a text validation stream")
            stream_state = text_stream.state_dict()
            try:
                control_rows = [
                    text_stream.next_batch() for _ in range(args.fixed_evaluation_batches)
                ]
            finally:
                text_stream.load_state_dict(stream_state)
        control_report = _evaluate_workspace_ignition_controls(
            model,
            control_rows,
            collator,
            device,
            evaluation_rate=args.workspace_ignition_eval_rate,
        )
        control_report["step"] = trainer.step_index
        control_path = args.output_dir / "workspace_ignition_controls.json"
        control_path.write_text(json.dumps(control_report, indent=2) + "\n", encoding="utf-8")
        print(
            "workspace ignition controls=" + json.dumps(control_report, sort_keys=True),
            flush=True,
        )
    data_state = {name: stream.state_dict() for name, stream in streams.items()}
    data_state.update(
        {f"validation_{name}": stream.state_dict() for name, stream in validation_streams.items()}
    )
    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        step=trainer.step_index,
        config=run_config,
        tokenizer_path=tokenizer_path,
        data_state=data_state,
        extra_state={
            "trainer": trainer.state_dict(),
            "validation_loss": prior_validation,
            "sampler_rng": sampler_rng.getstate(),
            "pending_retention_drop": pending_retention_drop,
            "pending_lesson_event": pending_lesson_event,
            "text_tokens_seen": text_tokens_seen,
            "text_token_history_complete": text_token_history_complete,
            "best_raw_validation": best_raw_validation,
            "best_ema_validation": best_ema_validation,
            "ema": ema.state_dict(),
        },
    )
    print(
        f"training complete at step {trainer.step_index}; checkpoint={checkpoint_path}", flush=True
    )
    if args.context_use_diagnostics and workspace_diagnostic_rows is not None:
        backbone = model.backbone
        old_bypass = backbone.workspace_eval_bypass
        diagnostic_rows = workspace_diagnostic_rows[: args.context_diagnostic_batches]
        context_reports = {}
        try:
            for label, bypass in (("full", False), ("bypass", True)):
                backbone.workspace_eval_bypass = bypass
                context_reports[label] = _context_use_report(
                    model, diagnostic_rows, collator, device
                )
                print(
                    f"context_use {label} {json.dumps(context_reports[label], sort_keys=True)}",
                    flush=True,
                )
        finally:
            backbone.workspace_eval_bypass = old_bypass
        delta = {
            key: round(context_reports["bypass"][key] - context_reports["full"][key], 5)
            for key in ("seen", "new", "pos<128", "pos>=1024")
        }
        print(f"context_use bypass_minus_full {json.dumps(delta, sort_keys=True)}", flush=True)
        context_record = {
            "step": trainer.step_index,
            "full": context_reports["full"],
            "bypass": context_reports["bypass"],
            "bypass_minus_full": delta,
        }
        (args.output_dir / "context_use_metrics.json").write_text(
            json.dumps(context_record, indent=2) + "\n", encoding="utf-8"
        )
        if args.diagnostics_jsonl:
            with diagnostics_path.open("a", encoding="utf-8") as report:
                report.write(json.dumps({"event": "context_use", **context_record}) + "\n")
    if workspace_kv_test_path is not None and config.loss_weights.workspace_kv > 0:
        test_stream = _batches(
            [workspace_kv_test_path], args.batch_size, config.seed + 20_261, split="test"
        )
        test_example_count = (
            args.workspace_kv_test_examples
            if args.workspace_kv_test_examples is not None
            else args.evaluation_batches * args.batch_size
        )
        test_rows = _fixed_example_batches(test_stream, test_example_count)
        test_metrics = _evaluate_workspace_kv_dependency(
            model, test_rows, collator, tokenizer, device
        )
        test_metrics["step"] = trainer.step_index
        test_metrics["examples"] = sum(len(rows) for rows in test_rows)
        test_path = args.output_dir / "workspace_kv_test_metrics.json"
        test_path.write_text(json.dumps(test_metrics, indent=2) + "\n", encoding="utf-8")
        print(
            f"workspace key/value held-out test={json.dumps(test_metrics, sort_keys=True)}",
            flush=True,
        )
    if (
        args.workspace_kv_train_diagnostics
        and workspace_kv_root is not None
        and config.loss_weights.workspace_kv > 0
    ):
        train_stream = _batches(
            [workspace_kv_root / "train.jsonl.gz"],
            args.batch_size,
            config.seed + 20_262,
            split="train",
        )
        train_rows = _fixed_example_batches(train_stream, args.workspace_kv_train_examples)
        train_metrics = _evaluate_workspace_kv_dependency(
            model, train_rows, collator, tokenizer, device
        )
        train_metrics["step"] = trainer.step_index
        train_metrics["examples"] = sum(len(rows) for rows in train_rows)
        train_path = args.output_dir / "workspace_kv_train_metrics.json"
        train_path.write_text(json.dumps(train_metrics, indent=2) + "\n", encoding="utf-8")
        print(
            f"workspace key/value train sanity={json.dumps(train_metrics, sort_keys=True)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
