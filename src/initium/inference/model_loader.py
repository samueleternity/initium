"""
file: inference/model_loader.py

Rebuild ANY controller variant the training script can produce (lstm, mamba,
mamba2, mamba3, cfc, hybrids "<kind>+<kind>", MoE, link-matrix modes,
split-graph incl. controller combiners) from checkpoint["model_config"], then
load weights. Mirrors the construction logic in core_training.run().

Order matters and matches training: build -> patch link matrix -> create
output_proj -> install stochastic write heads -> load_state_dict (the state
dict contains the heads' mu/logvar params and prior buffers). nr_cells is
taken from the checkpoint (live size at save time), so no resize is needed.

Keys missing from older checkpoints fall back to config/controller_config.py
with a printed warning (a wrong fallback surfaces as a load_state_dict shape
error; fix with --model-config-override).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

import initium.config.controller_config as cc
from initium.mamba_controller.mamba_controller import MambaDNC
from initium.mamba_controller.split_graph_dnc import SplitGraphDNC
from initium.memory_manipulation.link_matrix_ablation import patch_link_matrix
from initium.memory_manipulation.stochastic_write_head_v2 import (
    install_stochastic_write_heads,
    load_prior_state,
)


@dataclass
class LoadedModel:
    rnn: nn.Module
    output_proj: nn.Module
    heads: list
    config: dict
    step: int
    run_id: str
    beta_target: float
    sampled_writes: bool
    combiner_stage_kinds: list | None = None


class _Cfg:
    """dict wrapper that remembers which keys fell back to defaults."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.defaulted: list[str] = []

    def get(self, key: str, default: Any = None) -> Any:
        v = self.cfg.get(key)
        if v is None:
            self.defaulted.append(key)
            return default
        return v


def _moe_kwargs(c: _Cfg) -> dict:
    return dict(
        moe_enabled=bool(c.cfg.get("moe_enabled", False)),
        moe_num_experts=c.get("moe_num_experts", cc.MOE_NUM_EXPERTS),
        moe_expert_dim=c.cfg.get("moe_expert_dim", cc.MOE_EXPERT_DIM),  # None is legitimate
        moe_capacity_factor=c.get("moe_capacity_factor", cc.MOE_CAPACITY_FACTOR),
        moe_load_balance_alpha=c.get("moe_load_balance_alpha", cc.MOE_LOAD_BALANCE_ALPHA),
        moe_top_k=c.get("moe_top_k", cc.MOE_TOP_K),
    )


def _mamba1(c):
    return dict(
        mamba_d_state=c.get("mamba_d_state", cc.MAMBA_D_STATE),
        mamba_d_conv=c.get("mamba_d_conv", cc.MAMBA_D_CONV),
        mamba_expand=c.get("mamba_expand", cc.MAMBA_EXPAND),
    )


def _mamba2(c):
    return dict(
        mamba2_d_state=c.get("mamba2_d_state", cc.MAMBA2_D_STATE),
        mamba2_d_conv=c.get("mamba2_d_conv", cc.MAMBA2_D_CONV),
        mamba2_expand=c.get("mamba2_expand", cc.MAMBA2_EXPAND),
        mamba2_headdim=c.get("mamba2_headdim", cc.MAMBA2_HEADDIM),
        mamba2_ngroups=c.get("mamba2_ngroups", cc.MAMBA2_NGROUPS),
    )


def _mamba3(c):
    return dict(
        mamba3_d_state=c.get("mamba3_d_state", cc.MAMBA3_D_STATE),
        mamba3_expand=c.get("mamba3_expand", cc.MAMBA3_EXPAND),
        mamba3_headdim=c.get("mamba3_headdim", cc.MAMBA3_HEADDIM),
        mamba3_rope_fraction=c.get("mamba3_rope_fraction", cc.MAMBA3_ROPE_FRACTION),
    )


def _cfc(c):
    return dict(
        cfc_mode=c.get("cfc_mode", cc.CFC_MODE),
        cfc_backbone_units=c.get("cfc_backbone_units", cc.CFC_BACKBONE_UNITS),
        cfc_backbone_layers=c.get("cfc_backbone_layers", cc.CFC_BACKBONE_LAYERS),
        cfc_backbone_dropout=c.get("cfc_backbone_dropout", cc.CFC_BACKBONE_DROPOUT),
        cfc_activation=c.get("cfc_activation", cc.CFC_ACTIVATION),
        cfc_mixed_memory=c.get("cfc_mixed_memory", cc.CFC_MIXED_MEMORY),
        cfc_residual=c.get("cfc_residual", cc.CFC_RESIDUAL),
    )


def _controller_kwargs(controller: str, c: _Cfg) -> dict:
    moe = _moe_kwargs(c)
    if controller == "mamba":
        return {**_mamba1(c), **moe}
    if controller == "mamba2":
        return {**_mamba2(c), **moe}
    if controller == "mamba3":
        return {**_mamba3(c), **moe}
    if controller == "cfc":
        return {**_cfc(c), **moe}
    if "+" in controller:
        return {
            **_mamba1(c),
            **_mamba2(c),
            **_mamba3(c),
            **_cfc(c),
            "hybrid_cfc_num_blocks": c.get("hybrid_cfc_num_blocks", cc.HYBRID_CFC_NUM_BLOCKS),
            **moe,
        }
    return {}  # lstm: identical to training (no extra kwargs)


def _build_split_graph(c: _Cfg, input_dim, hidden, nr_cells, cell_size, read_heads, device):
    variant = c.get("split_graph_variant", cc.SPLIT_GRAPH_MAMBA_VARIANT)
    default_hp = (
        dict(d_state=cc.MAMBA3_D_STATE, d_conv=cc.MAMBA_D_CONV, expand=cc.MAMBA3_EXPAND)
        if variant.startswith("mamba3")
        else dict(d_state=cc.MAMBA2_D_STATE, d_conv=cc.MAMBA2_D_CONV, expand=cc.MAMBA2_EXPAND)
        if variant.startswith("mamba2")
        else dict(d_state=cc.MAMBA_D_STATE, d_conv=cc.MAMBA_D_CONV, expand=cc.MAMBA_EXPAND)
    )
    hp = c.get("split_graph_mamba_hparams", default_hp)
    cfc_kwargs = c.get(
        "split_graph_cfc_kwargs",
        dict(
            mode=cc.CFC_MODE,
            backbone_units=cc.CFC_BACKBONE_UNITS,
            backbone_layers=cc.CFC_BACKBONE_LAYERS,
            backbone_dropout=cc.CFC_BACKBONE_DROPOUT,
            activation=cc.CFC_ACTIVATION,
            mixed_memory=cc.CFC_MIXED_MEMORY,
            residual=cc.CFC_RESIDUAL,
        ),
    )
    _moe = _moe_kwargs(c)
    model = SplitGraphDNC(
        input_size=input_dim,
        hidden_size=hidden,
        nr_cells=nr_cells,
        cell_size=cell_size,
        read_heads=read_heads,
        num_backbone_blocks=c.get("split_graph_num_blocks", cc.SPLIT_GRAPH_NUM_BLOCKS),
        mamba_variant=variant,
        activation_checkpointing=c.get("split_graph_activation_checkpointing", False),
        mamba_d_state=hp["d_state"],
        mamba_d_conv=hp["d_conv"],
        mamba_expand=hp["expand"],
        mamba_headdim=c.get("split_graph_headdim", cc.SPLIT_GRAPH_MAMBA_HEADDIM),
        cfc_kwargs=cfc_kwargs,
        combine_reads=c.get("split_graph_combine_reads", cc.SPLIT_GRAPH_COMBINE_READS),
        combiner_mode=c.get("split_graph_combiner_mode", cc.SPLIT_GRAPH_COMBINER_MODE),
        combiner_variant=c.get("split_graph_combiner_variant", cc.SPLIT_GRAPH_COMBINER_VARIANT),
        combiner_num_blocks=c.get(
            "split_graph_combiner_num_blocks", cc.SPLIT_GRAPH_COMBINER_NUM_BLOCKS
        ),
        dnc_read_variant=c.get("dnc_read_variant", cc.DNC_READ_VARIANT),
        dnc_read_residual_scale=c.get(
            # Older relational-residual checkpoints used gain 1.
            "dnc_read_residual_scale",
            1.0,
        ),
        dnc_read_residual_max_ratio=c.get("dnc_read_residual_max_ratio", 0.5),
        dnc_write_variant=c.get("dnc_write_variant", cc.DNC_WRITE_VARIANT),
        dnc_write_observation_variance=c.get(
            "dnc_write_observation_variance", cc.DNC_WRITE_OBSERVATION_VARIANCE
        ),
        dnc_link_sharpness=c.get("dnc_link_sharpness", 1.0),
        dnc_allocation_topk=c.get("dnc_allocation_topk", None),
        dnc_implementation=c.get("dnc_implementation", "base"),
        dnc_enabled=c.get(
            "dnc_enabled",
            not c.get("split_graph_backbone_only", False),
        ),
        memory_type=c.get("memory_type", "dnc"),
        memory_heads=c.get("memory_heads", 4),
        memory_dk=c.get("memory_dk", 64),
        memory_dv=c.get("memory_dv", 64),
        memory_read_lag=c.get("memory_read_lag", 1),
        memory_inter_layer_read=c.get("memory_inter_layer_read", False),
        memory_inter_layer_read_every_block=c.get("memory_inter_layer_read_every_block", False),
        # Historical checkpoints injected full-strength inter-layer reads.
        memory_inter_layer_read_scale=c.get("memory_inter_layer_read_scale", 1.0),
        memory_topk=c.get("memory_topk"),
        memory_position=c.get("memory_position", "none"),
        delta_gate=c.get("delta_gate", True),
        delta_chunk=c.get("delta_chunk", 64),
        delta_use_fla=c.get("delta_use_fla", False),
        independent_linears=True,
        moe_enabled=_moe["moe_enabled"],
        moe_placement=c.get("split_graph_moe_placement", "all"),
        moe_backbone_block_isolation=c.get("split_graph_moe_backbone_block_isolation", None),
        moe_backbone_residual_scale=c.get("split_graph_moe_backbone_residual_scale", 1.0),
        moe_num_experts=_moe["moe_num_experts"],
        moe_expert_dim=_moe["moe_expert_dim"],
        moe_top_k=_moe["moe_top_k"],
        moe_capacity_factor=_moe["moe_capacity_factor"],
        moe_load_balance_alpha=_moe["moe_load_balance_alpha"],
        moe_cfc_multi_source=c.get(
            "split_graph_combiner_cfc_multi_source_moe",
            cc.SPLIT_GRAPH_COMBINER_CFC_MULTI_SOURCE_MOE,
        ),
        workspace_enabled=c.get("workspace_enabled", cc.WORKSPACE_ENABLED),
        workspace_num_slots=c.get("workspace_num_slots", cc.WORKSPACE_NUM_SLOTS),
        workspace_token_id_input=c.get("workspace_token_id_input", False),
        workspace_parallel_dense=c.get("workspace_parallel_dense", False),
        workspace_block_index=c.get("workspace_block_index", 1),
        workspace_key_dim=c.get("workspace_key_dim", 64),
        workspace_scan_chunk=c.get("workspace_scan_chunk", 32),
        workspace_readback_prediction_lambda=c.get(
            "workspace_readback_prediction_lambda", 0.0
        ),
        workspace_read_before_write=c.get("workspace_read_before_write", False),
        workspace_retrieval_lambda=c.get("workspace_retrieval_lambda", 0.0),
        workspace_retrieval_mode=c.get("workspace_retrieval_mode", "lag"),
        workspace_retrieval_min_lag=c.get("workspace_retrieval_min_lag", 8),
        workspace_retrieval_max_lag=c.get("workspace_retrieval_max_lag", 128),
        workspace_retrieval_queries=c.get("workspace_retrieval_queries", 8),
        workspace_retrieval_negatives=c.get("workspace_retrieval_negatives", 31),
        workspace_retrieval_temperature=c.get("workspace_retrieval_temperature", 0.1),
        workspace_parallel_moe_feed=c.get("workspace_parallel_moe_feed", False),
        modulation_route_code=c.get("modulation_route_code", False),
        modulation_enabled=c.get("modulation_enabled", False),
        modulation_targets=tuple(c.get("modulation_targets", ("dt",))),
        modulation_blocks=tuple(c.get("modulation_blocks", (3,))),
        modulation_source=c.get("modulation_source", "workspace"),
        modulation_rank=c.get("modulation_rank", 32),
        modulation_alphas=c.get("modulation_alphas", None),
        modulation_lambda=c.get("modulation_lambda", 0.0),
        modulation_temporal_lambda=c.get("modulation_temporal_lambda", 0.0),
        modulation_responsiveness_max_log_gain=c.get(
            "modulation_responsiveness_max_log_gain", 0.5
        ),
        modulation_responsiveness_lambda=c.get("modulation_responsiveness_lambda", 0.0),
        modulation_meta_responsiveness=c.get("modulation_meta_responsiveness", False),
        workspace_slot_readout=c.get("workspace_slot_readout", False),
        workspace_semantic_entity_count=c.get("workspace_semantic_entity_count", 64),
        workspace_allocator=c.get("workspace_allocator", False),
        workspace_adaptive_enabled=c.get("workspace_adaptive_enabled", False),
        workspace_adaptive_v2_enabled=c.get("workspace_adaptive_v2_enabled", False),
        workspace_adaptive_v2_num_skills=c.get("workspace_adaptive_v2_num_skills", 8),
        workspace_adaptive_v2_mi_weight=c.get("workspace_adaptive_v2_mi_weight", 0.01),
        workspace_adaptive_v3_enabled=c.get("workspace_adaptive_v3_enabled", False),
        workspace_adaptive_v3_rank=c.get("workspace_adaptive_v3_rank", 32),
        workspace_adaptive_v3_usage_floor_weight=c.get(
            "workspace_adaptive_v3_usage_floor_weight", 0.0
        ),
        workspace_adaptive_v3_readback_consistency_weight=c.get(
            "workspace_adaptive_v3_readback_consistency_weight", 0.0
        ),
        workspace_adaptive_v3_attention_temperature=c.get(
            "workspace_adaptive_v3_attention_temperature", 12.0
        ),
        workspace_adaptive_v3_temperature_enabled=c.get(
            "workspace_adaptive_v3_temperature_enabled", False
        ),
        workspace_adaptive_v3_straight_through_binding=c.get(
            "workspace_adaptive_v3_straight_through_binding", False
        ),
        workspace_adaptive_v3_entity_destinations=c.get(
            "workspace_adaptive_v3_entity_destinations", False
        ),
        workspace_adaptive_v3_split_context_norm=c.get(
            "workspace_adaptive_v3_split_context_norm", False
        ),
        workspace_adaptive_v3_use_backbone_context=c.get(
            "workspace_adaptive_v3_use_backbone_context", False
        ),
        workspace_adaptive_v3_teacher_forced_operator_outputs=c.get(
            "workspace_adaptive_v3_teacher_forced_operator_outputs", False
        ),
        workspace_adaptive_v3_class_balanced_operator_loss=c.get(
            "workspace_adaptive_v3_class_balanced_operator_loss", False
        ),
        workspace_compile_recurrence=c.get("workspace_compile_recurrence", False),
        workspace_entity_keyed_writes=c.get("workspace_entity_keyed_writes", False),
        workspace_semantic_entity_addressing=c.get("workspace_semantic_entity_addressing", False),
        workspace_parallel_scan=c.get("workspace_parallel_scan", False),
        workspace_key_value_readout=bool(c.get("workspace_key_value_loss_weight", 0.0) > 0),
        workspace_no_report_confidence_readout=c.get(
            "workspace_no_report_confidence_readout", False
        ),
        workspace_masked_prime_trace=c.get("workspace_masked_prime_trace", False),
        workspace_key_match_threshold=c.get("workspace_key_match_threshold", 0.5),
        workspace_no_selection=c.get("workspace_no_selection", cc.WORKSPACE_NO_SELECTION),
        workspace_reset_each_step=c.get("workspace_reset_each_step", cc.WORKSPACE_RESET_EACH_STEP),
        workspace_train_mode=c.get("workspace_train_mode", cc.WORKSPACE_TRAIN_MODE),
        workspace_gate_variant=c.get("workspace_gate_variant", "continuous"),
        workspace_bistable_selection_scale=c.get("workspace_bistable_selection_scale", 1.0),
        workspace_bistable_noise_scale=c.get("workspace_bistable_noise_scale", 0.75),
        workspace_bistable_gradient_mode=c.get("workspace_bistable_gradient_mode", "truncated"),
        workspace_bptt_horizon=c.get("workspace_bptt_horizon", 0),
        workspace_reconsideration_enabled=c.get("workspace_reconsideration_enabled", False),
        workspace_reconsideration_surprise_threshold=c.get(
            "workspace_reconsideration_surprise_threshold", 0.5
        ),
        workspace_reconsideration_trigger_mode=c.get(
            "workspace_reconsideration_trigger_mode", "innovation"
        ),
        device=device,
    ).to(device)
    model.workspace_bistable_deterministic = c.get("workspace_bistable_deterministic", False)
    return model


def load_model(
    ckpt: dict,
    device: torch.device,
    deterministic_write: bool = False,
    *,
    allow_legacy_tokenizer_manifest_mismatch: bool = False,
    language_tokenizer_dir: str | None = None,
) -> LoadedModel:
    raw = ckpt["model_config"]
    c = _Cfg(raw)
    controller = raw.get("controller_type", "lstm")
    input_dim = int(raw.get("input_dim", raw.get("input_size")))
    hidden, nr_cells = int(raw["hidden_size"]), int(raw["nr_cells"])
    cell_size, read_heads = int(raw["cell_size"]), int(raw["read_heads"])

    if raw.get("split_graph_enabled", False):
        rnn = _build_split_graph(c, input_dim, hidden, nr_cells, cell_size, read_heads, device)
    else:
        extra: dict[str, Any] = {}
        if raw.get("num_hidden_layers") is not None:
            extra["num_hidden_layers"] = int(raw["num_hidden_layers"])
        rnn = MambaDNC(
            input_size=input_dim,
            hidden_size=hidden,
            rnn_type=controller,
            num_layers=1,
            nr_cells=nr_cells,
            cell_size=cell_size,
            read_heads=read_heads,
            batch_first=True,
            device=device,
            independent_linears=True,
            dnc_implementation=raw.get("dnc_implementation", "base"),
            **_controller_kwargs(controller, c),
            **extra,
        ).to(device)

    link_mode = raw.get("link_matrix_mode", "dense")
    if link_mode != "dense":
        patch_link_matrix(rnn, mode=link_mode, topk=raw.get("link_matrix_topk"))

    # Language checkpoints use a checkpoint-specific SentencePiece tokenizer.
    # Validate it for token-ID models even without the legacy semantic
    # slot-text readout (for example, a parallel dense workspace).
    if isinstance(rnn, SplitGraphDNC) and (
        raw.get("workspace_slot_readout") or raw.get("workspace_token_id_input")
    ):
        from initium.data.workspace_capability.tracks import _lang_text

        if language_tokenizer_dir is not None:
            from pathlib import Path

            tokenizer_dir = Path(language_tokenizer_dir).expanduser().resolve()
            if not tokenizer_dir.is_dir():
                raise FileNotFoundError(
                    f"language tokenizer directory does not exist: {tokenizer_dir}"
                )
            _lang_text.DATA_DIR = tokenizer_dir
            _lang_text.tokenizer.cache_clear()
        stage5 = int(raw.get("workspace_semantic_entity_count", 64)) == 128
        _lang_text.configure(stage5=stage5)
        expected_tokenizer_hash = raw.get("workspace_lang_tokenizer_sha256")
        if expected_tokenizer_hash:
            actual_tokenizer_hash = _lang_text.tokenizer_sha256()
            if actual_tokenizer_hash != expected_tokenizer_hash:
                raise ValueError(
                    "language checkpoint SentencePiece model mismatch: "
                    f"checkpoint={expected_tokenizer_hash} local={actual_tokenizer_hash}. "
                    "Restore the matching manifest.json and spm.model, or pass their "
                    "directory with --tokenizer-dir."
                )
            expected_vocab_size = raw.get("workspace_lang_tokenizer_vocab_size")
            if (
                expected_vocab_size is not None
                and int(expected_vocab_size) != _lang_text.tokenizer_vocab_size()
            ):
                raise ValueError(
                    "language checkpoint tokenizer vocabulary size mismatch: "
                    f"checkpoint={expected_vocab_size} local={_lang_text.tokenizer_vocab_size()}"
                )
        else:
            # Older checkpoints saved the hash of the whole generated corpus
            # manifest, which can drift when non-tokenizer corpus assets change.
            # Preserve strict behavior unless a caller explicitly opts in.
            expected_manifest = raw.get("workspace_lang_manifest_sha256")
            actual_manifest = _lang_text.manifest_sha256()
            if not expected_manifest:
                raise ValueError(
                    "language checkpoint has neither a tokenizer hash "
                    "nor a legacy corpus-manifest hash"
                )
            if (
                actual_manifest != expected_manifest
                and not allow_legacy_tokenizer_manifest_mismatch
            ):
                raise ValueError(
                    "legacy language checkpoint corpus-manifest mismatch: "
                    f"checkpoint={expected_manifest} local={actual_manifest}. "
                    "The legacy checkpoint does not record its SentencePiece hash; "
                    "restore the training tokenizer assets or explicitly pass "
                    "allow_legacy_tokenizer_manifest_mismatch=True after confirming "
                    "the tokenizer is the same."
                )
            if actual_manifest != expected_manifest:
                from initium.data.workspace_capability.episode import TEXT_BASE

                local_vocab_size = _lang_text.tokenizer_vocab_size()
                output_vocab_size = int(ckpt["output_proj_state_dict"]["weight"].shape[0])
                if local_vocab_size + TEXT_BASE != output_vocab_size:
                    raise ValueError(
                        "legacy tokenizer override rejected: local text vocabulary plus "
                        f"TEXT_BASE is {local_vocab_size + TEXT_BASE}, checkpoint output vocabulary "
                        f"is {output_vocab_size}"
                    )
                print(
                    "[inference] WARNING: accepting a legacy corpus-manifest mismatch "
                    "after vocabulary-size validation; tokenizer identity is not proven"
                )
        if raw.get("workspace_slot_readout"):
            from initium.data.workspace_capability.lang_dataset import LanguageDataset

            columns = LanguageDataset.slot_text_columns()
            import hashlib

            column_hash = hashlib.sha256(
                ",".join(str(int(token)) for token in columns).encode("ascii")
            ).hexdigest()
            expected_hash = raw.get("workspace_slot_text_columns_sha256")
            if expected_hash and column_hash != expected_hash:
                raise ValueError(
                    "language slot-text columns differ from the checkpoint manifest; "
                    "use the Stage 5 tokenizer/code revision used for training"
                )
            expected_count = raw.get("workspace_slot_text_columns_count")
            if expected_count is not None and len(columns) != int(expected_count):
                raise ValueError(
                    f"language slot-text column count mismatch: checkpoint={expected_count}, local={len(columns)}"
                )
            assert rnn.workspace is not None
            rnn.workspace.enable_slot_text(columns, tied_input_embedding=True)

    w = ckpt["output_proj_state_dict"]["weight"]
    output_proj = nn.Linear(w.shape[1], w.shape[0]).to(device)

    beta = float(ckpt.get("beta_target", 0.0) or 0.0)
    stochastic_heads_enabled = raw.get("stochastic_write_heads_enabled")
    if stochastic_heads_enabled is None:
        # Backward compatibility: pre-metadata DNC checkpoints installed the
        # Gaussian head, while pre-KV-beta checkpoints did not. Do not infer
        # KV stochasticity from beta alone.
        stochastic_heads_enabled = raw.get("memory_type", "dnc") == "dnc" and getattr(
            rnn, "dnc_enabled", True
        )
    heads = (
        install_stochastic_write_heads(rnn, device=device, sample=(beta > 0.0))
        if stochastic_heads_enabled
        else []
    )

    if c.defaulted:
        print(
            f"[model_loader] WARNING: checkpoint config lacks {sorted(set(c.defaulted))}; "
            f"used config/controller_config.py defaults. If loading fails, pass "
            f"--model-config-override with the right values."
        )
    try:
        rnn.load_state_dict(ckpt["rnn_state_dict"])
    except RuntimeError as e:
        raise RuntimeError(
            "rnn.load_state_dict failed -- the rebuilt architecture does not match the "
            "checkpoint (typically a legacy checkpoint whose config was defaulted). "
            f"Original error:\n{e}"
        ) from e
    output_proj.load_state_dict(ckpt["output_proj_state_dict"])
    if "prior_state" in ckpt:
        load_prior_state(heads, ckpt["prior_state"])

    if deterministic_write:  # use mu only (no write noise) even if trained with beta > 0
        for h in heads:
            h.sample = False

    rnn.eval()
    output_proj.eval()
    combiner_stage_kinds = (
        list(getattr(getattr(rnn, "combiner_wrapper", None), "stage_kinds", []) or []) or None
    )
    return LoadedModel(
        rnn=rnn,
        output_proj=output_proj,
        heads=heads,
        config=raw,
        step=int(ckpt.get("step", -1)),
        run_id=str(ckpt.get("run_id", "?")),
        beta_target=beta,
        sampled_writes=bool(heads and heads[0].sample),
        combiner_stage_kinds=combiner_stage_kinds,
    )
