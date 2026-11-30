"""
file: core_training.py

Dataset-agnostic DNC training core (stochastic write head + learned-prior KL,
selectable controller, AMP, LR schedule, checkpointing, periodic ID/OOD/
memory-dependency logging). All dataset specifics (data generation, encoding,
loss, curriculum, evaluation, OOD test) come from data/ via
    dataset = get_dataset(--dataset-type, --dataset-link)
(default: graph-traversal). See data/base_dataset.py for the interface.

Version notes (core-level):
- v3: capacity scale-up (MODEL_* constants), linear LR warmup, AMP
  init_scale=128 and GradScaler state saved/restored in checkpoints.
- v5 (Phase 2): learned, periodically-snapshotted prior N(mu_g, Sigma_g)
  (math in stochastic_write_head_v2.py); prior_snapshots.csv log;
  snapshot_step column; prior_state in checkpoints; run_id tag "_learnedprior".
- v6: snapshot_step in the console line; ood_rng state in checkpoints.
- v7+: pluggable controllers via MambaDNC (lstm/mamba/mamba2/mamba3/cfc/
  hybrids), MoE (Option 4), split-graph (Option 5), link-matrix ablation
  (Option 1), static/dynamic N (Option 2), dynamic beta. Each keeps its own
  CLI flag and run_id tag so runs never collide in logs/.
- v17: dataset split out of this file into data/. Core only talk to the
  dataset through the BaseDataset interface; curriculum's per-lesson memory
  size lives on the curriculum instance (curriculum.lesson_nr_cells).
- v18: constants moved out: train_config.py (loop/model/KL/prior/checkpoint)
  and controller_config.py (controllers, MoE, split-graph, link-matrix,
  Dynamic-N). Pure move, no value changes.
"""

import csv
import hashlib
import math
import os
import random
import shutil
import sys
import time
from contextlib import contextmanager, nullcontext
from typing import Any, TextIO, cast

# Support both ``python -m initium.core_training`` and direct execution of
# ``src/initium/core_training.py`` from a source checkout.
_SRC_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

import numpy as np
import torch
import torch.nn as nn

from initium.memory_manipulation.nvrtc_compat import patch_prod_jiterator

patch_prod_jiterator()  # environment workaround -- see module docstring

OGS_WEIGHTS = (1.0, 1.0, 1.0)
from initium.config.controller_config import (
    CFC_ACTIVATION,
    CFC_BACKBONE_DROPOUT,
    CFC_BACKBONE_LAYERS,
    CFC_BACKBONE_UNITS,
    CFC_MIXED_MEMORY,
    CFC_MODE,
    CFC_RESIDUAL,
    CONTROLLER_TYPE,
    DNC_READ_RESIDUAL_MAX_RATIO,
    DNC_READ_RESIDUAL_SCALE,
    DNC_READ_VARIANT,
    DNC_WRITE_OBSERVATION_VARIANCE,
    DNC_WRITE_VARIANT,
    DYNAMIC_N_CEILING,
    DYNAMIC_N_COOLDOWN_STEPS,
    DYNAMIC_N_EMA_DECAY,
    DYNAMIC_N_FLOOR,
    DYNAMIC_N_GROWTH_FACTOR,
    DYNAMIC_N_MODE,
    DYNAMIC_N_TRIGGER_FRAC,
    DYNAMIC_N_USAGE_HIGH,
    HYBRID_CFC_NUM_BLOCKS,
    ISOLATE_LINK_ABLATION,
    LINK_MATRIX_MODE,
    LINK_MATRIX_TOPK,
    MAMBA2_D_CONV,
    MAMBA2_D_STATE,
    MAMBA2_EXPAND,
    MAMBA2_HEADDIM,
    MAMBA2_NGROUPS,
    MAMBA3_D_STATE,
    MAMBA3_EXPAND,
    MAMBA3_HEADDIM,
    MAMBA3_ROPE_FRACTION,
    MAMBA_D_CONV,
    MAMBA_D_STATE,
    MAMBA_EXPAND,
    MOE_CAPACITY_FACTOR,
    MOE_ENABLED,
    MOE_EXPERT_DIM,
    MOE_LOAD_BALANCE_ALPHA,
    MOE_NUM_EXPERTS,
    MOE_TOP_K,
    SPLIT_GRAPH_COMBINE_READS,
    SPLIT_GRAPH_COMBINER_CFC_MULTI_SOURCE_MOE,
    SPLIT_GRAPH_COMBINER_MODE,
    SPLIT_GRAPH_COMBINER_NUM_BLOCKS,
    SPLIT_GRAPH_COMBINER_VARIANT,
    SPLIT_GRAPH_ENABLED,
    SPLIT_GRAPH_MAMBA_HEADDIM,
    SPLIT_GRAPH_MAMBA_VARIANT,
    SPLIT_GRAPH_NUM_BLOCKS,
    WORKSPACE_ENABLED,
    WORKSPACE_NO_SELECTION,
    WORKSPACE_NUM_SLOTS,
    WORKSPACE_RESET_EACH_STEP,
    WORKSPACE_TRAIN_MODE,
)
from initium.config.train_config import (
    AMP_INIT_SCALE,
    BACKBONE_WD,
    BATCH_SIZE,
    BETA_CTRL_ACC_TARGET,
    BETA_CTRL_EMA_DECAY,
    BETA_CTRL_LR,
    BETA_CTRL_MAX,
    BETA_CTRL_MIN,
    BETA_MODE,
    BETAS_TO_SWEEP,
    CHECKPOINT_DIR,
    CHECKPOINT_EVERY,
    DATASET_LINK,
    DATASET_TYPE,
    EVAL_EVERY,
    FREE_BITS,
    KL_ANNEAL_STEPS,
    LESSON_KL_DIP_STEPS,
    LOG_DIR,
    LOG_EVERY,
    LR,
    LR_DECAY_STEPS,
    LR_MIN,
    LR_SCALE,
    MODEL_CELL_SIZE,
    MODEL_HIDDEN_SIZE,
    MODEL_NR_CELLS,
    MODEL_READ_HEADS,
    OOD_EVAL_EPISODES,
    OOD_EVAL_EPISODES_PERIODIC,
    PRIOR_MAX_LOGVAR,
    PRIOR_MIN_LOGVAR,
    PRIOR_SNAPSHOT_EVERY,
    SEED,
    TOTAL_STEPS,
    USE_AMP,
    WARMUP_STEPS,
)
from initium.data.common.causal_prediction import (
    CausalInputPredictionHead,
    masked_input_prediction_loss,
)
from initium.data.dataset_registry import get_dataset
from initium.data.graph_traversal.order_probe import (
    build_q99_probe_batch,
    evaluate_q99_order_sensitivity,
)
from initium.data.graph_traversal.relational_probe import (
    build_relational_probe,
    cosine_top1_accuracy,
    score_probe_cases,
)
from initium.data.prepared_dataset import load_prepared_dataset, save_prepared_dataset
from initium.data.surprise_recall.next_token_prediction import (
    SurprisePredictionHead,
    evaluate_prediction_signals,
    masked_next_token_loss,
)
from initium.data.workspace_capability.tracks import _dev_lexicon, _lang_text
from initium.diagnostics.segment_logging import SegmentDiagnostics
from initium.diagnostics.split_graph_forward_trace import SplitGraphForwardTrace
from initium.diagnostics.surprise_recall_logging import SurpriseRecallLogger
from initium.mamba_controller.mamba_controller import MambaDNC
from initium.mamba_controller.sgr_backbone_only import SurpriseRecallBackboneOnly
from initium.mamba_controller.split_graph_dnc import SplitGraphDNC
from initium.memory_manipulation.dnc_mechanisms import compile_memory_forward
from initium.memory_manipulation.dynamic_memory_resize import resize_memory
from initium.memory_manipulation.dynamic_n_controller import DynamicNController
from initium.memory_manipulation.link_matrix_ablation import patch_link_matrix
from initium.memory_manipulation.stochastic_write_head_v2 import (
    get_prior_state,
    install_stochastic_write_heads,
    load_prior_state,
    pop_total_kl,
    update_all_prior_snapshots,
)
from initium.MoE.moe_layer import SwitchMoE, pop_total_moe_aux_loss
from initium.training.neuromodulator import Neuromodulator
from initium.workspace.broadcast import WorkspaceBroadcast

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def _arch_desc(
    controller,
    sg_enabled,
    sg_variant,
    sg_blocks,
    sg_comb_mode,
    sg_comb_variant,
    sg_comb_blocks,
    sg_combine_reads,
):
    if not sg_enabled:
        return f"controller={controller}"
    if sg_comb_mode == "controller":
        comb = f"controller:{sg_comb_variant}x{sg_comb_blocks}"
    else:
        comb = "linear" if sg_combine_reads else "none(no-combine)"
    return f"split-graph[backbone={sg_variant}x{sg_blocks} | combiner={comb}]"


def _first_nonfinite_report(tensor, name, step):
    """Silent when finite; prints once when not. Exists to bisect WHICH
    pipeline stage a NaN/Inf first appears at, since the interval-averaged
    training log only shows the aggregate, not the originating stage."""
    ok = torch.isfinite(tensor).all()
    if not ok:
        bad_frac = (~torch.isfinite(tensor)).float().mean().item()
        print(
            f"[NaN-TRACE] step {step}: non-finite in '{name}' ({bad_frac * 100:.2f}% of elements)"
        )
    return ok


def _capture_rng_state():
    """Capture all RNG streams used by task generation and model evaluation.

    Periodic dependency evaluations replay this state so the memory-on and
    memory-off scores use the same episodes, then restore the stream so the
    paired check does not perturb subsequent evaluation/training randomness.
    """
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.random.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


@contextmanager
def _shuffle_memory_reads_across_batch(model):
    """Rotate each memory module's read output across batch rows temporarily.

    Forward hooks keep this intervention independent of the memory API:
    DNC returns (read, state), while sequence memories return
    (read_sequence, state, aux). Memory state itself remains unshuffled.
    """
    handles = []
    seen = set()

    def shuffle_read(_module, _inputs, output):
        if not isinstance(output, tuple) or not output or not torch.is_tensor(output[0]):
            return output
        read = output[0]
        if read.ndim == 0 or read.shape[0] < 2:
            return output
        return (torch.roll(read, shifts=1, dims=0), *output[1:])

    for memory in getattr(model, "memories", ()):
        if isinstance(memory, nn.Module) and id(memory) not in seen:
            seen.add(id(memory))
            handles.append(memory.register_forward_hook(shuffle_read))
    if not handles:
        raise RuntimeError("memory-read shuffle requested but model exposes no memory modules")
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def _attach_memory_usage_hooks(model):
    """Capture a small common usage profile for every memory implementation."""
    handles = []
    stats: dict[str, Any] = {"scalars": {}, "cell_read": {}, "cell_write": {}}
    seen = set()

    def add_scalar(name, value):
        value = torch.as_tensor(value).detach().float().mean()
        total, count = stats["scalars"].get(name, (None, 0))
        stats["scalars"][name] = (value if total is None else total + value, count + 1)

    def hook_for(index):
        def collect(_module, _inputs, output):
            if not isinstance(output, tuple) or not output or not torch.is_tensor(output[0]):
                return
            read = output[0].detach().float()
            add_scalar(f"memory_{index}_read_rms", read.square().mean().sqrt())
            if len(output) < 2 or not isinstance(output[1], dict):
                return
            hidden = output[1]
            memory = hidden.get("memory")
            usage = hidden.get("usage_vector")
            read_weights = hidden.get("read_weights")
            write_weights = hidden.get("write_weights")
            if torch.is_tensor(memory):
                add_scalar(f"memory_{index}_cell_count", memory.shape[1])
                add_scalar(f"memory_{index}_state_rms", memory.square().mean().sqrt())
                cell_norm = memory.detach().float().square().mean(dim=(0, 2)).sqrt()
                add_scalar(f"memory_{index}_active_cell_fraction", (cell_norm > 1e-8).float())
            if torch.is_tensor(usage):
                add_scalar(f"memory_{index}_usage_mean", usage)
                add_scalar(f"memory_{index}_usage_active_fraction", (usage > 1e-6).float())
            for key, weights, dims in (
                ("cell_read", read_weights, (0, 1)),
                ("cell_write", write_weights, (0, 1)),
            ):
                if not torch.is_tensor(weights) or weights.ndim < 2:
                    continue
                mass = weights.detach().float().sum(dim=dims)
                collection = stats[key]
                collection[index] = mass if index not in collection else collection[index] + mass

        return collect

    for index, memory in enumerate(getattr(model, "memories", ())):
        if isinstance(memory, nn.Module) and id(memory) not in seen:
            seen.add(id(memory))
            handles.append(memory.register_forward_hook(hook_for(index)))
    return handles, stats


def _finish_memory_usage_hooks(handles, stats):
    for handle in handles:
        handle.remove()
    result = {}
    for name, (total, count) in stats["scalars"].items():
        result[f"{name}_mean"] = float((total / max(count, 1)).cpu().item())
    for kind in ("cell_read", "cell_write"):
        for index, mass in stats[kind].items():
            distribution = mass / mass.sum().clamp_min(1e-12)
            if distribution.numel() == 0:
                continue
            most = int(distribution.argmax().item())
            least = int(distribution.argmin().item())
            prefix = f"memory_{index}_{kind}"
            result[f"{prefix}_most_used_index"] = float(most)
            result[f"{prefix}_most_used_fraction"] = float(distribution[most].item())
            result[f"{prefix}_least_used_index"] = float(least)
            result[f"{prefix}_least_used_fraction"] = float(distribution[least].item())
            result[f"{prefix}_active_fraction"] = float((distribution > 0).float().mean().item())
    return result


def _report_first_nonfinite_gradient(named_parameters, step):
    """Identify the first parameter whose unscaled gradient is non-finite."""
    for name, parameter in named_parameters:
        grad = parameter.grad
        if grad is not None and not torch.isfinite(grad).all():
            bad_fraction = (~torch.isfinite(grad)).float().mean().item()
            print(
                f"[NaN-TRACE] step {step}: first non-finite gradient in "
                f"'{name}' ({bad_fraction * 100:.2f}% of elements)"
            )
            return name
    print(
        f"[NaN-TRACE] step {step}: gradient norm is non-finite but no bad gradient tensor was found"
    )
    return None


def _format_moe_layer_reports(diagnostics: dict) -> list[str]:
    """Format per-bank routing/activation summaries for console output."""
    reports = []
    for layer_diag in diagnostics.get("moe_layers", []):
        load = ",".join(f"{value:.2f}" for value in layer_diag.get("expert_load_frac", []))
        importance = ",".join(
            f"{value:.2f}" for value in layer_diag.get("router_importance_frac", [])
        )
        valid_load = ",".join(
            f"{value:.2f}" for value in layer_diag.get("valid_expert_load_frac", [])
        )
        padded_load = ",".join(
            f"{value:.2f}" for value in layer_diag.get("padded_expert_load_frac", [])
        )
        valid_importance = ",".join(
            f"{value:.2f}" for value in layer_diag.get("valid_router_importance_frac", [])
        )
        padded_importance = ",".join(
            f"{value:.2f}" for value in layer_diag.get("padded_router_importance_frac", [])
        )
        source_routes = layer_diag.get("source_routes") or []
        source_summary = " ".join(
            f"src{i}:accepted={source.get('accepted_route_frac', 0.0):.1%},"
            f"drop={source.get('capacity_drop_frac', 0.0):.1%}"
            for i, source in enumerate(source_routes)
        )
        split_summary = ""
        if "valid_token_count" in layer_diag:
            valid_count = layer_diag.get("valid_token_count", 0.0)
            padded_count = layer_diag.get("padded_token_count", 0.0)
            split_summary = (
                f" valid[n={valid_count:.1f} load=[{valid_load}] imp=[{valid_importance}] "
                f"H={layer_diag.get('valid_router_entropy', 0.0):.2f} "
                f"pmax={layer_diag.get('valid_router_max_prob', 0.0):.2f} "
                f"drop={layer_diag.get('valid_capacity_drop_frac', 0.0):.1%}]"
                f" padded[n={padded_count:.1f} load=[{padded_load}] imp=[{padded_importance}] "
                f"H={layer_diag.get('padded_router_entropy', 0.0):.2f} "
                f"pmax={layer_diag.get('padded_router_max_prob', 0.0):.2f} "
                f"drop={layer_diag.get('padded_capacity_drop_frac', 0.0):.1%}]"
            )
        reports.append(
            f"moe-bank[{layer_diag['name']} "
            f"load=[{load}] importance=[{importance}] "
            f"entropy={layer_diag.get('router_entropy', 0.0):.2f} "
            f"pmax={layer_diag.get('router_max_prob', 0.0):.2f} "
            f"cv_load={layer_diag.get('cv_load', 0.0):.2f} "
            f"cv_imp={layer_diag.get('cv_importance', 0.0):.2f} "
            f"max_load={layer_diag.get('max_load_frac', 0.0):.2f} "
            f"topk_gate={layer_diag.get('topk_gate_mean', 0.0):.2f} "
            f"in_rms={layer_diag.get('input_rms', 0.0):.3g} "
            f"in_max={layer_diag.get('input_absmax', 0.0):.3g} "
            f"expert_rms/max={layer_diag.get('expert_output_rms', 0.0):.3g}/"
            f"{layer_diag.get('expert_output_absmax', 0.0):.3g} "
            f"moe_delta_rms/max={layer_diag.get('routed_output_rms', 0.0):.3g}/"
            f"{layer_diag.get('routed_output_absmax', 0.0):.3g} "
            f"drop={layer_diag.get('capacity_drop_frac', 0.0):.1%} "
            f"gate_mass={layer_diag.get('accepted_gate_mass', 0.0):.2f}"
            f"{split_summary}"
            f"{(' ' + source_summary) if source_summary else ''}]"
        )
    return reports


def _ogs_components(id_acc, ood_acc, ood_perfect, ood_memory_off, lesson):
    depth = max(int(lesson), 1)
    offset_normalized = max(0.0, 1.0 - abs(float(id_acc) - float(ood_acc)) / (100.0 * depth))
    components = {
        "offset_normalized": offset_normalized,
        "memory_attributable_ood": (
            (float(ood_acc) - float(ood_memory_off)) / 100.0 if ood_memory_off is not None else None
        ),
        "ood_perfect_frac": float(ood_perfect) / 100.0,
    }
    return components


def _ogs_score(components, weights):
    active = [(components[k], w) for k, w in zip(components, weights) if components[k] is not None]
    return sum(value * weight for value, weight in active) / max(sum(w for _, w in active), 1e-12)


def _write_ogs_row(writer, step, lesson, id_acc, ood_acc, ood_perfect, ood_memory_off, weights):
    components = _ogs_components(id_acc, ood_acc, ood_perfect, ood_memory_off, lesson)
    writer.writerow(
        [
            step,
            lesson,
            id_acc,
            ood_acc,
            components["offset_normalized"],
            components["ood_perfect_frac"],
            ood_acc,
            ood_memory_off,
            components["memory_attributable_ood"],
            *weights,
            _ogs_score(components, weights),
        ]
    )


def _print_ood_analysis(
    run_id,
    label,
    step,
    lesson,
    id_acc,
    ood_acc,
    ood_perfect,
    ood_memory_off,
    weights,
    beta,
    kl_loss,
    kl_diag,
):
    components = _ogs_components(id_acc, ood_acc, ood_perfect, ood_memory_off, lesson)
    memory_off = "n/a" if ood_memory_off is None else f"{ood_memory_off:.2f}%"
    memory_delta = components["memory_attributable_ood"]
    memory_delta_text = "n/a" if memory_delta is None else f"{memory_delta * 100:.2f} pp"
    print(
        f"[{run_id}] Step {step} {label} OOD attribution: "
        f"ID {id_acc:.2f}% -> OOD {ood_acc:.2f}% (offset {id_acc - ood_acc:.2f} pp; "
        f"normalized {components['offset_normalized']:.4f}) | "
        f"OOD perfect {ood_perfect:.2f}% | memory off {memory_off} | "
        f"memory-attributable OOD {memory_delta_text} | "
        f"OGS {_ogs_score(components, weights):.4f} "
        f"[offset {components['offset_normalized']:.4f}, "
        f"memory {memory_delta if memory_delta is not None else float('nan'):.4f}, "
        f"perfect {components['ood_perfect_frac']:.4f}]"
    )
    if beta > 0 and kl_diag:
        raw_kl = (
            float(kl_loss.detach())
            if torch.is_tensor(kl_loss)
            else float(kl_loss)
            if kl_loss is not None
            else None
        )
        kl_loss_text = "n/a" if raw_kl is None else f"{raw_kl:.6g}"
        kl_contribution_text = "n/a" if raw_kl is None else f"{beta * raw_kl:.6g}"
        print(
            f"[{run_id}] Step {step} KL attribution: beta {beta:.6g} | "
            f"L_KL {kl_loss_text} | beta*L_KL {kl_contribution_text} | "
            f"KL mean {kl_diag.get('kl_mean', float('nan')):.6g} | "
            f"clamp fraction {kl_diag.get('clamp_frac', float('nan')):.4f} | "
            f"prior snapshot {kl_diag.get('snapshot_step', 'n/a')}"
        )


def _capture_torch_rng():
    return (
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )


@contextmanager
def _replay_torch_rng(state):
    """Replay evaluation randomness, then preserve the caller's advanced state."""
    advanced = _capture_torch_rng()
    torch.set_rng_state(state[0])
    if state[1] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state[1])
    try:
        yield
    finally:
        torch.set_rng_state(advanced[0])
        if advanced[1] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(advanced[1])


def save_checkpoint(
    path,
    rnn,
    output_proj,
    stochastic_heads,
    optimizer,
    curriculum,
    step,
    beta_target,
    run_id,
    scaler,
    ood_rng,
    controller_type=CONTROLLER_TYPE,
    link_matrix_mode=LINK_MATRIX_MODE,
    link_matrix_topk=LINK_MATRIX_TOPK,  # Static Option 1
    dynamic_n_mode=DYNAMIC_N_MODE,
    dynamic_n_state=None,  # Dynamic-N (macro-scale)
    moe_enabled=MOE_ENABLED,
    moe_num_experts=MOE_NUM_EXPERTS,
    moe_expert_dim=MOE_EXPERT_DIM,
    moe_capacity_factor=MOE_CAPACITY_FACTOR,
    moe_load_balance_alpha=MOE_LOAD_BALANCE_ALPHA,
    moe_top_k=MOE_TOP_K,
    split_graph_enabled=SPLIT_GRAPH_ENABLED,
    split_graph_variant=SPLIT_GRAPH_MAMBA_VARIANT,
    extra_model_config=None,
    sgr_prediction_decoder=None,
    neuromod_state=None,
    consolidation_state=None,
    retention_state=None,
):
    """Save everything needed to resume training or re-run eval later:
    - model + output-projection + optimizer state
    - LR is NOT saved separately -- it's now a pure function of `step`
      (see lr_at_step()/set_lr() in run()), clamped at LR_DECAY_STEPS, so
      it's fully reconstructible from `step` alone on resume. This also
      sidesteps the CosineAnnealingLR periodicity bug (see chat log /
      Q21-Experiment-Log Section 5) that previously let LR drift back up
      after LR_DECAY_STEPS via the old scheduler's carried internal state.
    - the stochastic write head(s)' own params are already inside
      rnn.state_dict() (they were installed as submodules via the
      write_vector_transform swap), so no separate save needed for those
    - RNG state (python/numpy/torch/cuda) for reproducibility
    - curriculum lesson, so eval-time episode difficulty matches training
    - v3 fix: GradScaler state (scale, growth tracker, etc). Previously
      NOT saved -- `scaler = torch.amp.GradScaler(...)` was rebuilt fresh
      on every resume, throwing away whatever scale the prior leg had
      found and re-running a smaller version of the AMP overflow cascade
      right after every resume (see header note). `scaler` is now a
      required arg so this can't silently regress back to being dropped.
    - v5 (Phase 2): `prior_state` -- mu_g, Sigma_g (as prior_logvar), and
      last_snapshot_step for every installed stochastic write head (see
      get_prior_state() in stochastic_write_head.py). NOT covered by
      rnn.state_dict(): prior_mu/prior_logvar are registered buffers, so
      they normally WOULD ride along inside rnn.state_dict() automatically
      -- but they are captured here explicitly, as their own top-level
      checkpoint key, so this checkpoint's prior state is self-describing
      and independently loadable (e.g. by eval_from_checkpoint.py without
      needing to reload the entire rnn state_dict), and so a Phase-1-era
      reader that doesn't expect these buffers can still load
      rnn_state_dict unmodified. Mirrors the reasoning already applied to
      scaler_state_dict: model weights alone are not enough to reproduce
      this run's behavior on resume/re-eval.
    - v6: `ood_rng_state` -- the dedicated OOD-sampling random.Random
      instance's own state (via .getstate()), saved separately from the
      existing `rng_state` block (which only ever covered the global
      python/numpy/torch/cuda streams). Without this, a resumed run would
      silently re-seed ood_rng back to its start-of-process value
      (deterministic from `seed` alone -- see run()) instead of
      continuing the exact OOD walk sequence the pre-resume leg had
      reached, which is a smaller version of the same "silently evaluate
      against the wrong state" bug class prior_state (above) exists to
      catch -- it doesn't change the metric's validity (ood_rng was
      always decoupled from the training stream, which was the actual
      fix), but it does mean a resume's OOD trajectory isn't bit-for-bit
      continuous with the pre-resume leg unless this is restored. `ood_rng`
      is now a required arg so this can't silently regress the way the
      scaler-state omission originally did.
    - v7 (Alternate Phase 3, Step 1): `model_config` gained `controller_type`
      and (only when it's "mamba") `mamba_d_state`/`mamba_d_conv`/
      `mamba_expand`. Same "self-describing checkpoint" rationale as
      prior_state/scaler_state_dict above: an LSTM checkpoint's
      rnn_state_dict has `lstm_layer_0...` keys, a Mamba checkpoint's has
      `mamba_layer_0...` keys (see mamba_controller.py's MambaDNC), and
      without this field a reader has no way to know which model class to
      reconstruct before attempting `load_state_dict`.
    - Dynamic-N (macro-scale): `model_config["dynamic_n_mode"]`, same
      self-describing-checkpoint rationale as controller_type/
      link_matrix_mode above -- records WHICH mechanism was responsible
      for whatever nr_cells this checkpoint's rnn.memories[0].nr_cells
      already self-describes (curriculum lookup vs. usage-triggered
      growth), even though the resulting nr_cells value itself doesn't
      care which mechanism produced it. Also `dynamic_n_state` (top-level
      key, not inside model_config, same convention as prior_state /
      scaler_state_dict): DynamicNController's usage-EMA, cooldown
      counter, and full growth_history -- this is run *state*, not model
      architecture, so it lives alongside prior_state/ood_rng_state
      rather than inside model_config. None when this run isn't in
      dynamic_n_mode.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model_config = {
        "input_size": rnn.input_size,
        "hidden_size": MODEL_HIDDEN_SIZE,
        "num_hidden_layers": getattr(rnn, "num_hidden_layers", None),
        "nr_cells": rnn.memories[0].nr_cells,
        "cell_size": MODEL_CELL_SIZE,
        "read_heads": MODEL_READ_HEADS,
        "controller_type": controller_type,  # v7
        "link_matrix_mode": link_matrix_mode,
        "link_matrix_topk": link_matrix_topk,  # Static Option 1
        "dynamic_n_mode": dynamic_n_mode,  # Dynamic-N (macro-scale)
        "moe_enabled": moe_enabled,
        "moe_num_experts": moe_num_experts,  # v8 (Option 4)
        "moe_expert_dim": moe_expert_dim,
        "moe_capacity_factor": moe_capacity_factor,
        "moe_load_balance_alpha": moe_load_balance_alpha,
        "moe_top_k": moe_top_k,
        "split_graph_enabled": split_graph_enabled,  # v9 (Option 5)
        "split_graph_variant": split_graph_variant,
    }
    if controller_type == "mamba":  # v7
        model_config.update(
            {
                "mamba_d_state": MAMBA_D_STATE,
                "mamba_d_conv": MAMBA_D_CONV,
                "mamba_expand": MAMBA_EXPAND,
            }
        )
    elif controller_type == "mamba2":
        model_config.update(
            {
                "mamba2_d_state": MAMBA2_D_STATE,
                "mamba2_d_conv": MAMBA2_D_CONV,
                "mamba2_expand": MAMBA2_EXPAND,
                "mamba2_headdim": MAMBA2_HEADDIM,
                "mamba2_ngroups": MAMBA2_NGROUPS,
            }
        )
    elif controller_type == "mamba3":
        model_config.update(
            {
                "mamba3_d_state": MAMBA3_D_STATE,
                "mamba3_expand": MAMBA3_EXPAND,
                "mamba3_headdim": MAMBA3_HEADDIM,
                "mamba3_rope_fraction": MAMBA3_ROPE_FRACTION,
            }
        )
    elif controller_type == "cfc":
        model_config.update(
            {
                "cfc_mode": CFC_MODE,
                "cfc_backbone_units": CFC_BACKBONE_UNITS,
                "cfc_backbone_layers": CFC_BACKBONE_LAYERS,
                "cfc_backbone_dropout": CFC_BACKBONE_DROPOUT,
                "cfc_activation": CFC_ACTIVATION,
                "cfc_mixed_memory": CFC_MIXED_MEMORY,
                "cfc_residual": CFC_RESIDUAL,
            }
        )
    elif "+" in controller_type:  # v14: hybrid chains, e.g. "mamba+cfc"
        model_config.update(
            {
                "mamba_d_state": MAMBA_D_STATE,
                "mamba_d_conv": MAMBA_D_CONV,
                "mamba_expand": MAMBA_EXPAND,
                "mamba2_d_state": MAMBA2_D_STATE,
                "mamba2_d_conv": MAMBA2_D_CONV,
                "mamba2_expand": MAMBA2_EXPAND,
                "mamba2_headdim": MAMBA2_HEADDIM,
                "mamba2_ngroups": MAMBA2_NGROUPS,
                "mamba3_d_state": MAMBA3_D_STATE,
                "mamba3_expand": MAMBA3_EXPAND,
                "mamba3_headdim": MAMBA3_HEADDIM,
                "mamba3_rope_fraction": MAMBA3_ROPE_FRACTION,
                "cfc_mode": CFC_MODE,
                "cfc_backbone_units": CFC_BACKBONE_UNITS,
                "cfc_backbone_layers": CFC_BACKBONE_LAYERS,
                "cfc_backbone_dropout": CFC_BACKBONE_DROPOUT,
                "cfc_activation": CFC_ACTIVATION,
                "cfc_mixed_memory": CFC_MIXED_MEMORY,
                "cfc_residual": CFC_RESIDUAL,
                "hybrid_cfc_num_blocks": HYBRID_CFC_NUM_BLOCKS,
            }
        )

    if extra_model_config:  # v19: dataset type / dims / split-graph details, read by inference/
        model_config.update(extra_model_config)

    checkpoint_payload = {
        "step": step,
        "run_id": run_id,
        "beta_target": beta_target,
        "model_config": model_config,
        "rnn_state_dict": rnn.state_dict(),
        "output_proj_state_dict": output_proj.state_dict(),
        "sgr_prediction_decoder_state_dict": (
            sgr_prediction_decoder.state_dict() if sgr_prediction_decoder is not None else None
        ),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),  # v3 fix
        "curriculum_lesson": curriculum.lesson,
        "curriculum_track_lessons": getattr(curriculum, "track_lessons", None),
        "curriculum_promotion_history": getattr(curriculum, "promotion_history", None),
        "prior_state": get_prior_state(stochastic_heads),  # v5 (Phase 2)
        "ood_rng_state": ood_rng.getstate(),  # v6
        "dynamic_n_state": dynamic_n_state,  # Dynamic-N (macro-scale); None if not dynamic_n_mode
        "neuromod_state": neuromod_state,
        "consolidation_state": consolidation_state,
        "retention_state": retention_state,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    torch.save(checkpoint_payload, path)


def load_checkpoint_for_resume(path, device):
    """Load a checkpoint saved by save_checkpoint(), for CONTINUING training
    (as opposed to eval_from_checkpoint.py, which loads for eval only and
    doesn't need optimizer/scheduler/RNG state).

    map_location='cpu' (not `device`): torch.load's map_location moves
    EVERY tensor in the checkpoint, including the RNG-state ByteTensors.
    torch.cuda.set_rng_state_all() requires those to stay plain CPU
    ByteTensors -- if map_location drags them onto CUDA they become
    torch.cuda.ByteTensor and set_rng_state_all rejects them. Loading to
    CPU and letting rnn.load_state_dict()/optimizer.load_state_dict() do
    their own (automatic) device casting for the model/optimizer tensors
    avoids that without needing two different map_locations for one file.

    weights_only=False: this checkpoint stores non-tensor python/numpy RNG
    state alongside the tensors, and PyTorch >=2.6 defaults torch.load to
    weights_only=True. Safe here since it's a checkpoint we produced
    ourselves, not a downloaded/untrusted file.
    """
    return torch.load(path, map_location="cpu", weights_only=False)


def restore_rng_state(rng_state):
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(
        rng_state["torch"].cpu() if torch.is_tensor(rng_state["torch"]) else rng_state["torch"]
    )
    if rng_state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng_state["cuda"])


def _causal_prediction_loss(
    predictions: torch.Tensor,
    input_sequence: torch.Tensor,
    decoder: nn.Module,
    valid_mask: torch.Tensor,
    stream_lengths: list[int] | None = None,
) -> torch.Tensor:
    if input_sequence.ndim == 2:
        input_sequence = torch.nn.functional.one_hot(
            input_sequence.to(dtype=torch.long), num_classes=predictions.shape[-1]
        ).to(dtype=torch.float32)
    if isinstance(decoder, CausalInputPredictionHead):
        return masked_input_prediction_loss(predictions, input_sequence, valid_mask)
    if stream_lengths is None:
        raise ValueError("categorical next-token prediction requires stream_lengths")
    return masked_next_token_loss(predictions, input_sequence, stream_lengths)


def load_frozen_workspace_warm_start(
    rnn: nn.Module,
    output_proj: nn.Module,
    checkpoint: dict,
    expected_model_config: dict,
) -> list[str]:
    """Load a workspace-disabled baseline into a frozen-workspace model.

    Only the newly introduced workspace state may be absent. Every shared
    tensor must match by name and shape, and the recorded architecture must
    match outside workspace settings and the curriculum-dependent memory
    size. Returns the target workspace keys left at their fresh initialization.
    """
    checkpoint_config = checkpoint.get("model_config")
    if not isinstance(checkpoint_config, dict):
        raise ValueError(
            "Frozen-workspace warm start requires a checkpoint with model_config metadata."
        )
    if checkpoint_config.get("workspace_enabled", False) or any(
        key.startswith("workspace.") or ".workspace." in key
        for key in checkpoint.get("rnn_state_dict", {})
    ):
        raise ValueError(
            "Frozen-workspace warm start expects a workspace-disabled baseline checkpoint."
        )

    ignored_config_keys = {
        "nr_cells",  # resized to the checkpoint size for load, then back to lesson 1
        "dnc_backward_trace",  # diagnostic instrumentation, not architecture
        "workspace_enabled",
        "workspace_num_slots",
        "workspace_adaptive_enabled",
        "workspace_adaptive_v2_enabled",
        "workspace_adaptive_v2_num_skills",
        "workspace_adaptive_v2_mi_weight",
        "workspace_adaptive_v3_enabled",
        "workspace_adaptive_v4_enabled",
        "workspace_adaptive_v3_rank",
        "workspace_adaptive_v3_usage_floor_weight",
        "workspace_adaptive_v3_readback_consistency_weight",
        "workspace_adaptive_v3_attention_temperature",
        "workspace_adaptive_v3_temperature_enabled",
        "workspace_adaptive_v3_straight_through_binding",
        "workspace_adaptive_v3_entity_destinations",
        "workspace_adaptive_v3_split_context_norm",
        "workspace_adaptive_v3_use_backbone_context",
        "workspace_adaptive_v3_teacher_forced_operator_outputs",
        "workspace_adaptive_v3_class_balanced_operator_loss",
        "workspace_adaptive_v3_compile_operators",  # state-dict-compatible execution optimization
        "workspace_compile_recurrence",  # execution backend only; checkpoint weights are compatible
        "workspace_adaptive_v3_distillation",
        "workspace_adaptive_v3_teacher_weight",
        "workspace_adaptive_v3_teacher_anneal_steps",
        "workspace_adaptive_v3_teacher_min_weight",
        "workspace_adaptive_v3_teacher_accuracy_threshold",
        "workspace_adaptive_v3_feature_off_probability",
        "workspace_adaptive_v3_feature_off_tracks",
        "workspace_adaptive_v3_always_feature_off_tracks",
        "workspace_adaptive_v3_holdout_tracks",
        "workspace_adaptive_v3_eval_episodes_per_track",
        "workspace_adaptive_v3_learning_rate_scale",
        "workspace_adaptive_v3_logit_diagnostics",
        "finite_check_interval",
        "split_graph_activation_checkpointing_min_seq_len",
        "workspace_entity_keyed_writes",
        "workspace_semantic_entity_addressing",
        "workspace_key_value_loss_weight",
        "workspace_operation_executor",
        "workspace_operation_diagnostics",  # evaluation-only instrumentation
        "workspace_exact_value_comparison",  # parameter-free answer readout
        "workspace_exact_selection",  # parameter-free answer readout
        "workspace_sparse_recurrence",  # execution optimization
        "workspace_parallel_scan",  # execution optimization; same parameter shapes
        "workspace_attentional_item_memory",  # workspace-only data addressing
        "workspace_attentional_cue_readout",  # task-specific typed decoders/readout
        "workspace_rule_feedback_update",  # training-target policy; no model state
        "workspace_gnw_task_design_version",  # generated task semantics, not model state
        "workspace_permutation_transactional",
        "workspace_key_match_threshold",
        "workspace_no_selection",
        "workspace_reset_each_step",
        "workspace_train_mode",
        "workspace_train_scope",
        "workspace_gate_variant",
        "workspace_bistable_selection_scale",
        "workspace_bistable_noise_scale",
        "workspace_bistable_gradient_mode",
        "workspace_bptt_horizon",
        "workspace_reconsideration_enabled",
        "workspace_reconsideration_surprise_threshold",
        "workspace_reconsideration_trigger_mode",
        "workspace_bistable_deterministic",
        "workspace_stability_max_activation",
        "workspace_token_id_input",  # exact input representation; parameters are shared
        "activation_offload_to_cpu",  # storage policy only; exact gradients are preserved
        "activation_offload_cpu_budget_mb",  # storage policy only
        "workspace_track_homogeneous_batches",  # training batch scheduler only
        "workspace_teacher_forced_answers",  # input feeding policy only
        "workspace_stage3_manifest_sha256",  # data provenance, not architecture
        "workspace_lexicon_mode",
        "workspace_lexical_family",
        "workspace_lexical_unkeyed",
        "workspace_lang_manifest_sha256",
        # Exact implementation-only optimization; old checkpoints default
        # to base and remain weight/state compatible with either backend.
        "dnc_implementation",
        "dnc_compile_memory",  # exact execution optimization; state-dict compatible
        "dnc_link_sharpness",  # parameter-free read-addressing experiment
        "dnc_allocation_topk",  # parameter-free allocation experiment
        "batch_size",
        "workspace_parallel_dense",
        "workspace_block_index",
        "workspace_key_dim",
        "workspace_scan_chunk",
        "workspace_parallel_moe_feed",
        "modulation_route_code",
        "modulation_enabled",
        "modulation_targets",
        "modulation_blocks",
        "modulation_source",
        "modulation_rank",
        "modulation_alphas",
        "modulation_lambda",
        "modulation_temporal_lambda",
        "modulation_responsiveness_max_log_gain",
        "modulation_responsiveness_lambda",
        "modulation_alpha_warmup_steps",
        "modulation_meta_responsiveness",
        "bf16",  # training precision; state-dict-compatible
        "workspace_length_bucket_microbatches",  # batching policy
        "neuromod_mode",
        "neuromod_range",
        "neuromod_every",
        "neuromod_slew",
        "neuromod_clip_rate_threshold",
        "neuromod_groups",
        "neuromod_seed",
        "neuromod_consolidation_lambda",
        "neuromod_loss_outlier_gating",
        "neuromod_prediction_error_gating",
        "neuromod_gate_kappa",
        "neuromod_prediction_beta",
        "neuromod_combine",
        "eval_earlier_lessons",
        "neuromod_retention_control",
    }
    missing_config = sorted(
        key
        for key in expected_model_config
        if key not in ignored_config_keys and key not in checkpoint_config
    )
    unexpected_config = sorted(
        key
        for key in checkpoint_config
        if key not in ignored_config_keys and key not in expected_model_config
    )
    mismatched_config = sorted(
        key
        for key, expected in expected_model_config.items()
        if key not in ignored_config_keys
        and key in checkpoint_config
        and checkpoint_config[key] != expected
    )
    if missing_config or unexpected_config or mismatched_config:
        details = []
        if missing_config:
            details.append(f"missing metadata: {', '.join(missing_config)}")
        if unexpected_config:
            details.append(f"unrecognized metadata: {', '.join(unexpected_config)}")
        if mismatched_config:
            details.append(
                "configuration differs: "
                + ", ".join(
                    f"{key}={checkpoint_config[key]!r} (expected {expected_model_config[key]!r})"
                    for key in mismatched_config
                )
            )
        raise ValueError(
            "Checkpoint is not a compatible frozen-workspace baseline: " + "; ".join(details)
        )

    checkpoint_state = checkpoint.get("rnn_state_dict")
    if not isinstance(checkpoint_state, dict):
        raise ValueError("Checkpoint does not contain an rnn_state_dict.")
    target_state = rnn.state_dict()
    missing_keys = set(target_state) - set(checkpoint_state)
    unexpected_keys = set(checkpoint_state) - set(target_state)

    def is_workspace_key(key: str) -> bool:
        return (
            key == "workspace"
            or key.startswith("workspace.")
            or key.startswith("workspace_adaptive.")
            or ".workspace." in key
        )

    missing_workspace_keys = sorted(key for key in missing_keys if is_workspace_key(key))
    missing_non_workspace = sorted(missing_keys - set(missing_workspace_keys))
    if missing_non_workspace or unexpected_keys:
        raise ValueError(
            "Checkpoint state does not match the frozen-workspace model. "
            f"Missing non-workspace keys={missing_non_workspace[:8]}, "
            f"unexpected keys={sorted(unexpected_keys)[:8]}"
        )
    shape_mismatches = [
        f"{key}: checkpoint{tuple(checkpoint_state[key].shape)} != model{tuple(target_state[key].shape)}"
        for key in target_state.keys() & checkpoint_state.keys()
        if torch.is_tensor(target_state[key])
        and torch.is_tensor(checkpoint_state[key])
        and target_state[key].shape != checkpoint_state[key].shape
    ]
    if shape_mismatches:
        raise ValueError(
            "Checkpoint has incompatible tensor shapes: " + "; ".join(shape_mismatches[:8])
        )

    load_result = rnn.load_state_dict(checkpoint_state, strict=False)
    if load_result.unexpected_keys or sorted(load_result.missing_keys) != missing_workspace_keys:
        raise RuntimeError(
            "Unexpected state mismatch while loading frozen-workspace baseline: "
            f"missing={load_result.missing_keys}, unexpected={load_result.unexpected_keys}"
        )
    output_proj.load_state_dict(checkpoint["output_proj_state_dict"])
    return missing_workspace_keys


# ==========================================
#              TRAINING LOOP
# ==========================================
_MAX_RUN_ID_BYTES = 180


def _filesystem_safe_run_id(run_id: str) -> str:
    """Keep every artifact filename below common 255-byte component limits.

    Preserve readable context from both ends (the architecture/config prefix
    and the user-provided run suffix), and include a digest of the full ID so
    distinct long configurations cannot silently collide after truncation.
    """
    if len(run_id.encode("utf-8")) <= _MAX_RUN_ID_BYTES:
        return run_id

    digest = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:12]
    retained_bytes = (_MAX_RUN_ID_BYTES - len(digest) - 3) // 2

    def keep_edge(value: str, limit: int, *, from_end: bool = False) -> str:
        chars = reversed(value) if from_end else iter(value)
        kept: list[str] = []
        used = 0
        for char in chars:
            char_size = len(char.encode("utf-8"))
            if used + char_size > limit:
                break
            kept.append(char)
            used += char_size
        if from_end:
            kept.reverse()
        return "".join(kept)

    prefix = keep_edge(run_id, retained_bytes)
    suffix = keep_edge(run_id, retained_bytes, from_end=True)
    return f"{prefix}_h{digest}_{suffix}"


@contextmanager
def _saved_activations_on_cpu_preserve_strides(max_bytes: int):
    """Offload autograd saves while preserving layouts required by Inductor.

    ``torch.autograd.graph.save_on_cpu`` packs into a contiguous CPU tensor.
    That changes the stride of non-contiguous views, which can violate the
    layout guards captured by AOTAutograd for the compiled workspace recurrence.
    These hooks use strided CPU/GPU allocations so unpacked tensors preserve
    the original size, dtype, device, and strides. Non-strided tensors remain
    resident rather than guessing a reconstruction layout.
    """

    stats = {"offloaded_bytes": 0, "resident_bytes": 0, "offloaded_tensors": 0}

    def pack(tensor: torch.Tensor):
        tensor_bytes = tensor.numel() * tensor.element_size()
        if tensor.device.type != "cuda" or tensor.layout != torch.strided:
            stats["resident_bytes"] += tensor_bytes
            return ("resident", tensor.detach())
        # Expanded/broadcast views can have overlapping strides (often zero
        # in an expanded axis). They cannot be reconstructed by copy_ into an
        # empty_strided destination, so leave those views on device rather
        # than materializing an incorrect copy on CPU.
        dimensions = sorted(
            (
                int(stride),
                int(size),
            )
            for size, stride in zip(tensor.size(), tensor.stride())
            if int(size) > 1
        )
        required_extent = 1
        for stride, size in dimensions:
            if stride < required_extent:
                stats["resident_bytes"] += tensor_bytes
                return ("resident", tensor.detach())
            required_extent += (size - 1) * stride
        # Bound pinned host-memory pressure. Saves over the configured budget
        # remain on their original device, preserving exact autograd semantics.
        if stats["offloaded_bytes"] + tensor_bytes > max_bytes:
            stats["resident_bytes"] += tensor_bytes
            return ("resident", tensor.detach())
        # Keep the host copy dense to minimize pinned-RAM use; restore the
        # source layout only when materializing the tensor for backward.
        cpu_copy = torch.empty(
            tensor.size(),
            dtype=tensor.dtype,
            device="cpu",
            pin_memory=True,
        )
        cpu_copy.copy_(tensor.detach(), non_blocking=True)
        stats["offloaded_bytes"] += tensor_bytes
        stats["offloaded_tensors"] += 1
        return ("offloaded", tensor.device, tensor.size(), tensor.stride(), cpu_copy)

    def unpack(packed):
        if packed[0] == "resident":
            return packed[1]
        _, device, size, stride, cpu_tensor = packed
        restored = torch.empty_strided(
            size,
            stride,
            dtype=cpu_tensor.dtype,
            device=device,
        )
        restored.copy_(cpu_tensor, non_blocking=True)
        return restored

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield stats


def _host_memory_snapshot_mb() -> tuple[float | None, float | None, float | None]:
    """Return current RSS, process peak RSS, and pinned RAM in MiB when available."""
    status_path = "/proc/self/status"
    try:
        values: dict[str, float] = {}
        with open(status_path, encoding="ascii") as status_file:
            for line in status_file:
                key, separator, value = line.partition(":")
                if not separator or key not in {"VmRSS", "VmHWM", "VmPin"}:
                    continue
                fields = value.split()
                if fields:
                    values[key] = float(fields[0]) / 1024.0
        return values.get("VmRSS"), values.get("VmHWM"), values.get("VmPin")
    except (OSError, ValueError):
        return None, None, None


def assign_group(name: str) -> str:
    """Map each named trainable parameter to its controller/LR group."""
    if name.startswith(("rnn.workspace.adaptive_v3.", "rnn.workspace.adaptive_v4.")):
        return "adaptive_v3"
    if name.startswith(("rnn.modulation_head.", "rnn.parallel_workspace.modulation_head.")):
        return "modulation"
    if name.startswith(("output_proj.", "output_norm.", "rnn.output_norm.")):
        return "task_head"
    if name.startswith(("rnn.workspace.", "rnn.parallel_workspace.")):
        return "workspace"
    if ".moe_blocks." in name or name.startswith("rnn.moe_blocks.") or ".moe." in name:
        return "moe"
    return "backbone"


def run(
    beta_target: float,
    run_id: str,
    seed: int = SEED,
    resume_from: str | None = None,
    controller: str = CONTROLLER_TYPE,  # v7 (Alternate Phase 3, Step 1)
    beta_mode: str = BETA_MODE,  # dynamic-beta toggle: "static" or "dynamic"
    total_steps: int = TOTAL_STEPS,  # see --total-steps.
    checkpoint_every: int = CHECKPOINT_EVERY,  # see --checkpoint-every.
    log_every: int = LOG_EVERY,  # see --log-every.
    finite_check_interval: int = 100,
    link_matrix_mode: str = LINK_MATRIX_MODE,  # Static Option 1
    link_matrix_topk: int | None = LINK_MATRIX_TOPK,  # Static Option 1
    isolate_link_ablation: bool = ISOLATE_LINK_ABLATION,  # Static Option 1
    dynamic_n_mode: bool = DYNAMIC_N_MODE,  # Dynamic-N (macro-scale)
    dynamic_n_floor: int = DYNAMIC_N_FLOOR,
    dynamic_n_ceiling: int = DYNAMIC_N_CEILING,
    dynamic_n_trigger_frac: float = DYNAMIC_N_TRIGGER_FRAC,
    dynamic_n_cooldown_steps: int = DYNAMIC_N_COOLDOWN_STEPS,
    moe_enabled: bool = MOE_ENABLED,
    moe_diagnostics_enabled: bool = True,
    segment_diagnostics_enabled: bool = True,
    segment_diagnostics_every_step: bool = False,
    activation_offload_to_cpu: bool = False,
    activation_offload_cpu_budget_mb: int = 2048,
    fp32: bool = False,
    bf16: bool = False,
    split_graph_moe_placement: str = "all",
    split_graph_moe_backbone_block_isolation: int | None = None,
    split_graph_moe_backbone_residual_scale: float = 1.0,
    moe_num_experts: int = MOE_NUM_EXPERTS,
    moe_expert_dim: int | None = MOE_EXPERT_DIM,
    moe_capacity_factor: float = MOE_CAPACITY_FACTOR,
    moe_load_balance_alpha: float = MOE_LOAD_BALANCE_ALPHA,
    moe_top_k: int = MOE_TOP_K,
    split_graph_combiner_cfc_multi_source_moe: bool = SPLIT_GRAPH_COMBINER_CFC_MULTI_SOURCE_MOE,
    split_graph_enabled: bool = SPLIT_GRAPH_ENABLED,
    split_graph_backbone_only: bool = False,
    split_graph_variant: str = SPLIT_GRAPH_MAMBA_VARIANT,
    split_graph_num_blocks: int = SPLIT_GRAPH_NUM_BLOCKS,
    split_graph_activation_checkpointing: bool = False,
    split_graph_activation_checkpointing_min_seq_len: int = 256,
    split_graph_headdim: int = SPLIT_GRAPH_MAMBA_HEADDIM,
    split_graph_combine_reads: bool = SPLIT_GRAPH_COMBINE_READS,
    split_graph_combiner_mode: str = SPLIT_GRAPH_COMBINER_MODE,
    split_graph_combiner_variant: str = SPLIT_GRAPH_COMBINER_VARIANT,
    split_graph_combiner_num_blocks: int = SPLIT_GRAPH_COMBINER_NUM_BLOCKS,
    workspace_enabled: bool = WORKSPACE_ENABLED,
    workspace_num_slots: int = WORKSPACE_NUM_SLOTS,
    workspace_adaptive_enabled: bool = False,
    workspace_adaptive_v2_enabled: bool = False,
    workspace_adaptive_v2_num_skills: int = 8,
    workspace_adaptive_v2_mi_weight: float = 0.01,
    workspace_adaptive_v3_enabled: bool = False,
    workspace_adaptive_v3_rank: int = 32,
    workspace_adaptive_v3_distillation: bool = True,
    workspace_adaptive_v3_teacher_weight: float = 1.0,
    workspace_adaptive_v3_teacher_anneal_steps: int = 20_000,
    workspace_adaptive_v3_teacher_min_weight: float = 0.1,
    workspace_adaptive_v3_teacher_accuracy_threshold: float = 0.9,
    workspace_adaptive_v3_feature_off_probability: float = 0.75,
    workspace_adaptive_v3_feature_off_tracks: tuple[str, ...] = ("mixed_skill", "variable_binding"),
    workspace_adaptive_v3_always_feature_off_tracks: tuple[str, ...] = ("variable_binding",),
    workspace_adaptive_v3_holdout_tracks: tuple[str, ...] = (),
    workspace_adaptive_v3_eval_episodes_per_track: int = 128,
    workspace_curriculum_eval_episodes_per_group: int = 16,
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
    workspace_adaptive_v3_learning_rate_scale: float = 2.0,
    workspace_adaptive_v3_logit_diagnostics: bool = False,
    workspace_compile_recurrence: bool = False,
    workspace_token_id_input: bool = False,
    workspace_entity_keyed_writes: bool = False,
    workspace_semantic_entity_addressing: bool = False,
    workspace_permutation_transactional: bool = False,
    workspace_key_match_threshold: float = 0.5,
    workspace_no_selection: bool = WORKSPACE_NO_SELECTION,
    workspace_reset_each_step: bool = WORKSPACE_RESET_EACH_STEP,
    workspace_train_mode: str = WORKSPACE_TRAIN_MODE,
    workspace_train_scope: str = "workspace",
    workspace_gate_variant: str = "continuous",
    workspace_bistable_selection_scale: float = 1.0,
    workspace_bistable_noise_scale: float = 0.75,
    workspace_bistable_gradient_mode: str = "truncated",
    workspace_bistable_debug: bool = False,
    workspace_bistable_anomaly_detection: bool = False,
    workspace_bistable_anomaly_step: int | None = None,
    workspace_bptt_horizon: int = 0,
    workspace_reconsideration_enabled: bool = False,
    workspace_reconsideration_surprise_threshold: float = 0.5,
    workspace_reconsideration_trigger_mode: str = "innovation",
    workspace_write_to_kv: bool = False,
    workspace_kv_read_scale: float = 0.1,
    workspace_bistable_deterministic: bool = False,
    workspace_stability_max_activation: float = 100_000.0,
    eval_only: bool = False,
    eval_workspace_mode: str = "checkpoint",
    eval_workspace_adaptive_bypass: bool = False,
    eval_seed: int | None = None,
    dnc_read_variant: str = DNC_READ_VARIANT,
    dnc_read_residual_scale: float = DNC_READ_RESIDUAL_SCALE,
    dnc_read_residual_max_ratio: float = DNC_READ_RESIDUAL_MAX_RATIO,
    dnc_write_variant: str = DNC_WRITE_VARIANT,
    dnc_write_observation_variance: float = DNC_WRITE_OBSERVATION_VARIANCE,
    dnc_link_sharpness: float = 1.0,
    dnc_allocation_topk: int | None = None,
    dnc_implementation: str = "base",
    memory_type: str = "dnc",
    memory_heads: int = 4,
    memory_dk: int = 64,
    memory_dv: int = 64,
    memory_read_lag: int = 1,
    memory_inter_layer_read: bool = False,
    memory_inter_layer_read_every_block: bool = False,
    memory_inter_layer_read_scale: float = 0.1,
    memory_topk: int | None = None,
    memory_position: str = "none",
    delta_gate: bool = True,
    delta_chunk: int = 64,
    delta_use_fla: bool = False,
    dnc_compile_memory: bool = False,
    dnc_backward_trace: bool = False,
    dnc_backward_trace_step: int | None = None,
    split_graph_numeric_trace_step: int | None = None,
    split_graph_numeric_trace_on_error: bool = False,
    dataset_type: str = DATASET_TYPE,
    dataset_link: str | None = DATASET_LINK,
    test_dataset_link: str | None = None,
    workspace_task_track: str = "all",
    workspace_track_homogeneous_batches: bool = False,
    workspace_semantic_state_diagnostics: bool = False,
    workspace_state_diagnostic_max_events: int = 16,
    workspace_state_loss_weight: float = 0.0,
    workspace_nth_farthest_exact_readout: bool = False,
    workspace_nth_farthest_vector_loss_weight: float = 0.1,
    workspace_retrieval_exact_readout: bool = False,
    workspace_retrieval_value_loss_weight: float = 0.1,
    workspace_key_value_loss_weight: float = 0.0,
    workspace_operation_executor: bool = False,
    workspace_operation_diagnostics: bool = False,
    workspace_exact_value_comparison: bool = False,
    workspace_exact_selection: bool = False,
    workspace_rule_feedback_update: bool = False,
    workspace_sparse_recurrence: bool = False,
    workspace_parallel_scan: bool = False,
    workspace_length_bucket_microbatches: int = 1,
    workspace_attentional_item_memory: bool = False,
    workspace_attentional_cue_readout: bool = False,
    workspace_no_report_confidence_readout: bool = False,
    workspace_masked_prime_trace: bool = False,
    workspace_functional_signature_diagnostics: bool = False,
    workspace_gnw_balanced_eval_episodes_per_cell: int = 0,
    prepared_dataset=None,
    ogs_weights: tuple[float, float, float] = OGS_WEIGHTS,
    batch_size: int = BATCH_SIZE,
    sgr_prediction_loss_weight: float = 0.0,
    sgr_prediction_eval_episodes: int = 128,
    sgr_phase2_arm: str | None = None,
    sgr_phase2_signal: str = "excess-surprise",
    sgr_gate_eval_override: str = "none",
    sgr_dnc_write_salience: bool = False,
    sgr_workspace_write_salience: bool = False,
    workspace_teacher_forced_answers: bool = False,
    workspace_generation_eval: bool = False,
    workspace_progression_eval_only: bool = False,
    workspace_eval_samples_per_group: int = 2,
    workspace_scheduled_sampling: float = 0.0,
    workspace_scheduled_sampling_steps: int = 20_000,
    init_from: str | None = None,
    workspace_lexicon_mode: str = "stable",
    workspace_lexical_family: str = "words",
    workspace_lexical_unkeyed: bool = False,
    workspace_slot_readout: bool = False,
    workspace_semantic_entity_count: int = 64,
    workspace_allocator: bool = False,
    workspace_allocator_anneal_steps: int = 20_000,
    workspace_allocator_label_addresses_only: bool = False,
    workspace_parallel_dense: bool = False,
    workspace_block_index: int = 1,
    workspace_key_dim: int = 64,
    workspace_scan_chunk: int = 32,
    modulation_enabled: bool = False,
    modulation_targets: tuple = ("dt",),
    modulation_blocks: tuple = (3,),
    modulation_source: str = "workspace",
    modulation_rank: int = 32,
    modulation_alphas: dict | None = None,
    modulation_lambda: float = 0.0,
    modulation_temporal_lambda: float = 0.0,
    modulation_responsiveness_max_log_gain: float = 0.5,
    modulation_responsiveness_lambda: float = 0.0,
    modulation_lr_scale: float = 1.0,
    workspace_probe_loss_weight: float = 0.0,
    workspace_lr_scale: float = 1.0,
    modulation_alpha_warmup_steps: int = 3000,
    workspace_parallel_moe_feed: bool = False,
    modulation_route_code: bool = False,
    eval_modulation_mode: str = "checkpoint",
    neuromod: str = "off",
    neuromod_range: float = 2.0,
    neuromod_every: int = 50,
    neuromod_slew: float = 0.05,
    neuromod_clip_rate_threshold: float = 0.95,
    neuromod_groups: tuple[str, ...] = ("backbone", "moe", "workspace", "modulation", "task_head"),
    neuromod_seed: int = 0,
    neuromod_consolidation_lambda: float = 0.1,
    neuromod_loss_outlier_gating: bool = False,
    neuromod_prediction_error_gating: bool = False,
    neuromod_gate_kappa: float = 2.0,
    neuromod_prediction_beta: float = 0.5,
    neuromod_combine: tuple[str, ...] = (),
    eval_earlier_lessons: bool = False,
    neuromod_retention_control: bool = False,
    language_induction_binding_loss_weight: float = 0.5,
):
    original_run_id = run_id
    progression_eval_only = bool(workspace_progression_eval_only)
    run_id = _filesystem_safe_run_id(run_id)
    if run_id != original_run_id:
        print(
            f"[run-id] shortened artifact identifier from "
            f"{len(original_run_id.encode('utf-8'))} to "
            f"{len(run_id.encode('utf-8'))} bytes "
            "to stay within filesystem filename limits"
        )
    if log_every <= 0:
        raise ValueError("log_every must be positive")
    _valid_nm_arms = {"lr", "plasticity", "gate", "responsiveness", "consolidation", "random"}
    neuromod_arms = set(neuromod_combine)
    if neuromod != "off":
        neuromod_arms.add(neuromod)
    unknown_nm_arms = neuromod_arms - _valid_nm_arms
    if unknown_nm_arms:
        raise ValueError(f"unknown neuromodulator arms: {sorted(unknown_nm_arms)}")
    if "random" in neuromod_arms and len(neuromod_arms) > 1:
        raise ValueError(
            "random multipliers are a signal-free control and cannot be combined with other arms"
        )
    nm_controller_mode = (
        "plasticity"
        if "plasticity" in neuromod_arms
        else "lr"
        if "lr" in neuromod_arms
        else "consolidation"
        if "consolidation" in neuromod_arms
        else "random"
        if "random" in neuromod_arms
        else "off"
    )
    nm_consolidation_enabled = "consolidation" in neuromod_arms
    nm_gate_enabled = "gate" in neuromod_arms
    nm_responsiveness_enabled = "responsiveness" in neuromod_arms
    nm_run_tag = "+".join(sorted(neuromod_arms)) if neuromod_arms else "off"
    if nm_responsiveness_enabled and not modulation_enabled:
        raise ValueError("neuromod responsiveness requires the modulation head")
    if neuromod_prediction_error_gating and sgr_prediction_loss_weight <= 0:
        raise ValueError("prediction-error gating requires --sgr-pred-loss-weight > 0")
    if neuromod_prediction_error_gating and (neuromod_loss_outlier_gating or nm_gate_enabled):
        raise ValueError(
            "prediction-error gating is a separate N3 arm; do not combine it with loss or gradient gating"
        )
    if neuromod_gate_kappa <= 0.0:
        raise ValueError("neuromod gate kappa must be positive")
    if not 0.0 <= neuromod_prediction_beta <= 0.5:
        raise ValueError("prediction-error beta must be in [0, 0.5]")
    if neuromod_retention_control and (
        not eval_earlier_lessons or "plasticity" not in neuromod_arms
    ):
        raise ValueError("retention control requires plasticity mode and --eval-earlier-lessons")
    if bf16 and fp32:
        raise ValueError("--bf16 and --fp32 are mutually exclusive")
    if bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("--bf16 requires a CUDA GPU with native bfloat16 support")
    if workspace_length_bucket_microbatches < 1:
        raise ValueError("workspace_length_bucket_microbatches must be >= 1")
    if finite_check_interval < 1:
        raise ValueError("finite_check_interval must be positive")
    if workspace_progression_eval_only and not (
        dataset_type == "workspace-capability"
        and str(workspace_task_track).replace("-", "_").startswith("lang_")
    ):
        raise ValueError(
            "workspace progression-only evaluation is limited to workspace-capability lang_* tracks"
        )
    if split_graph_activation_checkpointing_min_seq_len < 0:
        raise ValueError("activation-checkpoint minimum sequence length must be non-negative")
    if int(workspace_gnw_balanced_eval_episodes_per_cell) < 0:
        raise ValueError("workspace_gnw_balanced_eval_episodes_per_cell must be >= 0")
    if memory_type not in {"none", "dnc", "kv", "delta"}:
        raise ValueError("memory_type must be none, dnc, kv, or delta")
    if workspace_semantic_entity_count not in (64, 128):
        raise ValueError("workspace_semantic_entity_count must be 64 or 128")
    if workspace_semantic_entity_count == 128 and workspace_enabled and workspace_num_slots < 128:
        raise ValueError("128 semantic keys require --workspace-num-slots >= 128")
    if (
        workspace_semantic_entity_addressing
        and workspace_semantic_entity_count != 128
        and (
            str(workspace_task_track).replace("-", "_")
            in (*_lang_text.LANG_V5_TRACKS, "lang_all", _lang_text.LANG_V5_SELECTOR)
        )
    ):
        raise ValueError(
            "Stage 5 lang tracks and lang_all use keys up to 127: pass --workspace-semantic-entity-count 128 --workspace-num-slots 128"
        )
    if str(workspace_task_track).replace("-", "_") in _lang_text.LANG_TRACK_NAMES:
        if workspace_task_track == "lang_open" and not eval_only:
            raise ValueError("lang_open is retired from training (eval-only probe)")
    if workspace_allocator and (
        not workspace_token_id_input
        or (workspace_sparse_recurrence and not workspace_allocator_label_addresses_only)
    ):
        raise ValueError(
            "--workspace-allocator requires --workspace-token-id-input; sparse "
            "recurrence is incompatible with predicted allocator routing because "
            "predicted writes need every step (it is supported with "
            "--workspace-allocator-label-addresses-only)"
        )
    if workspace_attentional_cue_readout:
        # Cue readout depends on structured per-frame storage; the single flag
        # enables that prerequisite while retaining the same validation.
        workspace_attentional_item_memory = True
    workspace_task_name = str(workspace_task_track).lower().replace("-", "_")
    workspace_feature_requirements = (
        (workspace_no_report_confidence_readout, "no_report_confidence"),
        (workspace_masked_prime_trace, "masked_priming"),
    )
    for enabled, feature_track in workspace_feature_requirements:
        if enabled and not (
            workspace_enabled
            and workspace_key_value_loss_weight > 0
            and workspace_entity_keyed_writes
            and workspace_semantic_entity_addressing
            and dataset_type == "workspace-capability"
            and workspace_task_name in {feature_track, "gnw_all", "all"}
        ):
            raise ValueError(
                f"workspace {feature_track} feature requires key-value readout, "
                "semantic entity addressing, workspace-capability data, and a "
                f"compatible track ({feature_track}, gnw_all, or all)"
            )
    if workspace_token_id_input and dataset_type != "workspace-capability":
        raise ValueError("workspace token-ID input requires --dataset-type workspace-capability")
    if activation_offload_to_cpu and device.type != "cuda":
        raise ValueError("activation offload to CPU requires CUDA training")
    if activation_offload_to_cpu and split_graph_activation_checkpointing:
        raise ValueError(
            "choose either CPU activation offload or split-graph activation checkpointing; "
            "the latter keeps activations on GPU and recomputes Mamba blocks"
        )
    if activation_offload_cpu_budget_mb <= 0:
        raise ValueError("activation offload CPU budget must be positive")
    if not math.isfinite(workspace_state_loss_weight) or workspace_state_loss_weight < 0:
        raise ValueError("workspace_state_loss_weight must be finite and >= 0")
    if (
        not math.isfinite(workspace_nth_farthest_vector_loss_weight)
        or workspace_nth_farthest_vector_loss_weight < 0
    ):
        raise ValueError("workspace_nth_farthest_vector_loss_weight must be finite and >= 0")
    if (
        not math.isfinite(workspace_retrieval_value_loss_weight)
        or workspace_retrieval_value_loss_weight < 0
    ):
        raise ValueError("workspace_retrieval_value_loss_weight must be finite and >= 0")
    if not math.isfinite(workspace_key_value_loss_weight) or workspace_key_value_loss_weight < 0:
        raise ValueError("workspace_key_value_loss_weight must be finite and >= 0")
    if (
        not math.isfinite(language_induction_binding_loss_weight)
        or language_induction_binding_loss_weight < 0
    ):
        raise ValueError("language_induction_binding_loss_weight must be finite and >= 0")
    if workspace_operation_executor and not (
        workspace_key_value_loss_weight > 0
        and workspace_enabled
        and workspace_entity_keyed_writes
        and workspace_semantic_entity_addressing
        and dataset_type == "workspace-capability"
        and str(workspace_task_track).lower().replace("-", "_")
        in {"mixed_skill", "variable_binding", "mixed_binding", "new_all", "all"}
    ):
        raise ValueError(
            "workspace operation executor requires workspace key-value readout, "
            "semantic entity addressing, and a supported workspace-capability track"
        )
    if workspace_operation_diagnostics and not workspace_operation_executor:
        raise ValueError("workspace operation diagnostics require workspace_operation_executor")
    if workspace_functional_signature_diagnostics and not (
        workspace_enabled and dataset_type == "workspace-capability"
    ):
        raise ValueError(
            "workspace functional signature diagnostics require --workspace and "
            "--dataset-type workspace-capability"
        )
    if workspace_exact_value_comparison and not (
        workspace_key_value_loss_weight > 0
        and workspace_enabled
        and workspace_entity_keyed_writes
        and workspace_semantic_entity_addressing
        and dataset_type == "workspace-capability"
        and str(workspace_task_track).lower().replace("-", "_")
        in {"capacity_bottleneck", "new_all", "all"}
    ):
        raise ValueError(
            "exact workspace value comparison requires key-value readout, semantic "
            "entity addressing, and a supported workspace-capability track"
        )
    if workspace_sparse_recurrence and not (
        workspace_enabled and workspace_entity_keyed_writes and workspace_semantic_entity_addressing
    ):
        raise ValueError(
            "workspace sparse recurrence requires workspace, entity-keyed writes, "
            "and semantic entity addressing"
        )
    if workspace_parallel_scan and not (
        workspace_key_value_loss_weight > 0
        and workspace_enabled
        and workspace_entity_keyed_writes
        and workspace_semantic_entity_addressing
        and moe_top_k == 1
    ):
        raise ValueError(
            "workspace parallel scan requires workspace, key-value readout, "
            "entity-keyed writes, semantic entity addressing, and moe_top_k=1"
        )
    if workspace_exact_selection and not (
        workspace_key_value_loss_weight > 0
        and workspace_enabled
        and workspace_entity_keyed_writes
        and workspace_semantic_entity_addressing
        and dataset_type == "workspace-capability"
        and str(workspace_task_track).lower().replace("-", "_")
        in {"rule_switching", "new_all", "all"}
    ):
        raise ValueError(
            "exact workspace selection requires key-value readout, semantic entity "
            "addressing, and a supported workspace-capability track"
        )
    if workspace_rule_feedback_update and not (
        workspace_key_value_loss_weight > 0
        and workspace_enabled
        and workspace_entity_keyed_writes
        and workspace_semantic_entity_addressing
        and dataset_type == "workspace-capability"
        and str(workspace_task_track).lower().replace("-", "_")
        in {"rule_switching", "gnw_all", "new_all", "all"}
    ):
        raise ValueError(
            "workspace rule feedback update requires key-value readout, semantic "
            "entity addressing, and a supported workspace-capability track"
        )
    if workspace_attentional_item_memory and not (
        workspace_key_value_loss_weight > 0
        and workspace_enabled
        and workspace_entity_keyed_writes
        and workspace_semantic_entity_addressing
        and dataset_type == "workspace-capability"
        and str(workspace_task_track).lower().replace("-", "_")
        in {"attentional_blink", "gnw_all", "new_all", "all"}
    ):
        raise ValueError(
            "attentional item memory requires key-value readout, semantic entity "
            "addressing, and a supported workspace-capability track"
        )
    if workspace_attentional_item_memory and workspace_num_slots < 26:
        raise ValueError(
            "attentional item memory requires at least 26 workspace slots for the "
            "longest generated RSVP stream"
        )
    if memory_read_lag not in (0, 1):
        raise ValueError("memory_read_lag must be 0 or 1")
    if not math.isfinite(memory_inter_layer_read_scale) or memory_inter_layer_read_scale < 0:
        raise ValueError("memory_inter_layer_read_scale must be finite and >= 0")
    if not math.isfinite(workspace_kv_read_scale) or workspace_kv_read_scale < 0:
        raise ValueError("workspace_kv_read_scale must be finite and >= 0")
    if workspace_write_to_kv and not (
        workspace_enabled
        and workspace_num_slots >= 1
        and memory_type == "kv"
        and memory_inter_layer_read_every_block
    ):
        raise ValueError(
            "workspace_write_to_kv requires --workspace, --memory-type kv, and "
            "--memory-inter-layer-read-every-block with at least one workspace slot"
        )
    if memory_position not in {"none", "rope"}:
        raise ValueError("memory_position must be none or rope")
    if memory_position != "none" and memory_type != "kv":
        raise ValueError("memory_position is only supported by KV memory")
    if split_graph_activation_checkpointing and not (
        split_graph_enabled
        and any(
            kind.strip().lower().startswith("mamba") for kind in str(split_graph_variant).split("+")
        )
    ):
        raise ValueError(
            "split-graph activation checkpointing requires a split-graph backbone "
            "containing Mamba blocks"
        )
    if workspace_compile_recurrence and (
        not workspace_enabled
        or workspace_num_slots < 1
        or workspace_gate_variant != "continuous"
        or workspace_no_selection
    ):
        raise ValueError(
            "compiled workspace recurrence requires active slots, continuous gating, "
            "and routed writes; bistable gating and random writes are unsupported"
        )
    inter_layer_memory_enabled = memory_inter_layer_read or memory_inter_layer_read_every_block
    if inter_layer_memory_enabled and (
        memory_type not in {"kv", "delta"}
        or not split_graph_enabled
        or split_graph_variant != "mamba1"
        or split_graph_num_blocks < 2
    ):
        raise ValueError(
            "inter-layer memory requires KV/delta with split-graph Mamba-1 and at least two blocks"
        )
    if memory_type != "dnc" and not split_graph_enabled:
        raise ValueError("non-DNC memory types require --split-graph")
    if workspace_parallel_dense:
        if (
            workspace_enabled
            or workspace_compile_recurrence
            or workspace_gate_variant != "continuous"
            or workspace_entity_keyed_writes
            or workspace_semantic_entity_addressing
        ):
            raise ValueError(
                "--workspace-parallel-dense excludes --workspace, compiled recurrence, "
                "bistable gating and keyed/semantic addressing"
            )
        if (
            not split_graph_enabled
            or split_graph_variant != "mamba1"
            or memory_type != "none"
            or workspace_block_index < 0
            or split_graph_num_blocks <= workspace_block_index + 1
        ):
            raise ValueError(
                "--workspace-parallel-dense requires --split-graph mamba1, --memory-type none "
                "and --split-graph-num-blocks > --workspace-block-index + 1"
            )
        if min(workspace_num_slots, workspace_key_dim, workspace_scan_chunk) < 1:
            raise ValueError("parallel workspace slots/key-dim/scan-chunk must be positive")
    if (workspace_parallel_moe_feed or modulation_route_code) and not (
        workspace_parallel_dense
        and moe_enabled
        and split_graph_moe_placement in ("all", "backbone")
    ):
        raise ValueError(
            "MoE feed / route-code modulation require --workspace-parallel-dense and backbone MoE"
        )
    if modulation_route_code and not (
        workspace_parallel_moe_feed and modulation_enabled and modulation_source == "workspace"
    ):
        raise ValueError(
            "--mod-route-code requires --workspace-parallel-moe-feed, --modulation and --mod-source workspace"
        )
    if split_graph_backbone_only and memory_type != "dnc":
        raise ValueError("--split-graph-backbone-only cannot be combined with a memory module")
    if memory_type != "dnc" and dynamic_n_mode:
        raise ValueError("--dynamic-n-mode applies only to DNC memory")
    # Deliberately does NOT touch LR_DECAY_STEPS - that's a separate
    # module-level constant, fixed at import time from the *original*
    # TOTAL_STEPS, and lr_at_step()/set_lr() below read it directly by
    # name, not through this parameter. A pilot run still anneals LR on
    # the full 120000-step schedule and simply stops early partway
    # through it, exactly as the --total-steps help text promises.
    dataset = get_dataset(
        dataset_type,
        dataset_link,
        test_dataset_link=test_dataset_link,
        prepared_dataset=prepared_dataset,
        workspace_task_track=workspace_task_track,
        batch_size_hint=batch_size,
    )
    if getattr(dataset, "name", None) == "workspace-capability":
        if hasattr(dataset, "length_bucket_microbatches"):
            dataset.length_bucket_microbatches = int(workspace_length_bucket_microbatches)
        elif workspace_length_bucket_microbatches != 1:
            raise ValueError(
                "workspace length-bucket microbatches are only supported by lang_* tracks"
            )
        if workspace_length_bucket_microbatches > 1 and not str(
            getattr(dataset, "task_track", "")
        ).replace("-", "_").startswith("lang_"):
            raise ValueError("workspace length-bucket microbatches require a lang_* track")
        dataset.token_id_input = bool(workspace_token_id_input)
        dataset.v3_swap_operator = bool(workspace_adaptive_v3_enabled)
        dataset.v4_teacher = bool(workspace_adaptive_v4_enabled)
        if workspace_adaptive_v4_enabled:
            track_selector = getattr(dataset, "_tracks", None)
            selected_tracks = tuple(track_selector()) if callable(track_selector) else ()
            if selected_tracks and all(str(track).startswith("lang_") for track in selected_tracks):
                print(
                    "[adaptive-v4] enabled for a language run, but current language "
                    "generators emit no V4 operation programs; candidate steps and V4 "
                    "operator supervision will be empty."
                )
        dataset.curriculum_eval_episodes_per_group = int(
            workspace_curriculum_eval_episodes_per_group
        )
        dataset.track_homogeneous_batches = bool(workspace_track_homogeneous_batches)
        dataset.teacher_forced_answers = bool(workspace_teacher_forced_answers)
        progression_eval_only = bool(workspace_progression_eval_only)
        dataset.progression_eval_only = progression_eval_only
        dataset.generation_eval = bool(workspace_generation_eval) and not progression_eval_only
        dataset.sample_print_per_group = max(0, int(workspace_eval_samples_per_group))
        if progression_eval_only:
            dataset.sample_print_per_group = 0
            print(
                "[workspace-capability] progression-only evaluation enabled: "
                "per-track ID curriculum checks and workspace dependency checks stay on; "
                "OOD, generation and language probes are skipped"
            )
        _dev_lexicon.configure(
            lexicon_mode=workspace_lexicon_mode,
            family=workspace_lexical_family,
            unkeyed=workspace_lexical_unkeyed,
        )
        if dataset.task_track in _dev_lexicon.STAGE3_TRACKS:
            print(
                f"[stage3] lexicon_mode={workspace_lexicon_mode} family={workspace_lexical_family} "
                f"unkeyed={workspace_lexical_unkeyed} manifest_sha256={_dev_lexicon.manifest_sha256()[:16]}"
            )
        selected_tracks = dataset._tracks()
        if len(selected_tracks) > 1:
            if dataset.track_homogeneous_batches:
                print(
                    f"[workspace-capability] track-homogeneous batches: {batch_size} "
                    f"episodes from one track per optimizer step; tracks cycle every "
                    f"{len(selected_tracks)} steps; padding utilization is logged"
                )
            else:
                print(
                    f"[workspace-capability] weighted mixed-track batches: up to {batch_size} "
                    f"episodes sampled across {len(selected_tracks)} tracks; weak progression "
                    f"groups receive higher sampling weight and solved tracks keep a replay floor"
                )
        if not split_graph_enabled or split_graph_variant != "mamba1":
            raise ValueError("workspace-capability training requires split-graph Mamba-1")
        if memory_type not in {"none", "kv"}:
            raise ValueError("workspace-capability comparison supports memory_type='none' or 'kv'")
        if (
            dataset_link is not None
            or test_dataset_link is not None
            or prepared_dataset is not None
        ):
            raise ValueError(
                "workspace-capability uses generated episodes and does not accept dataset links/prepared data"
            )
        if workspace_semantic_state_diagnostics:
            if not workspace_semantic_entity_addressing:
                raise ValueError(
                    "workspace semantic state diagnostics require semantic entity addressing"
                )
            if workspace_state_diagnostic_max_events < 0:
                raise ValueError("workspace state diagnostic max events must be >= 0")
        if workspace_state_loss_weight > 0:
            if not workspace_enabled or not workspace_semantic_entity_addressing:
                raise ValueError(
                    "workspace state loss requires --workspace and semantic entity addressing"
                )
            if workspace_num_slots < 1:
                raise ValueError("workspace state loss requires at least one workspace slot")
            if workspace_task_track not in {"all", "permutation"}:
                raise ValueError("workspace state loss is supervised only on the permutation track")
        if workspace_nth_farthest_exact_readout:
            if not workspace_enabled or not workspace_semantic_entity_addressing:
                raise ValueError(
                    "Nth-farthest exact readout requires --workspace and semantic entity addressing"
                )
            if dataset_type != "workspace-capability" or workspace_task_track not in (
                "all",
                "nth_farthest",
            ):
                raise ValueError(
                    "Nth-farthest exact readout requires workspace-capability track all or nth_farthest"
                )
            if workspace_num_slots < 16:
                raise ValueError("Nth-farthest exact readout requires at least 16 workspace slots")
            if workspace_nth_farthest_vector_loss_weight <= 0:
                raise ValueError(
                    "Nth-farthest exact readout requires a positive vector state loss weight"
                )
        if workspace_retrieval_exact_readout:
            if not workspace_enabled or not workspace_semantic_entity_addressing:
                raise ValueError(
                    "retrieval exact readout requires --workspace and semantic entity addressing"
                )
            if workspace_task_track not in {"all", "retrieval_aggregation"}:
                raise ValueError(
                    "retrieval exact readout is supported only on retrieval_aggregation or all"
                )
            if workspace_num_slots < 64:
                raise ValueError("retrieval exact readout requires at least 64 workspace slots")
            if workspace_retrieval_value_loss_weight <= 0:
                raise ValueError("retrieval exact readout requires a positive value loss weight")
        if workspace_key_value_loss_weight > 0 and not (
            workspace_enabled
            and workspace_semantic_entity_addressing
            and workspace_entity_keyed_writes
            and dataset_type == "workspace-capability"
        ):
            raise ValueError(
                "workspace key-value supervision requires workspace-capability, "
                "semantic entity addressing, and entity-keyed writes"
            )
        if (
            workspace_semantic_entity_addressing
            and workspace_task_track in {"all", "retrieval_aggregation"}
            and workspace_num_slots < 64
        ):
            raise ValueError(
                "semantic entity addressing on retrieval_aggregation/all requires at least 64 "
                "workspace slots to cover every entity ID in the generated episodes"
            )
        if (
            workspace_semantic_entity_addressing
            and workspace_task_track in {"new_all", "belief_tracking"}
            and workspace_num_slots < 48
        ):
            raise ValueError(
                "semantic entity addressing on belief_tracking/new_all requires at least 48 "
                "workspace slots "
                "to cover all agent/object belief keys"
            )
        if (
            workspace_semantic_entity_addressing
            and dataset.task_track in _lang_text.LANG_TRACK_NAMES
            and workspace_num_slots < 48
        ):
            raise ValueError(
                "semantic entity addressing on lang_* tracks requires at least 48 workspace "
                "slots (24 discourse entities + 8 clause facts x 3 roles)"
            )
        if workspace_permutation_transactional:
            if not (
                workspace_enabled
                and workspace_semantic_entity_addressing
                and workspace_entity_keyed_writes
            ):
                raise ValueError(
                    "workspace_permutation_transactional requires --workspace and semantic entity-addressed writes"
                )
            if dataset_type != "workspace-capability" or workspace_task_track not in (
                "permutation",
                "all",
            ):
                raise ValueError(
                    "workspace_permutation_transactional requires workspace-capability permutation episodes"
                )
            if workspace_num_slots < 16:
                raise ValueError(
                    "workspace_permutation_transactional requires at least 16 workspace slots"
                )
    elif (
        workspace_semantic_state_diagnostics
        or workspace_state_loss_weight > 0
        or workspace_nth_farthest_exact_readout
        or workspace_retrieval_exact_readout
        or workspace_permutation_transactional
    ):
        raise ValueError(
            "workspace state diagnostics/loss, Nth-farthest and retrieval exact "
            "readouts, and transactional permutation mode require workspace-capability"
        )
    if split_graph_numeric_trace_step is not None:
        if not split_graph_enabled:
            raise ValueError("--split-graph-numeric-trace-step requires --split-graph")
        if eval_only:
            raise ValueError("--split-graph-numeric-trace-step requires a training run")
        if split_graph_numeric_trace_step < 0:
            raise ValueError("--split-graph-numeric-trace-step must be >= 0")
    if split_graph_numeric_trace_on_error and not split_graph_enabled:
        raise ValueError("--split-graph-numeric-trace-on-error requires --split-graph")
    if split_graph_numeric_trace_on_error and eval_only:
        raise ValueError("--split-graph-numeric-trace-on-error requires a training run")
    if split_graph_numeric_trace_on_error and split_graph_numeric_trace_step is not None:
        raise ValueError(
            "--split-graph-numeric-trace-on-error cannot be combined with "
            "--split-graph-numeric-trace-step"
        )
    sgr_prediction_enabled = sgr_prediction_loss_weight > 0.0
    sgr_phase4_enabled = (
        sgr_dnc_write_salience
        or sgr_workspace_write_salience
        or (workspace_reconsideration_enabled and sgr_prediction_enabled)
    )
    if not math.isfinite(sgr_prediction_loss_weight) or sgr_prediction_loss_weight < 0.0:
        raise ValueError("sgr_prediction_loss_weight must be finite and >= 0")
    if sgr_prediction_enabled:
        if not split_graph_enabled:
            raise ValueError("next-input prediction loss requires --split-graph backbone features")
        if (moe_enabled or workspace_enabled) and not sgr_phase4_enabled:
            raise ValueError(
                "prediction-signal isolation requires MoE and workspace to be disabled"
            )
        if getattr(dataset, "name", None) == "surprise-recall" and sgr_prediction_eval_episodes < 1:
            raise ValueError("sgr_prediction_eval_episodes must be positive")
    # Resolve the split-graph Mamba hyperparameters before model selection.
    # Phase 2 builds its dedicated backbone-only model in the first branch
    # below, so it does not enter the SplitGraphDNC branch where these values
    # were previously assigned. Run metadata still serializes them for both
    # model types, and Phase 2 needs the same variant-matched values.
    _sg_d_state, _sg_d_conv, _sg_expand = (
        (MAMBA3_D_STATE, MAMBA_D_CONV, MAMBA3_EXPAND)
        if split_graph_variant.startswith("mamba3")
        else (MAMBA2_D_STATE, MAMBA2_D_CONV, MAMBA2_EXPAND)
        if split_graph_variant.startswith("mamba2")
        else (MAMBA_D_STATE, MAMBA_D_CONV, MAMBA_EXPAND)
    )

    # The selected architecture is configured through the CLI and may be a
    # DNC, SplitGraphDNC, or a backbone-only module with different attributes.
    rnn: Any
    if sgr_phase2_arm is not None:
        valid_phase2_arms = {"content", "aux-only", "error", "blend", "shuffled", "oracle"}
        if sgr_phase2_arm not in valid_phase2_arms:
            raise ValueError(f"sgr_phase2_arm must be one of {sorted(valid_phase2_arms)}")
        if getattr(dataset, "name", None) != "surprise-recall":
            raise ValueError("Phase 2 arms require --dataset-type surprise-recall")
        if (
            not split_graph_enabled
            or split_graph_variant != "mamba1"
            or split_graph_num_blocks != 2
        ):
            raise ValueError("Phase 2 requires --split-graph-variant mamba1 and exactly 2 blocks")
        if moe_enabled or workspace_enabled or dnc_compile_memory or dnc_backward_trace:
            raise ValueError(
                "Phase 2 requires a backbone-only run with MoE/workspace/DNC tools off"
            )
        if dynamic_n_mode or link_matrix_mode != "dense" or isolate_link_ablation:
            raise ValueError("Phase 2 does not support memory sizing or link-matrix ablations")
        if sgr_phase2_signal not in {"surprisal", "excess-surprise"}:
            raise ValueError("sgr_phase2_signal must be surprisal or excess-surprise")
        if sgr_gate_eval_override not in {"none", "zero", "shuffle"}:
            raise ValueError("sgr_gate_eval_override must be none, zero, or shuffle")
        needs_decoder = sgr_phase2_arm in {"aux-only", "error", "blend", "shuffled"}
        if needs_decoder != sgr_prediction_enabled:
            raise ValueError(
                "Phase 2 arms aux-only/error/blend/shuffled require --sgr-pred-loss-weight > 0; "
                "content/oracle arms require it to be 0"
            )
    if split_graph_backbone_only:
        if not split_graph_enabled:
            raise ValueError("split_graph_backbone_only requires split_graph_enabled")
        if sgr_phase2_arm is not None:
            raise ValueError(
                "The Phase 2 SGR arms use their dedicated backbone-only model; "
                "omit split_graph_backbone_only"
            )
        if (
            dynamic_n_mode
            or link_matrix_mode != "dense"
            or isolate_link_ablation
            or dnc_compile_memory
            or dnc_backward_trace
            or dnc_read_variant != "cosine"
            or dnc_write_variant != "learned"
            or dnc_read_residual_scale != 1.0
            or dnc_read_residual_max_ratio != 0.5
            or dnc_write_observation_variance != 1.0
            or dnc_link_sharpness != 1.0
            or dnc_allocation_topk is not None
            or dnc_implementation != "base"
            or sgr_dnc_write_salience
        ):
            raise ValueError(
                "DNC-specific options (memory sizing, addressing, write/read variants, "
                "DNC traces/compilation, and DNC write salience) cannot be used with "
                "split_graph_backbone_only"
            )
        if split_graph_combiner_mode != "linear":
            raise ValueError(
                "split_graph_backbone_only has no sequential read combiner; "
                "use split_graph_combiner_mode='linear'"
            )
    if sgr_phase4_enabled:
        if not split_graph_enabled or split_graph_variant != "mamba1" or split_graph_num_blocks < 2:
            raise ValueError(
                "prediction-error consumers require split-graph Mamba-1 with at least two blocks"
            )
        if not sgr_prediction_enabled:
            raise ValueError("prediction-error consumers require --sgr-pred-loss-weight > 0")
        if sgr_dnc_write_salience and dnc_compile_memory:
            raise ValueError(
                "DNC compiled-forward mode does not include the Phase 4 prediction-error path"
            )
        if sgr_workspace_write_salience and not workspace_enabled:
            raise ValueError("workspace write salience requires --workspace")
        if sgr_workspace_write_salience and workspace_num_slots < 1:
            raise ValueError("workspace write salience requires at least one workspace slot")
        if (
            workspace_reconsideration_enabled
            and workspace_reconsideration_trigger_mode.startswith("prediction_error")
            and workspace_num_slots < 1
        ):
            raise ValueError(
                "prediction-error reconsideration requires at least one workspace slot"
            )
        if sgr_dnc_write_salience and workspace_enabled and workspace_train_mode == "frozen":
            raise ValueError(
                "DNC write salience cannot be learned with a frozen-workspace run; "
                "use workspace_train_mode='coadapted'"
            )
        if sgr_phase2_arm is not None:
            raise ValueError("Phase 2 backbone-only arms cannot be combined with Phase 4 consumers")
    has_dnc = not split_graph_backbone_only and sgr_phase2_arm is None and memory_type == "dnc"
    has_memory = (
        not split_graph_backbone_only
        and sgr_phase2_arm is None
        and memory_type in {"dnc", "kv", "delta"}
    )
    stochastic_write_heads_enabled = bool(
        (has_dnc and not (split_graph_enabled and dnc_write_variant == "kanerva-closed-form"))
        or (has_memory and memory_type == "kv")
    )
    periodic_ood_episodes = OOD_EVAL_EPISODES_PERIODIC
    final_ood_episodes = OOD_EVAL_EPISODES
    INPUT_DIM, TRIPLE_DIM = dataset.input_dim, dataset.output_dim
    beta_ctrl_acc_target = (
        BETA_CTRL_ACC_TARGET if BETA_CTRL_ACC_TARGET is not None else dataset.advance_threshold
    )

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True

    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f"run_{run_id}.csv")
    resume_requested = resume_from is not None
    if eval_only and not resume_requested:
        raise ValueError("eval_only requires --resume with a checkpoint")
    if eval_workspace_mode not in ("checkpoint", "reset-each-step", "bypass"):
        raise ValueError("eval_workspace_mode must be 'checkpoint', 'reset-each-step', or 'bypass'")
    workspace_adaptive_active = workspace_adaptive_enabled or workspace_adaptive_v2_enabled
    if workspace_adaptive_v3_enabled and workspace_adaptive_active:
        raise ValueError("workspace adaptive V3 is a separate architecture; disable V1/V2 flags")
    if workspace_adaptive_v3_enabled and not (
        workspace_enabled
        and workspace_num_slots >= 64
        and split_graph_enabled
        and workspace_semantic_entity_addressing
        and workspace_key_value_loss_weight > 0
    ):
        raise ValueError(
            "workspace adaptive V3 requires workspace slots, semantic entity addressing, "
            "a positive key-value readout loss weight, and split-graph; it needs at least 64 slots"
        )
    if workspace_adaptive_v3_rank < 1:
        raise ValueError("workspace adaptive V3 rank must be positive")
    if not math.isfinite(workspace_adaptive_v3_attention_temperature) or not (
        1.0 <= workspace_adaptive_v3_attention_temperature <= 32.0
    ):
        raise ValueError("adaptive V3 attention temperature must be finite and in [1, 32]")
    for name, value in (
        ("teacher weight", workspace_adaptive_v3_teacher_weight),
        ("teacher minimum weight", workspace_adaptive_v3_teacher_min_weight),
        ("teacher accuracy threshold", workspace_adaptive_v3_teacher_accuracy_threshold),
        ("feature-off probability", workspace_adaptive_v3_feature_off_probability),
        ("usage-floor weight", workspace_adaptive_v3_usage_floor_weight),
        ("readback-consistency weight", workspace_adaptive_v3_readback_consistency_weight),
        ("learning-rate scale", workspace_adaptive_v3_learning_rate_scale),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"adaptive V3 {name} must be finite and non-negative")
    if workspace_adaptive_v3_feature_off_probability > 1:
        raise ValueError("adaptive V3 feature-off probability must be <= 1")
    if workspace_adaptive_v3_teacher_anneal_steps < 0:
        raise ValueError("adaptive V3 teacher anneal steps must be non-negative")
    if workspace_adaptive_v3_teacher_min_weight > workspace_adaptive_v3_teacher_weight:
        raise ValueError("adaptive V3 teacher minimum weight cannot exceed its initial weight")
    if workspace_adaptive_v3_teacher_accuracy_threshold > 1:
        raise ValueError("adaptive V3 teacher accuracy threshold must be <= 1")
    if workspace_adaptive_v3_eval_episodes_per_track < 1:
        raise ValueError("adaptive V3 eval episodes per track must be positive")
    if workspace_adaptive_enabled and workspace_adaptive_v2_enabled:
        raise ValueError("choose either --workspace-autoadaptive or --workspace-autoadaptive-v2")
    if workspace_adaptive_active and not (workspace_enabled and workspace_num_slots > 0):
        raise ValueError("adaptive workspace skills require --workspace and at least one slot")
    if (
        workspace_adaptive_v3_enabled
        and workspace_train_mode == "frozen"
        and workspace_train_scope == "gate"
    ):
        raise ValueError("adaptive workspace V3 cannot train with frozen gate-only scope")
    if (
        workspace_adaptive_active
        and workspace_train_mode == "frozen"
        and workspace_train_scope == "gate"
    ):
        raise ValueError("adaptive workspace skills cannot train with frozen gate-only scope")
    if workspace_adaptive_v2_num_skills < 2:
        raise ValueError("workspace adaptive v2 requires at least two skills")
    if not math.isfinite(workspace_adaptive_v2_mi_weight) or workspace_adaptive_v2_mi_weight < 0:
        raise ValueError("workspace adaptive v2 MI weight must be finite and non-negative")
    if eval_workspace_adaptive_bypass and not (
        eval_only and (workspace_adaptive_active or workspace_adaptive_v3_enabled)
    ):
        raise ValueError(
            "adaptive workspace bypass is evaluation-only and requires an adaptive-workspace checkpoint"
        )
    if not math.isfinite(workspace_reconsideration_surprise_threshold) or not (
        0.0 <= workspace_reconsideration_surprise_threshold <= 1.0
    ):
        raise ValueError(
            "workspace_reconsideration_surprise_threshold must be finite and in [0, 1]"
        )
    if workspace_reconsideration_trigger_mode not in (
        "innovation",
        "random_rate_matched",
        "prediction_error",
        "prediction_error_random_rate_matched",
    ):
        raise ValueError("unknown workspace reconsideration trigger mode")
    if eval_only and eval_workspace_mode != "checkpoint" and not workspace_enabled:
        raise ValueError("workspace evaluation modes require --workspace")
    resume_checkpoint = (
        load_checkpoint_for_resume(resume_from, device) if resume_requested else None
    )
    checkpoint_config = (
        (resume_checkpoint.get("model_config") or {}) if resume_checkpoint is not None else {}
    )
    checkpoint_state = (
        (resume_checkpoint.get("rnn_state_dict") or {}) if resume_checkpoint is not None else {}
    )
    requested_adaptive_variant = (
        "v3"
        if workspace_adaptive_v3_enabled
        else "v2"
        if workspace_adaptive_v2_enabled
        else "v1"
        if workspace_adaptive_enabled
        else None
    )
    checkpoint_adaptive_variant = (
        "v3"
        if bool(checkpoint_config.get("workspace_adaptive_v3_enabled", False))
        else "v2"
        if bool(checkpoint_config.get("workspace_adaptive_v2_enabled", False))
        else "v1"
        if bool(checkpoint_config.get("workspace_adaptive_enabled", False))
        or any(key.startswith("workspace_adaptive.") for key in checkpoint_state)
        else None
    )
    if (
        eval_only
        and (workspace_adaptive_active or workspace_adaptive_v3_enabled)
        and checkpoint_adaptive_variant != requested_adaptive_variant
    ):
        raise ValueError(
            "adaptive workspace evaluation variant does not match the checkpoint: "
            f"checkpoint={checkpoint_adaptive_variant!r}, "
            f"requested={requested_adaptive_variant!r}"
        )
    if (
        resume_requested
        and getattr(dataset, "name", None) == "workspace-capability"
        and checkpoint_config.get("workspace_task_track") not in (None, dataset.task_track)
    ):
        raise ValueError(
            "cannot resume a workspace-capability checkpoint with a different task track: "
            f"checkpoint={checkpoint_config.get('workspace_task_track')!r}, "
            f"requested={dataset.task_track!r}"
        )
    if (
        resume_requested
        and getattr(dataset, "name", None) == "workspace-capability"
        and bool(checkpoint_config.get("workspace_track_homogeneous_batches", False))
        != bool(workspace_track_homogeneous_batches)
    ):
        raise ValueError(
            "cannot resume a workspace-capability run with a different "
            "track-homogeneous batch schedule"
        )
    revised_gnw_tracks = {
        "all",
        "gnw_all",
        "new_all",
        "ignition",
        "attentional_blink",
        "masked_priming",
    }
    if (
        resume_requested
        and getattr(dataset, "name", None) == "workspace-capability"
        and dataset.task_track in revised_gnw_tracks
        and int(checkpoint_config.get("workspace_gnw_task_design_version", 1))
        != int(getattr(dataset, "gnw_task_design_version", 2))
    ):
        raise ValueError(
            "cannot resume a checkpoint across GNW task-design versions; the "
            "ignition, attentional-blink, and masked-priming input/label semantics "
            "changed, so start a fresh run or use the matching source revision"
        )
    checkpoint_has_workspace = any(
        key.startswith("workspace.")
        or key.startswith("workspace_adaptive.")
        or ".workspace." in key
        for key in checkpoint_state
    )
    checkpoint_workspace_enabled = bool(
        checkpoint_config.get("workspace_enabled", False) or checkpoint_has_workspace
    )
    phase4_gate_control_warm_start = bool(
        resume_requested
        and workspace_enabled
        and workspace_train_scope == "gate"
        and checkpoint_workspace_enabled
        and (
            checkpoint_config.get("workspace_train_scope") != "gate"
            or checkpoint_config.get("workspace_train_mode") != workspace_train_mode
            or checkpoint_config.get("workspace_gate_variant", "continuous")
            != workspace_gate_variant
            or (
                workspace_gate_variant == "bistable"
                and checkpoint_config.get("workspace_bistable_gradient_mode", "unrolled")
                != workspace_bistable_gradient_mode
            )
        )
        and not eval_only
    )
    workspace_mode_warm_start = bool(
        resume_requested
        and workspace_enabled
        and checkpoint_workspace_enabled
        and checkpoint_config.get("workspace_train_mode") != workspace_train_mode
        and not eval_only
    )
    workspace_bptt_warm_start = bool(
        resume_requested
        and workspace_enabled
        and checkpoint_workspace_enabled
        and int(checkpoint_config.get("workspace_bptt_horizon", 0)) != workspace_bptt_horizon
        and not eval_only
    )
    workspace_reconsideration_warm_start = bool(
        resume_requested
        and workspace_enabled
        and checkpoint_workspace_enabled
        and (
            bool(checkpoint_config.get("workspace_reconsideration_enabled", False))
            != workspace_reconsideration_enabled
            or float(checkpoint_config.get("workspace_reconsideration_surprise_threshold", 0.5))
            != workspace_reconsideration_surprise_threshold
            or checkpoint_config.get("workspace_reconsideration_trigger_mode", "innovation")
            != workspace_reconsideration_trigger_mode
        )
        and not eval_only
    )
    adaptive_workspace_warm_start = bool(
        resume_requested
        and workspace_enabled
        and workspace_adaptive_active
        and checkpoint_workspace_enabled
        and checkpoint_adaptive_variant != requested_adaptive_variant
        and not eval_only
    )
    gate_variant_warm_start = bool(
        resume_requested
        and workspace_enabled
        and workspace_gate_variant == "bistable"
        and checkpoint_workspace_enabled
        and checkpoint_config.get("workspace_gate_variant", "continuous") == "continuous"
        and not eval_only
    )
    modulation_warm_start = bool(
        resume_requested
        and not eval_only
        and (
            (
                modulation_enabled
                and not any(k.startswith("modulation_head.") for k in checkpoint_state)
            )
            or (
                workspace_parallel_moe_feed
                and not any(k.startswith("parallel_workspace.Wm.") for k in checkpoint_state)
            )
        )
    )
    workspace_condition_warm_start = bool(
        modulation_warm_start
        or phase4_gate_control_warm_start
        or workspace_mode_warm_start
        or workspace_bptt_warm_start
        or workspace_reconsideration_warm_start
        or adaptive_workspace_warm_start
        or gate_variant_warm_start
    )
    frozen_workspace_warm_start = bool(
        resume_requested
        and workspace_enabled
        and workspace_train_mode == "frozen"
        and not checkpoint_workspace_enabled
    )
    if eval_only and frozen_workspace_warm_start:
        raise ValueError(
            "eval_only requires a checkpoint that already contains trained workspace weights; "
            "a workspace-disabled baseline would initialize a fresh workspace."
        )
    # A baseline-to-frozen-workspace warm start starts a new experiment: its
    # logs must be fresh, and it gets a fresh workspace-only optimizer.
    # Evaluation-only runs get independent, fresh logs keyed by their run ID;
    # they load checkpoint weights/state but must not append rows to the
    # original training logs.
    resuming = (
        resume_requested
        and not frozen_workspace_warm_start
        and not workspace_condition_warm_start
        and not eval_only
    )
    log_file = open(log_path, "a" if resuming else "w", newline="")
    log_writer = csv.writer(log_file)
    if not resuming:
        log_writer.writerow(
            [
                "step",
                "lesson",
                "beta_effective",
                "task_loss",
                "kl_loss",
                "kl_contrib",
                "total_loss",
                "digit_diversity",
                "kl_mean",
                "kl_max",
                "kl_min",
                "kl_std",
                "clamp_frac",
                "lr",
                "grad_norm",
                "amp_scale",
                "elapsed_sec",
                "snapshot_step",
                "gpu_mem_peak_mb",
                "param_count",
                "moe_aux_loss",
                "moe_cv_importance",
                "moe_cv_load",
                "moe_max_load_frac",
                "moe_capacity_drop_frac",
                "last_batch_reconsideration_eligible_frac",
                "last_batch_reconsideration_surprise_mean",
                "last_batch_reconsideration_trigger_frac",
                "last_batch_reconsideration_changed_frac",
                "last_batch_reconsideration_state_delta_rms",
                "sgr_prediction_loss",
                "sgr_error_signal_mean",
                "sgr_error_signal_abs_mean",
                "sgr_error_signal_positive_frac",
                "sgr_gate_signal_mean",
                "sgr_dnc_write_salience_coefficient",
                "sgr_workspace_write_scale_rms",
            ]
        )

    ood_log_path = os.path.join(LOG_DIR, f"run_{run_id}_ood.csv")
    ood_log_file = open(ood_log_path, "a" if resuming else "w", newline="")
    ood_log_writer = csv.writer(ood_log_file)
    if not resuming:
        ood_log_writer.writerow(
            [
                "step",
                "lesson",
                "id_triple_acc",
                "id_perfect_frac",
                "ood_triple_acc",
                "ood_perfect_frac",
                "ood_offset_triple",
                "ood_offset_perfect",
            ]
        )

    relational_probe_cases = (
        build_relational_probe(cell_size=MODEL_CELL_SIZE) if dataset_type == "graph" else None
    )
    relational_probe_file = None
    relational_probe_writer = None
    if relational_probe_cases is not None:
        relational_probe_file = open(
            os.path.join(LOG_DIR, f"run_{run_id}_relational_probe.csv"),
            "a" if resuming else "w",
            newline="",
        )
        relational_probe_writer = csv.writer(relational_probe_file)
        if not resuming:
            relational_probe_writer.writerow(
                [
                    "step",
                    "lesson",
                    "cosine_top1_accuracy",
                    "selected_read_top1_accuracy",
                    "selected_read_held_out_accuracy",
                    "cases",
                ]
            )

    track_a_file = None
    track_a_writer = None
    track_b_file = None
    track_b_writer = None
    if has_dnc and split_graph_enabled and dataset_type == "graph":
        track_a_file = open(
            os.path.join(LOG_DIR, f"run_{run_id}_track_a.csv"),
            "a" if resuming else "w",
            newline="",
        )
        track_a_writer = csv.writer(track_a_file)
        if not resuming:
            track_a_writer.writerow(
                [
                    "step",
                    "lesson",
                    "read_variant",
                    "id_triple_acc",
                    "ood_triple_acc",
                    "ood_offset_triple",
                    "stress_cosine_top1_acc",
                    "stress_selected_read_top1_acc",
                    "stress_held_out_acc",
                    "ordinary_read_score_cosine_rho_mean",
                    "ordinary_read_diagnostic_count",
                    "read_content_entropy_mean",
                    "read_content_max_weight_mean",
                    "relational_read_residual_rms_mean",
                    "relational_read_residual_to_cosine_rms_mean",
                ]
            )
        track_b_file = open(
            os.path.join(LOG_DIR, f"run_{run_id}_track_b.csv"),
            "a" if resuming else "w",
            newline="",
        )
        track_b_writer = csv.writer(track_b_file)
        if not resuming:
            track_b_writer.writerow(
                [
                    "event",
                    "step",
                    "lesson",
                    "write_variant",
                    "id_triple_acc",
                    "ood_triple_acc",
                    "ood_offset_triple",
                    "q99_gate",
                    "q99_tested_episodes",
                    "q99_tested_fact_episodes",
                    "q99_tested_query_episodes",
                    "q99_ordered_query_accuracy",
                    "q99_fact_permuted_accuracy",
                    "q99_fact_accuracy_delta",
                    "q99_fact_prediction_retention",
                    "q99_swapped_query_accuracy",
                    "q99_query_order_accuracy_drop",
                    "q99_query_prediction_flip_rate",
                    "q99_query_memory_incremental_order_effect",
                    "id_posterior_mean_variance",
                    "id_posterior_variance_min",
                    "id_posterior_variance_max",
                    "id_posterior_variance_reduction",
                    "id_posterior_mean_update_abs",
                    "id_active_write_cell_fraction",
                    "id_write_weight_mass",
                    "id_diagnostic_steps",
                    "ood_posterior_mean_variance",
                    "ood_posterior_variance_min",
                    "ood_posterior_variance_max",
                    "ood_posterior_variance_reduction",
                    "ood_posterior_mean_update_abs",
                    "ood_active_write_cell_fraction",
                    "ood_write_weight_mass",
                    "ood_diagnostic_steps",
                    "train_task_loss",
                    "train_kl_loss",
                    "train_total_loss",
                    "train_grad_norm",
                    "amp_scale",
                    "learning_rate",
                ]
            )

    ogs_log_path = os.path.join(LOG_DIR, f"run_{run_id}_ogs.csv")
    ogs_log_file = open(ogs_log_path, "a" if resuming else "w", newline="")
    ogs_log_writer = csv.writer(ogs_log_file)
    if not resuming:
        ogs_log_writer.writerow(
            [
                "step",
                "lesson",
                "id_acc",
                "ood_acc",
                "offset_normalized",
                "ood_perfect_frac",
                "ood_memory_on_acc",
                "ood_memory_off_acc",
                "memory_attributable_ood",
                "weight_offset",
                "weight_memory",
                "weight_perfect",
                "ogs",
            ]
        )

    # Functional-usage check (LB-9/Concept 6): same-cadence, same-distribution
    # companion to the ID/OOD log above, but with the model's own memory
    # path switched off (see evaluate_traversal's ablate_memory kwarg). A
    # standing per-run check, not a one-off sanity pass, per the roadmap's
    # explicit requirement -- catches rsDNC's silent bypass-path collapse
    # (still trains, still runs, loss curves look fine) that a KL- or
    # loss-only view can't see.
    mem_check_file: TextIO | None = None
    mem_check_writer: Any | None = None
    if has_memory:
        mem_check_path = os.path.join(LOG_DIR, f"run_{run_id}_memory_dependency.csv")
        mem_check_header = [
            "step",
            "lesson",
            "memory_type",
            "id_triple_acc",
            "id_perfect_frac",
            "ablated_triple_acc",
            "ablated_perfect_frac",
            "memory_dependency_triple",
            "memory_dependency_perfect",
            "shuffled_triple_acc",
            "shuffled_perfect_frac",
            "shuffle_dependency_triple",
            "shuffle_dependency_perfect",
        ]
        if resuming and os.path.exists(mem_check_path):
            with open(mem_check_path, newline="") as existing_file:
                existing_header = next(csv.reader(existing_file), [])
            if existing_header != mem_check_header:
                mem_check_path = os.path.join(LOG_DIR, f"run_{run_id}_memory_dependency_v2.csv")
        mem_check_file = open(mem_check_path, "a" if resuming else "w", newline="")
        mem_check_writer = csv.writer(mem_check_file)
        if (
            not resuming
            or not os.path.exists(mem_check_path)
            or os.path.getsize(mem_check_path) == 0
        ):
            mem_check_writer.writerow(mem_check_header)

    workspace_check_file: TextIO | None = None
    retention_log_file: TextIO | None = None
    retention_log_writer: Any | None = None
    retention_best_by_lesson: dict[str, float] = {}
    if eval_earlier_lessons:
        retention_log_path = os.path.join(LOG_DIR, f"run_{run_id}_retention.csv")
        retention_log_file = open(retention_log_path, "a" if resuming else "w", newline="")
        retention_log_writer = csv.writer(retention_log_file)
        if not resuming or os.path.getsize(retention_log_path) == 0:
            retention_log_writer.writerow(
                [
                    "step",
                    "lesson",
                    "track",
                    "exact_match_pct",
                    "peak_exact_match_pct",
                    "forgetting_pp",
                ]
            )

    workspace_check_writer: Any | None = None
    if (workspace_enabled or workspace_parallel_dense) and callable(
        getattr(dataset, "evaluate_workspace_ablated", None)
    ):
        workspace_check_path = os.path.join(LOG_DIR, f"run_{run_id}_workspace_dependency.csv")
        workspace_check_header = [
            "step",
            "lesson",
            "track",
            "condition",
            "answer_accuracy_pct",
            "episode_exact_match_pct",
            "accuracy_drop_vs_full_pp",
            "exact_match_drop_vs_full_pp",
        ]
        if resuming and os.path.exists(workspace_check_path):
            with open(workspace_check_path, newline="") as existing_file:
                existing_header = next(csv.reader(existing_file), [])
            if existing_header != workspace_check_header:
                workspace_check_path = os.path.join(
                    LOG_DIR, f"run_{run_id}_workspace_dependency_v2.csv"
                )
        workspace_check_file = open(workspace_check_path, "a" if resuming else "w", newline="")
        workspace_check_writer = csv.writer(workspace_check_file)
        if not resuming or os.path.getsize(workspace_check_path) == 0:
            workspace_check_writer.writerow(workspace_check_header)

    workspace_task_file: TextIO | None = None
    workspace_task_writer: Any | None = None
    adaptive_route_file: TextIO | None = None
    adaptive_route_writer: Any | None = None
    if getattr(dataset, "name", None) == "workspace-capability":
        workspace_task_path = os.path.join(LOG_DIR, f"run_{run_id}_workspace_task_metrics.csv")
        workspace_task_file = open(workspace_task_path, "a" if resuming else "w", newline="")
        workspace_task_writer = csv.writer(workspace_task_file)
        if not resuming or os.path.getsize(workspace_task_path) == 0:
            workspace_task_writer.writerow(
                [
                    "step",
                    "lesson",
                    "eval_type",
                    "track",
                    "answer_accuracy_pct",
                    "episode_exact_match_pct",
                    "episodes",
                    "answers",
                    "mean_context_tokens",
                    "mean_relevant_updates",
                    "mean_distractors",
                    "correction_episode_fraction",
                    "novelty_episode_fraction",
                    "mean_sources",
                    "candidate_baseline_pct",
                    "priority_tie_episode_fraction",
                ]
            )
        if workspace_adaptive_active:
            adaptive_route_path = os.path.join(
                LOG_DIR, f"run_{run_id}_workspace_adaptive_routes.csv"
            )
            adaptive_route_file = open(adaptive_route_path, "a" if resuming else "w", newline="")
            adaptive_route_writer = csv.writer(adaptive_route_file)
            if not resuming or os.path.getsize(adaptive_route_path) == 0:
                adaptive_route_writer.writerow(
                    [
                        "step",
                        "lesson",
                        "eval_type",
                        "track",
                        "skill_id",
                        "token_count",
                        "route_fraction",
                    ]
                )

    memory_usage_file: TextIO | None = None
    memory_usage_writer: Any | None = None
    if has_memory:
        memory_usage_path = os.path.join(LOG_DIR, f"run_{run_id}_memory_usage.csv")
        memory_usage_file = open(memory_usage_path, "a" if resuming else "w", newline="")
        memory_usage_writer = csv.writer(memory_usage_file)
        if not resuming or os.path.getsize(memory_usage_path) == 0:
            memory_usage_writer.writerow(
                ["step", "lesson", "eval_split", "memory_type", "metric", "value"]
            )

    memory_path_file: TextIO | None = None
    memory_path_writer: Any | None = None
    memory_path_probe_steps: set[int] = set()
    paired_graph_memory_diagnostics = (
        split_graph_enabled
        and memory_type in {"kv", "delta"}
        and callable(getattr(dataset, "sample_id_eval_episodes", None))
    )
    if paired_graph_memory_diagnostics:
        memory_path_path = os.path.join(LOG_DIR, f"run_{run_id}_memory_path_ablation.csv")
        memory_path_header = [
            "step",
            "lesson",
            "eval_split",
            "condition",
            "configured_lag",
            "configured_inter_layer",
            "configured_inter_layer_every_block",
            "triple_acc",
            "perfect_frac",
            "episodes",
            "evaluation_seed",
        ]
        if resuming and os.path.exists(memory_path_path):
            with open(memory_path_path, newline="") as existing_file:
                existing_header = next(csv.reader(existing_file), [])
            if existing_header != memory_path_header:
                memory_path_path = os.path.join(
                    LOG_DIR, f"run_{run_id}_memory_path_ablation_v2.csv"
                )
        memory_path_file = open(memory_path_path, "a" if resuming else "w", newline="")
        memory_path_writer = csv.writer(memory_path_file)
        if not resuming or os.path.getsize(memory_path_path) == 0:
            memory_path_writer.writerow(memory_path_header)

    def write_memory_usage(step_value, lesson_value, eval_split, diagnostics):
        if memory_usage_writer is None or memory_usage_file is None:
            return
        for metric, value in sorted(diagnostics.items()):
            memory_usage_writer.writerow(
                [step_value, lesson_value, eval_split, memory_type, metric, value]
            )
        memory_usage_file.flush()

    def write_workspace_task_metrics(step_value, lesson_value, eval_type, diagnostics):
        if workspace_task_writer is None or workspace_task_file is None or not diagnostics:
            return
        evaluated_lessons = diagnostics.get("evaluation_track_lessons", {})

        def track_lesson(track):
            return int(evaluated_lessons.get(track, lesson_value))

        overall_track = (
            "permutation/all_conditions"
            if diagnostics.get("permutation_generalization")
            else "all/max_track_lesson"
            if evaluated_lessons
            else "all"
        )
        workspace_task_writer.writerow(
            [
                step_value,
                lesson_value,
                eval_type,
                overall_track,
                diagnostics.get("accuracy"),
                diagnostics.get("episode_exact_match"),
                diagnostics.get("n_episodes"),
                sum(item.get("answers", 0) for item in diagnostics.get("tracks", {}).values()),
                diagnostics.get("mean_context_tokens"),
                diagnostics.get("mean_relevant_updates"),
                diagnostics.get("mean_distractors"),
                diagnostics.get("correction_episode_fraction"),
                diagnostics.get("novelty_episode_fraction"),
                diagnostics.get("mean_sources"),
                diagnostics.get("mean_candidate_baseline_pct"),
                diagnostics.get("priority_tie_episode_fraction"),
            ]
        )
        for track, values in sorted(diagnostics.get("tracks", {}).items()):
            workspace_task_writer.writerow(
                [
                    step_value,
                    track_lesson(track),
                    eval_type,
                    track,
                    values.get("accuracy"),
                    values.get("exact_match"),
                    values.get("episodes"),
                    values.get("answers"),
                    values.get("mean_context_tokens"),
                    values.get("mean_relevant_updates"),
                    values.get("mean_distractors"),
                    values.get("correction_episode_fraction"),
                    values.get("novelty_episode_fraction"),
                    values.get("mean_sources"),
                    values.get("mean_candidate_baseline_pct"),
                    values.get("priority_tie_episode_fraction"),
                ]
            )
        for track, route_metrics in sorted(
            diagnostics.get("adaptive_workspace_routes_by_track", {}).items()
        ):
            fractions = route_metrics.get("route_token_fractions", ())
            route_summary = ",".join(
                f"s{skill_id}={float(fraction):.2f}" for skill_id, fraction in enumerate(fractions)
            )
            print(
                f"[{run_id}] Step {step_value} adaptive routes/{track}: "
                f"{route_summary} | tokens={int(route_metrics.get('token_count', 0))}"
            )
        adaptive_dependency = diagnostics.get("gnw_balanced_adaptive_dependency")
        if adaptive_dependency is not None:
            workspace_task_writer.writerow(
                [
                    step_value,
                    lesson_value,
                    f"{eval_type}/adaptive-pathway-bypassed",
                    "all/adaptive_pathway_bypassed",
                    adaptive_dependency.get("adaptive_pathway_bypassed_accuracy_pct"),
                    adaptive_dependency.get("adaptive_pathway_bypassed_episode_exact_match_pct"),
                    adaptive_dependency.get("episodes"),
                    None,
                    *([None] * 8),
                ]
            )
            for track, values in sorted(adaptive_dependency.get("by_track", {}).items()):
                workspace_task_writer.writerow(
                    [
                        step_value,
                        track_lesson(track),
                        f"{eval_type}/adaptive-pathway-bypassed",
                        f"{track}/adaptive_pathway_bypassed",
                        values.get("adaptive_pathway_bypassed_accuracy_pct"),
                        values.get("adaptive_pathway_bypassed_exact_match_pct"),
                        values.get("episodes"),
                        None,
                        *([None] * 8),
                    ]
                )
        if adaptive_route_writer is not None and adaptive_route_file is not None:
            for track, route_metrics in sorted(
                diagnostics.get("adaptive_workspace_routes_by_track", {}).items()
            ):
                for skill_id, route_fraction in enumerate(
                    route_metrics.get("route_token_fractions", ())
                ):
                    adaptive_route_writer.writerow(
                        [
                            step_value,
                            track_lesson(track),
                            eval_type,
                            track,
                            skill_id,
                            route_metrics.get("token_count"),
                            route_fraction,
                        ]
                    )
            adaptive_route_file.flush()
        for track, groups in sorted(diagnostics.get("progression_groups", {}).items()):
            for group, values in sorted(groups.items()):
                workspace_task_writer.writerow(
                    [
                        step_value,
                        track_lesson(track),
                        eval_type,
                        f"{track}/difficulty/{group}",
                        values.get("accuracy"),
                        values.get("exact_match"),
                        values.get("episodes"),
                        values.get("answers"),
                        *([None] * 8),
                    ]
                )
        for track, query_types in sorted(diagnostics.get("query_types", {}).items()):
            for query_type, values in sorted(query_types.items()):
                workspace_task_writer.writerow(
                    [
                        step_value,
                        track_lesson(track),
                        eval_type,
                        f"{track}/query/{query_type}",
                        values.get("accuracy"),
                        values.get("exact_match"),
                        values.get("episodes"),
                        values.get("answers"),
                        *([None] * 8),
                    ]
                )
        for track, conditions in sorted(diagnostics.get("gnw_process_signatures", {}).items()):
            for condition, metrics in sorted(conditions.items()):
                for metric, value in sorted(metrics.items()):
                    if metric.endswith("episodes") or metric.endswith("reports"):
                        continue
                    workspace_task_writer.writerow(
                        [
                            step_value,
                            lesson_value,
                            eval_type,
                            f"GNW-process/{track}/{condition}/{metric}",
                            value,
                            None,
                            metrics.get("episodes"),
                            None,
                            *([None] * 8),
                        ]
                    )
        for strength, metrics in sorted(
            diagnostics.get("gnw_ignition_access_curve", {}).items(),
            key=lambda item: int(item[0]),
        ):
            for metric in (
                "hit_rate",
                "false_alarm_rate",
                "balanced_accuracy",
                "response_accuracy",
            ):
                workspace_task_writer.writerow(
                    [
                        step_value,
                        lesson_value,
                        eval_type,
                        f"GNW-ignition/strength_{strength}/{metric}",
                        metrics.get(metric),
                        None,
                        metrics.get("episodes"),
                        None,
                        *([None] * 8),
                    ]
                )
        ignition_fit = diagnostics.get("gnw_ignition_psychometric_fit", {})
        for metric in (
            "threshold_probability",
            "threshold_criterion",
            "threshold_criterion_in_observed_range",
            "slope",
            "n",
            "strength_levels",
        ):
            value = ignition_fit.get(metric)
            if isinstance(value, int | float):
                workspace_task_writer.writerow(
                    [
                        step_value,
                        lesson_value,
                        eval_type,
                        f"GNW-ignition/psychometric/{metric}",
                        value,
                        None,
                        ignition_fit.get("n"),
                        None,
                        *([None] * 8),
                    ]
                )
        for bound, value in zip(
            ("low", "high"), ignition_fit.get("threshold_criterion_wald95", ())
        ):
            workspace_task_writer.writerow(
                [
                    step_value,
                    lesson_value,
                    eval_type,
                    f"GNW-ignition/psychometric/threshold_criterion_ci_{bound}",
                    value,
                    None,
                    ignition_fit.get("n"),
                    None,
                    *([None] * 8),
                ]
            )
        priming_metrics = diagnostics.get("gnw_masked_priming_conditions", {})
        for metric in (
            "masked_minus_visible_prime_intrusion_on_conflict",
            "visible_conflict_episodes",
            "masked_conflict_episodes",
        ):
            value = priming_metrics.get(metric)
            if isinstance(value, int | float):
                workspace_task_writer.writerow(
                    [
                        step_value,
                        lesson_value,
                        eval_type,
                        f"GNW-masked-priming/{metric}",
                        value,
                        None,
                        min(
                            priming_metrics.get("visible_conflict_episodes", 0),
                            priming_metrics.get("masked_conflict_episodes", 0),
                        ),
                        None,
                        *([None] * 8),
                    ]
                )
        balanced_dependency = diagnostics.get("gnw_balanced_workspace_dependency", {})
        for metric, value in sorted(balanced_dependency.items()):
            if isinstance(value, int | float):
                workspace_task_writer.writerow(
                    [
                        step_value,
                        lesson_value,
                        eval_type,
                        f"GNW-balanced/workspace/{metric}",
                        value,
                        None,
                        balanced_dependency.get("episodes"),
                        None,
                        *([None] * 8),
                    ]
                )
        for track, metrics in sorted(
            diagnostics.get("gnw_balanced_workspace_dependency_by_track", {}).items()
        ):
            for metric, value in sorted(metrics.items()):
                if isinstance(value, int | float):
                    workspace_task_writer.writerow(
                        [
                            step_value,
                            lesson_value,
                            eval_type,
                            f"GNW-balanced/workspace/{track}/{metric}",
                            value,
                            None,
                            metrics.get("episodes"),
                            None,
                            *([None] * 8),
                        ]
                    )
        for feature, metrics in sorted(
            diagnostics.get("gnw_balanced_feature_ablations", {}).items()
        ):
            for metric, value in sorted(metrics.items()):
                workspace_task_writer.writerow(
                    [
                        step_value,
                        lesson_value,
                        eval_type,
                        f"GNW-balanced/feature-off/{feature}/{metric}",
                        value,
                        None,
                        metrics.get("episodes"),
                        None,
                        *([None] * 8),
                    ]
                )
        for metric, value in sorted(
            diagnostics.get("gnw_natural_report_confidence_calibration", {}).items()
        ):
            if isinstance(value, int | float):
                workspace_task_writer.writerow(
                    [
                        step_value,
                        lesson_value,
                        eval_type,
                        f"GNW-balanced/natural-report-calibration/{metric}",
                        value,
                        None,
                        diagnostics["gnw_natural_report_confidence_calibration"].get("episodes"),
                        None,
                        *([None] * 8),
                    ]
                )
        for metric, value in sorted(diagnostics.get("gnw_process_context", {}).items()):
            values = value.items() if isinstance(value, dict) else ((None, value),)
            for condition, metric_value in values:
                suffix = f"/{condition}" if condition is not None else ""
                workspace_task_writer.writerow(
                    [
                        step_value,
                        lesson_value,
                        eval_type,
                        f"GNW-process/context/{metric}{suffix}",
                        metric_value,
                        None,
                        diagnostics.get("n_episodes"),
                        None,
                        *([None] * 8),
                    ]
                )
        operation_diagnostics = diagnostics.get("workspace_operation_diagnostics", {})
        for operation, values in sorted(operation_diagnostics.get("by_operation", {}).items()):
            for metric, accuracy_key, correct_key, count_key in (
                (
                    "source_read",
                    "source_read_accuracy",
                    "source_reads_correct",
                    "source_reads_total",
                ),
                (
                    "destination_commit",
                    "destination_commit_rate",
                    "destination_commits",
                    "destination_attempts",
                ),
                (
                    "committed_value",
                    "committed_value_accuracy",
                    "committed_values_correct",
                    "committed_values_total",
                ),
            ):
                workspace_task_writer.writerow(
                    [
                        step_value,
                        lesson_value,
                        eval_type,
                        f"workspace_operation/{operation}/{metric}",
                        values.get(accuracy_key),
                        values.get(accuracy_key),
                        values.get(count_key),
                        values.get(correct_key),
                        *([None] * 8),
                    ]
                )
        for track, values in sorted(operation_diagnostics.get("final_query_by_track", {}).items()):
            workspace_task_writer.writerow(
                [
                    step_value,
                    lesson_value,
                    eval_type,
                    f"workspace_operation/final_query/{track}",
                    values.get("answer_accuracy"),
                    values.get("episode_exact_match"),
                    values.get("episodes"),
                    values.get("answers"),
                    *([None] * 8),
                ]
            )
        for operation, values in sorted(
            diagnostics.get("workspace_value_programs", {}).get("by_operation", {}).items()
        ):
            for metric, accuracy_key, correct_key, count_key in (
                (
                    "operand_value",
                    "operand_value_accuracy",
                    "operand_values_correct",
                    "operand_values_total",
                ),
                (
                    "program_output",
                    "output_accuracy",
                    "outputs_correct",
                    "outputs_total",
                ),
            ):
                workspace_task_writer.writerow(
                    [
                        step_value,
                        lesson_value,
                        eval_type,
                        f"workspace_value_program/{operation}/{metric}",
                        values.get(accuracy_key),
                        values.get(accuracy_key),
                        values.get(count_key),
                        values.get(correct_key),
                        *([None] * 8),
                    ]
                )
        for query_type, values in sorted(
            diagnostics.get("attentional_blink_by_lag_mask", {}).items()
        ):
            for target, accuracy_key in (("T1", "t1_accuracy"), ("T2", "t2_accuracy")):
                workspace_task_writer.writerow(
                    [
                        step_value,
                        lesson_value,
                        eval_type,
                        f"attentional_blink/{query_type}/{target}",
                        values.get(accuracy_key),
                        values.get("episode_exact_match") if target == "T2" else None,
                        values.get("episodes"),
                        values.get("episodes"),
                        *([None] * 8),
                    ]
                )
        for query_type, values in sorted(
            diagnostics.get("permutation_query_directions", {}).items()
        ):
            workspace_task_writer.writerow(
                [
                    step_value,
                    lesson_value,
                    eval_type,
                    f"permutation_query/{query_type}",
                    100.0 * values.get("exact_accuracy", 0.0),
                    100.0 * values.get("exact_accuracy", 0.0),
                    values.get("episodes", 0),
                    values.get("episodes", 0),
                    *([None] * 8),
                ]
            )
        for depth, values in sorted(
            diagnostics.get("permutation_state_accuracy_by_swap_depth", {}).items(),
            key=lambda item: int(item[0]),
        ):
            workspace_task_writer.writerow(
                [
                    step_value,
                    lesson_value,
                    eval_type,
                    f"permutation_state/swap_depth_{depth}",
                    100.0 * values.get("accuracy", 0.0),
                    None,
                    None,
                    values.get("entities", 0),
                    *([None] * 8),
                ]
            )
        if "permutation_pair_commit_attempts" in diagnostics:
            attempts = int(diagnostics.get("permutation_pair_commit_attempts", 0))
            successes = int(diagnostics.get("permutation_pair_commit_successes", 0))
            workspace_task_writer.writerow(
                [
                    step_value,
                    lesson_value,
                    eval_type,
                    "permutation_pair_commit",
                    100.0 * diagnostics.get("permutation_pair_commit_success_rate", 0.0),
                    None,
                    attempts,
                    successes,
                    *([None] * 8),
                ]
            )
        for split, values in sorted(diagnostics.get("permutation_generalization", {}).items()):
            workspace_task_writer.writerow(
                [
                    step_value,
                    lesson_value,
                    eval_type,
                    f"permutation/{split}",
                    values.get("accuracy"),
                    values.get("exact_match"),
                    values.get("episodes"),
                    values.get("answers"),
                    values.get("mean_context_tokens"),
                    values.get("mean_relevant_updates"),
                    values.get("mean_distractors"),
                    None,
                    None,
                    None,
                    None,
                    None,
                ]
            )
        state_probe = diagnostics.get("permutation_state_diagnostics")
        if state_probe:
            for event in state_probe.get("events", ()):
                for mode, accuracy in (
                    ("readback", event.get("accuracy")),
                    ("bypassed", event.get("bypass_accuracy")),
                ):
                    workspace_task_writer.writerow(
                        [
                            step_value,
                            lesson_value,
                            eval_type,
                            f"permutation_state_{mode}/{event['name']}",
                            accuracy,
                            None,
                            1,
                            event.get("queries"),
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                        ]
                    )
        nth_metrics = diagnostics.get("nth_farthest_workspace", {})
        for metric_name, accuracy_key, total_key in (
            (
                "vector_coordinate_accuracy",
                "vector_coordinate_accuracy",
                "vector_coordinates_total",
            ),
            ("candidate_vector_exact_accuracy", "vector_exact_accuracy", "vectors_total"),
            ("direct_exact_readout_accuracy", "exact_readout_accuracy", "readouts_total"),
        ):
            if not nth_metrics:
                continue
            if accuracy_key in nth_metrics:
                workspace_task_writer.writerow(
                    [
                        step_value,
                        lesson_value,
                        eval_type,
                        f"nth_farthest_workspace/{metric_name}",
                        nth_metrics.get(accuracy_key),
                        nth_metrics.get(accuracy_key),
                        nth_metrics.get(total_key),
                        nth_metrics.get(total_key),
                        *([None] * 8),
                    ]
                )
        for stratum, values in sorted(nth_metrics.get("readout_by_query_stratum", {}).items()):
            workspace_task_writer.writerow(
                [
                    step_value,
                    lesson_value,
                    eval_type,
                    f"nth_farthest_readout/{stratum}",
                    values.get("accuracy"),
                    values.get("accuracy"),
                    values.get("episodes"),
                    values.get("episodes"),
                    *([None] * 8),
                ]
            )
        if nth_metrics:
            workspace_task_writer.writerow(
                [
                    step_value,
                    lesson_value,
                    eval_type,
                    "nth_farthest_workspace/invalid_readout_count",
                    None,
                    None,
                    nth_metrics.get("readouts_total"),
                    nth_metrics.get("invalid_readouts"),
                    *([None] * 8),
                ]
            )
        retrieval_metrics = diagnostics.get("retrieval_workspace", {})
        for metric_key, metric_name, accuracy in (
            ("write_value_count", "write_value_accuracy", "write_value_accuracy"),
            ("initial_value_count", "initial_write_value_accuracy", "initial_write_value_accuracy"),
            ("update_value_count", "update_write_value_accuracy", "update_write_value_accuracy"),
            ("query_values_count", "queried_value_accuracy", "queried_value_accuracy"),
            (
                "updated_query_values_count",
                "updated_query_value_accuracy",
                "updated_query_value_accuracy",
            ),
            (
                "untouched_query_values_count",
                "untouched_query_value_accuracy",
                "untouched_query_value_accuracy",
            ),
            ("query_slots_total", "query_slot_lookup_rate", "query_slot_lookup_rate"),
            ("readout_count", "exact_readout_accuracy", "exact_readout_accuracy"),
        ):
            if retrieval_metrics:
                workspace_task_writer.writerow(
                    [
                        step_value,
                        lesson_value,
                        eval_type,
                        f"retrieval_workspace/{metric_name}",
                        retrieval_metrics.get(accuracy),
                        retrieval_metrics.get(accuracy),
                        retrieval_metrics.get(metric_key),
                        retrieval_metrics.get(
                            {
                                "write_value_count": "write_value_correct",
                                "initial_value_count": "initial_value_correct",
                                "update_value_count": "update_value_correct",
                                "query_values_count": "query_values_correct",
                                "updated_query_values_count": "updated_query_values_correct",
                                "untouched_query_values_count": "untouched_query_values_correct",
                                "query_slots_total": "query_slots_found",
                                "readout_count": "readout_exact",
                            }[metric_key]
                        ),
                        *([None] * 8),
                    ]
                )
        for query_type, values in sorted(
            retrieval_metrics.get("readout_by_query_type", {}).items()
        ):
            accuracy = 100.0 * values["correct"] / max(values["episodes"], 1)
            workspace_task_writer.writerow(
                [
                    step_value,
                    lesson_value,
                    eval_type,
                    f"retrieval_readout/{query_type}",
                    accuracy,
                    accuracy,
                    values["episodes"],
                    values["correct"],
                    *([None] * 8),
                ]
            )
        for _key in (
            "production",
            "production_generation",
            "production_gap",
            "axis_generalization",
            "stage3_counterfactual",
            "stage3_ood",
        ):
            for _label, _metrics in sorted((diagnostics.get(_key) or {}).items()):
                if not isinstance(_metrics, dict):
                    continue
                for _metric, _value in sorted(_metrics.items()):
                    if _metric != "episodes":
                        workspace_task_writer.writerow(
                            [
                                step_value,
                                lesson_value,
                                eval_type,
                                f"{_key}/{_label}/{_metric}",
                                _value,
                                None,
                                _metrics.get("episodes"),
                                None,
                                *([None] * 8),
                            ]
                        )
        workspace_task_file.flush()

    latest_workspace_dependency_drop = None

    def write_workspace_dependency(
        step_value, lesson_value, baseline_accuracy, baseline_exact, baseline_diagnostics
    ):
        nonlocal latest_workspace_dependency_drop
        if workspace_check_writer is None or workspace_check_file is None:
            return
        if not callable(getattr(dataset, "evaluate_workspace_ablated", None)):
            return
        rng_state_after = _capture_rng_state()
        try:
            segment_diagnostics.set_channel("eval-id-workspace-bypass")
            _restore_rng_state(id_eval_rng_state)
            ablated_accuracy, ablated_exact = dataset.evaluate_workspace_ablated(
                rnn, device, curriculum, lesson_value - 1
            )
            ablated_diagnostics = getattr(dataset, "last_eval_diagnostics", {})
            write_workspace_task_metrics(
                step_value, lesson_value, "id-workspace-bypassed", ablated_diagnostics
            )
            segment_diagnostics.emit("eval-id-workspace-bypass")
            segment_diagnostics.set_channel("eval-id-workspace-shuffled")
            _restore_rng_state(id_eval_rng_state)
            shuffled_accuracy, shuffled_exact = dataset.evaluate_workspace_shuffled(
                rnn, device, curriculum, lesson_value - 1
            )
            shuffled_diagnostics = getattr(dataset, "last_eval_diagnostics", {})
            write_workspace_task_metrics(
                step_value, lesson_value, "id-workspace-shuffled", shuffled_diagnostics
            )
            segment_diagnostics.emit("eval-id-workspace-shuffled")
            rows = [
                (
                    "all",
                    "full",
                    baseline_accuracy,
                    baseline_exact,
                    baseline_accuracy,
                    baseline_exact,
                ),
                (
                    "all",
                    "readback_bypassed",
                    ablated_accuracy,
                    ablated_exact,
                    baseline_accuracy,
                    baseline_exact,
                ),
                (
                    "all",
                    "readback_shuffled",
                    shuffled_accuracy,
                    shuffled_exact,
                    baseline_accuracy,
                    baseline_exact,
                ),
            ]
            base_tracks = (baseline_diagnostics or {}).get("tracks", {})
            ablated_tracks = ablated_diagnostics.get("tracks", {})
            shuffled_tracks = shuffled_diagnostics.get("tracks", {})
            for track in sorted(set(base_tracks) & set(ablated_tracks) & set(shuffled_tracks)):
                rows.extend(
                    [
                        (
                            track,
                            "full",
                            base_tracks[track]["accuracy"],
                            base_tracks[track]["exact_match"],
                            base_tracks[track]["accuracy"],
                            base_tracks[track]["exact_match"],
                        ),
                        (
                            track,
                            "readback_bypassed",
                            ablated_tracks[track]["accuracy"],
                            ablated_tracks[track]["exact_match"],
                            base_tracks[track]["accuracy"],
                            base_tracks[track]["exact_match"],
                        ),
                        (
                            track,
                            "readback_shuffled",
                            shuffled_tracks[track]["accuracy"],
                            shuffled_tracks[track]["exact_match"],
                            base_tracks[track]["accuracy"],
                            base_tracks[track]["exact_match"],
                        ),
                    ]
                )
            base_groups = (baseline_diagnostics or {}).get("progression_groups", {})
            ablated_groups = ablated_diagnostics.get("progression_groups", {})
            shuffled_groups = shuffled_diagnostics.get("progression_groups", {})
            for track in sorted(set(base_groups) & set(ablated_groups) & set(shuffled_groups)):
                common_groups = (
                    set(base_groups[track])
                    & set(ablated_groups[track])
                    & set(shuffled_groups[track])
                )
                for group in sorted(common_groups):
                    for condition, diagnostics in (
                        ("full", base_groups),
                        ("readback_bypassed", ablated_groups),
                        ("readback_shuffled", shuffled_groups),
                    ):
                        values = diagnostics[track][group]
                        rows.append(
                            (
                                f"{track}/difficulty/{group}",
                                condition,
                                values["accuracy"],
                                values["exact_match"],
                                base_groups[track][group]["accuracy"],
                                base_groups[track][group]["exact_match"],
                            )
                        )
            base_queries = (baseline_diagnostics or {}).get("query_types", {})
            ablated_queries = ablated_diagnostics.get("query_types", {})
            shuffled_queries = shuffled_diagnostics.get("query_types", {})
            for track in sorted(set(base_queries) & set(ablated_queries) & set(shuffled_queries)):
                common_queries = (
                    set(base_queries[track])
                    & set(ablated_queries[track])
                    & set(shuffled_queries[track])
                )
                for query_type in sorted(common_queries):
                    for condition, diagnostics in (
                        ("full", base_queries),
                        ("readback_bypassed", ablated_queries),
                        ("readback_shuffled", shuffled_queries),
                    ):
                        values = diagnostics[track][query_type]
                        rows.append(
                            (
                                f"{track}/query/{query_type}",
                                condition,
                                values["accuracy"],
                                values["exact_match"],
                                base_queries[track][query_type]["accuracy"],
                                base_queries[track][query_type]["exact_match"],
                            )
                        )
            base_blink = (baseline_diagnostics or {}).get("attentional_blink_by_lag_mask", {})
            ablated_blink = ablated_diagnostics.get("attentional_blink_by_lag_mask", {})
            shuffled_blink = shuffled_diagnostics.get("attentional_blink_by_lag_mask", {})
            for query_type in sorted(set(base_blink) & set(ablated_blink) & set(shuffled_blink)):
                for condition, diagnostics in (
                    ("full", base_blink),
                    ("readback_bypassed", ablated_blink),
                    ("readback_shuffled", shuffled_blink),
                ):
                    values = diagnostics[query_type]
                    rows.append(
                        (
                            f"attentional_blink/{query_type}",
                            condition,
                            values["t2_accuracy"],
                            values["episode_exact_match"],
                            base_blink[query_type]["t2_accuracy"],
                            base_blink[query_type]["episode_exact_match"],
                        )
                    )
            if getattr(rnn, "modulation_head", None) is not None:
                for _mode, _name in (("off", "modulation_off"), ("shuffle", "modulation_shuffled")):
                    segment_diagnostics.set_channel(f"eval-id-{_name}")
                    _restore_rng_state(id_eval_rng_state)
                    _macc, _mex = dataset.evaluate_modulation_ablated(
                        rnn, device, curriculum, lesson_value - 1, _mode
                    )
                    segment_diagnostics.emit(f"eval-id-{_name}")
                    rows.append(("all", _name, _macc, _mex, baseline_accuracy, baseline_exact))
            feature_ablation_due = (
                int(step_value) == int(total_steps)
                or int(step_value) % max(int(EVAL_EVERY) * 10, 1) == 0
            )
            if workspace_functional_signature_diagnostics and feature_ablation_due:
                eval_feature = getattr(dataset, "evaluate_workspace_feature_ablated", None)
                enabled_features = getattr(dataset, "enabled_workspace_functional_features", None)
                if callable(eval_feature) and callable(enabled_features):
                    for feature_name in enabled_features(rnn):
                        channel = f"eval-id-workspace-feature-{feature_name}"
                        segment_diagnostics.set_channel(channel)
                        _restore_rng_state(id_eval_rng_state)
                        feature_accuracy, feature_exact = eval_feature(
                            rnn, device, curriculum, lesson_value - 1, feature_name
                        )
                        segment_diagnostics.emit(channel)
                        feature_diagnostics = getattr(dataset, "last_eval_diagnostics", {})
                        write_workspace_task_metrics(
                            step_value,
                            lesson_value,
                            f"id-feature-off-{feature_name}",
                            feature_diagnostics,
                        )
                        rows.append(
                            (
                                "all",
                                f"feature_off/{feature_name}",
                                feature_accuracy,
                                feature_exact,
                                baseline_accuracy,
                                baseline_exact,
                            )
                        )
                        feature_tracks = feature_diagnostics.get("tracks", {})
                        for track in sorted(set(base_tracks) & set(feature_tracks)):
                            rows.append(
                                (
                                    track,
                                    f"feature_off/{feature_name}",
                                    feature_tracks[track]["accuracy"],
                                    feature_tracks[track]["exact_match"],
                                    base_tracks[track]["accuracy"],
                                    base_tracks[track]["exact_match"],
                                )
                            )
            for track, condition, accuracy, exact, reference_accuracy, reference_exact in rows:
                workspace_check_writer.writerow(
                    [
                        step_value,
                        lesson_value,
                        track,
                        condition,
                        accuracy,
                        exact,
                        reference_accuracy - accuracy,
                        reference_exact - exact,
                    ]
                )
            workspace_check_file.flush()
            print(
                f"[{run_id}] Step {step_value} workspace readback dependency: "
                f"on {baseline_accuracy:.2f}% exact {baseline_exact:.2f}% | "
                f"bypassed {ablated_accuracy:.2f}% | shuffled {shuffled_accuracy:.2f}% | "
                f"accuracy drops {baseline_accuracy - ablated_accuracy:.2f}/"
                f"{baseline_accuracy - shuffled_accuracy:.2f} pp | exact "
                f"{baseline_exact:.2f} -> {ablated_exact:.2f}/{shuffled_exact:.2f} "
                f"(drops {baseline_exact - ablated_exact:.2f}/{baseline_exact - shuffled_exact:.2f} pp)"
            )
            latest_workspace_dependency_drop = max(
                0.0,
                (baseline_accuracy - ablated_accuracy) / 100.0,
                (baseline_accuracy - shuffled_accuracy) / 100.0,
            )
            adaptive_ablated_evaluator = getattr(
                dataset, "evaluate_workspace_adaptive_ablated", None
            )
            if (workspace_adaptive_active or workspace_adaptive_v3_enabled) and callable(
                adaptive_ablated_evaluator
            ):
                adaptive_channel = "eval-id-adaptive-pathway-bypass"
                segment_diagnostics.set_channel(adaptive_channel)
                _restore_rng_state(id_eval_rng_state)
                adaptive_accuracy, adaptive_exact = adaptive_ablated_evaluator(
                    rnn, device, curriculum, lesson_value - 1
                )
                adaptive_diagnostics = getattr(dataset, "last_eval_diagnostics", {})
                write_workspace_task_metrics(
                    step_value,
                    lesson_value,
                    "id-adaptive-pathway-bypassed",
                    adaptive_diagnostics,
                )
                segment_diagnostics.emit(adaptive_channel)
                adaptive_tracks = adaptive_diagnostics.get("tracks", {})
                if workspace_adaptive_v3_enabled:
                    print(
                        f"[{run_id}] Step {step_value} V3 paired causal evaluation "
                        f"complete for {','.join(sorted(adaptive_tracks))}; "
                        "see [adaptive-v3/paired/*] for matched-set deltas and intervals"
                    )
                    _restore_rng_state(id_eval_rng_state)
                    matched_acc, matched_exact, _ = dataset._evaluate_paired_id(
                        rnn, device, lesson_value - 1, ablate_workspace_adaptive=True
                    )
                    matched_tracks = getattr(dataset, "last_eval_diagnostics", {}).get("tracks", {})
                    workspace_check_writer.writerow(
                        [
                            step_value,
                            lesson_value,
                            "all",
                            "adaptive_pathway_bypassed",
                            matched_acc,
                            matched_exact,
                            baseline_accuracy - matched_acc,
                            baseline_exact - matched_exact,
                        ]
                    )
                    for track in sorted(set(base_tracks) & set(matched_tracks)):
                        full_m, off_m = base_tracks[track], matched_tracks[track]
                        workspace_check_writer.writerow(
                            [
                                step_value,
                                lesson_value,
                                track,
                                "adaptive_pathway_bypassed",
                                off_m["accuracy"],
                                off_m["exact_match"],
                                full_m["accuracy"] - off_m["accuracy"],
                                full_m["exact_match"] - off_m["exact_match"],
                            ]
                        )
                        ws_m = ablated_tracks.get(track, {})
                        print(
                            f"[{run_id}] Step {step_value} dependence/{track} (exact): "
                            f"full {full_m['exact_match']:.1f}% | operators-off "
                            f"{off_m['exact_match']:.1f}% | workspace-off "
                            f"{ws_m.get('exact_match', float('nan')):.1f}%"
                        )
                    print(
                        f"[{run_id}] Step {step_value} operator dependence on matched ID episodes: "
                        f"full {baseline_accuracy:.2f}% -> operators-off {matched_acc:.2f}%"
                    )
                else:
                    print(
                        f"[{run_id}] Step {step_value} adaptive pathway dependency: "
                        f"on {baseline_accuracy:.2f}% exact {baseline_exact:.2f}% | "
                        f"bypassed {adaptive_accuracy:.2f}% exact {adaptive_exact:.2f}% | "
                        f"drops {baseline_accuracy - adaptive_accuracy:+.2f}/"
                        f"{baseline_exact - adaptive_exact:+.2f} pp"
                    )
                    for track, full_metrics in sorted(base_tracks.items()):
                        bypass_metrics = adaptive_tracks.get(track)
                        if bypass_metrics is None:
                            continue
                        accuracy_drop = full_metrics["accuracy"] - bypass_metrics["accuracy"]
                        exact_drop = full_metrics["exact_match"] - bypass_metrics["exact_match"]
                        episodes = int(full_metrics.get("episodes", 0))
                        print(
                            f"[{run_id}] Step {step_value} adaptive pathway/{track}: "
                            f"accuracy {full_metrics['accuracy']:.2f}%/"
                            f"{bypass_metrics['accuracy']:.2f}% | "
                            f"exact {full_metrics['exact_match']:.2f}%/"
                            f"{bypass_metrics['exact_match']:.2f}% | "
                            f"drops {accuracy_drop:+.2f}/{exact_drop:+.2f} pp n={episodes}"
                        )
                        workspace_check_writer.writerow(
                            [
                                step_value,
                                lesson_value,
                                track,
                                "adaptive_pathway_bypassed",
                                bypass_metrics["accuracy"],
                                bypass_metrics["exact_match"],
                                accuracy_drop,
                                exact_drop,
                            ]
                        )
                workspace_check_file.flush()
        finally:
            _restore_rng_state(rng_state_after)

    def write_paired_graph_memory_diagnostics(step_value, lesson_idx):
        if memory_path_writer is None or memory_path_file is None:
            return
        diagnostic_seed = (int(seed) * 1_000_003 + int(step_value)) % (2**32)
        include_inter_layer = split_graph_variant == "mamba1" and split_graph_num_blocks >= 2
        path_results = dataset.evaluate_memory_path_conditions(
            rnn,
            device,
            curriculum,
            lesson_idx,
            seed=diagnostic_seed,
            num_episodes=100,
            batch_size=8,
            include_inter_layer=include_inter_layer,
        )
        configured_inter_layer = int(inter_layer_memory_enabled)
        for result in path_results:
            memory_path_writer.writerow(
                [
                    step_value,
                    lesson_idx + 1,
                    result["eval_split"],
                    result["condition"],
                    result["configured_lag"],
                    result["configured_inter_layer"],
                    result["configured_inter_layer_every_block"],
                    result["triple_acc"],
                    result["perfect_frac"],
                    result["episodes"],
                    diagnostic_seed,
                ]
            )
            configured_path = (
                "every-block"
                if result["configured_inter_layer_every_block"]
                else "block0"
                if configured_inter_layer
                else "final"
            )
            print(
                f"[{run_id}] Step {step_value} paired memory-path "
                f"{result['condition']} ({result['eval_split']}): "
                f"triple accuracy {result['triple_acc']:.2f}% | "
                f"perfect {result['perfect_frac']:.2f}% "
                f"({result['episodes']} episodes; "
                f"configured lag={result['configured_lag']}, "
                f"inter-layer={configured_path})"
            )
        memory_path_file.flush()
        memory_path_probe_steps.add(int(step_value))

    combiner_stage_log_path = os.path.join(LOG_DIR, f"run_{run_id}_combiner_stage_dependency.csv")
    combiner_stage_log_file = open(combiner_stage_log_path, "a" if resuming else "w", newline="")
    combiner_stage_log_writer = csv.writer(combiner_stage_log_file)
    if not resuming:
        combiner_stage_log_writer.writerow(
            [
                "step",
                "lesson",
                "stage_index",
                "stage_kind",
                "triple_acc",
                "perfect_frac",
                "ablated_triple_acc",
                "ablated_perfect_frac",
                "stage_dependency_triple",
                "stage_dependency_perfect",
            ]
        )

    lesson_log_path = os.path.join(LOG_DIR, f"run_{run_id}_lesson_advances.csv")
    modality_log_path = os.path.join(LOG_DIR, f"run_{run_id}_modality_dependency.csv")
    modality_log_file = open(modality_log_path, "a" if resuming else "w", newline="")
    modality_log_writer = csv.writer(modality_log_file)
    if not resuming:
        modality_log_writer.writerow(
            [
                "step",
                "lesson",
                "modality",
                "id_acc",
                "id_perfect_frac",
                "ablated_acc",
                "ablated_perfect_frac",
                "modality_dependency_acc",
                "modality_dependency_perfect",
            ]
        )
    lesson_log_file = open(lesson_log_path, "a" if resuming else "w", newline="")
    lesson_log_writer = csv.writer(lesson_log_file)
    if not resuming:
        lesson_log_writer.writerow(["step", "new_lesson", "of_total_lessons"])

    # Static Option 1 watch-item: per-hop-count accuracy, logged as its own
    # trajectory instead of console-only. The link-matrix ablation/sparsify
    # finding this option validates (Session 009 synthesis) was established
    # on QA-style tasks, where each answer is effectively a 1-hop lookup and
    # content-based addressing dominates. Graph traversal chains multiple
    # hops per episode -- exactly where temporal/sequential-link addressing
    # could matter more than it does for QA. So the thing to watch isn't
    # whether aggregate triple_acc holds after ablating/sparsifying the link
    # matrix, it's whether accuracy holds *evenly across hop counts* or
    # collapses specifically at higher hops. hop_breakdown already computes
    # this at every advance-check; this file just persists it.
    hop_log_path = os.path.join(LOG_DIR, f"run_{run_id}_hop_breakdown.csv")
    hop_log_file = open(hop_log_path, "a" if resuming else "w", newline="")
    hop_log_writer = csv.writer(hop_log_file)
    if not resuming:
        hop_log_writer.writerow(
            [
                "step",
                "lesson",
                "eval_type",
                "hop_count",
                "triple_acc",
                "perfect_frac",
                "n_episodes",
            ]
        )

    # v5 (Phase 2): periodic "prior snapshot updated" log -- net-new file,
    # written every PRIOR_SNAPSHOT_EVERY steps by update_all_prior_snapshots()
    # below. This is the direct evidence for the Q48 periodic-snapshot
    # classification and for a collapse/drift check on the prior itself
    # (Sigma_g -> 0 would not show up in the existing kl_mean diagnostic,
    # which only ever describes q(v_t), never the prior it's compared
    # against). `snapshot_step` here is always == `step` (the update just
    # happened at this step); it's included anyway so this file's schema is
    # self-describing without cross-referencing the main log.
    prior_log_path = os.path.join(LOG_DIR, f"run_{run_id}_prior_snapshots.csv")
    prior_log_file = open(prior_log_path, "a" if resuming else "w", newline="")
    prior_log_writer = csv.writer(prior_log_file)
    if not resuming:
        prior_log_writer.writerow(
            [
                "step",
                "snapshot_step",
                "mu_g_norm",
                "sigma_g_mean",
                "sigma_g_min",
                "sigma_g_max",
                "trace_sigma_g",
                "n_samples",
                "raw_var_mean",
                "raw_var_max",
                "raw_hi_frac",
            ]
        )

    curriculum = dataset.make_curriculum()
    surprise_recall_logger = (
        SurpriseRecallLogger(
            LOG_DIR,
            run_id,
            append=resuming,
            phase1_enabled=sgr_prediction_enabled,
        )
        if getattr(dataset, "name", None) == "surprise-recall"
        else None
    )
    curriculum.advance_log_writer = lesson_log_writer  # log addition #4, read by maybe_advance
    curriculum.advance_log_file = lesson_log_file  # flushed after each write
    curriculum.hop_log_writer = hop_log_writer  # Static Option 1 watch-item
    curriculum.hop_log_file = hop_log_file

    field_log_path = os.path.join(LOG_DIR, f"run_{run_id}_field_breakdown.csv")
    field_log_file = open(field_log_path, "a" if resuming else "w", newline="")
    field_log_writer = csv.writer(field_log_file)
    if os.path.getsize(field_log_path) == 0:
        # v20: header is dataset-owned (see BaseDataset.field_log_header) instead of
        # hardcoded to graph's src/edge/dst schema, since text/audio/video/multimodal
        # now log their own value/cumsum breakdown into this same file.
        field_log_writer.writerow(["step", "lesson", "eval_type"] + dataset.field_log_header())
    curriculum.field_log_writer = field_log_writer
    curriculum.field_log_file = field_log_file

    # v5 (Phase 2): dedicated RNG stream for OOD (London Underground) walk
    # sampling, decoupled from the global `random` stream that curriculum ID
    # sampling uses. Constructed once per run (not re-seeded per call --
    # that was exactly the bug already fixed for
    # build_london_underground_eval()'s station/label mapping, see the v2
    # header note) and passed as `rng=` to every OOD evaluate_traversal()
    # call below. Seed is derived from this run's own seed so different
    # seeds in a panel still get different (but each internally
    # reproducible) OOD walk sequences, rather than all sharing one fixed
    # stream. Purely a cleanliness fix for the cross-seed comparisons Phase
    # 2 relies on -- see Section 2g in
    # Q21-Phase_1_Multi-seed_verification.md for the confound this removes.
    ood_rng = random.Random(seed * 1_000_003 + 17)

    starting_nr_cells = dynamic_n_floor if dynamic_n_mode else MODEL_NR_CELLS
    hidden_size, nr_cells, cell_size, read_heads = (
        MODEL_HIDDEN_SIZE,
        starting_nr_cells,
        MODEL_CELL_SIZE,
        MODEL_READ_HEADS,
    )

    print(
        f"[{run_id}] Model config: hidden={hidden_size} nr_cells={nr_cells} "
        f"cell_size={cell_size} read_heads={read_heads} | beta={beta_target} "
        f"| "
        + (
            f"split-graph[backbone={split_graph_variant}x{split_graph_num_blocks} | DNC=off]"
            if split_graph_backbone_only
            else _arch_desc(
                controller,
                split_graph_enabled,
                split_graph_variant,
                split_graph_num_blocks,
                split_graph_combiner_mode,
                split_graph_combiner_variant,
                split_graph_combiner_num_blocks,
                split_graph_combine_reads,
            )
        )
        + (f" | moe={moe_num_experts}e" if moe_enabled else "")
    )
    print(
        f"[{run_id}] diagnostics: moe={'on' if moe_diagnostics_enabled else 'off'} "
        f"segment={'on' if segment_diagnostics_enabled else 'off'}"
        + (
            " (every step)"
            if segment_diagnostics_enabled
            and (
                segment_diagnostics_every_step
                or workspace_train_scope == "gate"
                or workspace_bistable_debug
            )
            else " (one train step per log interval)"
            if segment_diagnostics_enabled
            else ""
        )
    )
    if split_graph_activation_checkpointing:
        print(
            f"[{run_id}] split-graph Mamba activation checkpointing=adaptive | "
            f"on for sequence length >= {split_graph_activation_checkpointing_min_seq_len} "
            "(0=always); short batches retain activations to avoid recomputation"
        )
    if activation_offload_to_cpu:
        print(
            f"[{run_id}] autograd saved-tensor offload=CPU pinned memory | "
            f"per-step budget={activation_offload_cpu_budget_mb} MiB | "
            "full BPTT and forward equations are unchanged; expect host-RAM and transfer overhead"
        )
    if moe_enabled:
        print(
            f"[{run_id}] MoE routing diagnostics="
            f"{'on' if moe_diagnostics_enabled else 'off'} "
            "(detailed metrics at log intervals) | "
            "load-balancing auxiliary loss and routing remain active"
        )

    if isolate_link_ablation:
        curriculum.lesson_nr_cells = [MODEL_NR_CELLS] * len(curriculum.table)
        print(
            f"[{run_id}] isolate_link_ablation=True - nr_cells held fixed "
            f"at {MODEL_NR_CELLS} for the whole run (Option 2's resize "
            f"mechanism will never fire this run)."
        )
    if dynamic_n_mode:
        # Same isolation mechanism as isolate_link_ablation above (Concept
        # 16/SP-10): hold the curriculum-indexed lookup constant so
        # TraversalCurriculum.maybe_advance()'s own resize_memory() call
        # never fires -- DynamicNController is the only thing allowed to
        # resize nr_cells this run.
        curriculum.lesson_nr_cells = [dynamic_n_floor] * len(curriculum.table)
        print(
            f"[{run_id}] dynamic_n_mode=True - nr_cells starts at "
            f"{dynamic_n_floor} and grows via usage-triggered "
            f"DynamicNController (ceiling={dynamic_n_ceiling}, "
            f"trigger_frac={dynamic_n_trigger_frac}, "
            f"cooldown_steps={dynamic_n_cooldown_steps}); Option 2's "
            f"curriculum-indexed resize mechanism will never fire this run."
        )
        if isolate_link_ablation:
            print(
                f"[{run_id}] NOTE: isolate_link_ablation AND dynamic_n_mode "
                f"are both set -- these are two independent overrides of "
                f"LESSON_NR_CELLS (dynamic_n_mode's wins, since it's "
                f"checked second). Combining an isolated-Option-1 run "
                f"with Dynamic-N growth is unusual; make sure that's "
                f"actually what you meant to measure per Concept 16/SP-10."
            )

    if memory_type != "dnc":
        # Dataset curricula carry DNC cell-count schedules even when their
        # task is being run against a fixed-size/sequence memory. Prevent the
        # curriculum's generic advance hook from calling resize_memory on a
        # non-DNC module.
        curriculum.lesson_nr_cells = [nr_cells] * len(curriculum.table)
        print(
            f"[{run_id}] memory={memory_type}: DNC cell-resize schedule disabled; "
            f"reported nr_cells metadata held at {nr_cells}"
        )

    mamba_kwargs: dict[str, Any] = {}
    if controller == "mamba":
        mamba_kwargs = dict(
            mamba_d_state=MAMBA_D_STATE,
            mamba_d_conv=MAMBA_D_CONV,
            mamba_expand=MAMBA_EXPAND,
            moe_enabled=moe_enabled,
            moe_num_experts=moe_num_experts,
            moe_expert_dim=moe_expert_dim,
            moe_capacity_factor=moe_capacity_factor,
            moe_load_balance_alpha=moe_load_balance_alpha,
            moe_top_k=moe_top_k,
        )
    elif controller == "mamba2":
        mamba_kwargs = dict(
            mamba2_d_state=MAMBA2_D_STATE,
            mamba2_d_conv=MAMBA2_D_CONV,
            mamba2_expand=MAMBA2_EXPAND,
            mamba2_headdim=MAMBA2_HEADDIM,
            mamba2_ngroups=MAMBA2_NGROUPS,
            moe_enabled=moe_enabled,
            moe_num_experts=moe_num_experts,
            moe_expert_dim=moe_expert_dim,
            moe_capacity_factor=moe_capacity_factor,
            moe_load_balance_alpha=moe_load_balance_alpha,
            moe_top_k=moe_top_k,
        )

    if controller == "mamba3":
        mamba_kwargs = dict(
            mamba3_d_state=MAMBA3_D_STATE,
            mamba3_expand=MAMBA3_EXPAND,
            mamba3_headdim=MAMBA3_HEADDIM,
            mamba3_rope_fraction=MAMBA3_ROPE_FRACTION,
            moe_enabled=moe_enabled,
            moe_num_experts=moe_num_experts,
            moe_expert_dim=moe_expert_dim,
            moe_capacity_factor=moe_capacity_factor,
            moe_load_balance_alpha=moe_load_balance_alpha,
            moe_top_k=moe_top_k,
        )

    if controller == "cfc":
        mamba_kwargs = dict(
            cfc_mode=CFC_MODE,
            cfc_backbone_units=CFC_BACKBONE_UNITS,
            cfc_backbone_layers=CFC_BACKBONE_LAYERS,
            cfc_backbone_dropout=CFC_BACKBONE_DROPOUT,
            cfc_activation=CFC_ACTIVATION,
            cfc_mixed_memory=CFC_MIXED_MEMORY,
            cfc_residual=CFC_RESIDUAL,
            moe_enabled=moe_enabled,
            moe_top_k=moe_top_k,
        )

    if "+" in controller:  # v14: hybrid chain, e.g. "mamba+cfc"
        mamba_kwargs = dict(
            mamba_d_state=MAMBA_D_STATE,
            mamba_d_conv=MAMBA_D_CONV,
            mamba_expand=MAMBA_EXPAND,
            mamba2_d_state=MAMBA2_D_STATE,
            mamba2_d_conv=MAMBA2_D_CONV,
            mamba2_expand=MAMBA2_EXPAND,
            mamba2_headdim=MAMBA2_HEADDIM,
            mamba2_ngroups=MAMBA2_NGROUPS,
            mamba3_d_state=MAMBA3_D_STATE,
            mamba3_expand=MAMBA3_EXPAND,
            mamba3_headdim=MAMBA3_HEADDIM,
            mamba3_rope_fraction=MAMBA3_ROPE_FRACTION,
            cfc_mode=CFC_MODE,
            cfc_backbone_units=CFC_BACKBONE_UNITS,
            cfc_backbone_layers=CFC_BACKBONE_LAYERS,
            cfc_backbone_dropout=CFC_BACKBONE_DROPOUT,
            cfc_activation=CFC_ACTIVATION,
            cfc_mixed_memory=CFC_MIXED_MEMORY,
            cfc_residual=CFC_RESIDUAL,
            hybrid_cfc_num_blocks=HYBRID_CFC_NUM_BLOCKS,
            moe_enabled=moe_enabled,
            moe_top_k=moe_top_k,
        )

    if sgr_phase2_arm is not None:
        rnn = SurpriseRecallBackboneOnly(
            input_size=INPUT_DIM,
            hidden_size=hidden_size,
            nr_cells_metadata=nr_cells,
            variant="mamba1",
            d_state=MAMBA_D_STATE,
            d_conv=MAMBA_D_CONV,
            expand=MAMBA_EXPAND,
            delta_error_gating=True,
            device=device,
        ).to(device)
        rnn.phase2_arm = sgr_phase2_arm
        rnn.phase2_signal_mode = sgr_phase2_signal
        rnn.gate_eval_override = sgr_gate_eval_override
        print(
            f"[{run_id}] SGR Phase 2 arm={sgr_phase2_arm} signal={sgr_phase2_signal} "
            f"| backbone-only Mamba-1 x2 | DNC/MoE/workspace absent | "
            f"eval_gate_override={sgr_gate_eval_override}"
        )
    elif split_graph_enabled:
        if moe_enabled:
            print(
                f"[{run_id}] split-graph MoE placement={split_graph_moe_placement}: "
                f"backbone={'on' if split_graph_moe_placement in ('all', 'backbone') else 'off'}, "
                f"combiner={'on' if has_dnc and split_graph_moe_placement in ('all', 'combiner') else 'off'} "
                f"(see split_graph_dnc.py). A combiner_variant='cfc' additionally routes its two "
                f"natural input sources (backbone output, previous read vector) through "
                f"per-source specialized experts when active="
                f"{has_dnc and split_graph_moe_placement in ('all', 'combiner') and split_graph_combiner_cfc_multi_source_moe} "
                f"(see moe_layer.MultiSourceMoEBlock)."
            )
            if split_graph_moe_backbone_block_isolation is not None:
                routing_note = (
                    "Graph routing diagnostics split selected routes into valid and zero-padded timesteps."
                    if dataset_type == "graph"
                    else "Token-subset routing diagnostics are unavailable for this dataset."
                )
                print(
                    f"[{run_id}] backbone MoE block isolation={split_graph_moe_backbone_block_isolation} "
                    f"(zero-based per backbone stage; all other backbone blocks run without MoE). "
                    f"{routing_note}"
                )
            if split_graph_moe_backbone_residual_scale != 1.0:
                print(
                    f"[{run_id}] backbone MoE residual scale="
                    f"{split_graph_moe_backbone_residual_scale:g} | "
                    "applies to each backbone MoE residual, including the "
                    "broadcast-enriched final bank when workspace is active; "
                    "router, experts, and auxiliary routing loss remain active."
                )

        rnn = SplitGraphDNC(
            input_size=INPUT_DIM,
            hidden_size=hidden_size,
            nr_cells=nr_cells,
            cell_size=cell_size,
            read_heads=read_heads,
            num_backbone_blocks=split_graph_num_blocks,
            mamba_variant=split_graph_variant,
            activation_checkpointing=split_graph_activation_checkpointing,
            mamba_d_state=_sg_d_state,
            mamba_d_conv=_sg_d_conv,
            mamba_expand=_sg_expand,
            mamba_headdim=split_graph_headdim,
            cfc_kwargs=dict(
                mode=CFC_MODE,
                backbone_units=CFC_BACKBONE_UNITS,
                backbone_layers=CFC_BACKBONE_LAYERS,
                backbone_dropout=CFC_BACKBONE_DROPOUT,
                activation=CFC_ACTIVATION,
                mixed_memory=CFC_MIXED_MEMORY,
                residual=CFC_RESIDUAL,
            ),
            combine_reads=split_graph_combine_reads,
            combiner_mode=split_graph_combiner_mode,
            combiner_variant=split_graph_combiner_variant,
            combiner_num_blocks=split_graph_combiner_num_blocks,
            independent_linears=True,
            moe_enabled=moe_enabled,
            moe_placement=split_graph_moe_placement,
            moe_backbone_block_isolation=split_graph_moe_backbone_block_isolation,
            moe_num_experts=moe_num_experts,
            moe_expert_dim=moe_expert_dim,
            moe_top_k=moe_top_k,
            moe_capacity_factor=moe_capacity_factor,
            moe_load_balance_alpha=moe_load_balance_alpha,
            moe_backbone_residual_scale=split_graph_moe_backbone_residual_scale,
            moe_cfc_multi_source=split_graph_combiner_cfc_multi_source_moe,
            dnc_enabled=not split_graph_backbone_only,
            memory_type=memory_type,
            memory_heads=memory_heads,
            memory_dk=memory_dk,
            memory_dv=memory_dv,
            memory_read_lag=memory_read_lag,
            memory_inter_layer_read=inter_layer_memory_enabled,
            memory_inter_layer_read_every_block=memory_inter_layer_read_every_block,
            memory_inter_layer_read_scale=memory_inter_layer_read_scale,
            memory_topk=memory_topk,
            memory_position=memory_position,
            delta_gate=delta_gate,
            delta_chunk=delta_chunk,
            delta_use_fla=delta_use_fla,
            dnc_read_variant=dnc_read_variant,
            dnc_read_residual_scale=dnc_read_residual_scale,
            dnc_read_residual_max_ratio=dnc_read_residual_max_ratio,
            dnc_write_variant=dnc_write_variant,
            dnc_write_observation_variance=dnc_write_observation_variance,
            dnc_link_sharpness=dnc_link_sharpness,
            dnc_allocation_topk=dnc_allocation_topk,
            dnc_implementation=dnc_implementation,
            sgr_write_salience_enabled=sgr_dnc_write_salience,
            sgr_workspace_salience_enabled=sgr_workspace_write_salience,
            workspace_enabled=workspace_enabled,
            workspace_num_slots=workspace_num_slots,
            workspace_adaptive_enabled=workspace_adaptive_enabled,
            workspace_adaptive_v2_enabled=workspace_adaptive_v2_enabled,
            workspace_adaptive_v2_num_skills=workspace_adaptive_v2_num_skills,
            workspace_adaptive_v2_mi_weight=workspace_adaptive_v2_mi_weight,
            workspace_adaptive_v3_enabled=workspace_adaptive_v3_enabled,
            workspace_adaptive_v3_rank=workspace_adaptive_v3_rank,
            workspace_adaptive_v3_usage_floor_weight=workspace_adaptive_v3_usage_floor_weight,
            workspace_adaptive_v3_readback_consistency_weight=(
                workspace_adaptive_v3_readback_consistency_weight
            ),
            workspace_adaptive_v3_attention_temperature=(
                workspace_adaptive_v3_attention_temperature
            ),
            workspace_adaptive_v3_temperature_enabled=(workspace_adaptive_v3_temperature_enabled),
            workspace_adaptive_v3_straight_through_binding=(
                workspace_adaptive_v3_straight_through_binding
            ),
            workspace_adaptive_v3_entity_destinations=workspace_adaptive_v3_entity_destinations,
            workspace_adaptive_v3_split_context_norm=workspace_adaptive_v3_split_context_norm,
            workspace_adaptive_v3_use_backbone_context=workspace_adaptive_v3_use_backbone_context,
            workspace_adaptive_v3_teacher_forced_operator_outputs=(
                workspace_adaptive_v3_teacher_forced_operator_outputs
            ),
            workspace_adaptive_v3_class_balanced_operator_loss=(
                workspace_adaptive_v3_class_balanced_operator_loss
            ),
            workspace_adaptive_v3_compile_operators=(workspace_adaptive_v3_compile_operators),
            workspace_compile_recurrence=workspace_compile_recurrence,
            workspace_adaptive_v4_enabled=workspace_adaptive_v4_enabled,
            workspace_sparse_recurrence=workspace_sparse_recurrence,
            workspace_parallel_scan=workspace_parallel_scan,
            workspace_attentional_item_memory=workspace_attentional_item_memory,
            workspace_attentional_cue_readout=workspace_attentional_cue_readout,
            workspace_rule_feedback_update=workspace_rule_feedback_update,
            workspace_no_report_confidence_readout=workspace_no_report_confidence_readout,
            workspace_masked_prime_trace=workspace_masked_prime_trace,
            workspace_token_id_input=workspace_token_id_input,
            workspace_slot_readout=workspace_slot_readout,
            workspace_semantic_entity_count=workspace_semantic_entity_count,
            workspace_allocator=workspace_allocator,
            workspace_parallel_dense=workspace_parallel_dense,
            workspace_block_index=workspace_block_index,
            workspace_key_dim=workspace_key_dim,
            workspace_scan_chunk=workspace_scan_chunk,
            workspace_parallel_moe_feed=workspace_parallel_moe_feed,
            modulation_route_code=modulation_route_code,
            modulation_enabled=modulation_enabled,
            modulation_targets=tuple(modulation_targets),
            modulation_blocks=tuple(modulation_blocks),
            modulation_source=modulation_source,
            modulation_rank=modulation_rank,
            modulation_alphas=modulation_alphas,
            modulation_lambda=modulation_lambda,
            modulation_temporal_lambda=modulation_temporal_lambda,
            modulation_responsiveness_max_log_gain=(
                modulation_responsiveness_max_log_gain
            ),
            modulation_responsiveness_lambda=modulation_responsiveness_lambda,
            modulation_meta_responsiveness=nm_responsiveness_enabled,
            workspace_entity_keyed_writes=workspace_entity_keyed_writes,
            workspace_semantic_entity_addressing=workspace_semantic_entity_addressing,
            workspace_permutation_transactional=workspace_permutation_transactional,
            workspace_nth_farthest_exact_readout=workspace_nth_farthest_exact_readout,
            workspace_retrieval_exact_readout=workspace_retrieval_exact_readout,
            workspace_key_value_readout=workspace_key_value_loss_weight > 0,
            workspace_operation_executor=workspace_operation_executor,
            workspace_operation_diagnostics=workspace_operation_diagnostics,
            workspace_exact_value_comparison=workspace_exact_value_comparison,
            workspace_exact_selection=workspace_exact_selection,
            workspace_key_match_threshold=workspace_key_match_threshold,
            workspace_no_selection=workspace_no_selection,
            workspace_reset_each_step=workspace_reset_each_step,
            workspace_train_mode=workspace_train_mode,
            workspace_gate_variant=workspace_gate_variant,
            workspace_bistable_selection_scale=workspace_bistable_selection_scale,
            workspace_bistable_noise_scale=workspace_bistable_noise_scale,
            workspace_bistable_gradient_mode=workspace_bistable_gradient_mode,
            workspace_bptt_horizon=workspace_bptt_horizon,
            workspace_reconsideration_enabled=workspace_reconsideration_enabled,
            workspace_reconsideration_surprise_threshold=(
                workspace_reconsideration_surprise_threshold
            ),
            workspace_reconsideration_trigger_mode=(workspace_reconsideration_trigger_mode),
            workspace_write_to_kv=workspace_write_to_kv,
            workspace_kv_read_scale=workspace_kv_read_scale,
            device=device,
        ).to(device)
        if workspace_token_id_input:
            print(
                f"[{run_id}] workspace-capability compact token-ID input enabled | "
                "one-hot input batches are replaced with int64 IDs and the existing "
                "split-graph input Linear is evaluated as an embedding lookup"
            )

        if workspace_bistable_debug:
            assert rnn.workspace is not None and rnn.workspace.bistable_gate is not None
            rnn.workspace.bistable_gate.debug_diagnostics = True
            print(
                f"[{run_id}] bistable deep diagnostics enabled | per-update forward "
                "conditioning, settling trajectory, raw gate gradients, clipping, "
                "parameter deltas and Adam moments will be printed"
            )

        if dnc_backward_trace and dnc_backward_trace_step is None:
            rnn.memories[0].set_backward_trace(True)
            print(
                f"[{run_id}] DNC backward trace enabled | watches usage, allocation, "
                "patched prod/cumprod, write/read addressing, temporal links, "
                "precedence, memory state and read vectors | forward equations unchanged"
            )
        print(
            f"[{run_id}] DNC compute precision=fp32 | memory interface, addressing, "
            "and recurrent state updates run outside CUDA autocast"
        )
    else:
        rnn = MambaDNC(
            input_size=INPUT_DIM,
            hidden_size=hidden_size,
            rnn_type=controller,  # v7: 'lstm' (default) or 'mamba'
            num_layers=1,
            nr_cells=nr_cells,
            cell_size=cell_size,
            read_heads=read_heads,
            batch_first=True,
            device=device,
            independent_linears=True,  # Phase 1: required so Memory exposes a
            # standalone write_vector_transform Linear for
            # install_stochastic_write_heads to swap out. Doesn't change the
            # addressing math - just which code path builds the (functionally
            # equivalent) per-head transforms. See header note + Section 5 of
            # Q21-Experiment-Log.md for why this makes Run 0 an anchor-by-
            # equivalence rather than a bit-identical beta=0 substitute.
            # v7: unaffected by the controller swap -- MambaDNC builds
            # dnc.memory.Memory identically regardless of rnn_type.
            dnc_implementation=dnc_implementation,
            **mamba_kwargs,
        ).to(device)

    if isinstance(rnn, SplitGraphDNC):
        rnn.workspace_adaptive_v3_logit_diagnostics_enabled = bool(
            workspace_adaptive_v3_logit_diagnostics
        )
        rnn.workspace_adaptive_v3_eval_episodes_per_track = int(
            workspace_adaptive_v3_eval_episodes_per_track
        )
        rnn.workspace_adaptive_v3_feature_off_tracks = tuple(
            workspace_adaptive_v3_feature_off_tracks
        )
        rnn.workspace_adaptive_v3_holdout_tracks = tuple(workspace_adaptive_v3_holdout_tracks)
    if workspace_slot_readout and dataset.task_track in _lang_text.LANG_TRACK_NAMES:
        rnn.workspace.enable_slot_text(dataset.slot_text_columns(), tied_input_embedding=True)
        rnn.workspace.to(device)

    if dnc_compile_memory and not isinstance(rnn, SurpriseRecallBackboneOnly):
        for memory in rnn.memories:
            compile_memory_forward(memory)
        print(
            f"[{run_id}] DNC memory forward compiled with torch.compile | "
            "first-call compilation overhead is expected"
        )

    split_graph_forward_trace = None
    if split_graph_numeric_trace_step is not None or split_graph_numeric_trace_on_error:
        if not isinstance(rnn, SplitGraphDNC):
            raise ValueError("split-graph numeric tracing requires SplitGraphDNC")
        split_graph_forward_trace = SplitGraphForwardTrace(
            LOG_DIR,
            run_id,
            split_graph_numeric_trace_step,
            trigger_on_error=split_graph_numeric_trace_on_error,
        )
        rnn._initium_forward_numeric_context = split_graph_forward_trace  # type: ignore[assignment]  # fmt: skip
        for module_name, module in rnn.named_modules():
            if module is rnn:
                prefix = "split_graph"
            elif module is rnn.backbone:
                prefix = "backbone"
            elif module.__class__.__name__ == "MambaBackboneParallel":
                prefix = module_name
            elif module.__class__.__name__ == "_ParallelBlock":
                prefix = module_name
            elif module.__class__.__name__ == "CfCControllerWrapper":
                prefix = "controller.cfc"
            elif module.__class__.__name__ == "CfCControllerBlock":
                prefix = module_name.replace("combiner_wrapper", "controller.cfc")
            else:
                continue

            def make_observer(module_prefix: str):
                return lambda boundary, tensor: split_graph_forward_trace.observe(
                    f"{module_prefix}.{boundary}", tensor
                )

            module._initium_forward_numeric_observer = make_observer(prefix)
        if split_graph_numeric_trace_on_error:
            print(
                f"[{run_id}] automatic split-graph forward numeric trace armed; "
                "detailed boundary tracing starts only after a trainer finite check "
                "fails, then replays that batch; output: "
                f"{split_graph_forward_trace.path}"
            )
        else:
            print(
                f"[{run_id}] split-graph forward numeric trace armed for absolute optimizer "
                f"step {split_graph_numeric_trace_step}; output: "
                f"{split_graph_forward_trace.path}"
            )

    def trace_split_graph_failure(
        step: int,
        failure: str,
        input_seq: torch.Tensor,
        target_digits: torch.Tensor,
        answer_mask: torch.Tensor,
        sequence_valid_mask: torch.Tensor | None,
        timespans: torch.Tensor | None,
    ) -> None:
        """Replay only the batch that tripped a finite check, with detailed tracing."""
        trace = split_graph_forward_trace
        if trace is None or not trace.activate_on_error(step, failure):
            return
        try:
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                replay_result = rnn(
                    input_seq,
                    (None, None, None),
                    reset_experience=True,
                    sequence_valid_mask=sequence_valid_mask,
                    prediction_valid_mask=prediction_valid_mask,
                    timespans=timespans,
                    return_backbone_features=sgr_prediction_decoder is not None,
                    **workspace_forward_kwargs,
                )
                replay_output = replay_result[0]
                replay_features = replay_result[2] if len(replay_result) > 2 else None
                trace.set_time_index(None)
                trace.observe("rnn.output", replay_output)
                replay_logits = output_proj(replay_output.transpose(0, 1))
                trace.observe("task_output.logits", replay_logits)
                replay_task_loss = dataset.loss(replay_logits, target_digits, answer_mask)
                trace.observe("task_output.loss", replay_task_loss)
                if sgr_prediction_decoder is not None:
                    assert isinstance(replay_features, torch.Tensor)
                    replay_prediction_logits = sgr_prediction_decoder(replay_features[:, :-1])
                    trace.observe("sgr_prediction.logits", replay_prediction_logits)
                    replay_prediction_loss = _causal_prediction_loss(
                        replay_prediction_logits,
                        input_seq,
                        sgr_prediction_decoder,
                        prediction_valid_mask,
                        dataset_stream_lengths,
                    )
                    trace.observe("sgr_prediction.loss", replay_prediction_loss)
            trace.finish_error_replay(step)
        except FloatingPointError as trace_error:
            print(
                f"[split-graph-forward-trace] automatic replay localized the first "
                f"non-finite boundary: {trace_error}",
                flush=True,
            )
            trace.close()
        except Exception as trace_error:
            print(
                f"[split-graph-forward-trace] automatic diagnostic replay failed "
                f"({type(trace_error).__name__}: {trace_error}); preserving the "
                "original training failure",
                flush=True,
            )
            trace.close()

    if memory_type in {"kv", "delta"}:
        memory_read_path = (
            "between-every-block"
            if memory_inter_layer_read_every_block
            else "block0->memory->block1"
            if inter_layer_memory_enabled
            else "final-backbone"
        )
        print(
            f"[{run_id}] memory={memory_type} | heads={memory_heads} d_k={memory_dk} "
            f"d_v={memory_dv} read_lag={memory_read_lag} | "
            f"read_path={memory_read_path}"
            + (
                f" read_scale={memory_inter_layer_read_scale:g}"
                if inter_layer_memory_enabled
                else ""
            )
        )
        if paired_graph_memory_diagnostics:
            inter_layer_probe = split_graph_variant == "mamba1" and split_graph_num_blocks >= 2
            print(
                f"[{run_id}] paired graph memory-path probes every "
                f"{max(EVAL_EVERY * 10, 1)} steps: shuffle + read-lag 0/1; "
                f"inter-layer probe={'enabled' if inter_layer_probe else 'unavailable for this config'}"
            )
    elif not has_dnc:
        print(f"[{run_id}] DNC absent | split-graph backbone-only model")
    else:
        print(
            f"[{run_id}] DNC implementation={dnc_implementation}"
            + (
                " | exact allocation path avoids one full usage-permutation sort per step"
                if dnc_implementation == "optimized"
                else ""
            )
            + (" | compiled memory forward" if dnc_compile_memory else "")
            + (
                f" | temporal-link sharpness exponent={dnc_link_sharpness:g}"
                if dnc_link_sharpness != 1.0
                else ""
            )
        )

    if split_graph_enabled:
        if workspace_enabled:
            workspace_active = isinstance(rnn, SplitGraphDNC) and rnn.workspace is not None
            write_mode = "random-control" if workspace_no_selection else "MoE-top-k"
            reset_workspace_each_step = workspace_reset_each_step or (
                eval_only and eval_workspace_mode == "reset-each-step"
            )
            persistence = "off (reset each timestep)" if reset_workspace_each_step else "on"
            semantic_state_bounds = (
                "semantic_state_bounds=slot_rms<=1,readback_rms<=writer_rms | "
                if workspace_semantic_entity_addressing
                else ""
            )
            print(
                f"[{run_id}] WORKSPACE {'active' if workspace_active else 'bypassed'} | "
                f"slots={workspace_num_slots} | write_selection={write_mode} | "
                f"adaptive_skills={requested_adaptive_variant or 'off'} | "
                f"write_addressing={('semantic-entity-token' if workspace_semantic_entity_addressing else 'learned-address') if workspace_entity_keyed_writes else 'shared'} | "
                f"permutation_commit={'atomic-pair' if workspace_permutation_transactional else 'standard'} | "
                f"{semantic_state_bounds}"
                f"persistence={persistence} | train_mode={workspace_train_mode} | "
                f"recurrence_kernel={'torch.compile' if workspace_compile_recurrence else 'eager'} | "
                f"gate={workspace_gate_variant} | "
                f"bistable_gradient={workspace_bistable_gradient_mode} | "
                f"workspace_bptt_horizon={workspace_bptt_horizon or 'full'} | "
                f"key_value_readout={'on' if workspace_key_value_loss_weight > 0 else 'off'} | "
                f"operation_executor={'on' if workspace_operation_executor else 'off'} | "
                f"operation_diagnostics={'on' if workspace_operation_diagnostics else 'off'} | "
                f"exact_value_comparison={'on' if workspace_exact_value_comparison else 'off'} | "
                f"exact_selection={'on' if workspace_exact_selection else 'off'} | "
                f"sparse_recurrence={'on' if workspace_sparse_recurrence else 'off'} | "
                f"parallel_scan={'on' if workspace_parallel_scan else 'off'} | "
                f"attentional_item_memory={'on' if workspace_attentional_item_memory else 'off'} | "
                f"attentional_cue_readout={'on' if workspace_attentional_cue_readout else 'off'} | "
                f"rule_feedback_update={'on' if workspace_rule_feedback_update else 'off'} | "
                f"no_report_readout={'on' if workspace_no_report_confidence_readout else 'off'} | "
                f"masked_prime_trace={'on' if workspace_masked_prime_trace else 'off'} | "
                f"workspace_to_kv={'on(two-pass, lag=1, read_scale=' + format(workspace_kv_read_scale, 'g') + ')' if workspace_write_to_kv else 'off'} | "
                f"reconsideration={'on' if workspace_reconsideration_enabled else 'off'}"
                f"(trigger={workspace_reconsideration_trigger_mode}, "
                f"threshold={workspace_reconsideration_surprise_threshold:g}) | "
                f"compute_precision={'fp32' if workspace_active else 'bypass'} | "
                "scope=final-backbone-MoE-bank; each specialist reads shared slots"
            )
            if getattr(dataset, "task_track", None) in _lang_text.LANG_TRACK_NAMES:
                slot_columns = dataset.slot_text_columns() if workspace_slot_readout else ()
                print(
                    f"[{run_id}] language readout | "
                    f"slot_readout={'on' if workspace_slot_readout else 'off'} "
                    f"columns={len(slot_columns)} "
                    f"answer_pointer_supervision={bool(workspace_slot_readout and workspace_key_value_loss_weight > 0)} "
                    f"pointer_loss_scale={workspace_key_value_loss_weight if workspace_slot_readout else 0.0:g} "
                    f"query_binding_aux={bool(workspace_key_value_loss_weight > 0)} "
                    f"binding_aux_scale={2.0 * workspace_key_value_loss_weight:g} "
                    f"context_copy_pointer={'on' if workspace_slot_readout and workspace_semantic_entity_count == 128 and workspace_key_value_loss_weight > 0 else 'off'} "
                    f"copy_tracks=lang_parse,lang_define,lang_logic,lang_induce,lang_act,lang_discourse,lang_nlg/retell_all"
                )
            if workspace_adaptive_v3_enabled:
                print(
                    f"[{run_id}] adaptive V3 | rank={workspace_adaptive_v3_rank} | "
                    f"teacher={'on' if workspace_adaptive_v3_distillation else 'off'} "
                    f"weight={workspace_adaptive_v3_teacher_weight:g} "
                    f"anneal_steps={workspace_adaptive_v3_teacher_anneal_steps} | "
                    f"manual_feature_off={workspace_adaptive_v3_feature_off_probability:.0%} "
                    f"tracks={','.join(workspace_adaptive_v3_feature_off_tracks)} | "
                    f"always_off={','.join(workspace_adaptive_v3_always_feature_off_tracks) or 'none'} | "
                    f"eval_n={workspace_adaptive_v3_eval_episodes_per_track}/track | "
                    f"heldout={','.join(workspace_adaptive_v3_holdout_tracks) or 'none'} | "
                    f"operator_lr_scale={workspace_adaptive_v3_learning_rate_scale:g} | "
                    f"temperature={'learned' if workspace_adaptive_v3_temperature_enabled else 'off'}"
                    f"(init={workspace_adaptive_v3_attention_temperature:g}) | "
                    f"hard_binding={workspace_adaptive_v3_straight_through_binding} | "
                    f"entity_destinations={workspace_adaptive_v3_entity_destinations} | "
                    f"split_context_norm={workspace_adaptive_v3_split_context_norm} | "
                    f"backbone_context={workspace_adaptive_v3_use_backbone_context} | "
                    f"teacher_forced_outputs={workspace_adaptive_v3_teacher_forced_operator_outputs} | "
                    f"balanced_op_loss={workspace_adaptive_v3_class_balanced_operator_loss} | "
                    f"compiled_operators={workspace_adaptive_v3_compile_operators}"
                )
        else:
            print(
                f"[{run_id}] WORKSPACE disabled | Selection-only split-graph run; "
                "no shared-slot writes or broadcast readback"
            )

    combiner_stage_kinds = getattr(
        getattr(rnn, "combiner_wrapper", None), "stage_kinds", None
    )  # set only for a hybrid ("<kind>+<kind>") split-graph combiner; None otherwise
    # v19: self-describing metadata for inference/ (capabilities + exact rebuild)
    extra_model_config = {
        "dataset_type": dataset_type,
        "dataset_name": dataset.name,
        "workspace_task_track": getattr(dataset, "task_track", None),
        "bf16": bool(bf16),
        "workspace_length_bucket_microbatches": int(workspace_length_bucket_microbatches),
        "workspace_track_homogeneous_batches": bool(
            getattr(dataset, "track_homogeneous_batches", False)
        ),
        "workspace_gnw_task_design_version": getattr(dataset, "gnw_task_design_version", None),
        "workspace_parallel_scan": bool(workspace_parallel_scan),
        "supported_dataset_types": [dataset_type],  # use ["*"] for a future multi-modal model
        "input_dim": INPUT_DIM,
        "output_dim": TRIPLE_DIM,
        "num_hidden_layers": getattr(rnn, "num_hidden_layers", None),
        "split_graph_num_blocks": split_graph_num_blocks,
        "split_graph_activation_checkpointing": split_graph_activation_checkpointing,
        "split_graph_headdim": split_graph_headdim,
        "split_graph_combine_reads": split_graph_combine_reads,
        "split_graph_combiner_mode": split_graph_combiner_mode,
        "split_graph_combiner_variant": split_graph_combiner_variant,
        "split_graph_combiner_num_blocks": split_graph_combiner_num_blocks,
        "split_graph_mamba_hparams": (
            dict(d_state=_sg_d_state, d_conv=_sg_d_conv, expand=_sg_expand)
            if split_graph_enabled
            else None
        ),
        "split_graph_cfc_kwargs": (
            dict(
                mode=CFC_MODE,
                backbone_units=CFC_BACKBONE_UNITS,
                backbone_layers=CFC_BACKBONE_LAYERS,
                backbone_dropout=CFC_BACKBONE_DROPOUT,
                activation=CFC_ACTIVATION,
                mixed_memory=CFC_MIXED_MEMORY,
                residual=CFC_RESIDUAL,
            )
            if split_graph_enabled
            else None
        ),
        "split_graph_combiner_cfc_multi_source_moe": split_graph_combiner_cfc_multi_source_moe,
        "split_graph_backbone_only": split_graph_backbone_only,
        "dnc_enabled": has_dnc,
        "stochastic_write_heads_enabled": stochastic_write_heads_enabled,
        "sgr_phase2_arm": sgr_phase2_arm,
        "sgr_phase2_signal": sgr_phase2_signal if sgr_phase2_arm is not None else None,
        "sgr_gate_eval_override": sgr_gate_eval_override if sgr_phase2_arm is not None else None,
        "sgr_phase4_dnc_write_salience": bool(sgr_dnc_write_salience),
        "sgr_phase4_workspace_write_salience": bool(sgr_workspace_write_salience),
        "sgr_prediction_error_signal": (
            None
            if not sgr_prediction_enabled
            else (
                "normalized-input-error"
                if getattr(dataset, "name", None) != "surprise-recall"
                else sgr_phase2_signal
            )
        ),
        "split_graph_moe_placement": split_graph_moe_placement,
        "split_graph_moe_backbone_block_isolation": split_graph_moe_backbone_block_isolation,
        "split_graph_moe_backbone_residual_scale": split_graph_moe_backbone_residual_scale,
        "dnc_read_variant": dnc_read_variant,
        "dnc_read_residual_scale": dnc_read_residual_scale,
        "dnc_read_residual_max_ratio": dnc_read_residual_max_ratio,
        "dnc_write_variant": dnc_write_variant,
        "dnc_write_observation_variance": dnc_write_observation_variance,
        "dnc_link_sharpness": dnc_link_sharpness,
        "dnc_allocation_topk": dnc_allocation_topk,
        "dnc_implementation": dnc_implementation,
        "dnc_compile_memory": dnc_compile_memory,
        "dnc_compute_precision": "fp32",
        "dnc_backward_trace": dnc_backward_trace,
        "batch_size": batch_size,
        "activation_offload_to_cpu": activation_offload_to_cpu,
        "activation_offload_cpu_budget_mb": activation_offload_cpu_budget_mb,
        "workspace_enabled": workspace_enabled,
        "workspace_num_slots": workspace_num_slots,
        "workspace_parallel_dense": workspace_parallel_dense,
        "workspace_block_index": workspace_block_index,
        "workspace_key_dim": workspace_key_dim,
        "workspace_scan_chunk": workspace_scan_chunk,
        "workspace_parallel_moe_feed": workspace_parallel_moe_feed,
        "modulation_route_code": modulation_route_code,
        "modulation_enabled": modulation_enabled,
        "modulation_targets": tuple(modulation_targets),
        "modulation_blocks": tuple(modulation_blocks),
        "modulation_source": modulation_source,
        "modulation_rank": modulation_rank,
        "modulation_alphas": dict(modulation_alphas or {}),
        "modulation_lambda": modulation_lambda,
        "modulation_temporal_lambda": modulation_temporal_lambda,
        "modulation_responsiveness_max_log_gain": modulation_responsiveness_max_log_gain,
        "modulation_responsiveness_lambda": modulation_responsiveness_lambda,
        "modulation_meta_responsiveness": nm_responsiveness_enabled,
        "modulation_alpha_warmup_steps": modulation_alpha_warmup_steps,
        "workspace_adaptive_v3_enabled": workspace_adaptive_v3_enabled,
        "workspace_adaptive_v4_enabled": workspace_adaptive_v4_enabled,
        "workspace_adaptive_v3_rank": workspace_adaptive_v3_rank,
        "workspace_adaptive_v3_usage_floor_weight": workspace_adaptive_v3_usage_floor_weight,
        "workspace_adaptive_v3_readback_consistency_weight": workspace_adaptive_v3_readback_consistency_weight,
        "workspace_adaptive_v3_attention_temperature": workspace_adaptive_v3_attention_temperature,
        "workspace_adaptive_v3_temperature_enabled": workspace_adaptive_v3_temperature_enabled,
        "workspace_adaptive_v3_straight_through_binding": workspace_adaptive_v3_straight_through_binding,
        "workspace_adaptive_v3_entity_destinations": workspace_adaptive_v3_entity_destinations,
        "workspace_adaptive_v3_split_context_norm": workspace_adaptive_v3_split_context_norm,
        "workspace_adaptive_v3_use_backbone_context": workspace_adaptive_v3_use_backbone_context,
        "workspace_adaptive_v3_teacher_forced_operator_outputs": workspace_adaptive_v3_teacher_forced_operator_outputs,
        "workspace_adaptive_v3_class_balanced_operator_loss": workspace_adaptive_v3_class_balanced_operator_loss,
        "workspace_adaptive_v3_compile_operators": workspace_adaptive_v3_compile_operators,
        "workspace_adaptive_v3_distillation": workspace_adaptive_v3_distillation,
        "workspace_adaptive_v3_teacher_weight": workspace_adaptive_v3_teacher_weight,
        "workspace_adaptive_v3_teacher_anneal_steps": workspace_adaptive_v3_teacher_anneal_steps,
        "workspace_adaptive_v3_teacher_min_weight": workspace_adaptive_v3_teacher_min_weight,
        "workspace_adaptive_v3_teacher_accuracy_threshold": workspace_adaptive_v3_teacher_accuracy_threshold,
        "workspace_adaptive_v3_feature_off_probability": workspace_adaptive_v3_feature_off_probability,
        "workspace_adaptive_v3_feature_off_tracks": tuple(workspace_adaptive_v3_feature_off_tracks),
        "workspace_adaptive_v3_always_feature_off_tracks": tuple(
            workspace_adaptive_v3_always_feature_off_tracks
        ),
        "workspace_adaptive_v3_holdout_tracks": tuple(workspace_adaptive_v3_holdout_tracks),
        "workspace_adaptive_v3_eval_episodes_per_track": workspace_adaptive_v3_eval_episodes_per_track,
        "workspace_adaptive_v3_learning_rate_scale": workspace_adaptive_v3_learning_rate_scale,
        "workspace_adaptive_v3_logit_diagnostics": workspace_adaptive_v3_logit_diagnostics,
        "workspace_compile_recurrence": workspace_compile_recurrence,
        "workspace_token_id_input": workspace_token_id_input,
        "workspace_teacher_forced_answers": workspace_teacher_forced_answers,
        "workspace_entity_keyed_writes": workspace_entity_keyed_writes,
        "workspace_permutation_transactional": workspace_permutation_transactional,
        "workspace_state_loss_weight": workspace_state_loss_weight,
        "workspace_nth_farthest_exact_readout": workspace_nth_farthest_exact_readout,
        "workspace_nth_farthest_vector_loss_weight": workspace_nth_farthest_vector_loss_weight,
        "workspace_retrieval_exact_readout": workspace_retrieval_exact_readout,
        "workspace_retrieval_value_loss_weight": workspace_retrieval_value_loss_weight,
        "workspace_key_match_threshold": workspace_key_match_threshold,
        "workspace_no_selection": workspace_no_selection,
        "workspace_reset_each_step": workspace_reset_each_step,
        "workspace_train_mode": workspace_train_mode,
        "workspace_gate_variant": workspace_gate_variant,
        "workspace_train_scope": workspace_train_scope,
        "workspace_bistable_selection_scale": workspace_bistable_selection_scale,
        "workspace_bistable_noise_scale": workspace_bistable_noise_scale,
        "workspace_bistable_gradient_mode": workspace_bistable_gradient_mode,
        "workspace_bptt_horizon": workspace_bptt_horizon,
        "workspace_reconsideration_enabled": workspace_reconsideration_enabled,
        "workspace_reconsideration_surprise_threshold": (
            workspace_reconsideration_surprise_threshold
        ),
        "workspace_reconsideration_trigger_mode": (workspace_reconsideration_trigger_mode),
        "workspace_write_to_kv": workspace_write_to_kv,
        "workspace_kv_read_scale": workspace_kv_read_scale,
        "workspace_bistable_deterministic": workspace_bistable_deterministic,
        "workspace_stability_max_activation": workspace_stability_max_activation,
    }
    if workspace_adaptive_enabled:
        extra_model_config["workspace_adaptive_enabled"] = True
    extra_model_config.update(
        {
            "neuromod_mode": nm_run_tag,
            "neuromod_range": float(neuromod_range),
            "neuromod_every": int(neuromod_every),
            "neuromod_slew": float(neuromod_slew),
            "neuromod_clip_rate_threshold": float(neuromod_clip_rate_threshold),
            "neuromod_groups": tuple(neuromod_groups),
            "neuromod_seed": int(neuromod_seed),
            "neuromod_consolidation_lambda": float(neuromod_consolidation_lambda),
            "neuromod_loss_outlier_gating": bool(neuromod_loss_outlier_gating),
            "neuromod_prediction_error_gating": bool(neuromod_prediction_error_gating),
            "neuromod_gate_kappa": float(neuromod_gate_kappa),
            "neuromod_prediction_beta": float(neuromod_prediction_beta),
            "neuromod_combine": tuple(sorted(neuromod_arms)),
            "eval_earlier_lessons": bool(eval_earlier_lessons),
            "neuromod_retention_control": bool(neuromod_retention_control),
        }
    )
    if workspace_semantic_entity_count != 64:
        extra_model_config["workspace_semantic_entity_count"] = int(workspace_semantic_entity_count)
    if workspace_allocator:
        extra_model_config["workspace_allocator"] = True
    if getattr(dataset, "task_track", None) in _dev_lexicon.STAGE3_TRACKS:
        extra_model_config["workspace_stage3_manifest_sha256"] = _dev_lexicon.manifest_sha256()
        extra_model_config["workspace_lexicon_mode"] = workspace_lexicon_mode
        extra_model_config["workspace_lexical_family"] = workspace_lexical_family
        extra_model_config["workspace_lexical_unkeyed"] = bool(workspace_lexical_unkeyed)
    if getattr(dataset, "task_track", None) in _lang_text.LANG_TRACK_NAMES:
        extra_model_config["workspace_lang_manifest_sha256"] = _lang_text.manifest_sha256()
        tokenizer_hash_fn = getattr(_lang_text, "tokenizer_sha256", None)
        tokenizer_hash = tokenizer_hash_fn() if callable(tokenizer_hash_fn) else None
        if tokenizer_hash is None:
            # Older copies of _lang_text expose the tokenizer and manifest but
            # predate the small tokenizer metadata helpers. Keep checkpoint
            # creation compatible with those source checkouts.
            tokenizer_data_dir = getattr(_lang_text, "DATA_DIR", None)
            tokenizer_model_path = (
                os.path.join(str(tokenizer_data_dir), "spm.model")
                if tokenizer_data_dir is not None
                else None
            )
            if tokenizer_model_path and os.path.isfile(tokenizer_model_path):
                with open(tokenizer_model_path, "rb") as tokenizer_model_file:
                    tokenizer_hash = hashlib.sha256(tokenizer_model_file.read()).hexdigest()
        if tokenizer_hash is not None:
            extra_model_config["workspace_lang_tokenizer_sha256"] = tokenizer_hash
        tokenizer_vocab_fn = getattr(_lang_text, "tokenizer_vocab_size", None)
        tokenizer_vocab_size: int
        if callable(tokenizer_vocab_fn):
            tokenizer_vocab_size = int(tokenizer_vocab_fn())
        else:
            tokenizer_fn = getattr(_lang_text, "tokenizer", None)
            tokenizer_obj = tokenizer_fn() if callable(tokenizer_fn) else None
            tokenizer_vocab_size_value = getattr(tokenizer_obj, "text_size", None)
            if tokenizer_vocab_size_value is None:
                tokenizer_vocab_size = int(dataset.input_dim) - int(
                    getattr(_lang_text, "TEXT_BASE", 0)
                )
            else:
                tokenizer_vocab_size = int(tokenizer_vocab_size_value)
        extra_model_config["workspace_lang_tokenizer_vocab_size"] = tokenizer_vocab_size
        if workspace_slot_readout:
            _slot_columns = dataset.slot_text_columns()
            _slot_manifest = ",".join(str(int(token)) for token in _slot_columns).encode("ascii")
            extra_model_config["workspace_slot_readout"] = True
            extra_model_config["workspace_slot_text_columns_count"] = len(_slot_columns)
            extra_model_config["workspace_slot_text_columns_sha256"] = hashlib.sha256(
                _slot_manifest
            ).hexdigest()
            extra_model_config["workspace_slot_pointer_supervision"] = bool(
                workspace_key_value_loss_weight > 0
            )
    if workspace_adaptive_v2_enabled:
        extra_model_config["workspace_adaptive_v2_enabled"] = True
        extra_model_config["workspace_adaptive_v2_num_skills"] = workspace_adaptive_v2_num_skills
        extra_model_config["workspace_adaptive_v2_mi_weight"] = workspace_adaptive_v2_mi_weight
    if workspace_semantic_entity_addressing:
        extra_model_config["workspace_semantic_entity_addressing"] = True
    if workspace_permutation_transactional:
        extra_model_config["workspace_permutation_transactional"] = True
    if workspace_nth_farthest_exact_readout:
        extra_model_config["workspace_nth_farthest_exact_readout"] = True
    if workspace_retrieval_exact_readout:
        extra_model_config["workspace_retrieval_exact_readout"] = True
    if workspace_attentional_cue_readout:
        extra_model_config["workspace_attentional_cue_readout"] = True
    if workspace_rule_feedback_update:
        extra_model_config["workspace_rule_feedback_update"] = True
    if workspace_no_report_confidence_readout:
        extra_model_config["workspace_no_report_confidence_readout"] = True
    if workspace_masked_prime_trace:
        extra_model_config["workspace_masked_prime_trace"] = True
    if workspace_key_value_loss_weight > 0:
        extra_model_config["workspace_key_value_loss_weight"] = float(
            workspace_key_value_loss_weight
        )
    if language_induction_binding_loss_weight > 0 and getattr(dataset, "_lang_ready", False):
        extra_model_config["language_induction_binding_loss_weight"] = float(
            language_induction_binding_loss_weight
        )
    if workspace_operation_executor:
        extra_model_config["workspace_operation_executor"] = True
    if sgr_prediction_enabled:
        extra_model_config["sgr_prediction_decoder_enabled"] = True
        extra_model_config["sgr_prediction_loss_weight"] = float(sgr_prediction_loss_weight)
        extra_model_config["sgr_prediction_decoder_objective"] = (
            "categorical-next-token"
            if getattr(dataset, "name", None) == "surprise-recall"
            else "normalized-input-vector"
        )
        extra_model_config["sgr_prediction_decoder_input_size"] = int(dataset.input_dim)
    controller_model_config: dict[str, Any] = {}
    if controller == "mamba":
        controller_model_config = {
            "mamba_d_state": MAMBA_D_STATE,
            "mamba_d_conv": MAMBA_D_CONV,
            "mamba_expand": MAMBA_EXPAND,
        }
    elif controller == "mamba2":
        controller_model_config = {
            "mamba2_d_state": MAMBA2_D_STATE,
            "mamba2_d_conv": MAMBA2_D_CONV,
            "mamba2_expand": MAMBA2_EXPAND,
            "mamba2_headdim": MAMBA2_HEADDIM,
            "mamba2_ngroups": MAMBA2_NGROUPS,
        }
    elif controller == "mamba3":
        controller_model_config = {
            "mamba3_d_state": MAMBA3_D_STATE,
            "mamba3_expand": MAMBA3_EXPAND,
            "mamba3_headdim": MAMBA3_HEADDIM,
            "mamba3_rope_fraction": MAMBA3_ROPE_FRACTION,
        }
    elif controller == "cfc":
        controller_model_config = {
            "cfc_mode": CFC_MODE,
            "cfc_backbone_units": CFC_BACKBONE_UNITS,
            "cfc_backbone_layers": CFC_BACKBONE_LAYERS,
            "cfc_backbone_dropout": CFC_BACKBONE_DROPOUT,
            "cfc_activation": CFC_ACTIVATION,
            "cfc_mixed_memory": CFC_MIXED_MEMORY,
            "cfc_residual": CFC_RESIDUAL,
        }
    elif "+" in controller:
        controller_model_config = {
            "mamba_d_state": MAMBA_D_STATE,
            "mamba_d_conv": MAMBA_D_CONV,
            "mamba_expand": MAMBA_EXPAND,
            "mamba2_d_state": MAMBA2_D_STATE,
            "mamba2_d_conv": MAMBA2_D_CONV,
            "mamba2_expand": MAMBA2_EXPAND,
            "mamba2_headdim": MAMBA2_HEADDIM,
            "mamba2_ngroups": MAMBA2_NGROUPS,
            "mamba3_d_state": MAMBA3_D_STATE,
            "mamba3_expand": MAMBA3_EXPAND,
            "mamba3_headdim": MAMBA3_HEADDIM,
            "mamba3_rope_fraction": MAMBA3_ROPE_FRACTION,
            "cfc_mode": CFC_MODE,
            "cfc_backbone_units": CFC_BACKBONE_UNITS,
            "cfc_backbone_layers": CFC_BACKBONE_LAYERS,
            "cfc_backbone_dropout": CFC_BACKBONE_DROPOUT,
            "cfc_activation": CFC_ACTIVATION,
            "cfc_mixed_memory": CFC_MIXED_MEMORY,
            "cfc_residual": CFC_RESIDUAL,
            "hybrid_cfc_num_blocks": HYBRID_CFC_NUM_BLOCKS,
        }
    memory_model_config = (
        {
            "memory_type": memory_type,
            "memory_heads": memory_heads,
            "memory_dk": memory_dk,
            "memory_dv": memory_dv,
            "memory_read_lag": memory_read_lag,
            "memory_topk": memory_topk,
            "memory_position": memory_position,
            "delta_gate": delta_gate,
            "delta_chunk": delta_chunk,
            "delta_use_fla": delta_use_fla,
        }
        if memory_type != "dnc"
        else {}
    )
    extra_model_config.update(memory_model_config)
    if inter_layer_memory_enabled:
        extra_model_config["memory_inter_layer_read"] = True
        extra_model_config["memory_inter_layer_read_scale"] = memory_inter_layer_read_scale
    if memory_inter_layer_read_every_block:
        extra_model_config["memory_inter_layer_read_every_block"] = True
    expected_resume_model_config: dict[str, Any] = {
        "input_size": INPUT_DIM,
        "hidden_size": hidden_size,
        "num_hidden_layers": getattr(rnn, "num_hidden_layers", None),
        "nr_cells": rnn.memories[0].nr_cells,
        "cell_size": cell_size,
        "read_heads": read_heads,
        "controller_type": controller,
        "link_matrix_mode": link_matrix_mode,
        "link_matrix_topk": link_matrix_topk,
        "dynamic_n_mode": dynamic_n_mode,
        "moe_enabled": moe_enabled,
        "moe_num_experts": moe_num_experts,
        "moe_expert_dim": moe_expert_dim,
        "moe_capacity_factor": moe_capacity_factor,
        "moe_load_balance_alpha": moe_load_balance_alpha,
        "moe_top_k": moe_top_k,
        "split_graph_enabled": split_graph_enabled,
        "split_graph_backbone_only": split_graph_backbone_only,
        "split_graph_variant": split_graph_variant,
        **memory_model_config,
        **controller_model_config,
        **extra_model_config,
    }

    if link_matrix_mode != "dense":
        patch_link_matrix(rnn, mode=link_matrix_mode, topk=link_matrix_topk)
        topk_note = f" topk={link_matrix_topk}" if link_matrix_mode == "sparse_topk" else ""
        print(
            f"[{run_id}] link_matrix_mode={link_matrix_mode}{topk_note} -- "
            f"Static Option 1 applied to rnn.memories."
        )

    output_proj = nn.Linear(
        hidden_size if not has_dnc else INPUT_DIM,
        TRIPLE_DIM,
    ).to(device)
    dataset.set_output_proj(output_proj)
    sgr_prediction_decoder = (
        (
            SurprisePredictionHead(hidden_size, INPUT_DIM)
            if getattr(dataset, "name", None) == "surprise-recall"
            else CausalInputPredictionHead(hidden_size, int(dataset.input_dim))
        ).to(device)
        if sgr_prediction_enabled
        else None
    )
    if isinstance(rnn, SurpriseRecallBackboneOnly):
        rnn.set_prediction_decoder(sgr_prediction_decoder)
    elif isinstance(rnn, SplitGraphDNC) and sgr_phase4_enabled:
        rnn.set_sgr_prediction_decoder(sgr_prediction_decoder, sgr_phase2_signal)
    if workspace_train_scope == "gate" and not segment_diagnostics_enabled:
        raise ValueError("Phase 4 gate-only stability checks require segment diagnostics")
    segment_diagnostics = SegmentDiagnostics(
        rnn,
        enabled=segment_diagnostics_enabled,
        activation_absmax_limit=(
            workspace_stability_max_activation if workspace_train_scope == "gate" else None
        ),
    )
    if workspace_train_scope == "gate" and isinstance(rnn, SplitGraphDNC):
        # PyTorch's Module __setattr__ typing only accepts parameters, buffers,
        # and submodules; this runtime diagnostic hook is a plain callback.
        rnn._initium_segment_observer = segment_diagnostics.observe_tensor  # type: ignore[assignment]  # fmt: skip
    segment_diagnostics.add_module(output_proj, "task_output")
    if segment_diagnostics_enabled and isinstance(rnn, SplitGraphDNC):
        combiner = rnn.combiner_wrapper
        if combiner is not None and hasattr(combiner, "in_adapter"):
            segment_diagnostics.add_module(combiner.in_adapter, "controller.cfc.in_adapter")
            for index, adapter in enumerate(getattr(combiner, "source_in_adapters", None) or ()):
                segment_diagnostics.add_module(adapter, f"controller.cfc.source_adapter.{index}")
            for index, block in enumerate(getattr(combiner, "blocks", ())):
                cfc_cell = getattr(block, "cfc", None)
                if isinstance(cfc_cell, nn.Module):
                    segment_diagnostics.add_module(cfc_cell, f"controller.cfc.cell.{index}")
    moe_layer_ids = {id(layer) for layer in getattr(rnn, "moe_layers", [])}
    for module_name, module in rnn.named_modules():
        if id(module) in moe_layer_ids:
            module.diagnostic_name = module_name or type(module).__name__
    moe_diagnostic_modules = tuple(
        module for module in rnn.modules() if isinstance(module, SwitchMoE)
    )
    for module in moe_diagnostic_modules:
        # Detailed routing summaries are consumed at the regular log cadence;
        # auxiliary routing loss remains active on every step.
        module.set_diagnostics_enabled(False)
    workspace_telemetry_enabled = bool(
        isinstance(rnn, SplitGraphDNC)
        and rnn.workspace is not None
        and (workspace_reconsideration_enabled or sgr_workspace_write_salience)
    )
    workspace_telemetry_log_file: TextIO | None = None
    workspace_telemetry_log_writer: Any | None = None
    if workspace_telemetry_enabled and not eval_only:
        workspace_telemetry_log_path = os.path.join(
            LOG_DIR, f"run_{run_id}_workspace_telemetry.csv"
        )
        telemetry_log_has_rows = os.path.isfile(workspace_telemetry_log_path) and (
            os.path.getsize(workspace_telemetry_log_path) > 0
        )
        workspace_telemetry_log_file = open(
            workspace_telemetry_log_path, "a" if resuming else "w", newline=""
        )
        workspace_telemetry_log_writer = csv.writer(workspace_telemetry_log_file)
        if not resuming or not telemetry_log_has_rows:
            workspace_telemetry_log_writer.writerow(
                [
                    "step",
                    "lesson",
                    "window_steps",
                    "reconsideration_trigger_mode",
                    "eligible_slots",
                    "triggered_slots",
                    "trigger_rate",
                    "changed_slots",
                    "changed_given_trigger",
                    "changed_of_eligible",
                    "state_delta_rms",
                    "prediction_error_mean",
                    "reconsideration_error_ema_mean",
                    "write_salience_weight_rms",
                    "write_salience_weight_absmax",
                    "write_salience_bias_rms",
                ]
            )
    if isinstance(rnn, SplitGraphDNC) and rnn.workspace is not None:
        # Phase 4 telemetry is required to interpret these interventions, so
        # collect workspace-only diagnostics whenever either consumer is active
        # even if the broader MoE diagnostics are disabled.
        rnn.workspace.set_diagnostics_enabled(
            moe_diagnostics_enabled or workspace_telemetry_enabled
        )
        rnn.workspace_bistable_deterministic = workspace_bistable_deterministic
        if workspace_train_scope == "gate":
            # PyTorch's Module __setattr__ typing rejects runtime callback hooks.
            rnn.workspace._initium_recurrent_state_observer = (
                segment_diagnostics.observe_recurrent_state  # type: ignore[assignment]
            )  # fmt: skip

    def emit_failure_diagnostics(channel: str, *, include_gradients: bool = False) -> None:
        segment_diagnostics.emit(channel, include_gradients=include_gradients)
        if dnc_backward_trace and split_graph_enabled:
            memory_diag = rnn.memories[0].pop_numerical_diagnostics()
            if memory_diag:
                print(
                    f"[dnc-numerics:{channel}] "
                    + " ".join(f"{name}={value:.4g}" for name, value in memory_diag.items())
                )
        if moe_enabled and moe_diagnostics_enabled:
            _, failure_moe_diag = pop_total_moe_aux_loss(rnn.moe_layers, include_diagnostics=True)
            reports = _format_moe_layer_reports(failure_moe_diag)
            if reports:
                print(f"[moe-diag:{channel}] " + " | ".join(reports))

    def report_bistable_evaluation(mode: str) -> None:
        if not (
            workspace_gate_variant == "bistable"
            and isinstance(rnn, SplitGraphDNC)
            and rnn.workspace is not None
        ):
            return
        diagnostics = rnn.workspace.consume_bistable_diagnostics()
        if not diagnostics or diagnostics["gate_candidate_count"].item() == 0:
            print(f"[{run_id}] [bistable:{mode}] no valid gate candidates were recorded")
            return
        histogram = ",".join(f"{value:.3f}" for value in diagnostics["gate_histogram"].tolist())
        writers = ",".join(f"{value:.3f}" for value in diagnostics["writer_frequency"].tolist())
        print(
            f"[{run_id}] [bistable:{mode}] p_mean="
            f"{diagnostics['gate_probability_mean'].item():.3f} "
            f"low/mid/high="
            f"{diagnostics['gate_low_frac'].item():.1%}/"
            f"{diagnostics['gate_mid_frac'].item():.1%}/"
            f"{diagnostics['gate_high_frac'].item():.1%} "
            f"commit_freq={diagnostics['write_frequency'].item():.1%} "
            f"selection_peak={diagnostics['selection_strength_mean'].item():.3f} "
            f"probability_histogram_10bin={histogram} "
            f"writer_frequency={writers}"
        )

    def format_bistable_forward_debug() -> str:
        if not workspace_bistable_debug or not isinstance(rnn, SplitGraphDNC):
            return ""
        if rnn.workspace is None:
            return ""
        diagnostics = rnn.workspace.last_diagnostics()
        fields = [
            (key.removeprefix("debug_"), value)
            for key, value in diagnostics.items()
            if key.startswith("debug_")
        ]
        fields.extend(
            (f"workspace_{key}", diagnostics[key])
            for key in (
                "slot_rms",
                "broadcast_to_specialist_ratio",
                "write_gate_mean",
                "read_gate",
            )
            if key in diagnostics
        )
        if not fields:
            return ""
        values = torch.stack([value.detach().float() for _, value in fields]).cpu().tolist()
        return " ".join(f"{name}={value:.3g}" for (name, _), value in zip(fields, values))

    def report_bistable_nonfinite(step_index: int, forward_debug: str, gradient_debug: str) -> None:
        if not workspace_bistable_debug:
            return
        print(
            f"[{run_id}] [bistable-debug:failure] step={step_index} "
            f"forward[{forward_debug or 'unavailable'}] "
            f"raw_gradients[{gradient_debug or 'unavailable'}]"
        )

    # Install Gaussian write heads BEFORE building the optimizer, so their
    # parameters are included in optimizer.parameters(). For KV, the head
    # replaces only the stored-value projection; queries and keys remain
    # deterministic. Its mean starts from the original Linear, and beta=0
    # keeps sampling disabled for the deterministic control.
    if not stochastic_write_heads_enabled:
        # Phase 2's dedicated backbone-only model has no DNC Memory modules;
        # the general split-graph backbone-only and delta-memory paths also
        # keep the shared training/checkpoint code's head list empty.
        stochastic_heads: list[Any] = []
    elif has_dnc and split_graph_enabled and dnc_write_variant == "kanerva-closed-form":
        # The Bayesian update consumes a deterministic observation from the
        # DNC write-value projection. Sampling a stochastic write head here
        # would make uncertainty sampling a second, confounded write change.
        stochastic_heads = []
    else:
        stochastic_heads = install_stochastic_write_heads(
            rnn, device=device, sample=(beta_target > 0.0)
        )

    if workspace_enabled and workspace_train_mode == "frozen":
        for parameter in rnn.parameters():
            parameter.requires_grad_(False)
        assert isinstance(rnn, SplitGraphDNC) and rnn.workspace is not None
        if workspace_train_scope == "gate":
            gate_parameters = (
                rnn.workspace.bistable_gate_parameters()
                if workspace_gate_variant == "bistable"
                else list(rnn.workspace.write_gate.parameters())
            )
            if rnn.workspace.prediction_error_to_write_gate is not None:
                gate_parameters = [
                    *gate_parameters,
                    *rnn.workspace.prediction_error_to_write_gate.parameters(),
                ]
            for parameter in gate_parameters:
                parameter.requires_grad_(True)
        else:
            for parameter in rnn.workspace.parameters():
                parameter.requires_grad_(True)
            if rnn.workspace_adaptive is not None:
                for parameter in rnn.workspace_adaptive.parameters():
                    parameter.requires_grad_(True)
            if rnn.workspace_kv_memory is not None:
                for parameter in rnn.workspace_kv_memory.parameters():
                    parameter.requires_grad_(True)
        for parameter in output_proj.parameters():
            parameter.requires_grad_(False)
    trainable_named_parameters = [
        (f"rnn.{name}", parameter)
        for name, parameter in rnn.named_parameters()
        if parameter.requires_grad
    ] + [
        (f"output_proj.{name}", parameter)
        for name, parameter in output_proj.named_parameters()
        if parameter.requires_grad
    ]
    if sgr_prediction_decoder is not None:
        trainable_named_parameters.extend(
            (f"sgr_prediction_decoder.{name}", parameter)
            for name, parameter in sgr_prediction_decoder.named_parameters()
            if parameter.requires_grad
        )
    trainable_parameters = [parameter for _, parameter in trainable_named_parameters]
    if not trainable_parameters:
        raise ValueError("training configuration has no trainable parameters")
    if (
        workspace_enabled
        and workspace_train_mode == "frozen"
        and workspace_train_scope == "gate"
        and workspace_gate_variant in ("continuous", "bistable")
    ):
        gate_prefix = (
            "rnn.workspace.bistable_gate."
            if workspace_gate_variant == "bistable"
            else "rnn.workspace.write_gate."
        )
        unexpected_trainable = [
            name for name, _ in trainable_named_parameters if not name.startswith(gate_prefix)
        ]
        if unexpected_trainable:
            raise RuntimeError(
                "Frozen gate-only training has parameters outside the selected write gate: "
                + ", ".join(unexpected_trainable)
            )
    fused_optimizer_enabled = bool(device.type == "cuda")
    _bb_wd = BACKBONE_WD
    _wd_ids = {
        id(p)
        for n, p in trainable_named_parameters
        if _bb_wd > 0
        and ".backbone.blocks." in n
        and ".mixer." in n
        and n.endswith(".weight")
        and p.ndim == 2  # in/x/dt/out_proj only; excludes conv1d, norms, biases, A_log, D
    }

    group_static_lr = {
        "backbone": 1.0,
        "moe": 1.0,
        "workspace": float(workspace_lr_scale if workspace_parallel_dense else 1.0),
        "modulation": float(modulation_lr_scale if modulation_enabled else 1.0),
        "task_head": 1.0,
        "adaptive_v3": float(workspace_adaptive_v3_learning_rate_scale),
    }
    _parameter_group_map: dict[tuple[str, float], dict[str, Any]] = {}
    for name, parameter in trainable_named_parameters:
        nm_group = assign_group(name)
        weight_decay = _bb_wd if id(parameter) in _wd_ids else 0.0
        key = (nm_group, weight_decay)
        group = _parameter_group_map.setdefault(
            key,
            {
                "params": [],
                "weight_decay": weight_decay,
                "nm_group": nm_group,
                "lr_multiplier": group_static_lr[nm_group],
            },
        )
        group["params"].append(parameter)
    parameter_groups = list(_parameter_group_map.values())
    # Preserve the pre-neuromodulator optimizer layout for `off` runs. This
    # keeps old optimizer checkpoints loadable while the shared name helper
    # still supplies labels for the new signal-driven groups.
    _legacy_parameter_groups: list[dict[str, Any]] = []
    if workspace_adaptive_v3_enabled:
        _v3_params = [p for n, p in trainable_named_parameters if assign_group(n) == "adaptive_v3"]
        _v3_ids = {id(p) for p in _v3_params}
        _base_params = [p for p in trainable_parameters if id(p) not in _v3_ids]
        if _base_params:
            _legacy_parameter_groups.append({"params": _base_params, "lr_multiplier": 1.0})
        if _v3_params:
            _legacy_parameter_groups.append(
                {"params": _v3_params, "lr_multiplier": workspace_adaptive_v3_learning_rate_scale}
            )
    else:
        _legacy_parameter_groups = [
            {
                "params": [p for p in trainable_parameters if id(p) in _wd_ids],
                "weight_decay": _bb_wd,
            },
            {
                "params": [p for p in trainable_parameters if id(p) not in _wd_ids],
                "weight_decay": 0.0,
            },
        ]
        _legacy_parameter_groups = [g for g in _legacy_parameter_groups if g["params"]]
    if workspace_parallel_dense and workspace_lr_scale != 1.0:
        _workspace_ids = {id(p) for p in rnn.parallel_workspace.parameters()}
        for _group in list(_legacy_parameter_groups):
            _workspace_params = [p for p in _group["params"] if id(p) in _workspace_ids]
            if _workspace_params:
                _group["params"] = [p for p in _group["params"] if id(p) not in _workspace_ids]
                _legacy_parameter_groups.append(
                    {
                        **{k: v for k, v in _group.items() if k != "params"},
                        "params": _workspace_params,
                        "lr_multiplier": float(_group.get("lr_multiplier", 1.0))
                        * workspace_lr_scale,
                    }
                )
    if modulation_enabled and modulation_lr_scale != 1.0:
        _modulation_ids = {id(p) for p in rnn.modulation_head.parameters()}
        for _group in list(_legacy_parameter_groups):
            _modulation_params = [p for p in _group["params"] if id(p) in _modulation_ids]
            if _modulation_params:
                _group["params"] = [p for p in _group["params"] if id(p) not in _modulation_ids]
                _legacy_parameter_groups.append(
                    {
                        **{k: v for k, v in _group.items() if k != "params"},
                        "params": _modulation_params,
                        "lr_multiplier": float(_group.get("lr_multiplier", 1.0))
                        * modulation_lr_scale,
                    }
                )
    _name_by_id = {id(p): n for n, p in trainable_named_parameters}
    for _group in _legacy_parameter_groups:
        _group.setdefault("lr_multiplier", 1.0)
        _group["nm_group"] = (
            assign_group(_name_by_id[id(_group["params"][0])]) if _group["params"] else "backbone"
        )
    if _wd_ids:
        print(f"[{run_id}] AdamW backbone mixer weight decay={_bb_wd:g} on {len(_wd_ids)} tensors")
    optimizer_kwargs: dict[str, Any] = (
        {"lr": LR, "fused": True} if fused_optimizer_enabled else {"lr": LR}
    )
    if nm_controller_mode == "off":
        parameter_groups = _legacy_parameter_groups
    if workspace_adaptive_v3_enabled:
        for _group in parameter_groups:
            # The legacy V3 optimizer is Adam (no weight decay), even though
            # the corresponding non-V3 optimizer is AdamW.
            _group["weight_decay"] = 0.0
        try:
            optimizer = torch.optim.Adam(parameter_groups, **optimizer_kwargs)
        except (TypeError, RuntimeError) as exc:
            if not fused_optimizer_enabled:
                raise
            print(f"[{run_id}] fused Adam unavailable ({exc}); using standard Adam")
            optimizer_kwargs = {"lr": LR}
            fused_optimizer_enabled = False
            optimizer = torch.optim.Adam(parameter_groups, **optimizer_kwargs)
    else:
        try:
            optimizer = torch.optim.AdamW(parameter_groups, **optimizer_kwargs)
        except (TypeError, RuntimeError) as exc:
            if not fused_optimizer_enabled:
                raise
            print(f"[{run_id}] fused Adam unavailable ({exc}); using standard Adam")
            optimizer_kwargs = {"lr": LR}
            fused_optimizer_enabled = False
            optimizer = torch.optim.AdamW(parameter_groups, **optimizer_kwargs)
    # Option 3 (Concept 24/LB-17): multi-axis efficiency accounting.
    # param_count is fixed for the life of this run -- static Option 2's
    # nr_cells resize never changes it (every Memory sublayer is sized by
    # cell_size/read_heads/input_size, never nr_cells, per the Option-2
    # analysis) -- so this is a one-time computation, not per-step.
    param_count = sum(p.numel() for p in rnn.parameters()) + sum(
        p.numel() for p in output_proj.parameters()
    )
    if sgr_prediction_decoder is not None:
        param_count += sum(p.numel() for p in sgr_prediction_decoder.parameters())

    neuromodulator = Neuromodulator(
        groups=list(neuromod_groups),
        r=neuromod_range,
        update_every=neuromod_every,
        slew=neuromod_slew,
        clipped_rate_threshold=neuromod_clip_rate_threshold,
        mode=nm_controller_mode,
        seed=seed if neuromod_seed == 0 else neuromod_seed,
    )
    neuromod_log_path = os.path.join(LOG_DIR, f"run_{run_id}_neuromod.csv")
    neuromod_log_file = open(neuromod_log_path, "a" if resuming else "w", newline="")
    neuromod_log_writer = csv.writer(neuromod_log_file)
    if not resuming or os.path.getsize(neuromod_log_path) == 0:
        neuromod_log_writer.writerow(
            [
                "step",
                "lesson",
                "group",
                "multiplier",
                "effective_lr",
                "loss_fast",
                "loss_slow",
                "gn_ema",
            ]
        )
    consolidation_params = {
        name: parameter
        for name, parameter in trainable_named_parameters
        if assign_group(name) in ("backbone", "modulation")
    }
    consolidation_importance = (
        {
            name: torch.zeros_like(parameter, memory_format=torch.preserve_format)
            for name, parameter in consolidation_params.items()
        }
        if nm_consolidation_enabled
        else {}
    )
    consolidation_anchor: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    # Mamba and the rest of the backbone must also run outside autocast when
    # diagnosing FP16 instability. Workspace internals already promote several
    # operations to FP32, which does not protect the backbone's recurrent path.
    amp_enabled = USE_AMP and device.type == "cuda" and not fp32
    amp_dtype = torch.bfloat16 if bf16 else torch.float16
    workspace_amp_stability = bool(amp_enabled and workspace_enabled and not bf16)
    workspace_amp_init_scale = 16.0 if workspace_amp_stability else AMP_INIT_SCALE
    workspace_amp_growth_interval = 100_000 if workspace_amp_stability else 2_000
    kl_on = bool(stochastic_heads) and stochastic_heads[0].sample
    print(
        f"[{run_id}] params {param_count} | kl_terms={'on' if kl_on else 'off'} | "
        f"amp={'bf16' if amp_enabled and bf16 else 'fp16' if amp_enabled else 'off'} | "
        f"optimizer=Adam{'-fused' if fused_optimizer_enabled else ''}"
    )
    if fp32:
        print(f"[{run_id}] full FP32 mode: CUDA autocast and GradScaler disabled")
    if bf16:
        print(
            f"[{run_id}] BF16 autocast enabled; workspace math remains FP32 and GradScaler is disabled"
        )
    if finite_check_interval > 1:
        print(
            f"[{run_id}] NaN/Inf tensor scans every {finite_check_interval} steps; "
            "gradient norm is still validated every optimizer step"
        )
    if workspace_amp_stability:
        print(
            f"[{run_id}] workspace AMP stability: FP16 GradScaler starts at "
            f"{workspace_amp_init_scale:g} with growth_interval="
            f"{workspace_amp_growth_interval} (dynamic backoff remains active)"
        )
    if sgr_prediction_decoder is not None:
        if sgr_phase2_arm is not None:
            decoder_phase_label = "Phase 2"
        elif sgr_phase4_enabled:
            decoder_phase_label = "Phase 4"
        else:
            decoder_phase_label = "Phase 1"
        print(
            f"[{run_id}] causal prediction {decoder_phase_label} decoder enabled | "
            "pred_loss_weight="
            f"{sgr_prediction_loss_weight:g} | objective="
            f"{'categorical next-token' if isinstance(sgr_prediction_decoder, SurprisePredictionHead) else 'normalized input-vector prediction'} "
            "| signal source=causal backbone features"
        )
    if sgr_phase4_enabled:
        consumers = []
        if sgr_dnc_write_salience:
            consumers.append("DNC write-strength")
        if sgr_workspace_write_salience:
            consumers.append("workspace write-gate")
        if workspace_reconsideration_enabled and workspace_reconsideration_trigger_mode.startswith(
            "prediction_error"
        ):
            consumers.append(
                f"workspace reconsideration ({workspace_reconsideration_trigger_mode}, "
                f"EMA decay={WorkspaceBroadcast._RECONSIDERATION_ERROR_EMA_DECAY:g})"
            )
        dnc_weight = (
            f", initial DNC salience coefficient="
            f"{rnn.memories[0].sgr_error_to_write_strength.detach().item():.3g}"
            if sgr_dnc_write_salience and hasattr(rnn.memories[0], "sgr_error_to_write_strength")
            else ""
        )
        consumer_summary = "; ".join(consumers) if consumers else "none (matched control arm)"
        print(
            f"[{run_id}] SGR Phase 4 consumers={consumer_summary} | "
            f"signal={sgr_phase2_signal} (detached){dnc_weight}"
        )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled and not bf16,
        init_scale=workspace_amp_init_scale,
        growth_interval=workspace_amp_growth_interval,
    )

    # Dynamic-N (macro-scale): None unless dynamic_n_mode -- every call site
    # below guards on `dynamic_n_ctrl is not None` so this is a true no-op
    # (not just a disabled-but-present object) when the flag is off.
    dynamic_n_ctrl = (
        DynamicNController(
            floor=dynamic_n_floor,
            ceiling=dynamic_n_ceiling,
            growth_factor=DYNAMIC_N_GROWTH_FACTOR,
            trigger_frac=dynamic_n_trigger_frac,
            ema_decay=DYNAMIC_N_EMA_DECAY,
            cooldown_steps=dynamic_n_cooldown_steps,
        )
        if dynamic_n_mode
        else None
    )
    dynamic_n_log_writer = None
    if dynamic_n_ctrl is not None:
        # Own CSV, same one-file-per-mechanism convention as
        # run_{run_id}_lesson_advances.csv / _prior_snapshots.csv above.
        dynamic_n_log_path = os.path.join(LOG_DIR, f"run_{run_id}_dynamic_n_growth.csv")
        dynamic_n_log_file = open(dynamic_n_log_path, "a" if resuming else "w", newline="")
        dynamic_n_log_writer = csv.writer(dynamic_n_log_file)
        if not resuming:
            dynamic_n_log_writer.writerow(
                ["step", "lesson", "old_nr_cells", "new_nr_cells", "usage_ema"]
            )

    # --- LR schedule -----------------------------------------------------
    # FIX (see chat log / Q21-Experiment-Log Section 5): CosineAnnealingLR's
    # formula -- eta_min + 0.5*(base_lr-eta_min)*(1+cos(pi*last_epoch/T_max))
    # -- is PERIODIC in last_epoch with period 2*T_max, not a one-way ramp
    # that flatlines at eta_min once last_epoch exceeds T_max. Every run
    # that trains past LR_DECAY_STEPS=20000 (i.e. every extended/switch-late
    # run in this project, since TOTAL_STEPS=80000) was therefore climbing
    # back toward LR=3e-4 after each trough at step 20000, 60000, ... and
    # peaking again at step 40000, 80000, ... -- confirmed empirically via
    # the added LR log column (observed ~2.94e-4 at step 78000, matching
    # the closed-form prediction almost exactly). The original 20,000-step
    # beta-sweep (Run 1 beta in {0.01,0.1,1.0}) is NOT affected -- it ends
    # exactly at the first trough -- but the extended beta=0 run and both
    # switch-late runs (beta=0.001, beta=0.01) trained/evaluated well past
    # that point under a partially-cycling, not monotonically-decaying, LR.
    #
    # Fix: don't use torch's stateful scheduler at all (its internal
    # last_epoch counter is also what silently carried the drift across
    # checkpoint resumes). Instead recompute LR directly from the absolute
    # step every iteration, with the step clamped at LR_DECAY_STEPS so the
    # schedule flatlines at LR_MIN once reached, exactly matching the
    # "cosine anneal from LR to LR_MIN over this many steps" comment this
    # constant always had -- it just was never enforced past that point.
    #
    # v3 addition: linear warmup 0 -> LR over the first WARMUP_STEPS,
    # before the cosine anneal (which now spans WARMUP_STEPS..LR_DECAY_STEPS
    # instead of 0..LR_DECAY_STEPS, so it still reaches LR_MIN exactly at
    # LR_DECAY_STEPS as before). Since LR is still a pure function of the
    # absolute step, this stays resume-safe for the same reason the original
    # fix was -- a resume past WARMUP_STEPS just lands in the cosine part,
    # no separate warmup state to save/restore.
    effective_training_batch_size = int(batch_size) * int(workspace_length_bucket_microbatches)
    lr_batch_scale = math.sqrt(effective_training_batch_size / max(1, int(BATCH_SIZE))) * LR_SCALE
    if lr_batch_scale != 1.0:
        print(
            f"[{run_id}] batch-scaled LR: effective batch "
            f"{effective_training_batch_size} vs reference {BATCH_SIZE}; "
            f"sqrt scale={lr_batch_scale:.3f}"
        )

    def lr_at_step(s):
        if s < WARMUP_STEPS:
            return LR * (s + 1) / WARMUP_STEPS
        s_clamped = min(s, LR_DECAY_STEPS)
        decay_span = max(1, LR_DECAY_STEPS - WARMUP_STEPS)
        progress = (s_clamped - WARMUP_STEPS) / decay_span
        return LR_MIN + 0.5 * (LR - LR_MIN) * (1 + math.cos(math.pi * progress))

    def set_lr(step_now):
        lr_now = lr_at_step(step_now) * lr_batch_scale
        nm_multipliers = neuromodulator.multipliers()
        for g in cast(list[dict[str, Any]], optimizer.param_groups):
            g["lr"] = (
                lr_now
                * float(g.get("lr_multiplier", 1.0))
                * nm_multipliers.get(g.get("nm_group", "backbone"), 1.0)
            )
        return lr_now

    step = 0
    anneal_start_step = 0  # Phase 1: absolute step the KL anneal ramp is measured from.
    # Stays 0 for a normal fresh run or a same-beta resume (anneal counted
    # from the true start, as before). Reset to the resume step below when
    # the checkpoint's beta_target differs from this run's -- i.e. a
    # deliberate deterministic(or other-beta)->this-beta switch -- so the
    # ramp restarts at 0 from the switch point instead of reading the
    # already-large absolute step and jumping straight to full beta_target
    # on the first post-switch update.
    lesson_dip_start_step = -(
        10**9
    )  # idle at run start (so the dip ramp is already at 1.0 immediately);
    # reset to `step` on every lesson advance instead
    lesson_event_pending = False
    latest_retention_drop = 0.0
    if resume_requested:
        ckpt = resume_checkpoint
        if ckpt is None:
            raise RuntimeError("resume_requested was set without a loaded checkpoint")
        # Static Option 2 resume fix: rnn was just constructed above at
        # LESSON_NR_CELLS[0] (curriculum.lesson doesn't exist yet at that
        # point in run()). If this checkpoint is mid-schedule, the live
        # model's Memory is still the wrong size -- maybe_advance() only
        # resizes on a LIVE lesson transition, which never replays for
        # lessons already passed before this resume. Must happen BEFORE
        # rnn.load_state_dict() below, so load_state_dict fills the
        # resized module's parameters with the checkpoint's trained values
        # directly, instead of transplanting fresh-init weights that then
        # get immediately overwritten anyway.
        # Prefer the checkpoint's own recorded nr_cells (self-describing,
        # Edit A above) over recomputing from the current LESSON_NR_CELLS
        # list, in case the schedule was edited since this checkpoint was
        # produced.
        ckpt_nr_cells = ckpt.get("model_config", {}).get("nr_cells")
        if ckpt_nr_cells is None:
            ckpt_nr_cells = curriculum.lesson_nr_cells[ckpt["curriculum_lesson"]]
            print(
                f"[{run_id}] WARNING: checkpoint predates per-lesson "
                f"nr_cells recording (static Option 2) -- inferring "
                f"nr_cells={ckpt_nr_cells} from LESSON_NR_CELLS"
                f"[{ckpt['curriculum_lesson']}] instead of a recorded value."
            )
        if not isinstance(rnn, SurpriseRecallBackboneOnly):
            resize_memory(rnn, ckpt_nr_cells, device=device, optimizer=optimizer)

        if frozen_workspace_warm_start:
            if ckpt.get("beta_target") != beta_target:
                raise ValueError(
                    "Frozen-workspace warm start requires the baseline checkpoint "
                    f"beta ({ckpt.get('beta_target')}) to match this run ({beta_target})."
                )
            missing_workspace_keys = load_frozen_workspace_warm_start(
                rnn,
                output_proj,
                ckpt,
                expected_resume_model_config,
            )
            # The baseline was saved at a later curriculum lesson, where
            # memory has more cells. Start the workspace experiment at lesson
            # 1 with that lesson's configured memory size and a fresh schedule.
            resize_memory(rnn, starting_nr_cells, device=device, optimizer=optimizer)
            # Memory resize constructs a replacement module with fresh
            # Parameter objects; reapply the frozen policy after transplant.
            for parameter in rnn.parameters():
                parameter.requires_grad_(False)
            assert isinstance(rnn, SplitGraphDNC) and rnn.workspace is not None
            if workspace_train_scope == "gate":
                gate_parameters = (
                    rnn.workspace.bistable_gate_parameters()
                    if workspace_gate_variant == "bistable"
                    else list(rnn.workspace.write_gate.parameters())
                )
                if rnn.workspace.prediction_error_to_write_gate is not None:
                    gate_parameters = [
                        *gate_parameters,
                        *rnn.workspace.prediction_error_to_write_gate.parameters(),
                    ]
                for parameter in gate_parameters:
                    parameter.requires_grad_(True)
            else:
                for parameter in rnn.workspace.parameters():
                    parameter.requires_grad_(True)
                if rnn.workspace_kv_memory is not None:
                    for parameter in rnn.workspace_kv_memory.parameters():
                        parameter.requires_grad_(True)
            # Model construction and checkpoint loading consume RNG state.
            # Start the new workspace experiment from the requested seed.
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            curriculum.lesson = 0
            step = 0
            print(
                f"[{run_id}] Warm-started frozen workspace from {resume_from} "
                f"(baseline step {ckpt['step']}, lesson "
                f"{ckpt.get('curriculum_lesson', 0) + 1}); loaded matching "
                f"backbone/combiner/MoE/DNC/task-head weights, kept "
                f"{len(missing_workspace_keys)} workspace tensors freshly initialized, "
                f"reset optimizer, scaler, RNG, and curriculum to step 0 / lesson 1."
            )
        elif gate_variant_warm_start and not adaptive_workspace_warm_start:
            incompatible = rnn.load_state_dict(ckpt["rnn_state_dict"], strict=False)
            expected_missing = {
                key for key in rnn.state_dict() if key.startswith("workspace.bistable_gate.")
            }
            if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
                raise ValueError(
                    "Bistable gate warm start only permits newly initialized "
                    "workspace.bistable_gate parameters; checkpoint state differs "
                    f"(missing={incompatible.missing_keys[:8]}, "
                    f"unexpected={incompatible.unexpected_keys[:8]})."
                )
            output_proj.load_state_dict(ckpt["output_proj_state_dict"])
            print(
                f"[{run_id}] Initialized bistable gate from continuous-workspace "
                f"checkpoint {resume_from} at step {step}; all shared model and "
                "workspace tensors loaded, gate parameters initialized fresh, "
                "optimizer reset."
            )
        elif adaptive_workspace_warm_start:
            checkpoint_rnn_state = ckpt["rnn_state_dict"]
            if checkpoint_adaptive_variant != requested_adaptive_variant:
                checkpoint_rnn_state = {
                    key: value
                    for key, value in checkpoint_rnn_state.items()
                    if not key.startswith("workspace_adaptive.")
                }
            incompatible = rnn.load_state_dict(checkpoint_rnn_state, strict=False)
            expected_missing = {
                key
                for key in rnn.state_dict()
                if key.startswith("workspace_adaptive.")
                or (gate_variant_warm_start and key.startswith("workspace.bistable_gate."))
            }
            if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
                raise ValueError(
                    "Adaptive workspace variant warm start only permits newly initialized "
                    "workspace_adaptive parameters; checkpoint state differs "
                    f"(missing={incompatible.missing_keys[:8]}, "
                    f"unexpected={incompatible.unexpected_keys[:8]})."
                )
            output_proj.load_state_dict(ckpt["output_proj_state_dict"])
            print(
                f"[{run_id}] Initialized adaptive workspace variant "
                f"{requested_adaptive_variant} from {resume_from} "
                f"at checkpoint step {ckpt['step']}; restored existing model and "
                "workspace weights, initialized the skill bank, and reset the optimizer."
            )
        elif modulation_warm_start:
            _inc = rnn.load_state_dict(ckpt["rnn_state_dict"], strict=False)
            if _inc.unexpected_keys or any(
                not k.startswith(
                    ("modulation_head.", "parallel_workspace.Wm.", "parallel_workspace.moe_norm.")
                )
                for k in _inc.missing_keys
            ):
                raise ValueError(
                    "Modulation warm start only permits new modulation_head.* parameters "
                    f"(missing={_inc.missing_keys[:8]}, unexpected={_inc.unexpected_keys[:8]})."
                )
            output_proj.load_state_dict(ckpt["output_proj_state_dict"])
            print(
                f"[{run_id}] Modulation head initialized fresh on top of {resume_from} (step {step}); optimizer reset."
            )
        elif workspace_condition_warm_start:
            rnn.load_state_dict(ckpt["rnn_state_dict"])
            output_proj.load_state_dict(ckpt["output_proj_state_dict"])
            print(
                f"[{run_id}] Started a fresh Phase 4 condition from {resume_from} "
                f"at step {step}; workspace/model tensors loaded, optimizer reset."
            )
        else:
            rnn.load_state_dict(ckpt["rnn_state_dict"])
            output_proj.load_state_dict(ckpt["output_proj_state_dict"])
            if not eval_only:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if sgr_prediction_decoder is not None:
            prediction_state = ckpt.get("sgr_prediction_decoder_state_dict")
            if prediction_state is None:
                raise ValueError(
                    "Phase 1 resume requires a checkpoint with a trained SGR prediction decoder"
                )
            sgr_prediction_decoder.load_state_dict(prediction_state)
        # v3 fix: restore GradScaler state (scale, growth tracker) instead
        # of leaving `scaler` at its freshly-constructed init_scale -- see
        # header note. `.get(...)` instead of ["..."] so a pre-v3 checkpoint
        # (saved before this key existed) still loads, just without this fix.
        if (
            not frozen_workspace_warm_start
            and not workspace_condition_warm_start
            and amp_enabled
            and "scaler_state_dict" in ckpt
        ):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        elif not frozen_workspace_warm_start and not workspace_condition_warm_start and amp_enabled:
            print(
                f"[{run_id}] WARNING: checkpoint predates GradScaler-state "
                f"saving (v3 fix) -- scaler starting fresh at "
                f"init_scale={scaler.get_scale()} instead of resuming the "
                # (continued below, unchanged)
                f"prior leg's scale."
            )
        if workspace_amp_stability:
            scaler_state = scaler.state_dict()
            restored_scale = float(scaler_state.get("scale", workspace_amp_init_scale))
            if (
                restored_scale > workspace_amp_init_scale
                or int(scaler_state.get("growth_interval", workspace_amp_growth_interval))
                != workspace_amp_growth_interval
            ):
                scaler_state["scale"] = min(restored_scale, workspace_amp_init_scale)
                scaler_state["growth_interval"] = workspace_amp_growth_interval
                scaler_state["_growth_tracker"] = 0
                scaler.load_state_dict(scaler_state)
        # NOT loading scheduler_state_dict: LR is now recomputed from the
        # absolute step every iteration via set_lr() (see above), clamped
        # at LR_DECAY_STEPS -- this sidesteps the periodicity bug entirely,
        # and also means old checkpoints' scheduler_state_dict (which may
        # already reflect the buggy drifted state) is simply ignored rather
        # than needing migration.
        if not frozen_workspace_warm_start:
            curriculum.lesson = ckpt["curriculum_lesson"]
            if getattr(curriculum, "track_lessons", None) is not None:
                restored = ckpt.get("curriculum_track_lessons")
                if isinstance(restored, dict):
                    curriculum.track_lessons.update(
                        {k: int(v) for k, v in restored.items() if k in curriculum.track_lessons}
                    )
                else:
                    curriculum.track_lessons = {
                        k: int(curriculum.lesson) for k in curriculum.track_lessons
                    }
                dataset._curriculum_track_levels = curriculum.track_lessons
            restored_promotion_history = ckpt.get("curriculum_promotion_history")
            if isinstance(restored_promotion_history, dict):
                curriculum.promotion_history = {
                    str(k): [float(v) for v in values][-2:]
                    for k, values in restored_promotion_history.items()
                    if isinstance(values, list | tuple)
                }
        # Dynamic-N (macro-scale): restore the usage-EMA/cooldown/growth
        # history, so a resumed run doesn't silently reset the trigger's
        # sustained-saturation window back to 0 (which would just delay the
        # next growth event by however long the EMA takes to re-climb --
        # not incorrect, but not reproducible either) and so growth_history
        # stays complete across resumed legs. `.get(...)` so a checkpoint
        # saved before dynamic_n_mode existed, or a checkpoint from a
        # non-dynamic-N run, still loads -- the controller (if this run
        # even has one) just starts fresh, same as a brand-new run would.
        if dynamic_n_ctrl is not None and not frozen_workspace_warm_start:
            if ckpt.get("dynamic_n_state") is not None:
                dynamic_n_ctrl.load_state_dict(ckpt["dynamic_n_state"])
            else:
                print(
                    f"[{run_id}] WARNING: checkpoint has no dynamic_n_state "
                    f"(pre-dates Dynamic-N, or was saved by a non-dynamic-N "
                    f"run) -- usage EMA/cooldown/growth_history starting "
                    f"fresh instead of resuming the prior leg's."
                )
        if not frozen_workspace_warm_start and ckpt.get("neuromod_state") is not None:
            neuromodulator.load_state_dict(ckpt["neuromod_state"])
        if eval_earlier_lessons and isinstance(ckpt.get("retention_state"), dict):
            retention_best_by_lesson.update(
                {str(key): float(value) for key, value in ckpt["retention_state"].items()}
            )
        if (
            not frozen_workspace_warm_start
            and nm_consolidation_enabled
            and ckpt.get("consolidation_state")
        ):
            for name, values in ckpt["consolidation_state"].items():
                if name in consolidation_params:
                    consolidation_importance[name].copy_(values["importance"].to(device))
                    if values.get("anchor") is not None:
                        consolidation_anchor[name] = (
                            values["anchor"].to(device),
                            values["anchor_importance"].to(device),
                        )
        # v5 (Phase 2): restore (mu_g, Sigma_g, last_snapshot_step) for every
        # installed stochastic write head. Without this, resuming would
        # silently continue training/evaluating against whatever prior
        # snapshot happens to sit in each freshly-constructed head's
        # zero-init buffers (i.e. silently reset to N(0,I)) instead of the
        # snapshot this checkpoint was actually trained against -- the same
        # class of bug the write_mode deterministic/sampled mismatch check
        # already exists to catch in eval_from_checkpoint.py. `.get(...)`
        # instead of ["..."] so a pre-v5 (Phase 1) checkpoint, which has no
        # prior state to restore at all, still loads -- just starting the
        # learned prior fresh at N(0,I), same as a brand-new run would.
        if not frozen_workspace_warm_start and "prior_state" in ckpt:
            load_prior_state(stochastic_heads, ckpt["prior_state"])
        elif not frozen_workspace_warm_start:
            print(
                f"[{run_id}] WARNING: checkpoint predates the learned-prior "
                f"snapshot (v5/Phase 2) - prior starting fresh at N(0,I) "
                f"instead of resuming a prior snapshot."
            )
        # v6: restore the dedicated OOD-sampling RNG's state, so a resumed
        # run's OOD walk sequence continues from exactly where the
        # pre-resume leg left off, rather than silently restarting from
        # ood_rng's fresh, seed-derived starting state (see save_checkpoint()
        # docstring). `.get(...)` so a pre-v6 checkpoint still loads --
        # ood_rng just starts fresh in that case, identical to today's
        # behavior before this fix.
        if not frozen_workspace_warm_start and "ood_rng_state" in ckpt:
            ood_rng.setstate(ckpt["ood_rng_state"])
        elif not frozen_workspace_warm_start:
            print(
                f"[{run_id}] WARNING: checkpoint predates ood_rng-state "
                f"saving (v6 fix) -- OOD sampling restarting from its "
                f"fresh, seed-derived state instead of continuing the "
                f"pre-resume leg's exact walk sequence."
            )
        if not frozen_workspace_warm_start:
            restore_rng_state(ckpt["rng_state"])
            step = ckpt["step"]
        if eval_only and eval_seed is not None:
            # An explicit evaluation seed overrides checkpoint RNG state so
            # separate checkpoints/modes can be compared on identical
            # generated episodes. Omit it to replay the checkpoint's stream.
            random.seed(eval_seed)
            np.random.seed(eval_seed)
            torch.manual_seed(eval_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(eval_seed)
            ood_rng.seed(eval_seed)
        if not frozen_workspace_warm_start and ckpt["beta_target"] != beta_target:
            anneal_start_step = step  # Phase 1: restart the ramp here
            print(
                f"[{run_id}] beta_target changed on resume "
                f"({ckpt['beta_target']} -> {beta_target}); KL anneal "
                f"restarted from step {anneal_start_step}, ramping over "
                f"the next {KL_ANNEAL_STEPS} steps."
            )
        if eval_only:
            if not isinstance(rnn, SplitGraphDNC) or rnn.workspace is None:
                if eval_workspace_mode != "checkpoint":
                    raise ValueError(
                        "workspace evaluation mode requires a checkpoint with an active workspace"
                    )
            else:
                if eval_workspace_mode == "reset-each-step":
                    rnn.workspace_reset_each_step = True
                elif eval_workspace_mode == "bypass":
                    rnn.workspace_eval_bypass = True
            if eval_workspace_adaptive_bypass:
                if not isinstance(rnn, SplitGraphDNC) or not (
                    rnn.workspace_adaptive is not None or rnn.workspace_adaptive_v3_enabled
                ):
                    raise ValueError(
                        "adaptive workspace bypass requires an adaptive-workspace checkpoint"
                    )
                if rnn.workspace_adaptive is not None:
                    rnn.workspace_adaptive_eval_bypass = True
                if rnn.workspace_adaptive_v3_enabled:
                    rnn.workspace_adaptive_v3_eval_bypass = True
            print(
                f"[{run_id}] Evaluation-only checkpoint load | step={step} | "
                f"workspace_mode={eval_workspace_mode} | "
                f"adaptive_workspace_bypass={'on' if eval_workspace_adaptive_bypass else 'off'} | "
                f"eval_seed={eval_seed if eval_seed is not None else 'checkpoint RNG'} | "
                "optimizer state not loaded"
            )
        elif not frozen_workspace_warm_start:
            print(
                f"[{run_id}] Resumed from {resume_from} at step {step} "
                f"(lesson {curriculum.lesson + 1}/{len(curriculum.table)}); "
                f"continuing to total_steps={total_steps}"
            )
        if step >= total_steps and not eval_only:
            print(
                f"[{run_id}] Checkpoint step {step} already >= total_steps "
                f"{total_steps} -- nothing to do. Raise --total-steps if you "
                f"want to extend further."
            )

    run_mode_label = "Evaluation-only" if eval_only else "Training"
    print(
        f"\n=== [{run_id}] {run_mode_label} (beta_target={beta_target}, beta_mode={beta_mode}) "
        f"{'[warm-started]' if frozen_workspace_warm_start else '[resumed]' if resuming else ''} ==="
    )
    rnn.train(not eval_only)
    output_proj.train(not eval_only)
    if getattr(rnn, "modulation_head", None) is not None:
        rnn.eval_modulation_mode = eval_modulation_mode
    if (
        init_from is not None and not resume_requested
    ):  # weights only: fresh optimizer/curriculum/step
        _init = load_checkpoint_for_resume(init_from, device)
        _cfg = _init.get("model_config", {})
        for _k in (
            "input_size",
            "split_graph_num_blocks",
            "workspace_num_slots",
            "moe_num_experts",
            "memory_type",
        ):
            if _k in _cfg and _cfg[_k] != expected_resume_model_config.get(_k):
                expanding_workspace = (
                    _k == "workspace_num_slots"
                    and int(_cfg[_k]) < int(expected_resume_model_config.get(_k, 0))
                    and workspace_semantic_entity_count == 128
                )
                if not expanding_workspace:
                    raise ValueError(
                        f"--init-from mismatch on {_k}: {_cfg[_k]!r} vs {expected_resume_model_config.get(_k)!r}"
                    )
        _warm_state = dict(_init["rnn_state_dict"])
        _model_state = rnn.state_dict()
        _dropped_warm_keys = []
        _expanded_warm_keys = []
        for _key, _value in list(_warm_state.items()):
            _target = _model_state.get(_key)
            if (
                _key.startswith("workspace.slot_text_head.")
                and workspace_semantic_entity_count == 128
            ):
                # Even an equal-sized legacy head uses a different column
                # map, so Stage 5 always starts this head from fresh weights.
                del _warm_state[_key]
                _dropped_warm_keys.append(_key)
                continue
            if _target is None or _value.shape == _target.shape:
                continue
            if (
                _key in ("workspace.slot_pointer.weight", "workspace.slot_pointer.bias")
                and _value.ndim == _target.ndim
                and _value.shape[1:] == _target.shape[1:]
                and _value.shape[0] < _target.shape[0]
                and workspace_semantic_entity_count == 128
            ):
                _expanded = _target.clone()
                _expanded[: _value.shape[0]].copy_(_value)
                _warm_state[_key] = _expanded
                _expanded_warm_keys.append(_key)
            else:
                raise ValueError(
                    f"--init-from tensor shape mismatch for {_key}: "
                    f"{tuple(_value.shape)} vs {tuple(_target.shape)}"
                )
        _loaded = rnn.load_state_dict(_warm_state, strict=False)
        output_proj.load_state_dict(_init["output_proj_state_dict"])
        print(
            f"[{run_id}] warm-started weights from {init_from} (missing={len(_loaded.missing_keys)}, "
            f"unexpected={len(_loaded.unexpected_keys)}, resized={len(_expanded_warm_keys)}, "
            f"reinitialized={len(_dropped_warm_keys)}); optimizer/curriculum/step fresh"
        )
    if not eval_only:
        set_lr(step)  # Phase 1 FIX: ensure correct clamped LR from the very first
    # iteration -- otherwise a resumed run's first step would briefly use
    # whatever LR was saved inside optimizer_state_dict at checkpoint time
    # (potentially still reflecting the old buggy drifted value).
    running_task_loss, running_kl_loss, running_div, running_grad_norm = 0.0, 0.0, 0, 0.0
    avg_kl = 0.0
    running_sgr_prediction_loss: Any = 0.0
    running_workspace_state_loss: Any = 0.0
    running_workspace_key_value_loss: Any = 0.0
    running_workspace_state_correct: Any = 0.0
    running_workspace_state_count: Any = 0.0
    running_nth_vector_loss: Any = 0.0
    running_nth_vector_correct: Any = 0.0
    running_nth_vector_count: Any = 0.0
    running_retrieval_value_loss: Any = 0.0
    running_retrieval_value_correct: Any = 0.0
    running_retrieval_value_count: Any = 0.0
    running_retrieval_query_correct: Any = 0.0
    running_retrieval_query_count: Any = 0.0
    running_retrieval_query_found: Any = 0.0
    running_retrieval_query_slots: Any = 0.0
    running_log_steps = 0
    running_micro_steps = 0
    running_batch_prepare_seconds = 0.0
    running_forward_backward_seconds = 0.0
    running_eval_seconds = 0.0
    running_v3_candidate_tokens = 0
    running_v3_executed_tokens = 0
    running_v3_candidate_steps = 0
    last_train_sgr_signal_diagnostics: dict[str, torch.Tensor] = {}
    workspace_reconsideration_window: dict[str, torch.Tensor] | None = None
    if workspace_telemetry_enabled and workspace_reconsideration_enabled:
        workspace_reconsideration_window = {
            name: torch.zeros((), device=device, dtype=torch.float64)
            for name in (
                "reconsideration_eligible_count",
                "reconsideration_trigger_count",
                "reconsideration_changed_count",
                "reconsideration_state_delta_sq_sum",
            )
        }
    running_postclip_grad_norm = 0.0
    running_finite_grad_steps = 0
    running_nonfinite_grad_steps = 0
    running_clipped_grad_steps = 0
    max_grad_norm = 10.0
    bistable_grad_probe = None
    if workspace_train_scope == "gate" and workspace_gate_variant == "bistable":
        # SegmentDiagnostics reports parameter gradients after clipping. Keep
        # a separate pre-clip trace so an unexpectedly large global norm can
        # be attributed to the exact trainable tensors that produced it.
        bistable_grad_probe = {
            name: {
                "sum_sq": torch.zeros((), device=device, dtype=torch.float64),
                "max": torch.zeros((), device=device, dtype=torch.float64),
                "max_step": torch.full((), -1, device=device, dtype=torch.int64),
            }
            for name, _ in trainable_named_parameters
        }
        bistable_grad_probe_steps = 0
        bistable_grad_probe_global_max = torch.zeros((), device=device, dtype=torch.float64)
        bistable_grad_probe_global_max_step = torch.full((), -1, device=device, dtype=torch.int64)
        bistable_grad_probe_relative_error = torch.zeros((), device=device, dtype=torch.float64)

    # Dynamic-beta controller state (no-op / unused when beta_mode == "static").
    # Initialized post-resume so a resumed dynamic run starts its health check
    # from the just-restored scaler scale rather than a fresh-process default.
    beta_constraint_ema = 0.0
    scale_at_last_eval = scaler.get_scale()
    grad_was_finite_since_eval = True
    consecutive_nonfinite_grad_steps = 0

    t0 = time.time()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    # Log addition #5: cumulative wall-clock for this run(). Starts fresh on
    # a resumed leg too (i.e. measures THIS process's elapsed time, not
    # elapsed time since the original run began across all resumed legs --
    # legs already have their own timestamped log rows if that's needed).
    t_run_start = time.time()

    adaptive_v3_teacher_weight_current = float(workspace_adaptive_v3_teacher_weight)
    seg_carry = None
    alloc_enabled = bool(isinstance(rnn, SplitGraphDNC) and rnn.allocator is not None)
    alloc_p = float(rnn.allocator.use_prob) if alloc_enabled else 0.0
    if alloc_enabled and workspace_allocator_label_addresses_only:
        alloc_p = 0.0
        rnn.allocator.use_prob.zero_()
        print(
            f"[{run_id}] allocator routing disabled; generator-labeled addresses remain authoritative"
        )
    if alloc_enabled:
        rnn.allocator_use_prob = alloc_p
    while (
        step < total_steps or bool(getattr(dataset, "has_pending_chain_segments", False))
    ) and not eval_only:
        adaptive_v3_teacher_weight_for_step = adaptive_v3_teacher_weight_current
        if getattr(rnn, "modulation_head", None) is not None:
            rnn.modulation_head.alpha_scale = min(1.0, step / max(1, modulation_alpha_warmup_steps))
        moe_diagnostics_due = bool(moe_diagnostics_enabled and running_micro_steps + 1 >= log_every)
        for module in moe_diagnostic_modules:
            if module.diagnostics_enabled != moe_diagnostics_due:
                module.set_diagnostics_enabled(moe_diagnostics_due)
        if isinstance(rnn, SplitGraphDNC) and rnn.workspace is not None:
            # Workspace health reductions are only consumed at the normal
            # logging cadence. Keep reconsideration/write-salience telemetry
            # continuous because it is accumulated per training step.
            workspace_diag_due = running_micro_steps + 1 >= log_every
            workspace_diagnostics_enabled = workspace_telemetry_enabled or workspace_diag_due
            if rnn.workspace.diagnostics_enabled != workspace_diagnostics_enabled:
                rnn.workspace.set_diagnostics_enabled(workspace_diagnostics_enabled)
        if split_graph_forward_trace is not None:
            split_graph_forward_trace.begin_step(step)
        dnc_trace_this_step = (
            dnc_backward_trace
            and isinstance(rnn, SplitGraphDNC)
            and dnc_backward_trace_step is not None
            and step == dnc_backward_trace_step
        )
        if dnc_backward_trace_step is not None and isinstance(rnn, SplitGraphDNC):
            # DNC boundary hooks synchronize while checking finiteness. Install
            # them only for the selected absolute step during targeted tracing.
            rnn.memories[0].set_backward_trace(dnc_trace_this_step, step=step)
        anomaly_this_step = (
            workspace_bistable_anomaly_detection
            and workspace_bistable_anomaly_step is not None
            and step == workspace_bistable_anomaly_step
        )
        segment_diagnostics.set_nonfinite_trace(anomaly_this_step)
        segment_sample_due = (
            segment_diagnostics_every_step
            or workspace_train_scope == "gate"
            or workspace_bistable_debug
            or anomaly_this_step
            or running_micro_steps + 1 >= log_every
        )
        segment_diagnostics.set_channel(
            "train" if segment_diagnostics_enabled and segment_sample_due else None
        )
        segment_diagnostics.set_step(step)
        if isinstance(rnn, SplitGraphDNC):
            combiner = rnn.combiner_wrapper
            if combiner is not None and hasattr(combiner, "set_gradient_trace"):
                combiner.set_gradient_trace(anomaly_this_step, step=step)
        if anomaly_this_step:
            # Anomaly detection must be enabled before this step's forward so
            # PyTorch can retain the originating stack for backward failures.
            torch.autograd.set_detect_anomaly(True, check_nan=True)
        batch_prepare_started = time.perf_counter()
        if getattr(dataset, "name", None) == "workspace-capability":
            dataset.training_step = step
        batch = dataset.sample_batch(curriculum, batch_size)
        chain_start = bool(getattr(dataset, "segment_chain_start", True))
        chain_complete = bool(getattr(dataset, "segment_chain_complete", True))
        chain_steps = max(1, int(getattr(dataset, "segment_chain_steps", 1)))
        optimizer_update_due = chain_complete
        language_sparse_projection = bool(
            getattr(dataset, "_lang_ready", False)
            and not workspace_permutation_transactional
            and not workspace_attentional_cue_readout
            and not workspace_nth_farthest_exact_readout
            and not workspace_exact_value_comparison
            and not workspace_exact_selection
            and not workspace_no_report_confidence_readout
            and not (split_graph_forward_trace is not None and split_graph_forward_trace.active)
        )
        if isinstance(rnn, SplitGraphDNC):
            rnn._initium_carry = (
                [seg_carry]
                if getattr(dataset, "segment_continue", False) and seg_carry is not None
                else []
            )
            scheduled_sampling_carry = list(rnn._initium_carry)
        if len(batch) == 3:
            input_seq, target_digits, answer_mask = batch
            timespans = None
        elif len(batch) == 4:
            input_seq, target_digits, answer_mask, timespans = batch
        else:
            raise ValueError(
                "dataset.sample_batch() must return (inputs, targets, mask) or "
                "(inputs, targets, mask, timespans)"
            )

        language_answer_positions_cpu = None
        language_sparse_positions_cpu = None
        language_induction_binding_aux_targets_cpu = None
        output_dim = int(getattr(dataset, "output_dim", 0))
        batch_examples = getattr(dataset, "last_batch_examples", ())
        if (
            language_induction_binding_loss_weight > 0
            and getattr(dataset, "_lang_ready", False)
            and any(
                episode.metadata.get("language_induction_binding_aux") for episode in batch_examples
            )
        ):
            language_induction_binding_aux_targets_cpu = torch.full(
                answer_mask.shape, -100, dtype=torch.long
            )
        if language_sparse_projection:
            language_answer_positions_cpu = answer_mask.bool().nonzero(as_tuple=False)
            sparse_mask_cpu = answer_mask.bool().clone()
        for row, episode in enumerate(batch_examples):
            input_limit = min(input_seq.shape[1], len(episode.inputs))
            if language_sparse_projection:
                for position, target_id in episode.metadata.get("workspace_binding_aux", ()):
                    position, target_id = int(position), int(target_id)
                    if 0 <= position < input_limit and 0 <= target_id < output_dim:
                        sparse_mask_cpu[row, position] = True
            for position, target_id in episode.metadata.get("language_induction_binding_aux", ()):
                position, target_id = int(position), int(target_id)
                if 0 <= position < input_limit and 0 <= target_id < output_dim:
                    if language_sparse_projection:
                        sparse_mask_cpu[row, position] = True
                    if language_induction_binding_aux_targets_cpu is not None:
                        language_induction_binding_aux_targets_cpu[row, position] = target_id
        if language_sparse_projection:
            language_sparse_positions_cpu = sparse_mask_cpu.nonzero(as_tuple=False)

        workspace_forward_kwargs = {}
        nth_metadata = None
        retrieval_metadata = None
        key_value_metadata = None
        workspace_token_rows = (
            dataset.workspace_input_token_rows(input_seq)
            if workspace_semantic_entity_addressing and workspace_key_value_loss_weight > 0
            else None
        )
        if workspace_semantic_entity_addressing:
            workspace_metadata = dataset.workspace_entity_address_metadata(
                input_seq,
                paired_swap_commits=workspace_permutation_transactional,
                attentional_item_memory=workspace_attentional_item_memory,
                attentional_cue_readout=workspace_attentional_cue_readout,
                masked_prime_trace=workspace_masked_prime_trace,
                token_rows=workspace_token_rows,
            )
            if workspace_nth_farthest_exact_readout:
                nth_metadata = dataset.workspace_nth_farthest_metadata(input_seq)
                workspace_metadata.update(
                    {
                        key: value
                        for key, value in nth_metadata.items()
                        if key != "nth_farthest_vector_targets"
                    }
                )
            if workspace_retrieval_exact_readout:
                retrieval_metadata = dataset.workspace_retrieval_metadata(input_seq)
                workspace_metadata.update(
                    {
                        key: value
                        for key, value in retrieval_metadata.items()
                        if key
                        not in (
                            "retrieval_value_targets",
                            "retrieval_query_targets",
                            "retrieval_value_is_update",
                            "retrieval_query_was_updated",
                        )
                    }
                )
            if workspace_permutation_transactional:
                workspace_metadata.update(dataset.workspace_permutation_query_metadata(input_seq))
            workspace_forward_kwargs = {
                key: value.to(device, non_blocking=True)
                if isinstance(value, torch.Tensor)
                else value
                for key, value in workspace_metadata.items()
            }
            if workspace_sparse_recurrence:
                # Keep sparse-index discovery on CPU. The old workspace path
                # called CUDA nonzero().tolist() every forward, synchronizing
                # the device before it could begin the sequential loop.
                sparse_steps = set(
                    int(index)
                    for index in workspace_metadata["entity_write_mask"]
                    .any(dim=0)
                    .nonzero(as_tuple=False)
                    .flatten()
                    .tolist()
                )
                workspace_forward_kwargs["workspace_sparse_active_steps"] = tuple(
                    sorted(sparse_steps)
                )
        if workspace_key_value_loss_weight > 0:
            key_value_metadata = {
                key: value.to(device, non_blocking=True)
                if isinstance(value, torch.Tensor)
                else value
                for key, value in dataset.workspace_key_value_metadata(
                    input_seq,
                    include_operations=workspace_operation_executor,
                    include_adaptive_v3=workspace_adaptive_v3_enabled,
                    adaptive_v3_distillation=workspace_adaptive_v3_distillation,
                    adaptive_v3_feature_off_probability=workspace_adaptive_v3_feature_off_probability,
                    adaptive_v3_feature_off_tracks=workspace_adaptive_v3_feature_off_tracks,
                    adaptive_v3_always_feature_off_tracks=workspace_adaptive_v3_always_feature_off_tracks,
                    adaptive_v3_holdout_tracks=workspace_adaptive_v3_holdout_tracks,
                    adaptive_v3_step=step,
                    adaptive_v3_seed=seed,
                    rule_feedback_update=workspace_rule_feedback_update,
                    attentional_item_memory=workspace_attentional_item_memory,
                    no_report_confidence_readout=workspace_no_report_confidence_readout,
                    masked_prime_trace=workspace_masked_prime_trace,
                    entity_metadata=(
                        workspace_metadata if workspace_semantic_entity_addressing else None
                    ),
                    token_rows=workspace_token_rows,
                ).items()
            }
            v3_batch_work = getattr(dataset, "last_adaptive_v3_batch_stats", {}).get(
                "__totals__", {}
            )
            running_v3_candidate_tokens += int(v3_batch_work.get("candidate_tokens", 0))
            running_v3_executed_tokens += int(v3_batch_work.get("executed_tokens", 0))
            running_v3_candidate_steps += int(v3_batch_work.get("candidate_steps", 0))
            workspace_forward_kwargs.update(
                {
                    "key_value_entity_ids": key_value_metadata["key_value_entity_ids"],
                    "key_value_mask": key_value_metadata["key_value_mask"],
                    "key_value_steps": key_value_metadata["key_value_steps"],
                }
            )
            if workspace_sparse_recurrence:
                sparse_steps = set(
                    workspace_forward_kwargs.get("workspace_sparse_active_steps", ())
                )
                for step_key in (
                    "key_value_steps",
                    "operation_steps",
                    "adaptive_operator_steps",
                    "adaptive_operator_teacher_steps",
                    "pair_swap_steps",
                    "permutation_query_steps",
                    "state_supervision_steps",
                    "nth_farthest_vector_steps",
                    "nth_farthest_query_steps",
                    "retrieval_value_steps",
                    "retrieval_query_steps",
                    "attentional_frame_steps",
                    "attentional_cue_readout_steps",
                ):
                    sparse_steps.update(workspace_forward_kwargs.get(step_key, ()))
                workspace_forward_kwargs["workspace_sparse_active_steps"] = tuple(
                    sorted(int(value) for value in sparse_steps)
                )
            if workspace_operation_executor:
                workspace_forward_kwargs.update(
                    {
                        "operation_metadata": key_value_metadata["workspace_operation_metadata"],
                        "operation_steps": key_value_metadata["workspace_operation_steps"],
                    }
                )
            if workspace_adaptive_v3_enabled:
                workspace_forward_kwargs.update(
                    {
                        "adaptive_operator_candidate_mask": key_value_metadata[
                            "adaptive_operator_candidate_mask"
                        ],
                        "adaptive_operator_execution_mask": key_value_metadata[
                            "adaptive_operator_execution_mask"
                        ],
                        "adaptive_operator_steps": key_value_metadata["adaptive_operator_steps"],
                        "adaptive_operator_teacher_steps": key_value_metadata[
                            "adaptive_operator_teacher_steps"
                        ],
                        "adaptive_operator_teacher_weight": (
                            adaptive_v3_teacher_weight_for_step
                            if workspace_adaptive_v3_distillation
                            else 0.0
                        ),
                    }
                )
                if "adaptive_operator_teacher_targets" in key_value_metadata:
                    workspace_forward_kwargs["adaptive_operator_teacher_targets"] = (
                        key_value_metadata["adaptive_operator_teacher_targets"]
                    )
        state_supervision_positions = None
        state_supervision_mask = None
        if workspace_state_loss_weight > 0:
            state_metadata = dataset.workspace_state_supervision_metadata(input_seq)
            state_supervision_positions = state_metadata["state_supervision_positions"].to(
                device, non_blocking=True
            )
            state_supervision_mask = state_metadata["state_supervision_mask"].to(
                device, non_blocking=True
            )
            workspace_forward_kwargs.update(
                {
                    "state_supervision_entity_ids": state_metadata[
                        "state_supervision_entity_ids"
                    ].to(device, non_blocking=True),
                    "state_supervision_mask": state_supervision_mask,
                    "state_supervision_steps": state_metadata["state_supervision_steps"],
                }
            )
        nth_vector_targets = None
        nth_vector_mask = None
        if workspace_nth_farthest_exact_readout:
            if nth_metadata is None:
                raise RuntimeError("Nth-farthest metadata requires semantic entity addressing")
            nth_vector_targets = nth_metadata["nth_farthest_vector_targets"].to(
                device, non_blocking=True
            )
            nth_vector_mask = nth_metadata["nth_farthest_vector_mask"].to(device, non_blocking=True)
        retrieval_value_targets = None
        retrieval_value_mask = None
        retrieval_query_targets = None
        if workspace_retrieval_exact_readout:
            if retrieval_metadata is None:
                raise RuntimeError("retrieval metadata requires semantic entity addressing")
            retrieval_value_targets = retrieval_metadata["retrieval_value_targets"].to(
                device, non_blocking=True
            )
            retrieval_value_mask = retrieval_metadata["retrieval_value_mask"].to(
                device, non_blocking=True
            )
            retrieval_query_targets = retrieval_metadata["retrieval_query_targets"].to(
                device, non_blocking=True
            )
        running_batch_prepare_seconds += time.perf_counter() - batch_prepare_started
        ws_probe_targets = ws_probe_mask = None
        if workspace_parallel_dense and workspace_probe_loss_weight > 0:
            _pm = dataset.workspace_retrieval_metadata(input_seq)
            ws_probe_targets = _pm["retrieval_value_targets"].to(device, non_blocking=True)
            ws_probe_mask = _pm["retrieval_value_mask"].to(device, non_blocking=True)
        input_seq = input_seq.to(device, non_blocking=True)
        target_digits = target_digits.to(device, non_blocking=True)
        answer_mask = answer_mask.to(device, non_blocking=True)
        language_answer_positions = (
            language_answer_positions_cpu.to(device, non_blocking=True)
            if language_answer_positions_cpu is not None
            else None
        )
        language_sparse_positions = (
            language_sparse_positions_cpu.to(device, non_blocking=True)
            if language_sparse_positions_cpu is not None
            else None
        )
        if timespans is not None:
            timespans = timespans.to(device, non_blocking=True)
        activation_checkpointing_this_step = False
        if split_graph_activation_checkpointing and isinstance(rnn, SplitGraphDNC):
            backbone = getattr(rnn, "backbone", None)
            if backbone is not None and hasattr(backbone, "activation_checkpointing"):
                seq_len = int(input_seq.shape[1])
                activation_checkpointing_this_step = (
                    split_graph_activation_checkpointing_min_seq_len == 0
                    or seq_len >= split_graph_activation_checkpointing_min_seq_len
                )
                backbone.activation_checkpointing = activation_checkpointing_this_step
        # The auxiliary head predicts only observed input vectors; task labels
        # are never part of its target. Nonzero input rows are the generic
        # padding contract, independent of dataset-specific answer masks.
        prediction_valid_mask = (
            input_seq.ne(0) if input_seq.ndim == 2 else input_seq.ne(0).any(dim=-1)
        )
        dataset_stream_lengths = getattr(dataset, "last_stream_lengths", None)
        if dataset_stream_lengths is not None:
            stream_positions = torch.arange(input_seq.shape[1], device=device).unsqueeze(0)
            stream_lengths_tensor = torch.as_tensor(
                dataset_stream_lengths, device=device
            ).unsqueeze(1)
            prediction_valid_mask &= stream_positions < stream_lengths_tensor
        # The Phase 2 backbone-only route does not enter the split-graph DNC
        # branch below, where this diagnostic mask is normally initialized.
        # Keep it defined for all architectures so failure tracing cannot
        # mask the original non-finite activation with UnboundLocalError.
        sequence_valid_mask = None
        check_finite_this_step = step % finite_check_interval == 0
        if check_finite_this_step:
            if not _first_nonfinite_report(input_seq, "input_seq", step):
                emit_failure_diagnostics("train")
                raise FloatingPointError(
                    f"[{run_id}] non-finite training input at step {step}; stopping."
                )
        hidden: Any = (None, None, None)
        if chain_start:
            optimizer.zero_grad(set_to_none=True)
        forward_backward_started = time.perf_counter()
        if workspace_scheduled_sampling > 0 and input_seq.ndim == 2:
            p_ss = workspace_scheduled_sampling * min(
                1.0, step / max(1, workspace_scheduled_sampling_steps)
            )
            if p_ss > 0:
                with (
                    torch.no_grad(),
                    torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype),
                ):
                    ss_out, ss_hidden = rnn(
                        input_seq,
                        (None, None, None),
                        reset_experience=True,
                        timespans=timespans,
                        **workspace_forward_kwargs,
                    )
                    # This no-grad pass consumes the carry entry. Restore it so
                    # the gradient-bearing pass sees the same prior segment.
                    if isinstance(rnn, SplitGraphDNC):
                        rnn._initium_carry = list(scheduled_sampling_carry)
                    ss_features = ss_out.transpose(0, 1)
                    if language_sparse_projection:
                        ss_positions = language_answer_positions
                        assert ss_positions is not None
                        ss_rows, ss_times = ss_positions[:, 0], ss_positions[:, 1]
                        ss_logits = output_proj(ss_features[ss_rows, ss_times])
                        if workspace_slot_readout:
                            ss_logits = rnn.apply_slot_readout_sparse(
                                ss_logits,
                                ss_features[ss_rows, ss_times],
                                ss_hidden,
                                ss_rows,
                                ss_times,
                                torch.ones_like(ss_rows, dtype=torch.bool),
                                copy_source_token_ids=(key_value_metadata or {}).get(
                                    "workspace_copy_source_token_ids"
                                ),
                                copy_source_mask=(key_value_metadata or {}).get(
                                    "workspace_copy_source_mask"
                                ),
                            )
                        if workspace_key_value_loss_weight > 0:
                            ss_logits = dataset.apply_workspace_key_value_readout_sparse(
                                ss_logits,
                                ss_positions,
                                rnn.workspace.pop_key_value_predictions(),
                                key_value_metadata,
                                answer_mask,
                            )
                        prev = torch.zeros(
                            (input_seq.shape[0], max(0, input_seq.shape[1] - 1)),
                            dtype=torch.long,
                            device=input_seq.device,
                        )
                        valid_next = ss_times.lt(prev.shape[1])
                        if bool(valid_next.any()):
                            prev[ss_rows[valid_next], ss_times[valid_next]] = ss_logits.argmax(-1)[
                                valid_next
                            ]
                    else:
                        ss_logits = output_proj(ss_features)
                        if workspace_slot_readout:
                            ss_logits = rnn.apply_slot_readout(
                                ss_logits,
                                ss_features,
                                ss_hidden,
                                answer_mask,
                                copy_source_token_ids=(key_value_metadata or {}).get(
                                    "workspace_copy_source_token_ids"
                                ),
                                copy_source_mask=(key_value_metadata or {}).get(
                                    "workspace_copy_source_mask"
                                ),
                            )
                        if workspace_key_value_loss_weight > 0:
                            ss_logits = dataset.apply_workspace_key_value_readout_logits(
                                ss_logits,
                                rnn.workspace.pop_key_value_predictions(),
                                key_value_metadata,
                                answer_mask,
                            )
                        prev = ss_logits.argmax(-1)[:, :-1]
                for _layer in getattr(rnn, "moe_layers", ()):
                    _layer.pop_aux_loss()
                ans = answer_mask.bool()
                swap = ans[:, 1:] & ans[:, :-1] & (torch.rand(prev.shape, device=device) < p_ss)
                input_seq = torch.cat(
                    (input_seq[:, :1], torch.where(swap, prev, input_seq[:, 1:])), 1
                )

        if dnc_backward_trace and split_graph_enabled:
            rnn.memories[0].set_backward_trace(True, step=step)
        bistable_forward_debug = ""
        prediction_loss = None
        event_predictions = vector_predictions = value_predictions = query_predictions = None
        position_logits: torch.Tensor | None = None
        vector_logits: torch.Tensor | None = None
        value_logits: torch.Tensor | None = None
        query_logits: torch.Tensor | None = None
        per_state_loss: torch.Tensor | None = None
        workspace_key_value_loss = None
        per_coordinate_loss: torch.Tensor | None = None
        per_value_loss: torch.Tensor | None = None
        saved_tensor_context = (
            _saved_activations_on_cpu_preserve_strides(
                activation_offload_cpu_budget_mb * 1024 * 1024
            )
            if activation_offload_to_cpu and torch.is_grad_enabled()
            else nullcontext(None)
        )
        with (
            saved_tensor_context as activation_offload_stats,
            torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype),
        ):
            if isinstance(rnn, SurpriseRecallBackboneOnly):
                oracle_flags = None
                if sgr_phase2_arm == "oracle":
                    oracle_flags = torch.zeros(
                        input_seq.shape[:2], device=device, dtype=torch.float32
                    )
                    for batch_index, example in enumerate(dataset.last_batch_examples):
                        for position, kind in zip(example.anomaly_positions, example.anomaly_types):
                            if kind in {"A1", "A2", "A4", "A5"}:
                                oracle_flags[batch_index, position] = 1.0
                output, hidden, backbone_features, prediction_logits = rnn(
                    input_seq,
                    hidden,
                    reset_experience=True,
                    return_backbone_features=True,
                    return_prediction_logits=True,
                    oracle_flags=oracle_flags,
                    stream_lengths=dataset.last_stream_lengths,
                )
                if prediction_logits is not None:
                    prediction_loss = masked_next_token_loss(
                        prediction_logits,
                        input_seq,
                        dataset.last_stream_lengths,
                    )
            elif split_graph_enabled:
                # Graph episodes are variable length and collate_fn pads them
                # with all-zero feature rows. This mask is diagnostic-only for
                # MoE routing: routing/capacity behavior remains unchanged.
                sequence_valid_mask = (
                    input_seq.ne(0).any(dim=-1) if moe_enabled and dataset_type == "graph" else None
                )
                if sgr_prediction_decoder is not None:
                    if sgr_phase4_enabled:
                        output, hidden, backbone_features, prediction_logits = rnn(
                            input_seq,
                            hidden,
                            reset_experience=True,
                            sequence_valid_mask=sequence_valid_mask,
                            prediction_valid_mask=prediction_valid_mask,
                            timespans=timespans,
                            return_backbone_features=True,
                            return_prediction_logits=True,
                            **workspace_forward_kwargs,
                        )
                        prediction_loss = _causal_prediction_loss(
                            prediction_logits,
                            input_seq,
                            sgr_prediction_decoder,
                            prediction_valid_mask,
                            dataset_stream_lengths,
                        )
                    else:
                        output, hidden, backbone_features = rnn(
                            input_seq,
                            hidden,
                            reset_experience=True,
                            sequence_valid_mask=sequence_valid_mask,
                            timespans=timespans,
                            return_backbone_features=True,
                            **workspace_forward_kwargs,
                        )
                else:
                    output, hidden = rnn(
                        input_seq,
                        hidden,
                        reset_experience=True,
                        sequence_valid_mask=sequence_valid_mask,
                        timespans=timespans,
                        **workspace_forward_kwargs,
                    )
            else:
                output, hidden = rnn(input_seq, hidden, reset_experience=True)
            if sgr_phase2_arm is not None or sgr_phase4_enabled:
                last_train_sgr_signal_diagnostics = dict(
                    getattr(rnn, "last_sgr_signal_diagnostics", {})
                )
            bistable_forward_debug = format_bistable_forward_debug()
            if isinstance(rnn, SplitGraphDNC):
                seg_carry = rnn._carry_out
            if workspace_train_scope == "gate":
                exceeded, maximum, segment = segment_diagnostics.activation_absmax_exceeded("train")
                if exceeded:
                    emit_failure_diagnostics("train")
                    raise FloatingPointError(
                        f"[{run_id}] Phase 4 activation safety limit "
                        f"{workspace_stability_max_activation:.6g} exceeded in "
                        f"{segment} (observed absmax={maximum:.6g}) at step {step}; "
                        "stopping before backward/optimizer update."
                    )
            if split_graph_forward_trace is not None and split_graph_forward_trace.active:
                split_graph_forward_trace.set_time_index(None)
                split_graph_forward_trace.observe("rnn.output", output)
            if check_finite_this_step and not _first_nonfinite_report(output, "rnn_output", step):
                emit_failure_diagnostics("train")
                output = None
                hidden = None
                trace_split_graph_failure(
                    step,
                    "non-finite recurrent output",
                    input_seq,
                    target_digits,
                    answer_mask,
                    sequence_valid_mask,
                    timespans,
                )
                raise FloatingPointError(
                    f"[{run_id}] non-finite recurrent output at step {step}; "
                    "stopping before backward/optimizer update to protect the checkpoint."
                )
            if workspace_nth_farthest_exact_readout:
                # Training uses the differentiable vector-state objective;
                # exact arg-sort is an inference/readout path and its hard
                # selected logits carry no useful gradient. Clear its graph.
                rnn.workspace.pop_nth_farthest_query_predictions()
            output = output.transpose(0, 1)  # (B, T, hidden); Linear accepts non-contiguous input.
            _slot_features = output
            sparse_positions = None
            if language_sparse_projection:
                sparse_positions = language_sparse_positions
                assert sparse_positions is not None
                sparse_rows, sparse_times = sparse_positions[:, 0], sparse_positions[:, 1]
                sparse_features = _slot_features[sparse_rows, sparse_times]
                output = output_proj(sparse_features)
                if workspace_slot_readout:
                    output = rnn.apply_slot_readout_sparse(
                        output,
                        sparse_features,
                        hidden,
                        sparse_rows,
                        sparse_times,
                        answer_mask[sparse_rows, sparse_times].bool(),
                        copy_source_token_ids=(key_value_metadata or {}).get(
                            "workspace_copy_source_token_ids"
                        ),
                        copy_source_mask=(key_value_metadata or {}).get(
                            "workspace_copy_source_mask"
                        ),
                    )
            else:
                output = output_proj(_slot_features)  # (B, T, vocab)
                if workspace_slot_readout:
                    output = rnn.apply_slot_readout(
                        output,
                        _slot_features,
                        hidden,
                        answer_mask,
                        copy_source_token_ids=(key_value_metadata or {}).get(
                            "workspace_copy_source_token_ids"
                        ),
                        copy_source_mask=(key_value_metadata or {}).get(
                            "workspace_copy_source_mask"
                        ),
                    )
            key_value_predictions = []
            if workspace_key_value_loss_weight > 0:
                workspace_module = getattr(rnn, "workspace", None)
                if workspace_module is None or key_value_metadata is None:
                    raise RuntimeError("workspace key-value supervision has no active readout")
                key_value_predictions = workspace_module.pop_key_value_predictions()
                if sparse_positions is not None:
                    output = dataset.apply_workspace_key_value_readout_sparse(
                        output,
                        sparse_positions,
                        key_value_predictions,
                        key_value_metadata,
                        answer_mask,
                    )
                else:
                    output = dataset.apply_workspace_key_value_readout_logits(
                        output,
                        key_value_predictions,
                        key_value_metadata,
                        answer_mask,
                        exact_value_comparison=workspace_exact_value_comparison,
                        exact_selection=workspace_exact_selection,
                        exact_no_report_readout=workspace_no_report_confidence_readout,
                    )
            if workspace_permutation_transactional:
                workspace_module = getattr(rnn, "workspace", None)
                if workspace_module is None:
                    raise RuntimeError("transactional permutation readout has no workspace module")
                output = dataset.apply_workspace_permutation_query_logits(
                    output, workspace_module.pop_semantic_query_predictions()
                )
            if workspace_attentional_cue_readout:
                workspace_module = getattr(rnn, "workspace", None)
                if workspace_module is None:
                    raise RuntimeError("attentional cue readout has no active workspace module")
                output = dataset.apply_workspace_attentional_cue_readout_logits(
                    output, workspace_module.pop_attentional_cue_predictions()
                )
            if split_graph_forward_trace is not None and split_graph_forward_trace.active:
                split_graph_forward_trace.observe("task_output.logits", output)
            if check_finite_this_step and not _first_nonfinite_report(
                output, "output_logits", step
            ):
                emit_failure_diagnostics("train")
                output = None
                hidden = None
                trace_split_graph_failure(
                    step,
                    "non-finite task output logits",
                    input_seq,
                    target_digits,
                    answer_mask,
                    sequence_valid_mask,
                    timespans,
                )
                raise FloatingPointError(
                    f"[{run_id}] non-finite output logits at step {step}; "
                    "stopping before backward/optimizer update to protect the checkpoint."
                )
            task_loss = (
                dataset.loss_sparse(output, target_digits, answer_mask, sparse_positions)
                if sparse_positions is not None
                else dataset.loss(output, target_digits, answer_mask)
            )
            language_induction_binding_loss = None
            if language_induction_binding_aux_targets_cpu is not None:
                aux_targets = language_induction_binding_aux_targets_cpu.to(
                    device, non_blocking=True
                )
                aux_positions = language_induction_binding_aux_targets_cpu.ge(0).nonzero(
                    as_tuple=False
                )
                if aux_positions.shape[0] > 0:
                    aux_positions = aux_positions.to(device, non_blocking=True)
                    aux_rows, aux_times = aux_positions[:, 0], aux_positions[:, 1]
                    if sparse_positions is not None:
                        sparse_index = torch.full(
                            aux_targets.shape, -1, device=device, dtype=torch.long
                        )
                        sparse_index[sparse_positions[:, 0], sparse_positions[:, 1]] = torch.arange(
                            sparse_positions.shape[0], device=device
                        )
                        aux_logits = output[sparse_index[aux_rows, aux_times]]
                    else:
                        aux_logits = output[aux_rows, aux_times]
                    language_induction_binding_loss = nn.functional.cross_entropy(
                        aux_logits,
                        aux_targets[aux_rows, aux_times],
                    ).to(dtype=task_loss.dtype)
            if workspace_key_value_loss_weight > 0:
                assert key_value_metadata is not None
                workspace_key_value_loss = dataset.workspace_key_value_loss(
                    key_value_predictions,
                    key_value_metadata,
                    device=device,
                    dtype=task_loss.dtype,
                )
                slot_target_ids = key_value_metadata.get("workspace_slot_target_ids")
                if workspace_slot_readout and slot_target_ids is not None:
                    workspace_module = getattr(rnn, "workspace", None)
                    if (
                        workspace_module is not None
                        and isinstance(hidden, tuple)
                        and isinstance(hidden[0], dict)
                    ):
                        slot_state = hidden[0].get("_initium_workspace_state")
                        if slot_state is not None:
                            # Train answer-time key selection directly. The target
                            # is auxiliary supervision only; inference still has
                            # to predict the key from the answer-prefix features.
                            if sparse_positions is not None:
                                pointer_positions = slot_target_ids.ge(0).nonzero(as_tuple=False)
                                pointer_rows, pointer_times = (
                                    pointer_positions[:, 0],
                                    pointer_positions[:, 1],
                                )
                                pointer_features = _slot_features[
                                    pointer_rows, pointer_times
                                ].unsqueeze(1)
                                pointer_state = slot_state.index_select(0, pointer_rows)
                                pointer_targets = slot_target_ids[
                                    pointer_rows, pointer_times
                                ].unsqueeze(1)
                                match_keys = hidden[0].get("_initium_workspace_match_keys")
                                if match_keys is not None:
                                    match_keys = match_keys.index_select(0, pointer_rows)
                                pointer_loss = workspace_module.slot_pointer_loss(
                                    pointer_features,
                                    pointer_state,
                                    pointer_targets,
                                    match_keys,
                                )
                            else:
                                pointer_loss = workspace_module.slot_pointer_loss(
                                    _slot_features,
                                    slot_state,
                                    slot_target_ids,
                                    hidden[0].get("_initium_workspace_match_keys"),
                                )
                            workspace_key_value_loss = workspace_key_value_loss + pointer_loss.to(
                                dtype=task_loss.dtype
                            )
                copy_source_mask = (key_value_metadata or {}).get("workspace_copy_source_mask")
                copy_source_token_ids = (key_value_metadata or {}).get(
                    "workspace_copy_source_token_ids"
                )
                copy_target_token_ids = key_value_metadata.get("workspace_copy_target_token_ids")
                copy_target_positions = key_value_metadata.get("workspace_copy_target_positions")
                workspace_module = getattr(rnn, "workspace", None)
                copy_adapter = getattr(getattr(rnn, "backbone", None), "in_adapter", None)
                if (
                    workspace_module is not None
                    and copy_source_mask is not None
                    and copy_source_token_ids is not None
                    and copy_target_token_ids is not None
                    and key_value_metadata.get("workspace_copy_has_targets", False)
                    and workspace_module.context_copy_query is not None
                    and isinstance(copy_adapter, nn.Linear)
                ):
                    copy_source_features = torch.nn.functional.embedding(
                        copy_source_token_ids, copy_adapter.weight.T
                    )
                    if sparse_positions is not None:
                        copy_positions = copy_target_token_ids.ge(0).nonzero(as_tuple=False)
                        copy_rows, copy_times = copy_positions[:, 0], copy_positions[:, 1]
                        copy_features = _slot_features[copy_rows, copy_times].unsqueeze(1)
                        copy_loss = workspace_module.context_copy_loss(
                            copy_features,
                            copy_source_features.index_select(0, copy_rows),
                            copy_source_token_ids.index_select(0, copy_rows),
                            copy_source_mask.index_select(0, copy_rows),
                            copy_target_token_ids[copy_rows, copy_times].unsqueeze(1),
                            (
                                copy_target_positions[copy_rows, copy_times].unsqueeze(1)
                                if copy_target_positions is not None
                                else None
                            ),
                        )
                    else:
                        copy_loss = workspace_module.context_copy_loss(
                            _slot_features,
                            copy_source_features,
                            copy_source_token_ids,
                            copy_source_mask,
                            copy_target_token_ids,
                            copy_target_positions,
                        )
                    workspace_key_value_loss = workspace_key_value_loss + copy_loss.to(
                        dtype=task_loss.dtype
                    )
                binding_aux_targets = key_value_metadata.get("workspace_binding_aux_targets")
                if binding_aux_targets is not None:
                    binding_mask = binding_aux_targets.ge(0)
                    if binding_mask.any():
                        # Stage-5 induction needs an explicit intermediate
                        # objective: infer the bound MR/surface value at each
                        # query token before serializing the full answer.
                        # These labels are only attached to query positions,
                        # after the in-context examples have been observed.
                        if sparse_positions is not None:
                            binding_rows, binding_times = binding_mask.nonzero(as_tuple=True)
                            sparse_index = torch.full(
                                binding_mask.shape, -1, device=output.device, dtype=torch.long
                            )
                            sparse_index[sparse_positions[:, 0], sparse_positions[:, 1]] = (
                                torch.arange(sparse_positions.shape[0], device=output.device)
                            )
                            binding_logits = output[sparse_index[binding_rows, binding_times]]
                        else:
                            binding_logits = output[binding_mask]
                        workspace_key_value_loss = (
                            workspace_key_value_loss
                            + nn.functional.cross_entropy(
                                binding_logits,
                                binding_aux_targets[binding_mask].to(dtype=torch.long),
                            ).to(dtype=task_loss.dtype)
                            * 2.0
                        )
                if workspace_attentional_cue_readout:
                    workspace_module = getattr(rnn, "workspace", None)
                    if workspace_module is None or key_value_metadata is None:
                        raise RuntimeError(
                            "attentional frame supervision has no active workspace metadata"
                        )
                    frame_predictions = workspace_module.pop_attentional_frame_predictions()
                    frame_field_loss = dataset.workspace_attentional_frame_loss(
                        frame_predictions,
                        key_value_metadata,
                        device=device,
                        dtype=task_loss.dtype,
                    )
                    workspace_key_value_loss = workspace_key_value_loss + frame_field_loss
            workspace_state_loss = None
            if workspace_state_loss_weight > 0:
                workspace_module = getattr(rnn, "workspace", None)
                if workspace_module is None:
                    raise RuntimeError("workspace state supervision has no active workspace module")
                if state_supervision_positions is None or state_supervision_mask is None:
                    raise RuntimeError("workspace state supervision metadata was not initialized")
                event_predictions = workspace_module.pop_semantic_state_predictions()
                if event_predictions:
                    event_steps = torch.tensor(
                        [event_step for event_step, _ in event_predictions],
                        device=device,
                        dtype=torch.long,
                    )
                    position_logits = torch.stack(
                        [logits for _, logits in event_predictions], dim=1
                    ).float()
                    position_targets = state_supervision_positions.index_select(1, event_steps)
                    valid_states = state_supervision_mask.index_select(1, event_steps)
                    masked_targets = position_targets.masked_fill(~valid_states, -100)
                    num_positions = position_logits.shape[-1]
                    per_state_loss = nn.functional.cross_entropy(
                        position_logits.reshape(-1, num_positions),
                        masked_targets.reshape(-1),
                        reduction="none",
                        ignore_index=-100,
                    ).reshape_as(position_targets)
                    event_counts = valid_states.sum(dim=(0, 2)).to(per_state_loss.dtype)
                    active_events = event_counts.gt(0).to(per_state_loss.dtype)
                    event_losses = per_state_loss.sum(dim=(0, 2)) / event_counts.clamp_min(1.0)
                    workspace_state_loss = (event_losses * active_events).sum() / (
                        active_events.sum().clamp_min(1.0)
                    )
                    state_correct = (
                        ((position_logits.argmax(dim=-1) == position_targets) & valid_states)
                        .sum()
                        .to(task_loss.dtype)
                    )
                    state_count = valid_states.sum().to(task_loss.dtype)
                else:
                    workspace_state_loss = task_loss.new_zeros(())
                    state_correct = task_loss.new_zeros(())
                    state_count = task_loss.new_zeros(())
            nth_vector_loss = None
            if workspace_nth_farthest_exact_readout:
                workspace_module = getattr(rnn, "workspace", None)
                if (
                    workspace_module is None
                    or nth_vector_targets is None
                    or nth_vector_mask is None
                ):
                    raise RuntimeError(
                        "Nth-farthest vector supervision is missing workspace metadata"
                    )
                vector_predictions = workspace_module.pop_nth_farthest_vector_predictions()
                if vector_predictions:
                    vector_steps = torch.tensor(
                        [event_step for event_step, _ in vector_predictions],
                        device=device,
                        dtype=torch.long,
                    )
                    vector_logits = torch.stack(
                        [value for _, value in vector_predictions], dim=1
                    ).float()
                    vector_targets = nth_vector_targets.index_select(1, vector_steps)
                    vector_valid = nth_vector_mask.index_select(1, vector_steps).unsqueeze(-1)
                    vector_valid = vector_valid.expand_as(vector_targets) & vector_targets.ne(-100)
                    per_coordinate_loss = nn.functional.cross_entropy(
                        vector_logits.reshape(-1, 16),
                        vector_targets.reshape(-1),
                        reduction="none",
                        ignore_index=-100,
                    ).reshape_as(vector_targets)
                    per_event_counts = vector_valid.sum(dim=(0, 2, 3)).to(per_coordinate_loss.dtype)
                    active_events = per_event_counts.gt(0).to(per_coordinate_loss.dtype)
                    per_event_loss = per_coordinate_loss.sum(
                        dim=(0, 2, 3)
                    ) / per_event_counts.clamp_min(1.0)
                    nth_vector_loss = (
                        per_event_loss * active_events
                    ).sum() / active_events.sum().clamp_min(1.0)
                    nth_vector_correct = (
                        (vector_logits.argmax(dim=-1).eq(vector_targets) & vector_valid)
                        .sum()
                        .to(task_loss.dtype)
                    )
                    nth_vector_count = vector_valid.sum().to(task_loss.dtype)
                else:
                    nth_vector_loss = task_loss.new_zeros(())
                    nth_vector_correct = task_loss.new_zeros(())
                    nth_vector_count = task_loss.new_zeros(())
            retrieval_value_loss = None
            retrieval_value_correct = task_loss.new_zeros(())
            retrieval_value_count = task_loss.new_zeros(())
            retrieval_query_correct = task_loss.new_zeros(())
            retrieval_query_count = task_loss.new_zeros(())
            retrieval_query_found = task_loss.new_zeros(())
            retrieval_query_slots = task_loss.new_zeros(())
            if workspace_retrieval_exact_readout:
                workspace_module = getattr(rnn, "workspace", None)
                if (
                    workspace_module is None
                    or retrieval_value_targets is None
                    or retrieval_value_mask is None
                    or retrieval_query_targets is None
                ):
                    raise RuntimeError("retrieval value supervision metadata is missing")
                value_predictions = workspace_module.pop_retrieval_value_predictions()
                query_predictions = workspace_module.pop_retrieval_query_predictions()
                if value_predictions:
                    value_steps = torch.tensor(
                        [event_step for event_step, _, _ in value_predictions],
                        device=device,
                        dtype=torch.long,
                    )
                    value_logits = torch.stack(
                        [value for _, value, _ in value_predictions], dim=1
                    ).float()
                    value_found = torch.stack(
                        [found for _, _, found in value_predictions], dim=1
                    ).bool()
                    value_targets = retrieval_value_targets.index_select(1, value_steps)
                    value_valid = retrieval_value_mask.index_select(1, value_steps)
                    value_supervised = value_valid & value_found
                    supervised_targets = value_targets.masked_fill(~value_supervised, -100)
                    per_value_loss = nn.functional.cross_entropy(
                        value_logits.reshape(-1, 16),
                        supervised_targets.reshape(-1),
                        reduction="none",
                        ignore_index=-100,
                    ).reshape_as(value_targets)
                    per_event_counts = value_supervised.sum(dim=0).to(per_value_loss.dtype)
                    active_events = per_event_counts.gt(0).to(per_value_loss.dtype)
                    event_losses = per_value_loss.sum(dim=0) / per_event_counts.clamp_min(1.0)
                    retrieval_value_loss = (event_losses * active_events).sum() / (
                        active_events.sum().clamp_min(1.0)
                    )
                    value_predicted = value_logits.argmax(dim=-1)
                    retrieval_value_correct = (
                        (value_predicted.eq(value_targets) & value_valid & value_found)
                        .sum()
                        .to(task_loss.dtype)
                    )
                    retrieval_value_count = value_valid.sum().to(task_loss.dtype)
                else:
                    retrieval_value_loss = task_loss.new_zeros(())
                if query_predictions:
                    for (
                        query_step,
                        query_logits,
                        query_found_mask,
                        active_mask,
                    ) in query_predictions:
                        active = active_mask.bool()
                        targets = retrieval_query_targets[:, query_step]
                        predicted_values = query_logits.argmax(dim=-1)
                        valid_targets = active & targets.ge(0)
                        retrieval_query_correct += (
                            (predicted_values.eq(targets) & valid_targets).sum().to(task_loss.dtype)
                        )
                        retrieval_query_count += valid_targets.sum().to(task_loss.dtype)
                        retrieval_query_found += (
                            (query_found_mask.bool() & active).sum().to(task_loss.dtype)
                        )
                        retrieval_query_slots += active.sum().to(task_loss.dtype)
            if split_graph_forward_trace is not None and split_graph_forward_trace.active:
                split_graph_forward_trace.observe("task_output.loss", task_loss)
            if (
                sgr_prediction_decoder is not None
                and not isinstance(rnn, SurpriseRecallBackboneOnly)
                and not sgr_phase4_enabled
            ):
                prediction_logits = sgr_prediction_decoder(backbone_features[:, :-1])
                prediction_loss = _causal_prediction_loss(
                    prediction_logits,
                    input_seq,
                    sgr_prediction_decoder,
                    prediction_valid_mask,
                    dataset_stream_lengths,
                )

        if check_finite_this_step and not _first_nonfinite_report(task_loss, "task_loss", step):
            emit_failure_diagnostics("train")
            output = None
            task_loss = None
            hidden = None
            trace_split_graph_failure(
                step,
                "non-finite task loss",
                input_seq,
                target_digits,
                answer_mask,
                sequence_valid_mask,
                timespans,
            )
            raise FloatingPointError(
                f"[{run_id}] non-finite task loss at step {step}; "
                "stopping before backward/optimizer update to protect the checkpoint."
            )
        if (
            prediction_loss is not None
            and check_finite_this_step
            and not _first_nonfinite_report(prediction_loss, "sgr_prediction_loss", step)
        ):
            emit_failure_diagnostics("train")
            prediction_loss = None
            output = None
            hidden = None
            trace_split_graph_failure(
                step,
                "non-finite SGR prediction loss",
                input_seq,
                target_digits,
                answer_mask,
                sequence_valid_mask,
                timespans,
            )
            raise FloatingPointError(
                f"[{run_id}] non-finite SGR prediction loss at step {step}; stopping."
            )
        kl_loss, kl_diag = pop_total_kl(stochastic_heads, free_bits=FREE_BITS)  # Phase 1
        if check_finite_this_step and not _first_nonfinite_report(kl_loss, "kl_loss", step):
            emit_failure_diagnostics("train")
            raise FloatingPointError(
                f"[{run_id}] non-finite KL loss at step {step}; stopping before backward."
            )
        moe_aux_loss, moe_diag = (
            pop_total_moe_aux_loss(
                rnn.moe_layers,
                include_diagnostics=(
                    moe_diagnostics_enabled and running_micro_steps + 1 >= log_every
                ),
            )
            if moe_enabled
            else (torch.zeros((), device=device), {})
        )  # v8 (Option 4): Switch-style load-balancing loss, already scaled
        # by moe_load_balance_alpha inside SwitchMoE.pop_aux_loss() -- no
        # extra weighting applied here, unlike beta_eff*kl_loss below.
        adaptive_skill_loss = None
        if workspace_adaptive_active and isinstance(rnn, SplitGraphDNC):
            assert rnn.workspace_adaptive is not None
            adaptive_skill_loss = rnn.workspace_adaptive.pop_aux_loss()
        adaptive_v3_loss = None
        if workspace_adaptive_v3_enabled and isinstance(rnn, SplitGraphDNC):
            assert rnn.workspace is not None
            adaptive_v3_loss = rnn.workspace.pop_adaptive_v3_aux_loss()
        if check_finite_this_step and not _first_nonfinite_report(
            moe_aux_loss, "moe_aux_loss", step
        ):
            emit_failure_diagnostics("train")
            raise FloatingPointError(
                f"[{run_id}] non-finite MoE auxiliary loss at step {step}; "
                "stopping before backward."
            )
        if (
            adaptive_skill_loss is not None
            and check_finite_this_step
            and not _first_nonfinite_report(adaptive_skill_loss, "adaptive_skill_loss", step)
        ):
            emit_failure_diagnostics("train")
            raise FloatingPointError(
                f"[{run_id}] non-finite adaptive workspace loss at step {step}; stopping."
            )
        if (
            adaptive_v3_loss is not None
            and check_finite_this_step
            and not _first_nonfinite_report(adaptive_v3_loss, "adaptive_v3_loss", step)
        ):
            emit_failure_diagnostics("train")
            raise FloatingPointError(
                f"[{run_id}] non-finite adaptive workspace V3 loss at step {step}; stopping."
            )
        alloc_loss = rnn.pop_allocator_loss() if isinstance(rnn, SplitGraphDNC) else None
        mod_aux_loss = (
            rnn.modulation_head.pop_aux_loss()
            if getattr(rnn, "modulation_head", None) is not None
            else None
        )
        global_ramp = min(1.0, (step - anneal_start_step) / max(1, KL_ANNEAL_STEPS))
        lesson_dip_ramp = min(1.0, (step - lesson_dip_start_step) / max(1, LESSON_KL_DIP_STEPS))
        beta_eff = beta_target * global_ramp * lesson_dip_ramp
        ws_probe_loss = None
        _wsa = getattr(rnn, "_ws_aux", None)
        if (
            ws_probe_targets is not None
            and ws_probe_mask is not None
            and _wsa
            and "written" in _wsa
            and ws_probe_mask.any()
        ):
            _pl = rnn.parallel_workspace.probe(_wsa["written"]).float()
            ws_probe_loss = nn.functional.cross_entropy(
                _pl.transpose(1, 2),
                ws_probe_targets.long().masked_fill(~ws_probe_mask.bool(), -100),
                ignore_index=-100,
            )
        loss = (
            task_loss
            + (sgr_prediction_loss_weight * prediction_loss if prediction_loss is not None else 0.0)
            + (
                workspace_state_loss_weight * workspace_state_loss
                if workspace_state_loss is not None
                else 0.0
            )
            + (
                workspace_nth_farthest_vector_loss_weight * nth_vector_loss
                if nth_vector_loss is not None
                else 0.0
            )
            + (
                workspace_retrieval_value_loss_weight * retrieval_value_loss
                if retrieval_value_loss is not None
                else 0.0
            )
            + (
                workspace_key_value_loss_weight * workspace_key_value_loss
                if workspace_key_value_loss is not None
                else 0.0
            )
            + (
                language_induction_binding_loss_weight * language_induction_binding_loss
                if language_induction_binding_loss is not None
                else 0.0
            )
            + beta_eff * kl_loss
            + moe_aux_loss
            + (adaptive_skill_loss if adaptive_skill_loss is not None else 0.0)
            + (adaptive_v3_loss if adaptive_v3_loss is not None else 0.0)
            + (alloc_loss if alloc_loss is not None else 0.0)
            + (mod_aux_loss if mod_aux_loss is not None else 0.0)
            + (workspace_probe_loss_weight * ws_probe_loss if ws_probe_loss is not None else 0.0)
        )
        if nm_consolidation_enabled and consolidation_anchor:
            nm_multipliers = neuromodulator.multipliers()
            consolidation_penalty = loss.new_zeros(())
            for name, parameter in consolidation_params.items():
                anchor_entry = consolidation_anchor.get(name)
                if anchor_entry is None:
                    continue
                anchor_value, importance = anchor_entry
                group_scale = nm_multipliers.get(assign_group(name), 1.0)
                if nm_controller_mode != "consolidation":
                    group_scale *= (
                        neuromod_range if assign_group(name) == "backbone" else 1.0 / neuromod_range
                    )
                consolidation_penalty = (
                    consolidation_penalty
                    + (group_scale * importance * (parameter.float() - anchor_value).square()).sum()
                )
            loss = loss + 0.5 * neuromod_consolidation_lambda * consolidation_penalty
        if split_graph_forward_trace is not None and split_graph_forward_trace.active:
            split_graph_forward_trace.observe("training.total_loss", loss)
        if check_finite_this_step and not _first_nonfinite_report(loss, "total_loss", step):
            emit_failure_diagnostics("train")
            raise FloatingPointError(
                f"[{run_id}] non-finite total loss at step {step}; stopping before backward."
            )
        if split_graph_forward_trace is not None:
            split_graph_forward_trace.end_step(step)
        # A split language batch is one optimizer example made of several
        # recurrent forwards. Keep answer CE at full scale (answers occur in
        # the terminal segment), and average the per-segment auxiliary losses
        # so context/workspace supervision does not grow with chain length.
        segment_loss_weight = float(getattr(dataset, "segment_loss_weight", 1.0))
        backward_loss = segment_loss_weight * (task_loss + (loss - task_loss) / chain_steps)
        try:
            scaler.scale(backward_loss).backward()
        except RuntimeError:
            if anomaly_this_step:
                # Anomaly detection raises as soon as one backward node emits
                # NaN, before the normal post-backward failure path can flush
                # module-boundary summaries. Emit the hooks collected up to
                # that point while they still carry this step's evidence.
                emit_failure_diagnostics("train", include_gradients=True)
                segment_diagnostics.set_nonfinite_trace(False)
            raise
        running_forward_backward_seconds += time.perf_counter() - forward_backward_started
        if anomaly_this_step:
            torch.autograd.set_detect_anomaly(False)
            segment_diagnostics.set_nonfinite_trace(False)
        if dnc_trace_this_step and isinstance(rnn, SplitGraphDNC):
            rnn.memories[0].set_backward_trace(False, step=step)
        if optimizer_update_due:
            scaler.unscale_(optimizer)
            if nm_consolidation_enabled:
                for _name, _parameter in consolidation_params.items():
                    if _parameter.grad is not None:
                        consolidation_importance[_name].mul_(0.99).addcmul_(
                            _parameter.grad.detach().float(),
                            _parameter.grad.detach().float(),
                            value=0.01,
                        )
            bistable_debug_gradient_stats: dict[str, tuple[float, float, int]] = {}
            bistable_debug_parameter_before: dict[str, torch.Tensor] = {}
            if workspace_bistable_debug and isinstance(rnn, SplitGraphDNC):
                assert rnn.workspace is not None and rnn.workspace.bistable_gate is not None
                for name, parameter in rnn.workspace.bistable_gate.named_parameters():
                    bistable_debug_parameter_before[name] = parameter.detach().clone()
                    gradient = parameter.grad
                    if gradient is None:
                        bistable_debug_gradient_stats[name] = (0.0, 0.0, 0)
                        continue
                    finite_mask = torch.isfinite(gradient)
                    finite_gradient = torch.where(finite_mask, gradient, 0.0).detach().float()
                    finite_count = int(finite_mask.sum().item())
                    nonfinite_count = gradient.numel() - finite_count
                    norm = float(torch.linalg.vector_norm(finite_gradient.to(torch.float64)).cpu())
                    absmax = float(finite_gradient.abs().max().cpu())
                    bistable_debug_gradient_stats[name] = (
                        norm,
                        absmax,
                        nonfinite_count,
                    )
            independent_grad_norm = None
            if bistable_grad_probe is not None:
                step_parameter_norms = []
                for name, parameter in trainable_named_parameters:
                    if parameter.grad is None:
                        continue
                    parameter_norm = torch.linalg.vector_norm(
                        parameter.grad.detach().to(dtype=torch.float64)
                    )
                    probe = bistable_grad_probe[name]
                    probe["sum_sq"].add_(parameter_norm.square())
                    probe["max_step"].copy_(
                        torch.where(
                            parameter_norm > probe["max"],
                            torch.full_like(probe["max_step"], step),
                            probe["max_step"],
                        )
                    )
                    probe["max"].copy_(torch.maximum(probe["max"], parameter_norm))
                    step_parameter_norms.append(parameter_norm)
                if step_parameter_norms:
                    independent_grad_norm = torch.linalg.vector_norm(
                        torch.stack(step_parameter_norms)
                    )
                    bistable_grad_probe_global_max_step.copy_(
                        torch.where(
                            independent_grad_norm > bistable_grad_probe_global_max,
                            torch.full_like(bistable_grad_probe_global_max_step, step),
                            bistable_grad_probe_global_max_step,
                        )
                    )
                    bistable_grad_probe_global_max.copy_(
                        torch.maximum(bistable_grad_probe_global_max, independent_grad_norm)
                    )
                    bistable_grad_probe_steps += 1
            bistable_gate_grad_norm = 0.0
            if workspace_gate_variant == "bistable":
                assert isinstance(rnn, SplitGraphDNC) and rnn.workspace is not None
                assert rnn.workspace.bistable_gate is not None
                gate_gradient_items = [
                    (name, parameter.grad.detach())
                    for name, parameter in rnn.workspace.bistable_gate.named_parameters()
                    if parameter.grad is not None
                ]
                if not gate_gradient_items:
                    if workspace_bistable_debug:
                        report_bistable_nonfinite(
                            step,
                            bistable_forward_debug,
                            "no bistable gate parameter received a gradient",
                        )
                    emit_failure_diagnostics("train", include_gradients=True)
                    raise FloatingPointError(
                        f"[{run_id}] bistable write gate received no gradients at step {step}."
                    )
                gate_gradients = [gradient for _, gradient in gate_gradient_items]
                bistable_gate_grad_norm = float(
                    torch.linalg.vector_norm(
                        torch.cat(
                            [gradient.to(torch.float64).reshape(-1) for gradient in gate_gradients]
                        )
                    ).cpu()
                )
                if not math.isfinite(bistable_gate_grad_norm) or bistable_gate_grad_norm == 0.0:
                    gradient_debug_parts = []
                    for name, gradient in gate_gradient_items:
                        finite = torch.isfinite(gradient)
                        finite_values = gradient[finite]
                        finite_norm = (
                            float(torch.linalg.vector_norm(finite_values.to(torch.float64)).cpu())
                            if finite_values.numel()
                            else 0.0
                        )
                        finite_absmax = (
                            float(finite_values.abs().max().cpu()) if finite_values.numel() else 0.0
                        )
                        bad_count = gradient.numel() - finite_values.numel()
                        gradient_debug_parts.append(
                            f"{name}:finite_norm={finite_norm:.3g},"
                            f"finite_absmax={finite_absmax:.3g},nonfinite={bad_count}"
                        )
                    gradient_debug = " ".join(gradient_debug_parts)
                    if workspace_bistable_debug:
                        report_bistable_nonfinite(step, bistable_forward_debug, gradient_debug)
                    emit_failure_diagnostics("train", include_gradients=True)
                    raise FloatingPointError(
                        f"[{run_id}] bistable write gate gradient norm is "
                        f"{bistable_gate_grad_norm} at step {step}; "
                        f"parameter-gradient details: {gradient_debug}."
                    )
            # Log addition #2: capture the pre-clip gradient norm instead of
            # discarding clip_grad_norm_'s return value. Gives a β=0 baseline
            # gradient-scale trajectory to compare a future β>0 switch-in
            # against, useful for telling a genuine instability apart from the
            # expected one-off "shock" when sampling noise is switched on.
            # Clip every parameter in this optimizer, including output_proj.
            # Clipping only rnn.parameters() left the trainable prediction head
            # unbounded while its gradients were still being applied by Adam.
            if bistable_grad_probe is not None:
                # Gate-only bistable runs have three scalar trainables. Their raw
                # gradients can be large but finite; clipping_grad_norm_'s usual
                # FP32 sum-of-squares can overflow before it gets a chance to
                # rescale them. Compute the norm in FP64 and scale the original
                # gradients directly so Adam never sees the unbounded values.
                grad_norm = independent_grad_norm
                if grad_norm is None:
                    grad_norm = torch.zeros((), device=device, dtype=torch.float64)
                clip_coefficient = (max_grad_norm / grad_norm.clamp_min(1e-12)).clamp(max=1.0)
                for parameter in trainable_parameters:
                    if parameter.grad is not None:
                        parameter.grad.mul_(clip_coefficient.to(parameter.grad.dtype))
                postclip_grad_norm = grad_norm * clip_coefficient
            else:
                try:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        trainable_parameters, max_norm=max_grad_norm, error_if_nonfinite=True
                    )
                    # clip_grad_norm_ scales every gradient by this shared
                    # coefficient. Derive the resulting norm from its returned
                    # pre-clip norm instead of making another full pass over all
                    # model gradients on every training step.
                    clip_coefficient = (max_grad_norm / (grad_norm + 1e-6)).clamp(max=1.0)
                    postclip_grad_norm = grad_norm * clip_coefficient
                except RuntimeError as error:
                    if "non-finite" not in str(error):
                        raise
                    # error_if_nonfinite raises before applying the clip coefficient,
                    # preserving the original bad gradients for the diagnostic below.
                    grad_norm = torch.tensor(float("nan"), device=device)
                    postclip_grad_norm = torch.tensor(float("nan"), device=device)
            grad_norm_value = float(grad_norm)
            postclip_grad_norm_value = float(postclip_grad_norm)
            bistable_optimizer_updated = False
            if independent_grad_norm is not None and math.isfinite(grad_norm_value):
                relative_error = (
                    independent_grad_norm - grad_norm.detach().to(dtype=torch.float64)
                ).abs() / independent_grad_norm.clamp_min(1e-12)
                bistable_grad_probe_relative_error.copy_(
                    torch.maximum(bistable_grad_probe_relative_error, relative_error)
                )
            if not math.isfinite(grad_norm_value):
                if workspace_bistable_debug:
                    gradient_debug = " ".join(
                        f"{name}:norm={norm:.3g},absmax={absmax:.3g},nonfinite={bad}"
                        for name, (norm, absmax, bad) in bistable_debug_gradient_stats.items()
                    )
                    report_bistable_nonfinite(step, bistable_forward_debug, gradient_debug)
                grad_was_finite_since_eval = False
                consecutive_nonfinite_grad_steps += 1
                running_nonfinite_grad_steps += 1
                _report_first_nonfinite_gradient(
                    [(f"rnn.{name}", parameter) for name, parameter in rnn.named_parameters()]
                    + [
                        (f"output_proj.{name}", parameter)
                        for name, parameter in output_proj.named_parameters()
                    ],
                    step,
                )
                emit_failure_diagnostics("train", include_gradients=True)
                # Skip this optimizer update. GradScaler's found_inf scan happens
                # during unscale_; the explicit finite-norm check also covers
                # non-finite gradients that arise after that scan.
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                if consecutive_nonfinite_grad_steps >= 8:
                    raise FloatingPointError(
                        f"[{run_id}] {consecutive_nonfinite_grad_steps} consecutive optimizer "
                        f"steps had non-finite gradients (AMP scale={scaler.get_scale():.4g}); "
                        "stopping rather than silently training without parameter updates."
                    )
            else:
                consecutive_nonfinite_grad_steps = 0
                if (
                    nm_gate_enabled
                    and neuromodulator.gn_ema is not None
                    and grad_norm_value > neuromod_gate_kappa * max(neuromodulator.gn_ema, 1e-8)
                ):
                    # N3 keeps Adam's moments advancing while attenuating a
                    # gradient-spike update after the ordinary global clip.
                    for parameter in trainable_parameters:
                        if parameter.grad is not None:
                            parameter.grad.mul_(0.25)
                if (
                    neuromod_loss_outlier_gating
                    and neuromodulator.loss_observations >= 2
                    and neuromodulator.loss_fast is not None
                ):
                    _loss_value = float(task_loss.detach().float().mean().item())
                    _loss_std = math.sqrt(max(neuromodulator.loss_var or 0.0, 0.0))
                    if _loss_value > float(neuromodulator.loss_fast) + 3.0 * _loss_std:
                        for parameter in trainable_parameters:
                            if parameter.grad is not None:
                                parameter.grad.mul_(0.25)
                if neuromod_prediction_error_gating:
                    _pred_error = (
                        prediction_loss
                        if torch.is_tensor(prediction_loss)
                        else last_train_sgr_signal_diagnostics.get("mean")
                    )
                    if _pred_error is not None:
                        _pred_error_value = float(_pred_error.detach().float().item())
                        _pred_z = neuromodulator.pred_error_z(_pred_error_value)
                        _gate_scale = min(
                            1.5,
                            max(0.5, 1.0 + neuromod_prediction_beta * math.tanh(_pred_z)),
                        )
                        for parameter in trainable_parameters:
                            if parameter.grad is not None:
                                parameter.grad.mul_(_gate_scale)
                scaler.step(optimizer)
                scaler.update()
                bistable_optimizer_updated = True
        else:
            independent_grad_norm = None
            grad_norm_value = 0.0
            postclip_grad_norm_value = 0.0
            bistable_optimizer_updated = False
        if optimizer_update_due and workspace_bistable_debug and isinstance(rnn, SplitGraphDNC):
            assert rnn.workspace is not None and rnn.workspace.bistable_gate is not None
            clip_scale = (
                min(1.0, max_grad_norm / max(grad_norm_value, 1e-12))
                if math.isfinite(grad_norm_value)
                else float("nan")
            )
            parameter_reports = []
            for name, parameter in rnn.workspace.bistable_gate.named_parameters():
                grad_norm_raw, grad_absmax, bad_count = bistable_debug_gradient_stats.get(
                    name, (0.0, 0.0, 0)
                )
                before = bistable_debug_parameter_before.get(name, parameter.detach())
                after = parameter.detach()
                delta = after - before
                state = optimizer.state.get(parameter, {})
                exp_avg = state.get("exp_avg")
                exp_avg_sq = state.get("exp_avg_sq")
                step_state = state.get("step")
                adam_step = (
                    int(step_state.item()) if torch.is_tensor(step_state) else int(step_state or 0)
                )
                m_absmax = float(exp_avg.detach().abs().max().cpu()) if exp_avg is not None else 0.0
                v_max = float(exp_avg_sq.detach().max().cpu()) if exp_avg_sq is not None else 0.0
                parameter_reports.append(
                    f"{name}[v={float(after.cpu()):.4g},g_norm_raw={grad_norm_raw:.3g},"
                    f"g_absmax_raw={grad_absmax:.3g},g_nonfinite={bad_count},"
                    f"delta={float(delta.cpu()):.3g},m_absmax={m_absmax:.3g},"
                    f"v_max={v_max:.3g},adam_step={adam_step}]"
                )
            print(
                f"[{run_id}] [bistable-debug:update] step={step} "
                f"loss={float(loss.detach().cpu()):.5g} "
                f"task={float(task_loss.detach().cpu()):.5g} "
                f"kl={float(kl_loss.detach().cpu()):.5g} beta={beta_eff:.4g} "
                f"moe_aux={float(moe_aux_loss.detach().cpu()):.5g} "
                f"lr={optimizer.param_groups[0]['lr']:.5g} "
                f"preclip_global_norm={grad_norm_value:.4g} "
                f"clip_scale={clip_scale:.4g} max_grad_norm={max_grad_norm:g} "
                f"updated={bistable_optimizer_updated} amp_scale={scaler.get_scale():.4g} "
                f"forward[{bistable_forward_debug or 'unavailable'}] "
                f"parameters[{'; '.join(parameter_reports)}]"
            )
            # Segment hooks collect this optimizer step's per-call gate/slot,
            # controller, and DNC backward statistics. Emitting here gives a
            # step-resolved view, while the normal 100-step aggregation stays
            # unchanged for non-debug runs.
            segment_diagnostics.emit("train", include_gradients=True)
        # Log addition #3: AMP loss-scale value. A collapsing/repeatedly
        # halved scale is the standard AMP symptom of inf/NaN gradients --
        # the exp()/logvar path in the stochastic write head is the most
        # numerically fragile part of this pipeline, so a clean β=0 baseline
        # of scaler behavior is useful context once β>0 introduces that path.
        amp_scale = scaler.get_scale()
        running_task_loss += task_loss.detach() * segment_loss_weight
        running_kl_loss += kl_loss.detach()
        if workspace_state_loss is not None:
            running_workspace_state_loss += workspace_state_loss.detach()
            running_workspace_state_correct += state_correct.detach()
            running_workspace_state_count += state_count
        if workspace_key_value_loss is not None:
            running_workspace_key_value_loss += workspace_key_value_loss.detach()
        if nth_vector_loss is not None:
            running_nth_vector_loss += nth_vector_loss.detach()
            running_nth_vector_correct += nth_vector_correct.detach()
            running_nth_vector_count += nth_vector_count.detach()
        if retrieval_value_loss is not None:
            running_retrieval_value_loss += retrieval_value_loss.detach()
            running_retrieval_value_correct += retrieval_value_correct.detach()
            running_retrieval_value_count += retrieval_value_count.detach()
            running_retrieval_query_correct += retrieval_query_correct.detach()
            running_retrieval_query_count += retrieval_query_count.detach()
            running_retrieval_query_found += retrieval_query_found.detach()
            running_retrieval_query_slots += retrieval_query_slots.detach()
        if prediction_loss is not None:
            running_sgr_prediction_loss += prediction_loss.detach()
        if sparse_positions is not None and hasattr(dataset, "diversity_sparse"):
            running_div += dataset.diversity_sparse(output.detach(), answer_mask, sparse_positions)
        else:
            running_div += dataset.diversity(output.detach(), target_digits, answer_mask)
        if optimizer_update_due and math.isfinite(grad_norm_value):
            running_grad_norm += grad_norm_value
            running_postclip_grad_norm += postclip_grad_norm_value
            running_finite_grad_steps += 1
            if grad_norm_value > max_grad_norm:
                running_clipped_grad_steps += 1
        if workspace_reconsideration_window is not None:
            assert isinstance(rnn, SplitGraphDNC) and rnn.workspace is not None
            step_workspace_diag = rnn.workspace.last_diagnostics()
            for name, total in workspace_reconsideration_window.items():
                diag_val = step_workspace_diag.get(name)
                if diag_val is not None:
                    total.add_(diag_val.detach())
        if optimizer_update_due:
            step += 1
            _gate_ema_required = (
                nm_gate_enabled or neuromod_loss_outlier_gating or neuromod_prediction_error_gating
            )
            _nm_update_due = bool(neuromod_arms) and step % neuromod_every == 0
            if _gate_ema_required or _nm_update_due:
                _nm_loss = (
                    task_loss.detach().float().mean().item()
                    if torch.is_tensor(task_loss)
                    else float(task_loss)
                )
                neuromodulator.observe(
                    _nm_loss,
                    grad_norm_value,
                    grad_norm_value > max_grad_norm,
                    pred_error=(
                        float(prediction_loss.detach().float().mean().item())
                        if torch.is_tensor(prediction_loss)
                        else (
                            float(last_train_sgr_signal_diagnostics["mean"].detach().float().item())
                            if "mean" in last_train_sgr_signal_diagnostics
                            else None
                        )
                    ),
                )
            if _nm_update_due:
                neuromodulator.update(
                    step,
                    lesson_event=lesson_event_pending,
                    eval_signals={
                        "retention_drop": (
                            latest_retention_drop if neuromod_retention_control else 0.0
                        ),
                        "workspace_dependency_drop": latest_workspace_dependency_drop,
                        "moe_cv_load": float(moe_diag.get("moe_cv_load", 0.0)),
                        "moe_capacity_drop_frac": float(
                            moe_diag.get("moe_capacity_drop_frac", 0.0)
                        ),
                    },
                )
                lesson_event_pending = False
        if (
            optimizer_update_due
            and workspace_adaptive_v3_enabled
            and workspace_adaptive_v3_teacher_anneal_steps > 0
            and step % 100 == 0
            and isinstance(rnn, SplitGraphDNC)
        ):
            assert rnn.workspace is not None
            teacher_diagnostics = rnn.workspace.adaptive_v3_training_diagnostics()
            measured = []
            for name, teacher_val in teacher_diagnostics.items():
                if not name.startswith("teacher_feature_off_") or not name.endswith("_accuracy"):
                    continue
                count_value = teacher_diagnostics.get(f"{name}_count")
                if count_value is None or float(count_value.item()) <= 0:
                    continue
                measured.append(float(teacher_val.item()))
            if measured:
                anneal_delta = (
                    (
                        workspace_adaptive_v3_teacher_weight
                        - workspace_adaptive_v3_teacher_min_weight
                    )
                    * 100.0
                    / workspace_adaptive_v3_teacher_anneal_steps
                )
                if min(measured) >= workspace_adaptive_v3_teacher_accuracy_threshold:
                    adaptive_v3_teacher_weight_current = max(
                        workspace_adaptive_v3_teacher_min_weight,
                        adaptive_v3_teacher_weight_current - anneal_delta,
                    )
                else:
                    adaptive_v3_teacher_weight_current = min(
                        workspace_adaptive_v3_teacher_weight,
                        adaptive_v3_teacher_weight_current + anneal_delta,
                    )

        running_log_steps += int(optimizer_update_due)
        running_micro_steps += 1
        if (
            optimizer_update_due
            and alloc_enabled
            and not workspace_allocator_label_addresses_only
            and step % 100 == 0
            and rnn.allocator_stats
        ):
            _d = 100.0 / max(1, workspace_allocator_anneal_steps)
            _acc = min(float(v) for v in rnn.allocator_stats.values())
            # Predicted addresses are not aligned with the gold KV/readout
            # targets yet. Keep them fully out of the routing path until both
            # allocator heads are at least 95% accurate; Stage-5 runs should
            # normally use --workspace-allocator-label-addresses-only.
            target_alloc_p = 1.0 if _acc >= 0.95 else 0.0
            alloc_p = (
                min(target_alloc_p, alloc_p + _d)
                if alloc_p < target_alloc_p
                else max(target_alloc_p, alloc_p - _d)
            )
            rnn.allocator_use_prob = alloc_p
            rnn.allocator.use_prob.fill_(alloc_p)
            print(
                f"[{run_id}] Step {step} allocator acc="
                + ",".join(f"{k}:{float(v):.3f}" for k, v in rnn.allocator_stats.items())
                + f" predicted-key prob={alloc_p:.3f}"
            )
        if optimizer_update_due:
            current_lr = set_lr(step)  # Phase 1 FIX: clamped manual LR, replaces scheduler.step()

        # Dynamic-N (usage-triggered), macro-scale: record this just-finished
        # episode's memory-usage saturation and, if the trigger has been
        # sustained past cooldown, resize nr_cells before the NEXT episode's
        # forward pass. Placed here -- after scaler.step()/scaler.update()
        # above, using `hidden` from the forward pass that just completed --
        # so a resize never touches a live autograd graph: this episode's
        # backward pass and optimizer step are both already done, and the
        # very next `hidden = (None, None, None)` at the top of the loop
        # means nothing carries the old size forward anyway (same "no
        # cross-episode memory content to preserve" fact static Option 2
        # relies on -- see dynamic_memory_resize.py's module docstring).
        # This record()/should_grow() split (see dynamic_n_controller.py) is
        # deliberately timing-agnostic -- it's what lets a future mid-episode
        # (micro-scale) variant reuse the same decision core fed from a
        # per-timestep usage reading instead, without redesigning the
        # EMA/cooldown logic.
        if optimizer_update_due and dynamic_n_ctrl is not None:
            with torch.no_grad():
                # mem_hidden's shape differs by controller: MambaDNC's
                # _init_hidden returns mhx as a bare dict for rnn_type!=
                # 'mamba' (deferring to stock dnc.DNC._init_hidden, share_
                # memory_between_layers=True case), but wraps it in a
                # single-entry list for rnn_type=='mamba' (see
                # mamba_controller.py's _init_hidden memory-state branch,
                # which is otherwise byte-identical to upstream). Both cases
                # are layer 0 of a single shared Memory in this project, so
                # this just picks the right unwrap for whichever controller
                # is active rather than hardcoding one shape.
                mem_hidden = hidden[1]
                mhx = mem_hidden[0] if isinstance(mem_hidden, list) else mem_hidden
                usage = mhx["usage_vector"].float()
                frac_saturated = (usage > DYNAMIC_N_USAGE_HIGH).float().mean().item()
            dynamic_n_ctrl.record(frac_saturated)
            last_frac_saturated = frac_saturated
            current_nr_cells = rnn.memories[0].nr_cells
            new_n = dynamic_n_ctrl.should_grow(current_nr_cells)
            if new_n is not None:
                ema_at_trigger = dynamic_n_ctrl.ema  # captured before mark_grown() resets it to 0.0
                resize_memory(rnn, new_n, device=device, optimizer=optimizer)
                dynamic_n_ctrl.mark_grown(step, current_nr_cells, new_n)
                print(
                    f"[{run_id}] Step {step} Dynamic-N growth: nr_cells "
                    f"{current_nr_cells} -> {new_n} (usage-saturation EMA "
                    f"{ema_at_trigger:.3f} had reached the "
                    f"{dynamic_n_ctrl.trigger_frac:.2f} trigger, sustained "
                    f"past cooldown)"
                )
                assert dynamic_n_log_writer is not None and dynamic_n_log_file is not None
                dynamic_n_log_writer.writerow(
                    [
                        step,
                        curriculum.lesson + 1,
                        current_nr_cells,
                        new_n,
                        ema_at_trigger,
                    ]
                )
                dynamic_n_log_file.flush()

        if running_log_steps >= log_every:
            window_steps = max(running_micro_steps, 1)
            window_optimizer_steps = running_log_steps
            # CUDA launches are asynchronous. Synchronize at the measurement
            # boundary, then report training throughput with periodic
            # evaluation time removed (evaluation remains reported separately).
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            # t0 is advanced by each evaluation duration below, so evaluation
            # time is already excluded from this training-only window.
            elapsed = max(time.time() - t0, 1e-9)
            measured_prep_total = running_batch_prepare_seconds + running_forward_backward_seconds
            batch_prepare_share = (
                running_batch_prepare_seconds / measured_prep_total
                if measured_prep_total > 0
                else 0.0
            )
            total_elapsed = time.time() - t_run_start  # log addition #5
            avg_task = (
                running_task_loss.item()
                if torch.is_tensor(running_task_loss)
                else running_task_loss
            ) / max(window_optimizer_steps, 1)
            avg_workspace_state_loss = (
                (
                    running_workspace_state_loss.item()
                    if torch.is_tensor(running_workspace_state_loss)
                    else running_workspace_state_loss
                )
                / window_steps
                if workspace_state_loss_weight > 0
                else None
            )
            avg_workspace_key_value_loss = (
                (
                    running_workspace_key_value_loss.item()
                    if torch.is_tensor(running_workspace_key_value_loss)
                    else running_workspace_key_value_loss
                )
                / window_steps
                if workspace_key_value_loss_weight > 0
                else None
            )
            avg_workspace_state_accuracy = (
                (
                    running_workspace_state_correct.item()
                    if torch.is_tensor(running_workspace_state_correct)
                    else running_workspace_state_correct
                )
                / max(
                    running_workspace_state_count.item()
                    if torch.is_tensor(running_workspace_state_count)
                    else running_workspace_state_count,
                    1,
                )
                if workspace_state_loss_weight > 0
                else None
            )
            avg_workspace_state_count = (
                (
                    running_workspace_state_count.item()
                    if torch.is_tensor(running_workspace_state_count)
                    else running_workspace_state_count
                )
                / window_steps
                if workspace_state_loss_weight > 0
                else None
            )
            avg_nth_vector_loss = (
                (
                    running_nth_vector_loss.item()
                    if torch.is_tensor(running_nth_vector_loss)
                    else running_nth_vector_loss
                )
                / window_steps
                if workspace_nth_farthest_exact_readout
                else None
            )
            avg_nth_vector_accuracy = (
                (
                    running_nth_vector_correct.item()
                    if torch.is_tensor(running_nth_vector_correct)
                    else running_nth_vector_correct
                )
                / max(
                    running_nth_vector_count.item()
                    if torch.is_tensor(running_nth_vector_count)
                    else running_nth_vector_count,
                    1,
                )
                if workspace_nth_farthest_exact_readout
                else None
            )
            avg_retrieval_value_loss = (
                (
                    running_retrieval_value_loss.item()
                    if torch.is_tensor(running_retrieval_value_loss)
                    else running_retrieval_value_loss
                )
                / window_steps
                if workspace_retrieval_exact_readout
                else None
            )
            avg_retrieval_value_accuracy = (
                (
                    running_retrieval_value_correct.item()
                    if torch.is_tensor(running_retrieval_value_correct)
                    else running_retrieval_value_correct
                )
                / max(
                    running_retrieval_value_count.item()
                    if torch.is_tensor(running_retrieval_value_count)
                    else running_retrieval_value_count,
                    1,
                )
                if workspace_retrieval_exact_readout
                else None
            )
            avg_retrieval_query_accuracy = (
                (
                    running_retrieval_query_correct.item()
                    if torch.is_tensor(running_retrieval_query_correct)
                    else running_retrieval_query_correct
                )
                / max(
                    running_retrieval_query_count.item()
                    if torch.is_tensor(running_retrieval_query_count)
                    else running_retrieval_query_count,
                    1,
                )
                if workspace_retrieval_exact_readout
                else None
            )
            avg_retrieval_lookup_rate = (
                (
                    running_retrieval_query_found.item()
                    if torch.is_tensor(running_retrieval_query_found)
                    else running_retrieval_query_found
                )
                / max(
                    running_retrieval_query_slots.item()
                    if torch.is_tensor(running_retrieval_query_slots)
                    else running_retrieval_query_slots,
                    1,
                )
                if workspace_retrieval_exact_readout
                else None
            )
            avg_sgr_prediction_loss = (
                (
                    running_sgr_prediction_loss.item()
                    if torch.is_tensor(running_sgr_prediction_loss)
                    else running_sgr_prediction_loss
                )
                / window_steps
                if sgr_prediction_decoder is not None
                else None
            )
            if surprise_recall_logger is not None:
                surprise_recall_logger.write_training_batch(
                    step,
                    curriculum.lesson + 1,
                    dataset.last_batch_examples,
                    task_loss=avg_task,
                    prediction_loss=avg_sgr_prediction_loss,
                )
            avg_kl = (
                running_kl_loss.item() if torch.is_tensor(running_kl_loss) else running_kl_loss
            ) / window_steps
            avg_div = (
                float(running_div.item()) / window_steps
                if torch.is_tensor(running_div)
                else running_div / window_steps
            )
            avg_grad_norm = running_grad_norm / max(running_finite_grad_steps, 1)
            avg_postclip_grad_norm = running_postclip_grad_norm / max(running_finite_grad_steps, 1)
            _nm_diag = neuromodulator.diagnostics()
            _nm_mults = neuromodulator.multipliers()
            _nm_lr: dict[str, float] = {}
            for _group in optimizer.param_groups:
                _name = str(_group.get("nm_group", "backbone"))
                _nm_lr[_name] = float(_group["lr"])
            for _name, _mult in _nm_mults.items():
                neuromod_log_writer.writerow(
                    [
                        step,
                        curriculum.lesson + 1,
                        _name,
                        _mult,
                        _nm_lr.get(_name),
                        _nm_diag["loss_fast"],
                        _nm_diag["loss_slow"],
                        _nm_diag["gn_ema"],
                    ]
                )
            neuromod_log_file.flush()
            kl_contrib = (
                beta_eff * avg_kl
            )  # actual beta*L_KL added to total loss, vs. avg_kl (pre-beta, raw clamped sum)
            gpu_mem_peak_mb = (
                torch.cuda.max_memory_allocated(device) / 1e6 if torch.cuda.is_available() else 0.0
            )
            dyn_n_str = ""
            if dynamic_n_ctrl is not None:
                dyn_n_str = (
                    f"| dynN[nr_cells {rnn.memories[0].nr_cells} frac_sat {last_frac_saturated:.3f} "
                    f"ema {dynamic_n_ctrl.ema:.3f} cooldown {dynamic_n_ctrl.cooldown_remaining}] "
                )

            track_lesson_state = getattr(curriculum, "track_lessons", None)
            if isinstance(track_lesson_state, dict):
                track_lesson_text = ",".join(
                    f"{track.removeprefix('lang_')}={level + 1}"
                    for track, level in track_lesson_state.items()
                )
                lesson_status = (
                    f"MaxLesson {curriculum.lesson + 1}/{len(curriculum.table)} "
                    f"| TrackLessons[{track_lesson_text}]"
                )
            else:
                lesson_status = f"Lesson {curriculum.lesson + 1}/{len(curriculum.table)}"

            parts = [
                f"[{run_id}] Step {step}/{total_steps} | {lesson_status}",
                f"L_task {avg_task:.4f}",
            ]
            parts.append(
                "neuro[mult "
                + " ".join(
                    f"{label}={_nm_mults.get(group, 1.0):.3f}"
                    for label, group in (
                        ("backbone", "backbone"),
                        ("moe", "moe"),
                        ("ws", "workspace"),
                        ("mod", "modulation"),
                        ("head", "task_head"),
                    )
                )
                + f" | {_nm_diag['loss_fast'] if _nm_diag['loss_fast'] is not None else float('nan'):.4g}/"
                + f"{_nm_diag['loss_slow'] if _nm_diag['loss_slow'] is not None else float('nan'):.4g} "
                + f"gn_ema={_nm_diag['gn_ema'] if _nm_diag['gn_ema'] is not None else float('nan'):.4g}]"
            )
            if getattr(dataset, "name", None) == "workspace-capability":
                parts.append(
                    f"seq_max/mean {dataset.last_batch_sequence_max}/"
                    f"{dataset.last_batch_sequence_mean:.1f} "
                    f"batch_pad_util {dataset.last_batch_padding_utilization:.1%}"
                )
            if avg_workspace_state_loss is not None:
                parts.append(
                    f"L_ws_state {avg_workspace_state_loss:.4f} "
                    f"acc={avg_workspace_state_accuracy:.1%} "
                    f"states/batch={avg_workspace_state_count:.1f}"
                )
            if avg_workspace_key_value_loss is not None:
                parts.append(f"L_ws_kv {avg_workspace_key_value_loss:.4f}")
            if avg_nth_vector_loss is not None:
                parts.append(
                    f"L_nth_vec {avg_nth_vector_loss:.4f} "
                    f"coord_acc={avg_nth_vector_accuracy:.1%} "
                    f"coords/batch={((running_nth_vector_count.item() if torch.is_tensor(running_nth_vector_count) else running_nth_vector_count) / window_steps):.1f}"
                )
            if avg_retrieval_value_loss is not None:
                parts.append(
                    f"L_ws_retrieval {avg_retrieval_value_loss:.4f} "
                    f"write_acc={avg_retrieval_value_accuracy:.1%} "
                    f"query_value_acc={avg_retrieval_query_accuracy:.1%} "
                    f"slot_found={avg_retrieval_lookup_rate:.1%}"
                )
            if avg_sgr_prediction_loss is not None:
                parts.append(f"L_pred {avg_sgr_prediction_loss:.4f}")
            sgr_signal_values = {
                key: float(value.detach().float().item())
                for key, value in last_train_sgr_signal_diagnostics.items()
            }
            if sgr_phase2_arm is not None or sgr_phase4_enabled:
                parts.append(
                    "sgr_error["
                    f"mean={sgr_signal_values.get('mean', 0.0):.3f} "
                    f"abs_mean={sgr_signal_values.get('abs_mean', 0.0):.3f} "
                    f"positive={sgr_signal_values.get('positive_frac', 0.0):.1%} "
                    f"gate_mean={sgr_signal_values.get('gate_mean', 0.0):.3f}]"
                )
                if sgr_dnc_write_salience:
                    parts.append(
                        "dnc_error_write_scale="
                        f"{rnn.memories[0].sgr_error_to_write_strength.detach().item():.4g}"
                    )
            if kl_on:
                parts += [
                    f"L_KL {avg_kl:.4f}",
                    f"beta {beta_eff:.4f}",
                    f"KL_contrib {kl_contrib:.4f}",
                    f"KL[mean {kl_diag['kl_mean']:.4f} max {kl_diag['kl_max']:.4f}]",
                    f"clamp_frac {kl_diag['clamp_frac']:.4f}",
                    f"floor_frac {kl_diag['floor_frac']:.4f}",
                    f"snapshot_step {kl_diag['snapshot_step']}",
                ]
            parts += [
                f"diversity {avg_div:.2f}",
                f"{window_optimizer_steps / elapsed:.2f} optimizer_steps/s "
                f"{window_steps / elapsed:.2f} segment_steps/s",
                f"eval_overhead {running_eval_seconds:.1f}s",
                f"data_prep {running_batch_prepare_seconds:.2f}s "
                f"({batch_prepare_share:.1%} of prep+forward/backward) "
                f"fwd_bwd {running_forward_backward_seconds:.2f}s",
                f"LR {current_lr:.6f}",
                f"grad_norm {avg_grad_norm:.4g}",
                f"postclip_grad_norm {avg_postclip_grad_norm:.4g}",
                f"nonfinite_grad_steps {running_nonfinite_grad_steps}",
                f"clipped_grad_steps {running_clipped_grad_steps}/{running_finite_grad_steps}",
            ]
            if split_graph_activation_checkpointing:
                parts.append(
                    f"act_ckpt={'on' if activation_checkpointing_this_step else 'off'}"
                    f"(seq={int(input_seq.shape[1])})"
                )
            if amp_enabled:
                parts.append(f"amp_scale {amp_scale:.1f}")
            parts.append(f"gpu_mem_peak_mb {gpu_mem_peak_mb:.1f}")
            if activation_offload_to_cpu:
                if activation_offload_stats is None:
                    raise RuntimeError("activation offload statistics were not collected")
                offload_mb = activation_offload_stats["offloaded_bytes"] / (1024 * 1024)
                resident_mb = activation_offload_stats["resident_bytes"] / (1024 * 1024)
                host_rss_mb, host_peak_mb, host_pinned_mb = _host_memory_snapshot_mb()
                offload_report = (
                    f"saved_cpu_mb {offload_mb:.1f}/{activation_offload_cpu_budget_mb} "
                    f"resident_saved_mb {resident_mb:.1f} "
                    f"offloaded_tensors {activation_offload_stats['offloaded_tensors']}"
                )
                if host_rss_mb is not None:
                    offload_report += f" host_rss_mb {host_rss_mb:.0f}"
                if host_peak_mb is not None:
                    offload_report += f" host_peak_mb {host_peak_mb:.0f}"
                if host_pinned_mb is not None:
                    offload_report += f" host_pinned_mb {host_pinned_mb:.0f}"
                parts.append(offload_report)
            if moe_enabled and moe_diagnostics_enabled:
                parts.append(f"moe_aux {float(moe_aux_loss.detach()):.4f}")
                parts += [
                    f"moe_cv_load {moe_diag.get('moe_cv_load', 0.0):.4f}",
                    f"moe_max_load_frac {moe_diag.get('moe_max_load_frac', 0.0):.4f}",
                    f"moe_capacity_drop {moe_diag.get('moe_capacity_drop_frac', 0.0):.1%}",
                ]
                parts.extend(_format_moe_layer_reports(moe_diag))
            if adaptive_skill_loss is not None:
                parts.append(f"adaptive_skill_aux {adaptive_skill_loss.detach().item():.5f}")
            if adaptive_v3_loss is not None:
                parts.append(f"adaptive_v3_aux {adaptive_v3_loss.detach().item():.5f}")
            if workspace_adaptive_v3_enabled:
                v3_diagnostics = rnn.workspace.adaptive_v3_training_diagnostics()
                context_diagnostics = [
                    f"{label}:{float(v3_diagnostics[key]):.3f}"
                    for label, key in (
                        ("routed_rms", "controller_routed_context_rms"),
                        ("slot_rms", "controller_slot_context_rms"),
                        ("backbone_rms", "controller_backbone_context_rms"),
                        ("inv_temp", "binding_inverse_temperature"),
                    )
                    if key in v3_diagnostics
                ]
                if context_diagnostics:
                    parts.append(f"adaptive_v3_context[{','.join(context_diagnostics)}]")
                candidate_events = [
                    f"{label}:{value}"
                    for label, value in (
                        ("tokens", running_v3_candidate_tokens),
                        ("executed", running_v3_executed_tokens),
                        ("steps", running_v3_candidate_steps),
                    )
                ]
                if candidate_events:
                    parts.append(f"adaptive_v3_events[{','.join(candidate_events)}]")
                operation_probability = v3_diagnostics.get("operation_probability")
                if operation_probability is not None:
                    route_names = getattr(
                        rnn.workspace.adaptive_v3,
                        "operator_names",
                        (
                            "noop",
                            "copy",
                            "add_mod",
                            "compare",
                            "select",
                            "rank",
                            "sort",
                            "swap",
                            "reduce",
                        ),
                    )
                    route_summary = ",".join(
                        f"{name}:{float(value):.2f}"
                        for name, value in zip(route_names, operation_probability)
                    )
                    parts.append(f"adaptive_v3_route[{route_summary}]")
                teacher_loss_parts = [
                    f"{label}:{float(v3_diagnostics[key]):.3f}"
                    for label, key in (
                        ("op", "teacher_operation_loss"),
                        ("operand0", "teacher_operand0_loss"),
                        ("operand1", "teacher_operand1_loss"),
                        ("output", "teacher_output_loss"),
                        ("output1", "teacher_output1_loss"),
                        ("bind0", "teacher_operand0_binding_loss"),
                        ("bind1", "teacher_operand1_binding_loss"),
                        ("write0", "teacher_destination0_binding_loss"),
                        ("write1", "teacher_destination1_binding_loss"),
                    )
                    if key in v3_diagnostics
                ]
                teacher_accuracy_parts = [
                    f"{label}:{float(v3_diagnostics[key]):.2f}"
                    for label, key in (
                        ("op", "teacher_operation_accuracy"),
                        ("active_op", "teacher_active_operation_accuracy"),
                        ("operand0", "teacher_operand0_accuracy"),
                        ("operand1", "teacher_operand1_accuracy"),
                        ("output", "teacher_output_accuracy"),
                        ("output1", "teacher_output1_accuracy"),
                        ("bind0", "teacher_operand0_binding_accuracy"),
                        ("bind1", "teacher_operand1_binding_accuracy"),
                        ("write0", "teacher_destination0_binding_accuracy"),
                        ("write1", "teacher_destination1_binding_accuracy"),
                        ("off_op", "teacher_feature_off_active_operation_accuracy"),
                        ("off_read0", "teacher_feature_off_operand0_accuracy"),
                        ("off_read1", "teacher_feature_off_operand1_accuracy"),
                        ("off_value", "teacher_feature_off_output_accuracy"),
                        ("off_commit", "teacher_feature_off_destination0_binding_accuracy"),
                    )
                    if key in v3_diagnostics
                ]
                teacher_operator_loss_parts = [
                    f"{name}:{float(v3_diagnostics[f'teacher_op_loss_{name}']):.3f}/"
                    f"{int(v3_diagnostics[f'teacher_op_loss_{name}_count'].item())}"
                    for name in getattr(
                        rnn.workspace.adaptive_v3,
                        "operator_names",
                        (
                            "noop",
                            "copy",
                            "add_mod",
                            "compare",
                            "select",
                            "rank",
                            "sort",
                            "swap",
                            "reduce",
                        ),
                    )
                    if f"teacher_op_loss_{name}" in v3_diagnostics
                ]
                teacher_operator_output_parts = [
                    f"{name}:{float(v3_diagnostics[f'teacher_operator_output_loss_{name}']):.3f}/"
                    f"{int(v3_diagnostics[f'teacher_operator_output_loss_{name}_count'].item())}"
                    for name in (
                        "copy",
                        "add_mod",
                        "compare",
                        "select",
                        "rank",
                        "sort",
                        "swap",
                        "reduce",
                    )
                    if f"teacher_operator_output_loss_{name}" in v3_diagnostics
                ]
                if teacher_loss_parts or teacher_accuracy_parts:
                    parts.append(
                        f"adaptive_v3_teacher[w={adaptive_v3_teacher_weight_for_step:.3f};"
                        f"loss {','.join(teacher_loss_parts)};"
                        f"acc {','.join(teacher_accuracy_parts)};"
                        f"op_loss/count {','.join(teacher_operator_loss_parts)};"
                        f"forced_output_loss/count {','.join(teacher_operator_output_parts)}]"
                    )
                batch_stats = getattr(dataset, "last_adaptive_v3_batch_stats", {})
                if batch_stats:
                    reported_tracks = set(workspace_adaptive_v3_feature_off_tracks) | set(
                        workspace_adaptive_v3_always_feature_off_tracks
                    )
                    parts.append(
                        "adaptive_v3_feature_off["
                        + ",".join(
                            f"{track}:{stats['manual_off']}/{stats['episodes']}"
                            for track, stats in sorted(batch_stats.items())
                            if track in reported_tracks
                        )
                        + "]"
                    )
            workspace_diag: dict[str, Any] = {}
            if workspace_enabled and isinstance(rnn, SplitGraphDNC):
                if rnn.workspace is None:
                    parts.append("workspace[bypassed: slots=0]")
                else:
                    workspace_diag = rnn.workspace.last_diagnostics()
                    if workspace_diag:
                        parts.append(
                            "workspace["
                            f"write_mass {workspace_diag['write_mass'].item():.3f} "
                            f"active_writes {workspace_diag['active_write_frac'].item():.1%} "
                            f"write_gate {workspace_diag['write_gate_mean'].item():.3f} "
                            f"slot_rms {workspace_diag['slot_rms'].item():.3f} "
                            f"broadcast/specialist {workspace_diag['broadcast_to_specialist_ratio'].item():.3f} "
                            f"read_gate {workspace_diag['read_gate'].item():.3f}]"
                        )
                        if workspace_entity_keyed_writes:
                            parts.append(
                                "workspace_address["
                                f"matched {workspace_diag['address_match_frac'].item():.1%} "
                                f"allocated {workspace_diag['address_allocation_frac'].item():.1%} "
                                f"overflow {workspace_diag['address_capacity_overflow_frac'].item():.1%} "
                                f"occupied {workspace_diag['address_occupied_frac'].item():.1%}]"
                            )
                        if "prediction_error_write_scale_rms" in workspace_diag:
                            parts.append(
                                "sgr_workspace_write_scale_rms="
                                f"{workspace_diag['prediction_error_write_scale_rms'].item():.4g}"
                            )
                        if workspace_reconsideration_enabled:
                            parts.append(
                                "reconsideration["
                                f"eligible "
                                f"{workspace_diag['reconsideration_eligible_frac'].item():.1%} "
                                f"surprise "
                                f"{workspace_diag['reconsideration_surprise_mean'].item():.3f} "
                                f"trigger "
                                f"{workspace_diag['reconsideration_trigger_frac'].item():.1%} "
                                f"changed "
                                f"{workspace_diag['reconsideration_changed_frac'].item():.1%} "
                                f"delta_rms "
                                f"{workspace_diag['reconsideration_state_delta_rms'].item():.3f}]"
                            )
                            if "prediction_error_mean" in workspace_diag:
                                parts.append(
                                    "sgr_reconsideration_error["
                                    f"raw={workspace_diag['prediction_error_mean'].item():.3f} "
                                    f"ema={workspace_diag['reconsideration_prediction_error_mean'].item():.3f}]"
                                )
                        if "gate_low_frac" in workspace_diag:
                            print(
                                f"[{run_id}] [bistable] p_mean="
                                f"{workspace_diag['gate_probability_mean'].item():.3f} "
                                f"low/mid/high="
                                f"{workspace_diag['gate_low_frac'].item():.1%}/"
                                f"{workspace_diag['gate_mid_frac'].item():.1%}/"
                                f"{workspace_diag['gate_high_frac'].item():.1%} "
                                f"commit_freq={workspace_diag['write_frequency'].item():.1%} "
                                f"selection_peak="
                                f"{workspace_diag['selection_strength_mean'].item():.3f} "
                                f"gate_grad_norm={bistable_gate_grad_norm:.3g}"
                            )
                            if "gate_histogram" in workspace_diag:
                                histogram = ",".join(
                                    f"{value:.2f}"
                                    for value in workspace_diag["gate_histogram"].tolist()
                                )
                                print(
                                    f"[{run_id}] [bistable] probability_histogram_10bin={histogram}"
                                )
                            if "writer_frequency" in workspace_diag:
                                writer_frequency = ",".join(
                                    f"{value:.3f}"
                                    for value in workspace_diag["writer_frequency"].tolist()
                                )
                                print(f"[{run_id}] [workspace] writer_frequency={writer_frequency}")
                    workspace_kv_diag = rnn.workspace_kv_diagnostics
                    if workspace_write_to_kv and workspace_kv_diag:
                        parts.append(
                            "workspace_kv["
                            f"commit_rate {workspace_kv_diag['workspace_kv_commit_fraction'].item():.1%} "
                            f"records {workspace_kv_diag['workspace_kv_committed_records'].item():.0f} "
                            f"history {workspace_kv_diag['workspace_kv_history_records'].item():.1f} "
                            f"read_rms {workspace_kv_diag['workspace_kv_read_rms'].item():.3f}]"
                        )
                if rnn.workspace_adaptive is not None:
                    adaptive_diag = rnn.workspace_adaptive.last_diagnostics()
                    if adaptive_diag:
                        route_frequency = ",".join(
                            f"{value:.2f}"
                            for value in adaptive_diag["route_frequency"].cpu().tolist()
                        )
                        output_scales = adaptive_diag["output_scale"].detach().cpu().reshape(-1)
                        scale_text = ",".join(f"{value:.3f}" for value in output_scales.tolist())
                        routing_info = (
                            f" mi={adaptive_diag['routing_mutual_information'].item():.3f}"
                            if "routing_mutual_information" in adaptive_diag
                            else ""
                        )
                        parts.append(
                            "workspace_adaptive["
                            f"route={route_frequency} "
                            f"entropy={adaptive_diag['route_entropy'].item():.3f} "
                            f"delta_rms={adaptive_diag['adaptive_delta_rms'].item():.4g} "
                            f"scale={scale_text}{routing_info} "
                            f"balance={adaptive_diag['balance_loss'].item():.4g}]"
                        )
            if getattr(rnn, "modulation_head", None) is not None:
                _md = {k: float(v) for k, v in rnn.modulation_head.last_diagnostics.items()}
                _ms = {
                    k: float(v)
                    for k, v in getattr(rnn.backbone, "last_modulation_stats", {}).items()
                }
                parts.append(
                    "mod[" + " ".join(f"{k}={v:.3g}" for k, v in {**_md, **_ms}.items()) + "]"
                )
                if any(
                    k.endswith("last_state_norm") and v > 1e4 for k, v in _ms.items()
                ) and not getattr(run, "_ls_alerted", False):
                    setattr(run, "_ls_alerted", True)  # noqa: B010  # type: ignore[attr-defined]
                    print(f"[{run_id}] [mod-ALERT] step {step}: SSM last-state norm > 1e4")
                if any(k.endswith("_sat") and v > 0.2 for k, v in _md.items()):
                    print(f"[{run_id}] [mod-ALERT] step {step}: modulation saturation > 0.2")
            if getattr(getattr(rnn, "parallel_workspace", None), "last_diag", None):
                parts.append(
                    "pws["
                    + " ".join(
                        f"{k}={float(v):.3g}" for k, v in rnn.parallel_workspace.last_diag.items()
                    )
                    + "]"
                )
            if dyn_n_str:
                parts.append(dyn_n_str.strip(" |"))
            if bistable_grad_probe is not None:
                probe_steps = max(bistable_grad_probe_steps, 1)
                per_parameter: list[tuple[float, str, float, int]] = []
                for name, probe in bistable_grad_probe.items():
                    rms = (probe["sum_sq"] / probe_steps).sqrt()
                    maximum_tensor = probe["max"]
                    maximum_step = int(probe["max_step"].cpu())
                    per_parameter.append(
                        (
                            float(maximum_tensor.cpu()),
                            name,
                            float(rms.cpu()),
                            maximum_step,
                        )
                    )
                per_parameter.sort(reverse=True)
                parameter_summary = (
                    ", ".join(
                        f"{name}:rms={rms:.3g},max={maximum:.3g}@step{maximum_step}"
                        for maximum, name, rms, maximum_step in per_parameter[:8]
                    )
                    or "none"
                )
                parts.append(
                    "bistable_grad_probe["
                    f"trainable={len(trainable_named_parameters)} steps={bistable_grad_probe_steps} "
                    f"independent_global_max={float(bistable_grad_probe_global_max.cpu()):.3g}"
                    f"@step{int(bistable_grad_probe_global_max_step.cpu())} "
                    f"max_norm_relative_error={float(bistable_grad_probe_relative_error.cpu()):.3g} "
                    f"parameters={parameter_summary}]"
                )
                for probe in bistable_grad_probe.values():
                    probe["sum_sq"].zero_()
                    probe["max"].zero_()
                bistable_grad_probe_steps = 0
                bistable_grad_probe_global_max.zero_()
                bistable_grad_probe_global_max_step.fill_(-1)
                bistable_grad_probe_relative_error.zero_()
            print(" | ".join(parts))
            if workspace_telemetry_enabled:
                telemetry_parts = [
                    f"[{run_id}] [workspace-telemetry] step={step} window_steps={window_steps}"
                ]
                eligible_count = None
                trigger_count = None
                changed_count = None
                trigger_rate = None
                changed_given_trigger = None
                changed_of_eligible = None
                state_delta_rms = None
                if workspace_reconsideration_window is not None:
                    count_values = (
                        torch.stack(
                            [
                                workspace_reconsideration_window[name]
                                for name in (
                                    "reconsideration_eligible_count",
                                    "reconsideration_trigger_count",
                                    "reconsideration_changed_count",
                                    "reconsideration_state_delta_sq_sum",
                                )
                            ]
                        )
                        .detach()
                        .cpu()
                        .tolist()
                    )
                    eligible_count, trigger_count, changed_count, state_delta_sq_sum = (
                        float(value) for value in count_values
                    )
                    trigger_rate = trigger_count / max(eligible_count, 1.0)
                    changed_given_trigger = changed_count / max(trigger_count, 1.0)
                    changed_of_eligible = changed_count / max(eligible_count, 1.0)
                    state_delta_rms = math.sqrt(state_delta_sq_sum / max(trigger_count, 1.0))
                    telemetry_parts.append(
                        f"reconsideration_trigger={workspace_reconsideration_trigger_mode} "
                        f"eligible_slots={eligible_count:.0f} "
                        f"triggered_slots={trigger_count:.0f} "
                        f"trigger_rate={trigger_rate:.2%} "
                        f"changed_slots={changed_count:.0f} "
                        f"changed_given_trigger={changed_given_trigger:.2%} "
                        f"changed_of_eligible={changed_of_eligible:.2%} "
                        f"state_delta_rms={state_delta_rms:.4g}"
                    )
                write_scale_rms = None
                write_scale_absmax = None
                bias_rms = None
                if (
                    isinstance(rnn, SplitGraphDNC)
                    and rnn.workspace is not None
                    and rnn.workspace.prediction_error_to_write_gate is not None
                ):
                    write_gate = rnn.workspace.prediction_error_to_write_gate
                    weight = write_gate.weight.detach().float()
                    write_scale_rms = weight.square().mean().sqrt().item()
                    write_scale_absmax = weight.abs().max().item()
                    bias = getattr(write_gate, "bias", None)
                    bias_rms = (
                        bias.detach().float().square().mean().sqrt().item()
                        if bias is not None
                        else 0.0
                    )
                    telemetry_parts.append(
                        f"write_salience_weight_rms={write_scale_rms:.4g} "
                        f"weight_absmax={write_scale_absmax:.4g} "
                        f"bias_rms={bias_rms:.4g}"
                    )
                elif sgr_workspace_write_salience:
                    telemetry_parts.append("write_salience=enabled_but_projection_missing")
                else:
                    write_scale_rms = None
                    write_scale_absmax = None
                    bias_rms = None
                    telemetry_parts.append("write_salience=off")
                print(" | ".join(telemetry_parts))
                if workspace_telemetry_log_writer is not None:
                    prediction_error_mean = workspace_diag.get("prediction_error_mean")
                    reconsideration_error_ema_mean = workspace_diag.get(
                        "reconsideration_prediction_error_mean"
                    )
                    workspace_telemetry_log_writer.writerow(
                        [
                            step,
                            curriculum.lesson + 1,
                            window_steps,
                            (
                                workspace_reconsideration_trigger_mode
                                if workspace_reconsideration_enabled
                                else None
                            ),
                            eligible_count,
                            trigger_count,
                            trigger_rate,
                            changed_count,
                            changed_given_trigger,
                            changed_of_eligible,
                            state_delta_rms,
                            (
                                float(prediction_error_mean.item())
                                if torch.is_tensor(prediction_error_mean)
                                else None
                            ),
                            (
                                float(reconsideration_error_ema_mean.item())
                                if torch.is_tensor(reconsideration_error_ema_mean)
                                else None
                            ),
                            write_scale_rms,
                            write_scale_absmax,
                            bias_rms,
                        ]
                    )
                    assert workspace_telemetry_log_file is not None
                    workspace_telemetry_log_file.flush()
            if not workspace_bistable_debug:
                segment_diagnostics.emit("train", include_gradients=True)
            if dnc_backward_trace and split_graph_enabled:
                memory_diag = rnn.memories[0].pop_numerical_diagnostics()
                if memory_diag:
                    print(
                        f"[dnc-numerics:train] step={step} "
                        + " ".join(f"{name}={value:.4g}" for name, value in memory_diag.items())
                    )

            if (
                track_b_writer is not None
                and track_b_file is not None
                and dnc_write_variant == "kanerva-closed-form"
            ):
                train_total_loss = avg_task + kl_contrib
                track_b_writer.writerow(
                    [
                        "training_window",
                        step,
                        curriculum.lesson + 1,
                        dnc_write_variant,
                        None,
                        None,
                        None,
                        *([None] * 28),
                        avg_task,
                        avg_kl,
                        train_total_loss,
                        avg_grad_norm,
                        amp_scale,
                        current_lr,
                    ]
                )
                track_b_file.flush()
                print(
                    f"[{run_id}] [Track B / train] task/total loss="
                    f"{avg_task:.5f}/{train_total_loss:.5f} | "
                    f"grad_norm={avg_grad_norm:.4f} | amp_scale={amp_scale:.1f} | "
                    f"lr={current_lr:.6g}"
                )

            log_writer.writerow(
                [
                    step,
                    curriculum.lesson + 1,
                    beta_eff,
                    avg_task,
                    avg_kl,
                    kl_contrib,
                    avg_task + kl_contrib,
                    avg_div,
                    kl_diag["kl_mean"],
                    kl_diag["kl_max"],
                    kl_diag["kl_min"],
                    kl_diag["kl_std"],
                    kl_diag["clamp_frac"],
                    current_lr,
                    avg_grad_norm,
                    amp_scale,
                    total_elapsed,
                    kl_diag["snapshot_step"],
                    gpu_mem_peak_mb,
                    param_count,
                    float(moe_aux_loss.detach()),
                    moe_diag.get("moe_cv_importance", 0.0),
                    moe_diag.get("moe_cv_load", 0.0),
                    moe_diag.get("moe_max_load_frac", 0.0),
                    moe_diag.get("moe_capacity_drop_frac", 0.0),
                    float(workspace_diag.get("reconsideration_eligible_frac", 0.0)),
                    float(workspace_diag.get("reconsideration_surprise_mean", 0.0)),
                    float(workspace_diag.get("reconsideration_trigger_frac", 0.0)),
                    float(workspace_diag.get("reconsideration_changed_frac", 0.0)),
                    float(workspace_diag.get("reconsideration_state_delta_rms", 0.0)),
                    avg_sgr_prediction_loss,
                    sgr_signal_values.get("mean"),
                    sgr_signal_values.get("abs_mean"),
                    sgr_signal_values.get("positive_frac"),
                    sgr_signal_values.get("gate_mean"),
                    (
                        float(rnn.memories[0].sgr_error_to_write_strength.detach().item())
                        if sgr_dnc_write_salience
                        else None
                    ),
                    (
                        float(workspace_diag["prediction_error_write_scale_rms"].item())
                        if "prediction_error_write_scale_rms" in workspace_diag
                        else None
                    ),
                ]
            )
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)  # so next window's peak isn't cumulative
            log_file.flush()
            running_task_loss, running_kl_loss, running_div, running_grad_norm = 0.0, 0.0, 0, 0.0
            running_sgr_prediction_loss = 0.0
            running_workspace_state_loss = 0.0
            running_workspace_key_value_loss = 0.0
            running_workspace_state_correct = 0.0
            running_workspace_state_count = 0.0
            running_nth_vector_loss = 0.0
            running_nth_vector_correct = 0.0
            running_nth_vector_count = 0.0
            running_retrieval_value_loss = 0.0
            running_retrieval_value_correct = 0.0
            running_retrieval_value_count = 0.0
            running_retrieval_query_correct = 0.0
            running_retrieval_query_count = 0.0
            running_retrieval_query_found = 0.0
            running_retrieval_query_slots = 0.0
            running_log_steps = 0
            running_micro_steps = 0
            running_batch_prepare_seconds = 0.0
            running_forward_backward_seconds = 0.0
            running_eval_seconds = 0.0
            running_v3_candidate_tokens = 0
            running_v3_executed_tokens = 0
            running_v3_candidate_steps = 0
            running_postclip_grad_norm = 0.0
            running_finite_grad_steps = 0
            # Start the next wall-clock window after logging and its host-side
            # scalar formatting, so console/CSV output does not look like a
            # model-throughput regression.
            t0 = time.time()
            running_nonfinite_grad_steps = 0
            running_clipped_grad_steps = 0
            if workspace_reconsideration_window is not None:
                for total in workspace_reconsideration_window.values():
                    total.zero_()

        if kl_on and step % PRIOR_SNAPSHOT_EVERY == 0:
            # v5 (Phase 2): refit (mu_g, Sigma_g) from the writes
            # accumulated since the last snapshot, freeze the result into
            # every stochastic write head's buffers, and log a summary.
            # This call -- and only this call -- is where the prior's
            # non-locality lives (see stochastic_write_head.py v2,
            # update_prior_snapshot); it happens here, outside the
            # per-step backward pass above, never inside it. This is a
            # brand-new console line and a brand-new log file -- it does
            # not touch the per-step console line above, or any other
            # existing print/log call in this loop.
            snap_diag = update_all_prior_snapshots(
                stochastic_heads,
                step,
                min_logvar=PRIOR_MIN_LOGVAR,
                max_logvar=PRIOR_MAX_LOGVAR,
            )
            print(
                f"[{run_id}] Step {step} prior snapshot updated | "
                f"||mu_g|| {snap_diag['mu_g_norm']:.4f} | "
                f"diag(Sigma_g) mean/min/max {snap_diag['sigma_g_mean']:.4f}/"
                f"{snap_diag['sigma_g_min']:.4f}/{snap_diag['sigma_g_max']:.4f} | "
                f"trace(Sigma_g) {snap_diag['trace_sigma_g']:.4f} | "
                f"n_samples {snap_diag['n_samples']} "
                f" | raw_var mean/max {snap_diag['raw_var_mean']:.3f}/{snap_diag['raw_var_max']:.3f} hi_frac {snap_diag['raw_hi_frac']:.2f}"
            )
            prior_log_writer.writerow(
                [
                    step,
                    snap_diag["snapshot_step"],
                    snap_diag["mu_g_norm"],
                    snap_diag["sigma_g_mean"],
                    snap_diag["sigma_g_min"],
                    snap_diag["sigma_g_max"],
                    snap_diag["trace_sigma_g"],
                    snap_diag["n_samples"],
                    snap_diag["raw_var_mean"],
                    snap_diag["raw_var_max"],
                    snap_diag["raw_hi_frac"],
                ]
            )
            prior_log_file.flush()

        # Drop the just-backpropagated graph before periodic evaluation. Local
        # names otherwise keep sequence outputs, auxiliary decoder logits, and
        # the final recurrent state reachable while evaluation allocates its
        # own long-sequence activations.
        output = hidden = loss = task_loss = None
        prediction_loss = workspace_state_loss = nth_vector_loss = None
        retrieval_value_loss = kl_loss = moe_aux_loss = None
        event_predictions = None
        vector_predictions = None
        value_predictions = None
        query_predictions = None
        position_logits = None
        vector_logits = None
        value_logits = None
        query_logits = None
        per_state_loss = None
        per_coordinate_loss = None
        per_value_loss = None
        prediction_logits = backbone_features = None

        evaluation_started_at = (
            time.time() if optimizer_update_due and step % EVAL_EVERY == 0 else None
        )
        if optimizer_update_due and step % EVAL_EVERY == 0:
            pre_advance_lesson = curriculum.lesson  # capture before maybe_advance can bump it
            id_stage_memory = rnn.memories[0]
            id_usage_handles, id_usage_capture = _attach_memory_usage_hooks(rnn)
            if hasattr(id_stage_memory, "begin_stage_diagnostics"):
                id_stage_memory.begin_stage_diagnostics()
            id_eval_rng_state = _capture_rng_state()
            segment_diagnostics.set_channel("eval-id")
            _, id_triple_acc, id_perfect_frac = curriculum.maybe_advance(
                rnn, device, step=step, optimizer=optimizer
            )
            id_task_diagnostics = getattr(dataset, "last_eval_diagnostics", None)
            if eval_earlier_lessons:
                current_track_scores = (id_task_diagnostics or {}).get("tracks", {})
                current_eval_levels = (id_task_diagnostics or {}).get(
                    "evaluation_track_lessons", {}
                )
                if current_track_scores:
                    for _track, _metrics in current_track_scores.items():
                        _level = int(current_eval_levels.get(_track, pre_advance_lesson))
                        _key = f"{_track}:{_level}"
                        retention_best_by_lesson[_key] = max(
                            retention_best_by_lesson.get(_key, 0.0),
                            float(_metrics.get("exact_match", 0.0)),
                        )
                else:
                    _key = f"all:{pre_advance_lesson}"
                    retention_best_by_lesson[_key] = max(
                        retention_best_by_lesson.get(_key, 0.0), float(id_perfect_frac)
                    )
            write_workspace_task_metrics(step, pre_advance_lesson + 1, "id", id_task_diagnostics)
            if surprise_recall_logger is not None:
                surprise_recall_logger.write_evaluation(
                    step, pre_advance_lesson + 1, "id", dataset.last_eval_diagnostics
                )
            if not progression_eval_only and isinstance(
                sgr_prediction_decoder, SurprisePredictionHead
            ):
                sgr_phase1_eval = evaluate_prediction_signals(
                    rnn.backbone,
                    sgr_prediction_decoder,
                    device,
                    episodes_per_lesson=sgr_prediction_eval_episodes,
                    lesson_indices=(pre_advance_lesson,),
                    seed=seed + 730_201,
                )
                if surprise_recall_logger is not None:
                    surprise_recall_logger.write_phase1_evaluation(
                        step, "periodic-active-lesson", sgr_phase1_eval
                    )
            segment_diagnostics.emit("eval-id")
            id_stage_diagnostics = (
                id_stage_memory.finish_stage_diagnostics()
                if hasattr(id_stage_memory, "finish_stage_diagnostics")
                else {}
            )
            id_stage_diagnostics.update(
                _finish_memory_usage_hooks(id_usage_handles, id_usage_capture)
            )
            write_memory_usage(step, pre_advance_lesson + 1, "id", id_stage_diagnostics)
            if (
                has_dnc
                and relational_probe_writer is not None
                and relational_probe_file is not None
                and relational_probe_cases is not None
            ):
                probe_metrics = score_probe_cases(rnn.memories[0], relational_probe_cases)
                relational_probe_writer.writerow(
                    [
                        step,
                        curriculum.lesson + 1,
                        cosine_top1_accuracy(relational_probe_cases),
                        probe_metrics["accuracy"],
                        probe_metrics["held_out_accuracy"],
                        int(probe_metrics["cases"]),
                    ]
                )
                relational_probe_file.flush()

            if curriculum.lesson != pre_advance_lesson:
                lesson_dip_start_step = step
                lesson_event_pending = True
                if nm_consolidation_enabled:
                    consolidation_anchor = {
                        name: (parameter.detach().clone(), consolidation_importance[name].clone())
                        for name, parameter in consolidation_params.items()
                    }
                    for _importance in consolidation_importance.values():
                        _importance.zero_()
                if kl_on:
                    print(
                        f"[{run_id}] Step {step} lesson advance {pre_advance_lesson + 1}->"
                        f"{curriculum.lesson + 1}: KL briefly dipping and ramping back up "
                        f"over the next {LESSON_KL_DIP_STEPS} steps (global anneal unaffected)."
                    )
            latest_retention_drop = 0.0
            if eval_earlier_lessons and curriculum.lesson > 0:
                _saved_eval_diagnostics = getattr(dataset, "last_eval_diagnostics", None)
                _saved_track_weights = getattr(dataset, "_track_weights", None)
                _saved_eval_lesson = getattr(dataset, "_last_id_eval_lesson", None)
                _saved_eval_episodes = getattr(dataset, "_last_id_eval_episodes", None)
                for _level in range(min(curriculum.lesson, len(curriculum.table))):
                    _eval_track_levels = None
                    _restore_rng_state(id_eval_rng_state)
                    _retention_channel = f"eval-retention-lesson-{_level + 1}"
                    segment_diagnostics.set_channel(_retention_channel)
                    if callable(getattr(dataset, "evaluate_curriculum_id", None)):
                        if curriculum.track_lessons is not None:
                            _levels = {
                                _track: min(_level, int(_current_level))
                                for _track, _current_level in curriculum.track_lessons.items()
                            }
                            _eval_track_levels = _levels
                            _result = dataset.evaluate_curriculum_id(
                                rnn, device, _levels, field_log={}
                            )
                        else:
                            _result = dataset.evaluate_curriculum_id(
                                rnn, device, _level, field_log={}
                            )
                    else:
                        _result = dataset.evaluate_id(
                            rnn,
                            device,
                            _level,
                            num_episodes=64,
                            rng=random.Random(seed + 910_000 + _level),
                        )
                    _eval_accuracy, _eval_exact = float(_result[0]), float(_result[1])
                    segment_diagnostics.emit(_retention_channel)
                    _diag = getattr(dataset, "last_eval_diagnostics", {}) or {}
                    _track_metrics = _diag.get("tracks", {})
                    _rows = (
                        [
                            (
                                str(_track),
                                float(_metrics.get("exact_match", _eval_exact)),
                                int((_eval_track_levels or {}).get(_track, _level)),
                            )
                            for _track, _metrics in _track_metrics.items()
                        ]
                        if _track_metrics
                        else [("all", _eval_exact, _level)]
                    )
                    for _track, _exact, _track_level in _rows:
                        _key = f"{_track}:{_track_level}"
                        _peak = max(retention_best_by_lesson.get(_key, _exact), _exact)
                        retention_best_by_lesson[_key] = _peak
                        _drop = max(0.0, _peak - _exact)
                        latest_retention_drop = max(latest_retention_drop, _drop / 100.0)
                        if retention_log_writer is not None:
                            retention_log_writer.writerow(
                                [step, _track_level + 1, _track, _exact, _peak, _drop]
                            )
                _restore_rng_state(id_eval_rng_state)
                dataset.last_eval_diagnostics = _saved_eval_diagnostics
                if hasattr(dataset, "_track_weights"):
                    dataset._track_weights = _saved_track_weights
                if hasattr(dataset, "_last_id_eval_lesson"):
                    dataset._last_id_eval_lesson = _saved_eval_lesson
                    dataset._last_id_eval_episodes = _saved_eval_episodes
                if retention_log_file is not None:
                    retention_log_file.flush()
            if beta_mode == "dynamic":
                # Hard safety ceiling -- enforced every eval cycle unconditionally,
                # independent of the health gate below. Without this, starting
                # beta_target above [BETA_CTRL_MIN, BETA_CTRL_MAX] (e.g. testing
                # 0.001) could ride out the whole KL_ANNEAL_STEPS window unclamped
                # if early-training grad instability keeps failing the health
                # check on every eval cycle -- i.e. behave identically to static
                # mode at the known-collapse value, silently. This is a clamp,
                # not a rate-limited step: it can move beta_target more than
                # BETA_CTRL_LR in one cycle, on purpose.
                if not (BETA_CTRL_MIN <= beta_target <= BETA_CTRL_MAX):
                    clamped = float(np.clip(beta_target, BETA_CTRL_MIN, BETA_CTRL_MAX))
                    print(
                        f"[{run_id}] Step {step} beta_target {beta_target:.6f} outside "
                        f"[{BETA_CTRL_MIN}, {BETA_CTRL_MAX}] -- hard-clamping to {clamped:.6f} "
                        f"(unconditional, ignores health gate below)"
                    )
                    beta_target = clamped

                scale_backed_off = scaler.get_scale() < scale_at_last_eval
                healthy = grad_was_finite_since_eval and not scale_backed_off
                if healthy:
                    acc_frac = id_triple_acc / 100.0
                    raw_constraint = acc_frac - beta_ctrl_acc_target
                    beta_constraint_ema = (
                        BETA_CTRL_EMA_DECAY * beta_constraint_ema
                        + (1 - BETA_CTRL_EMA_DECAY) * raw_constraint
                    )
                    beta_target = float(
                        np.clip(
                            beta_target + BETA_CTRL_LR * beta_constraint_ema,
                            BETA_CTRL_MIN,
                            BETA_CTRL_MAX,
                        )
                    )
                    print(
                        f"[{run_id}] Step {step} dynamic-beta update | "
                        f"acc {acc_frac:.4f} target {beta_ctrl_acc_target:.4f} | "
                        f"constraint_ema {beta_constraint_ema:.4f} | beta -> {beta_target:.6f}"
                    )
                else:
                    print(
                        f"[{run_id}] Step {step} dynamic-beta update SKIPPED "
                        f"(grad_finite={grad_was_finite_since_eval}, "
                        f"scale_backoff={scale_backed_off}) | beta stays {beta_target:.6f}"
                    )
                scale_at_last_eval = scaler.get_scale()
                grad_was_finite_since_eval = True

            if not progression_eval_only:
                ood_field_log: dict[tuple[int, int], list[int]] = {}
                ood_rng_state = ood_rng.getstate()
                ood_torch_rng = _capture_torch_rng()
                ood_stage_memory = rnn.memories[0]
                ood_usage_handles, ood_usage_capture = _attach_memory_usage_hooks(rnn)
                if hasattr(ood_stage_memory, "begin_stage_diagnostics"):
                    ood_stage_memory.begin_stage_diagnostics()
                segment_diagnostics.set_channel("eval-ood")
                ood_triple_acc, ood_perfect_frac, ood_hop_breakdown = dataset.evaluate_ood(
                    rnn,
                    device,
                    num_episodes=periodic_ood_episodes,
                    rng=ood_rng,
                    field_log=ood_field_log,
                )
                write_workspace_task_metrics(
                    step,
                    curriculum.lesson + 1,
                    "ood",
                    getattr(dataset, "last_eval_diagnostics", None),
                )
                if surprise_recall_logger is not None:
                    surprise_recall_logger.write_evaluation(
                        step, curriculum.lesson + 1, "ood", dataset.last_eval_diagnostics
                    )
                segment_diagnostics.emit("eval-ood")
                ood_stage_diagnostics = (
                    ood_stage_memory.finish_stage_diagnostics()
                    if hasattr(ood_stage_memory, "finish_stage_diagnostics")
                    else {}
                )
                ood_stage_diagnostics.update(
                    _finish_memory_usage_hooks(ood_usage_handles, ood_usage_capture)
                )
                write_memory_usage(step, curriculum.lesson + 1, "ood", ood_stage_diagnostics)
                ood_ablated_acc = None
                if has_memory and hasattr(dataset, "evaluate_ood_ablated"):
                    ood_ablated_rng = random.Random()
                    ood_ablated_rng.setstate(ood_rng_state)
                    segment_diagnostics.set_channel("eval-ood-memory-off")
                    with _replay_torch_rng(ood_torch_rng):
                        ood_ablated_acc, _ood_ablated_perfect = dataset.evaluate_ood_ablated(
                            rnn, device, periodic_ood_episodes, ood_ablated_rng
                        )
                    segment_diagnostics.emit("eval-ood-memory-off")

                if callable(
                    getattr(dataset, "evaluate_permutation_generalization", None)
                ) and getattr(dataset, "task_track", None) in {"all", "permutation"}:
                    permutation_eval_seed = int(seed) * 1_000_003 + int(step) + 0x5045524D
                    permutation_episodes_per_split = max(8, periodic_ood_episodes // 4)
                    permutation_torch_rng = _capture_torch_rng()
                    segment_diagnostics.set_channel("eval-permutation-generalization")
                    with _replay_torch_rng(permutation_torch_rng):
                        dataset.evaluate_permutation_generalization(
                            rnn,
                            device,
                            curriculum.lesson,
                            episodes_per_split=permutation_episodes_per_split,
                            rng=random.Random(permutation_eval_seed),
                        )
                    permutation_diagnostics = dataset.last_eval_diagnostics
                    write_workspace_task_metrics(
                        step,
                        curriculum.lesson + 1,
                        "permutation-generalization",
                        permutation_diagnostics,
                    )
                    segment_diagnostics.emit("eval-permutation-generalization")
                    if has_memory:
                        segment_diagnostics.set_channel(
                            "eval-permutation-generalization-memory-off"
                        )
                        with _replay_torch_rng(permutation_torch_rng):
                            dataset.evaluate_permutation_generalization(
                                rnn,
                                device,
                                curriculum.lesson,
                                episodes_per_split=permutation_episodes_per_split,
                                rng=random.Random(permutation_eval_seed),
                                ablate_memory=True,
                            )
                        write_workspace_task_metrics(
                            step,
                            curriculum.lesson + 1,
                            "permutation-generalization-memory-off",
                            dataset.last_eval_diagnostics,
                        )
                        segment_diagnostics.emit("eval-permutation-generalization-memory-off")

                ood_log_writer.writerow(
                    [
                        step,
                        curriculum.lesson + 1,
                        id_triple_acc,
                        id_perfect_frac,
                        ood_triple_acc,
                        ood_perfect_frac,
                        id_triple_acc - ood_triple_acc,
                        id_perfect_frac - ood_perfect_frac,
                    ]
                )
                ood_log_file.flush()
                if (
                    has_dnc
                    and track_a_writer is not None
                    and track_a_file is not None
                    and relational_probe_cases is not None
                ):
                    rho_key = "ordinary_read_score_cosine_correlation_mean"
                    rho = id_stage_diagnostics.get(
                        rho_key,
                        1.0 if dnc_read_variant == "cosine" else None,
                    )
                    rho_count = id_stage_diagnostics.get("diagnostic_steps", 0.0)
                    stress_metrics = score_probe_cases(rnn.memories[0], relational_probe_cases)
                    track_a_writer.writerow(
                        [
                            step,
                            pre_advance_lesson + 1,
                            dnc_read_variant,
                            id_triple_acc,
                            ood_triple_acc,
                            id_triple_acc - ood_triple_acc,
                            cosine_top1_accuracy(relational_probe_cases),
                            stress_metrics["accuracy"],
                            stress_metrics["held_out_accuracy"],
                            rho,
                            rho_count,
                            id_stage_diagnostics.get("read_content_entropy_mean"),
                            id_stage_diagnostics.get("read_content_max_weight_mean"),
                            id_stage_diagnostics.get("relational_read_residual_rms_mean"),
                            id_stage_diagnostics.get("relational_read_residual_to_cosine_rms_mean"),
                        ]
                    )
                    track_a_file.flush()
                    print(
                        f"[{run_id}] [Track A] read={dnc_read_variant} | "
                        f"ID/OOD/offset={id_triple_acc:.2f}/{ood_triple_acc:.2f}/"
                        f"{id_triple_acc - ood_triple_acc:.2f} | "
                        f"stress cosine/read/held-out="
                        f"{cosine_top1_accuracy(relational_probe_cases):.3f}/"
                        f"{stress_metrics['accuracy']:.3f}/"
                        f"{stress_metrics['held_out_accuracy']:.3f} | "
                        f"ordinary MLP-cosine rho="
                        f"{rho if rho is not None else float('nan'):.4f} | "
                        f"read entropy/max="
                        f"{id_stage_diagnostics.get('read_content_entropy_mean', float('nan')):.3f}/"
                        f"{id_stage_diagnostics.get('read_content_max_weight_mean', float('nan')):.3f} | "
                        f"residual/cosine rms="
                        f"{id_stage_diagnostics.get('relational_read_residual_to_cosine_rms_mean', float('nan')):.3f}"
                    )
                if track_b_writer is not None and track_b_file is not None:
                    id_write_values = [
                        id_stage_diagnostics.get("posterior_variance_mean"),
                        id_stage_diagnostics.get("posterior_variance_min"),
                        id_stage_diagnostics.get("posterior_variance_max"),
                        id_stage_diagnostics.get("posterior_variance_reduction_mean"),
                        id_stage_diagnostics.get("posterior_mean_update_abs_mean"),
                        id_stage_diagnostics.get("active_write_cell_fraction_mean"),
                        id_stage_diagnostics.get("write_weight_mass_mean"),
                        id_stage_diagnostics.get("diagnostic_steps"),
                    ]
                    ood_write_values = [
                        ood_stage_diagnostics.get("posterior_variance_mean"),
                        ood_stage_diagnostics.get("posterior_variance_min"),
                        ood_stage_diagnostics.get("posterior_variance_max"),
                        ood_stage_diagnostics.get("posterior_variance_reduction_mean"),
                        ood_stage_diagnostics.get("posterior_mean_update_abs_mean"),
                        ood_stage_diagnostics.get("active_write_cell_fraction_mean"),
                        ood_stage_diagnostics.get("write_weight_mass_mean"),
                        ood_stage_diagnostics.get("diagnostic_steps"),
                    ]
                    track_b_writer.writerow(
                        [
                            "evaluation",
                            step,
                            pre_advance_lesson + 1,
                            dnc_write_variant,
                            id_triple_acc,
                            ood_triple_acc,
                            id_triple_acc - ood_triple_acc,
                            *([None] * 12),
                            *id_write_values,
                            *ood_write_values,
                            *([None] * 6),
                        ]
                    )
                    track_b_file.flush()
                    if dnc_write_variant == "kanerva-closed-form":
                        print(
                            f"[{run_id}] [Track B] write={dnc_write_variant} | "
                            f"posterior variance ID/OOD="
                            f"{id_stage_diagnostics.get('posterior_variance_mean', float('nan')):.5f}/"
                            f"{ood_stage_diagnostics.get('posterior_variance_mean', float('nan')):.5f} | "
                            f"mean update ID/OOD="
                            f"{id_stage_diagnostics.get('posterior_mean_update_abs_mean', float('nan')):.6g}/"
                            f"{ood_stage_diagnostics.get('posterior_mean_update_abs_mean', float('nan')):.6g} | "
                            f"active cells ID/OOD="
                            f"{id_stage_diagnostics.get('active_write_cell_fraction_mean', float('nan')):.4f}/"
                            f"{ood_stage_diagnostics.get('active_write_cell_fraction_mean', float('nan')):.4f}"
                        )
                _write_ogs_row(
                    ogs_log_writer,
                    step,
                    pre_advance_lesson + 1,
                    id_triple_acc,
                    ood_triple_acc,
                    ood_perfect_frac,
                    ood_ablated_acc,
                    ogs_weights,
                )
                ogs_log_file.flush()
                _print_ood_analysis(
                    run_id,
                    "periodic",
                    step,
                    pre_advance_lesson + 1,
                    id_triple_acc,
                    ood_triple_acc,
                    ood_perfect_frac,
                    ood_ablated_acc,
                    ogs_weights,
                    beta_eff,
                    avg_kl,
                    kl_diag,
                )
                dataset.write_field_log(
                    field_log_writer,
                    field_log_file,
                    step,
                    curriculum.lesson + 1,
                    "ood",
                    ood_field_log,
                )
                print(
                    f"[{run_id}] Step {step} periodic OOD check: "
                    f"ID {id_triple_acc:.2f}% | OOD {ood_triple_acc:.2f}% | "
                    f"offset {id_triple_acc - ood_triple_acc:.2f}"
                )
                for hops, (acc, pf, n) in sorted(ood_hop_breakdown.items()):
                    hop_log_writer.writerow([step, curriculum.lesson + 1, "ood", hops, acc, pf, n])
                hop_log_file.flush()

                # Functional-usage check: same lesson distribution the ID eval
                # above just used (pre_advance_lesson, not curriculum.lesson --
                # this call may have just advanced it).
                # Replay the exact ID evaluation episodes with memory bypassed.
                # Comparing two independently sampled episode sets made this
                # purported causal dependency metric too noisy to diagnose
                # whether the model actually used memory. Restore the post-ID
                # stream afterward so the paired evaluation consumes no extra
                # randomness from the run.
                if not has_memory:
                    print(
                        f"[{run_id}] Step {step} memory-dependency check: n/a "
                        "(this model has no active memory module)."
                    )
                else:
                    rng_state_after_other_evaluations = _capture_rng_state()
                    ablated_triple_acc = ablated_perfect_frac = None
                    shuffled_triple_acc = shuffled_perfect_frac = None
                    try:
                        _restore_rng_state(id_eval_rng_state)
                        segment_diagnostics.set_channel("eval-id-memory-off")
                        ablated_triple_acc, ablated_perfect_frac = dataset.evaluate_id_ablated(
                            rnn, device, curriculum, pre_advance_lesson
                        )
                        if surprise_recall_logger is not None:
                            surprise_recall_logger.write_evaluation(
                                step,
                                pre_advance_lesson + 1,
                                "id-memory-off",
                                dataset.last_eval_diagnostics,
                            )
                        segment_diagnostics.emit("eval-id-memory-off")

                        _restore_rng_state(id_eval_rng_state)
                        if paired_graph_memory_diagnostics:
                            # Graph traversal evaluates one episode per forward,
                            # so the old batch-row hook could only return the
                            # unmodified read. A real shuffle is logged below by
                            # the fixed-episode batched diagnostic.
                            shuffled_triple_acc = shuffled_perfect_frac = None
                        else:
                            segment_diagnostics.set_channel("eval-id-memory-shuffled")
                            saved_lesson = curriculum.lesson
                            saved_writers = {
                                name: getattr(curriculum, name, None)
                                for name in ("hop_log_writer", "field_log_writer")
                            }
                            try:
                                curriculum.lesson = pre_advance_lesson
                                for name in saved_writers:
                                    if hasattr(curriculum, name):
                                        setattr(curriculum, name, None)
                                with _shuffle_memory_reads_across_batch(rnn):
                                    _, shuffled_triple_acc, shuffled_perfect_frac = (
                                        curriculum.maybe_advance(
                                            rnn,
                                            device,
                                            step=step,
                                            optimizer=optimizer,
                                            allow_advance=False,
                                        )
                                    )
                                if surprise_recall_logger is not None:
                                    surprise_recall_logger.write_evaluation(
                                        step,
                                        pre_advance_lesson + 1,
                                        "id-memory-shuffled",
                                        dataset.last_eval_diagnostics,
                                    )
                            finally:
                                curriculum.lesson = saved_lesson
                                for writer_name, writer_value in saved_writers.items():
                                    if hasattr(curriculum, writer_name):
                                        setattr(curriculum, writer_name, writer_value)
                            segment_diagnostics.emit("eval-id-memory-shuffled")
                    finally:
                        _restore_rng_state(rng_state_after_other_evaluations)

                    assert mem_check_writer is not None and mem_check_file is not None
                    mem_check_writer.writerow(
                        [
                            step,
                            pre_advance_lesson + 1,
                            memory_type,
                            id_triple_acc,
                            id_perfect_frac,
                            ablated_triple_acc,
                            ablated_perfect_frac,
                            id_triple_acc - ablated_triple_acc,
                            id_perfect_frac - ablated_perfect_frac,
                            shuffled_triple_acc,
                            shuffled_perfect_frac,
                            (
                                id_triple_acc - shuffled_triple_acc
                                if shuffled_triple_acc is not None
                                else None
                            ),
                            (
                                id_perfect_frac - shuffled_perfect_frac
                                if shuffled_perfect_frac is not None
                                else None
                            ),
                        ]
                    )
                    mem_check_file.flush()
                    shuffle_summary = (
                        "shuffled pending paired batch diagnostic"
                        if shuffled_triple_acc is None
                        else f"shuffled {shuffled_triple_acc:.2f}% "
                        f"(drop {id_triple_acc - shuffled_triple_acc:.2f})"
                    )
                    print(
                        f"[{run_id}] Step {step} memory-dependency check ({memory_type}): "
                        f"on {id_triple_acc:.2f}% | off {ablated_triple_acc:.2f}% "
                        f"(drop {id_triple_acc - ablated_triple_acc:.2f}) | "
                        f"{shuffle_summary}"
                    )

                if workspace_check_writer is not None:
                    write_workspace_dependency(
                        step,
                        pre_advance_lesson + 1,
                        id_triple_acc,
                        id_perfect_frac,
                        id_task_diagnostics,
                    )

                if workspace_semantic_state_diagnostics:
                    state_rng = random.Random(int(seed) * 1_000_003 + int(step) + 0x53544154)
                    state_torch_rng = _capture_torch_rng()
                    segment_diagnostics.set_channel("eval-permutation-state-diagnostics")
                    with _replay_torch_rng(state_torch_rng):
                        state_probe = dataset.evaluate_permutation_state_diagnostics(
                            rnn,
                            device,
                            pre_advance_lesson,
                            num_episodes=1,
                            max_events_per_episode=workspace_state_diagnostic_max_events,
                            rng=state_rng,
                        )
                    write_workspace_task_metrics(
                        step,
                        pre_advance_lesson + 1,
                        "permutation-state-diagnostics",
                        {"permutation_state_diagnostics": state_probe},
                    )
                    segment_diagnostics.emit("eval-permutation-state-diagnostics")

                if (
                    paired_graph_memory_diagnostics
                    and memory_path_writer is not None
                    and step % max(EVAL_EVERY * 10, 1) == 0
                ):
                    write_paired_graph_memory_diagnostics(step, pre_advance_lesson)

                if combiner_stage_kinds is not None:
                    # Same pattern as the memory-dependency check above, but
                    # ablating one combiner stage (e.g. the CfC block in a
                    # "mamba+cfc" combiner) at a time, so each stage's actual
                    # contribution to accuracy is measured directly instead of
                    # inferred from loss curves / plateau shape.
                    for stage_idx, stage_kind in enumerate(combiner_stage_kinds):
                        segment_diagnostics.set_channel(f"eval-combiner-{stage_idx}")
                        stage_triple_acc, stage_perfect_frac = (
                            dataset.evaluate_id_combiner_stage_ablated(
                                rnn, device, curriculum, pre_advance_lesson, skip_stages={stage_idx}
                            )
                        )
                        segment_diagnostics.emit(f"eval-combiner-{stage_idx}")
                        combiner_stage_log_writer.writerow(
                            [
                                step,
                                pre_advance_lesson + 1,
                                stage_idx,
                                stage_kind,
                                id_triple_acc,
                                id_perfect_frac,
                                stage_triple_acc,
                                stage_perfect_frac,
                                id_triple_acc - stage_triple_acc,
                                id_perfect_frac - stage_perfect_frac,
                            ]
                        )
                        combiner_stage_log_file.flush()
                        print(
                            f"[{run_id}] Step {step} combiner-stage-dependency check "
                            f"[{stage_idx}:{stage_kind}]: ID (full) {id_triple_acc:.2f}% | "
                            f"ablated ({stage_kind} off) {stage_triple_acc:.2f}% | "
                            f"dependency {id_triple_acc - stage_triple_acc:.2f}"
                        )

                if getattr(dataset, "modalities", None):
                    for modality in dataset.modalities:
                        m_acc, m_pf = dataset.evaluate_modality_ablated(
                            rnn, device, curriculum, pre_advance_lesson, modality
                        )
                        modality_log_writer.writerow(
                            [
                                step,
                                pre_advance_lesson + 1,
                                modality,
                                id_triple_acc,
                                id_perfect_frac,
                                m_acc,
                                m_pf,
                                id_triple_acc - m_acc,
                                id_perfect_frac - m_pf,
                            ]
                        )
                        modality_log_file.flush()
                        print(
                            f"[{run_id}] Step {step} modality-dependency check "
                            f"[{modality}]: full {id_triple_acc:.2f}% | ablated ({modality} off) "
                            f"{m_acc:.2f}% | dependency {id_triple_acc - m_acc:.2f}"
                        )

        if (
            progression_eval_only
            and workspace_check_writer is not None
            and evaluation_started_at is not None
        ):
            write_workspace_dependency(
                step,
                pre_advance_lesson + 1,
                id_triple_acc,
                id_perfect_frac,
                id_task_diagnostics,
            )

        if evaluation_started_at is not None:
            evaluation_seconds = time.time() - evaluation_started_at
            # The throughput window is intended to describe optimizer steps,
            # not periodic evaluation/ablation work. Keep that overhead
            # visible separately so longer workspace diagnostics do not make
            # training throughput appear to regress.
            t0 += evaluation_seconds
            running_eval_seconds += evaluation_seconds

        if optimizer_update_due and (step % checkpoint_every == 0 or step == total_steps):
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"{run_id}_step{step}.pt")
            save_checkpoint(
                ckpt_path,
                rnn,
                output_proj,
                stochastic_heads,
                optimizer,
                curriculum,
                step,
                beta_target,
                run_id,
                scaler,
                ood_rng,
                controller_type=controller,
                link_matrix_mode=link_matrix_mode,
                link_matrix_topk=link_matrix_topk,
                dynamic_n_mode=dynamic_n_mode,
                dynamic_n_state=(
                    dynamic_n_ctrl.state_dict() if dynamic_n_ctrl is not None else None
                ),
                moe_enabled=moe_enabled,
                moe_num_experts=moe_num_experts,
                moe_expert_dim=moe_expert_dim,
                moe_capacity_factor=moe_capacity_factor,
                moe_load_balance_alpha=moe_load_balance_alpha,
                moe_top_k=moe_top_k,
                split_graph_enabled=split_graph_enabled,
                split_graph_variant=split_graph_variant,
                extra_model_config=extra_model_config,
                sgr_prediction_decoder=sgr_prediction_decoder,
                neuromod_state=neuromodulator.state_dict(),
                consolidation_state=(
                    {
                        name: {
                            "anchor": consolidation_anchor[name][0].detach().cpu(),
                            "anchor_importance": consolidation_anchor[name][1].detach().cpu(),
                            "importance": consolidation_importance[name].detach().cpu(),
                        }
                        if name in consolidation_anchor
                        else {
                            "anchor": None,
                            "anchor_importance": None,
                            "importance": consolidation_importance[name].detach().cpu(),
                        }
                        for name in consolidation_params
                    }
                    if nm_consolidation_enabled
                    else None
                ),
                retention_state=retention_best_by_lesson if eval_earlier_lessons else None,
            )
            latest_path = os.path.join(CHECKPOINT_DIR, f"{run_id}_latest.pt")
            shutil.copyfile(ckpt_path, latest_path)

    completion_label = "Evaluation-only pass" if eval_only else "Training complete"
    if eval_only:
        # No optimization step ran, so there is no effective training beta or
        # KL measurement to attribute in the shared final-reporting path.
        beta_eff = 0.0
        kl_loss = None
        kl_diag = {}
    print(f"\n[{run_id}] {completion_label}. Final evaluation on training-distribution lesson:")
    final_id_stage_memory = rnn.memories[0]
    final_id_usage_handles, final_id_usage_capture = _attach_memory_usage_hooks(rnn)
    if isinstance(rnn, SplitGraphDNC) and rnn.workspace is not None:
        rnn.workspace.reset_bistable_diagnostics()
    if hasattr(final_id_stage_memory, "begin_stage_diagnostics"):
        final_id_stage_memory.begin_stage_diagnostics()
    id_eval_rng_state = _capture_rng_state()
    final_eval_lesson = curriculum.lesson
    segment_diagnostics.set_channel("eval-final-id")
    _, id_triple_acc, id_perfect_frac = curriculum.maybe_advance(
        rnn, device, step=step, optimizer=optimizer, allow_advance=not eval_only
    )
    final_id_task_diagnostics = getattr(dataset, "last_eval_diagnostics", None)
    write_workspace_task_metrics(step, final_eval_lesson + 1, "final-id", final_id_task_diagnostics)
    if surprise_recall_logger is not None:
        surprise_recall_logger.write_evaluation(
            step, curriculum.lesson + 1, "final-id", dataset.last_eval_diagnostics
        )
    final_sgr_phase1_eval = None
    if not progression_eval_only and isinstance(sgr_prediction_decoder, SurprisePredictionHead):
        final_sgr_phase1_eval = evaluate_prediction_signals(
            rnn.backbone,
            sgr_prediction_decoder,
            device,
            episodes_per_lesson=sgr_prediction_eval_episodes,
            seed=seed + 730_201,
        )
        if surprise_recall_logger is not None:
            surprise_recall_logger.write_phase1_evaluation(
                step, "final-all-lessons", final_sgr_phase1_eval
            )
    segment_diagnostics.emit("eval-final-id")
    if workspace_check_writer is not None:
        write_workspace_dependency(
            step,
            final_eval_lesson + 1,
            id_triple_acc,
            id_perfect_frac,
            final_id_task_diagnostics,
        )
    report_bistable_evaluation("ID")
    final_id_stage_diagnostics = (
        final_id_stage_memory.finish_stage_diagnostics()
        if hasattr(final_id_stage_memory, "finish_stage_diagnostics")
        else {}
    )
    final_id_stage_diagnostics.update(
        _finish_memory_usage_hooks(final_id_usage_handles, final_id_usage_capture)
    )
    write_memory_usage(step, curriculum.lesson + 1, "final-id", final_id_stage_diagnostics)
    if (
        has_dnc
        and relational_probe_writer is not None
        and relational_probe_file is not None
        and relational_probe_cases is not None
    ):
        probe_metrics = score_probe_cases(rnn.memories[0], relational_probe_cases)
        relational_probe_writer.writerow(
            [
                step,
                curriculum.lesson + 1,
                cosine_top1_accuracy(relational_probe_cases),
                probe_metrics["accuracy"],
                probe_metrics["held_out_accuracy"],
                int(probe_metrics["cases"]),
            ]
        )
        relational_probe_file.flush()

    ood_triple_acc = ood_perfect_frac = None
    ood_offset_triple = ood_offset_perfect = None
    ood_hop_breakdown = {}
    final_ood_ablated_acc = None
    if not progression_eval_only:
        print(f"\n[{run_id}] Generalization test:")

        final_ood_rng_state = ood_rng.getstate()
        final_ood_torch_rng = _capture_torch_rng()
        final_ood_field_log: dict[tuple[int, int], list[int]] = {}
        final_ood_stage_memory = rnn.memories[0]
        final_ood_usage_handles, final_ood_usage_capture = _attach_memory_usage_hooks(rnn)
        if isinstance(rnn, SplitGraphDNC) and rnn.workspace is not None:
            rnn.workspace.reset_bistable_diagnostics()
        if hasattr(final_ood_stage_memory, "begin_stage_diagnostics"):
            final_ood_stage_memory.begin_stage_diagnostics()
        segment_diagnostics.set_channel("eval-final-ood")
        ood_triple_acc, ood_perfect_frac, ood_hop_breakdown = dataset.evaluate_ood(
            rnn,
            device,
            num_episodes=final_ood_episodes,
            rng=ood_rng,
            verbose_n=10,
            field_log=final_ood_field_log,
        )
        write_workspace_task_metrics(
            step,
            curriculum.lesson + 1,
            "final-ood",
            getattr(dataset, "last_eval_diagnostics", None),
        )
        if surprise_recall_logger is not None:
            surprise_recall_logger.write_evaluation(
                step, curriculum.lesson + 1, "final-ood", dataset.last_eval_diagnostics
            )
        segment_diagnostics.emit("eval-final-ood")
        report_bistable_evaluation("OOD")
        final_ood_stage_diagnostics = (
            final_ood_stage_memory.finish_stage_diagnostics()
            if hasattr(final_ood_stage_memory, "finish_stage_diagnostics")
            else {}
        )
        final_ood_stage_diagnostics.update(
            _finish_memory_usage_hooks(final_ood_usage_handles, final_ood_usage_capture)
        )
        write_memory_usage(step, curriculum.lesson + 1, "final-ood", final_ood_stage_diagnostics)

        ood_offset_triple = id_triple_acc - ood_triple_acc
        ood_offset_perfect = id_perfect_frac - ood_perfect_frac

        if (
            paired_graph_memory_diagnostics
            and memory_path_writer is not None
            and int(step) not in memory_path_probe_steps
        ):
            write_paired_graph_memory_diagnostics(step, curriculum.lesson)

        if (
            has_dnc
            and track_a_writer is not None
            and track_a_file is not None
            and relational_probe_cases is not None
        ):
            final_stress_metrics = score_probe_cases(rnn.memories[0], relational_probe_cases)
            rho = final_id_stage_diagnostics.get(
                "ordinary_read_score_cosine_correlation_mean",
                1.0 if dnc_read_variant == "cosine" else None,
            )
            track_a_writer.writerow(
                [
                    step,
                    curriculum.lesson + 1,
                    dnc_read_variant,
                    id_triple_acc,
                    ood_triple_acc,
                    ood_offset_triple,
                    cosine_top1_accuracy(relational_probe_cases),
                    final_stress_metrics["accuracy"],
                    final_stress_metrics["held_out_accuracy"],
                    rho,
                    final_id_stage_diagnostics.get("diagnostic_steps", 0.0),
                    final_id_stage_diagnostics.get("read_content_entropy_mean"),
                    final_id_stage_diagnostics.get("read_content_max_weight_mean"),
                    final_id_stage_diagnostics.get("relational_read_residual_rms_mean"),
                    final_id_stage_diagnostics.get("relational_read_residual_to_cosine_rms_mean"),
                ]
            )
            track_a_file.flush()
            residual_ratio = final_id_stage_diagnostics.get(
                "relational_read_residual_to_cosine_rms_mean"
            )
            residual_ratio_text = (
                f"{residual_ratio:.3f}"
                if residual_ratio is not None
                else f"n/a (not defined for {dnc_read_variant} read)"
            )
            print(
                f"[{run_id}] [Track A / final] stress cosine/read/held-out="
                f"{cosine_top1_accuracy(relational_probe_cases):.3f}/"
                f"{final_stress_metrics['accuracy']:.3f}/"
                f"{final_stress_metrics['held_out_accuracy']:.3f} | "
                f"ordinary MLP-cosine rho="
                f"{rho if rho is not None else float('nan'):.4f} | "
                f"read entropy/max="
                f"{final_id_stage_diagnostics.get('read_content_entropy_mean', float('nan')):.3f}/"
                f"{final_id_stage_diagnostics.get('read_content_max_weight_mean', float('nan')):.3f} | "
                f"residual/cosine rms={residual_ratio_text}"
            )
        if track_b_writer is not None and track_b_file is not None:

            def _write_diagnostic_values(diagnostics):
                return [
                    diagnostics.get("posterior_variance_mean"),
                    diagnostics.get("posterior_variance_min"),
                    diagnostics.get("posterior_variance_max"),
                    diagnostics.get("posterior_variance_reduction_mean"),
                    diagnostics.get("posterior_mean_update_abs_mean"),
                    diagnostics.get("active_write_cell_fraction_mean"),
                    diagnostics.get("write_weight_mass_mean"),
                    diagnostics.get("diagnostic_steps"),
                ]

            track_b_writer.writerow(
                [
                    "final_evaluation",
                    step,
                    curriculum.lesson + 1,
                    dnc_write_variant,
                    id_triple_acc,
                    ood_triple_acc,
                    ood_offset_triple,
                    *([None] * 12),
                    *_write_diagnostic_values(final_id_stage_diagnostics),
                    *_write_diagnostic_values(final_ood_stage_diagnostics),
                    *([None] * 6),
                ]
            )
            track_b_file.flush()
            if dnc_write_variant == "kanerva-closed-form":
                print(
                    f"[{run_id}] [Track B / final] posterior variance ID/OOD="
                    f"{final_id_stage_diagnostics.get('posterior_variance_mean', float('nan')):.5f}/"
                    f"{final_ood_stage_diagnostics.get('posterior_variance_mean', float('nan')):.5f} | "
                    f"mean update ID/OOD="
                    f"{final_id_stage_diagnostics.get('posterior_mean_update_abs_mean', float('nan')):.6g}/"
                    f"{final_ood_stage_diagnostics.get('posterior_mean_update_abs_mean', float('nan')):.6g}"
                )

        ood_log_writer.writerow(
            [
                step,
                curriculum.lesson + 1,
                id_triple_acc,
                id_perfect_frac,
                ood_triple_acc,
                ood_perfect_frac,
                ood_offset_triple,
                ood_offset_perfect,
            ]
        )
        ood_log_file.flush()
        final_ood_ablated_acc = None
        if has_memory and hasattr(dataset, "evaluate_ood_ablated"):
            final_ood_ablated_rng = random.Random()
            final_ood_ablated_rng.setstate(final_ood_rng_state)
            segment_diagnostics.set_channel("eval-final-ood-memory-off")
            with _replay_torch_rng(final_ood_torch_rng):
                final_ood_ablated_acc, _final_ood_ablated_perfect = dataset.evaluate_ood_ablated(
                    rnn, device, final_ood_episodes, final_ood_ablated_rng
                )
            segment_diagnostics.emit("eval-final-ood-memory-off")

        if callable(getattr(dataset, "evaluate_permutation_generalization", None)) and getattr(
            dataset, "task_track", None
        ) in {"all", "permutation"}:
            permutation_eval_seed = int(seed) * 1_000_003 + int(step) + 0x5045524D
            permutation_episodes_per_split = max(8, final_ood_episodes // 4)
            permutation_torch_rng = _capture_torch_rng()
            segment_diagnostics.set_channel("eval-final-permutation-generalization")
            with _replay_torch_rng(permutation_torch_rng):
                dataset.evaluate_permutation_generalization(
                    rnn,
                    device,
                    curriculum.lesson,
                    episodes_per_split=permutation_episodes_per_split,
                    rng=random.Random(permutation_eval_seed),
                )
            write_workspace_task_metrics(
                step,
                curriculum.lesson + 1,
                "final-permutation-generalization",
                dataset.last_eval_diagnostics,
            )
            segment_diagnostics.emit("eval-final-permutation-generalization")
            if has_memory:
                segment_diagnostics.set_channel("eval-final-permutation-generalization-memory-off")
                with _replay_torch_rng(permutation_torch_rng):
                    dataset.evaluate_permutation_generalization(
                        rnn,
                        device,
                        curriculum.lesson,
                        episodes_per_split=permutation_episodes_per_split,
                        rng=random.Random(permutation_eval_seed),
                        ablate_memory=True,
                    )
                write_workspace_task_metrics(
                    step,
                    curriculum.lesson + 1,
                    "final-permutation-generalization-memory-off",
                    dataset.last_eval_diagnostics,
                )
                segment_diagnostics.emit("eval-final-permutation-generalization-memory-off")

        if workspace_semantic_state_diagnostics:
            state_rng = random.Random(int(seed) * 1_000_003 + int(step) + 0x53544154)
            state_torch_rng = _capture_torch_rng()
            segment_diagnostics.set_channel("eval-final-permutation-state-diagnostics")
            with _replay_torch_rng(state_torch_rng):
                state_probe = dataset.evaluate_permutation_state_diagnostics(
                    rnn,
                    device,
                    curriculum.lesson,
                    num_episodes=1,
                    max_events_per_episode=workspace_state_diagnostic_max_events,
                    rng=state_rng,
                )
            write_workspace_task_metrics(
                step,
                curriculum.lesson + 1,
                "final-permutation-state-diagnostics",
                {"permutation_state_diagnostics": state_probe},
            )
            segment_diagnostics.emit("eval-final-permutation-state-diagnostics")

    q99_metrics = None
    if (
        not progression_eval_only
        and split_graph_enabled
        and dnc_write_variant == "kanerva-closed-form"
    ):
        q99_inputs, q99_targets, q99_answer_mask = build_q99_probe_batch()
        q99_metrics = evaluate_q99_order_sensitivity(
            rnn,
            output_proj,
            q99_inputs,
            q99_targets,
            q99_answer_mask,
        )
        print(
            f"[{run_id}] [Track B / Q99] post-training gate={q99_metrics['gate']} | "
            f"episodes={q99_metrics['tested_episodes']} | "
            f"ordered/fact-permuted accuracy="
            f"{q99_metrics['ordered_query_accuracy']:.2f}/"
            f"{q99_metrics['fact_permuted_accuracy']:.2f}% "
            f"(delta {q99_metrics['fact_accuracy_delta']:+.2f} pp) | "
            f"ordered/swapped query accuracy="
            f"{q99_metrics['ordered_query_accuracy']:.2f}/"
            f"{q99_metrics['swapped_query_accuracy']:.2f}% "
            f"(drop {q99_metrics['query_order_accuracy_drop']:+.2f} pp) | "
            f"query memory effect="
            f"{q99_metrics['query_memory_incremental_order_effect']:.6g}"
        )
        if track_b_writer is not None and track_b_file is not None:
            track_b_writer.writerow(
                [
                    "q99_semantic_order_check",
                    step,
                    curriculum.lesson + 1,
                    dnc_write_variant,
                    id_triple_acc,
                    ood_triple_acc,
                    ood_offset_triple,
                    q99_metrics["gate"],
                    q99_metrics["tested_episodes"],
                    q99_metrics["tested_fact_episodes"],
                    q99_metrics["tested_query_episodes"],
                    q99_metrics["ordered_query_accuracy"],
                    q99_metrics["fact_permuted_accuracy"],
                    q99_metrics["fact_accuracy_delta"],
                    q99_metrics["fact_prediction_retention"],
                    q99_metrics["swapped_query_accuracy"],
                    q99_metrics["query_order_accuracy_drop"],
                    q99_metrics["query_prediction_flip_rate"],
                    q99_metrics["query_memory_incremental_order_effect"],
                    *([None] * 16),
                    *([None] * 6),
                ]
            )
            track_b_file.flush()
    if not progression_eval_only:
        _write_ogs_row(
            ogs_log_writer,
            step,
            curriculum.lesson + 1,
            id_triple_acc,
            ood_triple_acc,
            ood_perfect_frac,
            final_ood_ablated_acc,
            ogs_weights,
        )
        ogs_log_file.flush()
        _print_ood_analysis(
            run_id,
            "final",
            step,
            curriculum.lesson + 1,
            id_triple_acc,
            ood_triple_acc,
            ood_perfect_frac,
            final_ood_ablated_acc,
            ogs_weights,
            beta_eff,
            avg_kl,
            kl_diag,
        )

    gnw_balanced_probe_result = None
    if workspace_gnw_balanced_eval_episodes_per_cell and not progression_eval_only:
        balanced_probe_seed = int(seed) * 1_000_003 + int(step) + 0x474E57
        segment_diagnostics.set_channel("eval-final-gnw-balanced-probe")
        gnw_balanced_probe_result = dataset.evaluate_gnw_balanced_probe(
            rnn,
            device,
            episodes_per_cell=workspace_gnw_balanced_eval_episodes_per_cell,
            seed=balanced_probe_seed,
            feature_ablations=workspace_functional_signature_diagnostics,
        )
        write_workspace_task_metrics(
            step,
            curriculum.lesson + 1,
            "final-gnw-balanced-probe",
            getattr(dataset, "last_eval_diagnostics", None),
        )
        segment_diagnostics.emit("eval-final-gnw-balanced-probe")

    for hops, (acc, pf, n) in sorted(ood_hop_breakdown.items()):
        hop_log_writer.writerow([step, curriculum.lesson + 1, "ood", hops, acc, pf, n])
    hop_log_file.flush()

    summary = {
        "run_id": run_id,
        "progression_eval_only": progression_eval_only,
        "beta_target": beta_target,
        "id_triple_acc": id_triple_acc,
        "id_perfect_frac": id_perfect_frac,
        "ood_triple_acc": ood_triple_acc,
        "ood_perfect_frac": ood_perfect_frac,
        "ood_offset_triple": ood_offset_triple,
        "ood_offset_perfect": ood_offset_perfect,
        "total_elapsed_sec": time.time() - t_run_start,
    }
    if gnw_balanced_probe_result is not None:
        summary["gnw_balanced_probe_accuracy"] = gnw_balanced_probe_result[0]
        summary["gnw_balanced_probe_episode_exact"] = gnw_balanced_probe_result[1]
    if final_sgr_phase1_eval is not None:
        summary["sgr_prediction_loss_weight"] = float(sgr_prediction_loss_weight)
        for kind, values in final_sgr_phase1_eval["per_type"].items():
            summary[f"phase1_{kind.lower()}_raw_auroc"] = values["raw_auroc_vs_clean_normal"]
            summary[f"phase1_{kind.lower()}_excess_auroc"] = values["excess_auroc_vs_clean_normal"]
        summary["phase1_a6_vs_anomalies_raw_auroc"] = final_sgr_phase1_eval["a6_vs_true_anomalies"][
            "raw_auroc"
        ]
        summary["phase1_a6_vs_anomalies_excess_auroc"] = final_sgr_phase1_eval[
            "a6_vs_true_anomalies"
        ]["excess_auroc"]
        summary["phase1_next_token_ece"] = final_sgr_phase1_eval["calibration"]["ece"]
        summary["phase1_a5_mean_tokens_to_recovery"] = final_sgr_phase1_eval["a5_recovery"][
            "mean_tokens_to_recovery"
        ]
    if q99_metrics is not None:
        summary["q99_gate"] = q99_metrics["gate"]
        summary["q99_fact_permuted_accuracy"] = q99_metrics["fact_permuted_accuracy"]
        summary["q99_query_order_accuracy_drop"] = q99_metrics["query_order_accuracy_drop"]
    print(f"\n[{run_id}] SUMMARY: {summary}")

    log_writer.writerow([])
    log_writer.writerow(["SUMMARY"] + list(summary.keys()))
    log_writer.writerow([""] + list(summary.values()))
    log_file.close()
    neuromod_log_file.close()
    if retention_log_file is not None:
        retention_log_file.close()
    if workspace_telemetry_log_file is not None:
        workspace_telemetry_log_file.close()
    ood_log_file.close()
    if relational_probe_file is not None:
        relational_probe_file.close()
    if track_a_file is not None:
        track_a_file.close()
    if track_b_file is not None:
        track_b_file.close()
    ogs_log_file.close()
    if mem_check_file is not None:
        mem_check_file.close()
    if workspace_check_file is not None:
        workspace_check_file.close()
    if workspace_task_file is not None:
        workspace_task_file.close()
    if adaptive_route_file is not None:
        adaptive_route_file.close()
    if memory_usage_file is not None:
        memory_usage_file.close()
    if memory_path_file is not None:
        memory_path_file.close()
    lesson_log_file.close()
    prior_log_file.close()
    field_log_file.close()  # v16
    combiner_stage_log_file.close()
    modality_log_file.close()
    if dynamic_n_ctrl is not None:
        dynamic_n_log_file.close()

    segment_diagnostics.close()
    if surprise_recall_logger is not None:
        surprise_recall_logger.close()
    if split_graph_forward_trace is not None:
        split_graph_forward_trace.close()
    return summary


# ==========================================
# 11. GATE
# ==========================================
if __name__ == "__main__":
    import argparse
    import sys

    class _OptimizedDNCAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            namespace.dnc_implementation = "optimized"
            namespace.dnc_compile_memory = True
            namespace._dnc_optimized_bundle = True

    parser = argparse.ArgumentParser(
        description="Phase 2 KL sweep (learned, periodically-snapshotted "
        "prior). Positional beta for single-beta mode; "
        "no beta runs the full BETAS_TO_SWEEP list sequentially."
    )
    parser.add_argument(
        "beta",
        nargs="?",
        type=float,
        default=None,
        help=f"beta to run, one of {BETAS_TO_SWEEP}. Omit to run the full sweep sequentially.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="path to a checkpoint .pt (requires --beta / positional beta). Normally "
        "restores model, optimizer, RNG, curriculum, and step. With --workspace "
        "--workspace-train-mode=frozen, a compatible workspace-disabled baseline "
        "instead warm-starts matching weights and begins a fresh workspace training run.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Load --resume checkpoint and run only the final ID/OOD evaluation; no training updates or optimizer-state restore.",
    )
    parser.add_argument(
        "--eval-workspace-mode",
        choices=("checkpoint", "reset-each-step", "bypass"),
        default="checkpoint",
        help="Evaluation-only workspace counterfactual: preserve checkpoint behavior, clear slots before every timestep, or bypass workspace readback while retaining the selected MoE residual.",
    )
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=None,
        help="Evaluation-only RNG seed. Use the same value across checkpoints to evaluate identical generated ID/OOD episodes; omit to replay checkpoint RNG state.",
    )
    parser.add_argument(
        "--run-id-suffix",
        type=str,
        default=None,
        help="appended to the derived run_id (e.g. 'switch') so this run's checkpoints "
        "(checkpoints/beta_XXX<suffix>_stepN.pt) and log "
        "(logs/run_beta_XXX<suffix>.csv) don't collide with an existing run "
        "that used the same beta value -- e.g. resuming a beta=0 checkpoint into a "
        "beta=0.01 run would otherwise reuse the same run_id/files as a prior plain "
        "beta=0.01 sweep run.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="random seed for torch/random/numpy (default: SEED module constant)",
    )
    parser.add_argument(
        "--neuromod",
        choices=("off", "lr", "plasticity", "gate", "responsiveness", "consolidation", "random"),
        default="off",
    )
    parser.add_argument("--neuromod-range", type=float, default=2.0)
    parser.add_argument("--neuromod-every", type=int, default=50)
    parser.add_argument("--neuromod-slew", type=float, default=0.05)
    parser.add_argument("--neuromod-clip-rate-threshold", type=float, default=0.95,
                        help="clipped-step EMA above which LR control treats training as unstable")
    parser.add_argument(
        "--neuromod-groups",
        nargs="+",
        choices=("backbone", "moe", "workspace", "modulation", "task_head"),
        default=("backbone", "moe", "workspace", "modulation", "task_head"),
    )
    parser.add_argument("--neuromod-seed", type=int, default=0)
    parser.add_argument("--neuromod-consolidation-lambda", type=float, default=0.1)
    parser.add_argument(
        "--neuromod-loss-outlier-gating",
        action="store_true",
        help="N3: attenuate clipped optimizer updates for task-loss outliers.",
    )
    parser.add_argument(
        "--neuromod-prediction-error-gating",
        action="store_true",
        help="N3 separate arm: scale updates from the standardized detached SGR prediction error.",
    )
    parser.add_argument("--neuromod-gate-kappa", type=float, default=2.0)
    parser.add_argument("--neuromod-prediction-beta", type=float, default=0.5)
    parser.add_argument(
        "--neuromod-combine",
        nargs="+",
        choices=("lr", "plasticity", "gate", "responsiveness", "consolidation"),
        default=(),
        help="N6: compose arms on top of --neuromod (for example: --neuromod-combine plasticity gate consolidation responsiveness).",
    )
    parser.add_argument(
        "--eval-earlier-lessons",
        action="store_true",
        help="Evaluate completed curriculum lessons during periodic evaluation and log retention drops.",
    )
    parser.add_argument(
        "--neuromod-retention-control",
        action="store_true",
        help="N2: use measured earlier-lesson retention drops to lower backbone plasticity.",
    )
    parser.add_argument(
        "--controller",
        type=str,
        default=CONTROLLER_TYPE,
        choices=[
            "lstm",
            "mamba",
            "mamba2",
            "mamba3",
            "cfc",
            "mamba+cfc",
            "mamba2+cfc",
            "mamba3+cfc",
        ],
        help="DNC controller type. 'lstm' (default) "
        "reproduces Phase 2 exactly. 'mamba' swaps in the "
        "Mamba-1 controller from mamba_controller.py. "
        "'mamba2' swaps in the standalone, "
        "per-timestep Mamba-2 controller from "
        "mamba_controller/mamba2_controller.py - distinct "
        "from --split-graph-variant=mamba2, which is a "
        "parallel whole-sequence backbone, not an "
        "interleaved controller. Both require mamba-ssm.",
    )
    parser.add_argument(
        "--beta-mode",
        type=str,
        default=BETA_MODE,
        choices=["static", "dynamic"],
        help="'static' (default): beta_target is fixed for the run, "
        "current sweep behavior, unchanged. 'dynamic': beta_target "
        "starts at the given positional beta and is then adjusted "
        "every EVAL_EVERY steps by a task-accuracy-constrained "
        "controller, bounded to [BETA_CTRL_MIN, BETA_CTRL_MAX].",
    )
    parser.add_argument(
        "--total-steps",
        type=int,
        default=None,
        help="Override the training loop's stopping point for a "
        "cheap pilot run (e.g. the seed-0/seed-2, short-budget staging pass "
        "suggested before committing to the full 4-seed x 3-config x "
        f"{TOTAL_STEPS}-step sweep). Defaults to the module constant "
        f"TOTAL_STEPS ({TOTAL_STEPS}) if omitted. Does NOT change "
        "LR_DECAY_STEPS -- a pilot run still anneals on the full schedule.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=None,
        help="Override how often (in steps) a periodic safety checkpoint "
        "is saved, in addition to the end-of-run checkpoint. Defaults "
        f"to the module constant CHECKPOINT_EVERY ({CHECKPOINT_EVERY}) "
        "if omitted.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=LOG_EVERY,
        metavar="N",
        help=f"print the training summary and emit grouped training diagnostics every N steps (default: {LOG_EVERY}).",
    )
    parser.add_argument(
        "--finite-check-interval",
        type=int,
        default=100,
        metavar="N",
        help="Synchronously scan model outputs/losses for NaN/Inf every N steps (1 checks every step). Gradient-norm finiteness is still checked each step.",
    )
    parser.add_argument(
        "--link-matrix-mode",
        type=str,
        default=LINK_MATRIX_MODE,
        choices=["dense", "ablated", "sparse_topk"],
        help="Static Option 1: link-matrix ablation/sparsification at "
        "fixed N. 'dense' (default): unchanged Memory behavior. "
        "'ablated': link matrix never updated (temporal addressing "
        "contributes nothing). 'sparse_topk': link matrix updated "
        "as normal, then each row keeps only its --link-matrix-topk "
        "largest-magnitude entries.",
    )
    parser.add_argument(
        "--link-matrix-topk",
        type=int,
        default=LINK_MATRIX_TOPK,
        help="Required when --link-matrix-mode=sparse_topk: how many "
        "entries each link-matrix row keeps per step.",
    )
    parser.add_argument(
        "--isolate-link-ablation",
        action="store_true",
        help="Hold nr_cells fixed at MODEL_NR_CELLS for the whole run "
        "(overrides LESSON_NR_CELLS to a constant list), so Option "
        "2's curriculum-indexed resize never fires. Use this for "
        "the isolated Option-1 run the roadmap's ordering requires "
        "-- do not combine with Option 2 in the same run.",
    )
    parser.add_argument(
        "--dynamic-n-mode",
        action="store_true",
        help="Dynamic-N, macro-scale: usage-triggered nr_cells growth "
        "between episodes, instead of LESSON_NR_CELLS's "
        "curriculum-indexed lookup (which this disables, same "
        "isolation as --isolate-link-ablation). Model starts at "
        "--dynamic-n-floor and grows toward --dynamic-n-ceiling "
        "whenever memory-usage saturation stays above "
        "--dynamic-n-trigger-frac past the post-growth cooldown.",
    )
    parser.add_argument(
        "--dynamic-n-floor",
        type=int,
        default=DYNAMIC_N_FLOOR,
        help="Starting (and minimum) nr_cells under --dynamic-n-mode.",
    )
    parser.add_argument(
        "--dynamic-n-ceiling",
        type=int,
        default=DYNAMIC_N_CEILING,
        help="Hard ceiling nr_cells will never grow past under "
        "--dynamic-n-mode (Strategy doc: sparse-link-matrix "
        "approximation only validated to N=512).",
    )
    parser.add_argument(
        "--dynamic-n-trigger-frac",
        type=float,
        default=DYNAMIC_N_TRIGGER_FRAC,
        help="Growth fires when the EMA fraction of memory cells with "
        "usage above DYNAMIC_N_USAGE_HIGH exceeds this, past cooldown.",
    )
    parser.add_argument(
        "--dynamic-n-cooldown-steps",
        type=int,
        default=DYNAMIC_N_COOLDOWN_STEPS,
        help="Steps to wait after a growth event before another can fire, "
        "so the model's addressing policy gets time to re-settle.",
    )
    parser.add_argument(
        "--moe",
        action="store_true",
        help="Alternative Phase 3, Step 2, Option 4: interleave external "
        "SwitchMoE blocks between Mamba controller blocks (mamba_controller.py "
        "/ moe_layer.py).",
    )
    parser.add_argument(
        "--moe-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Collect and print detailed MoE routing/activation diagnostics "
        "(enabled by default; use --no-moe-diagnostics to reduce diagnostic "
        "overhead, including workspace activity summaries). Expert routing, "
        "workspace computation, and the load-balancing auxiliary loss stay active.",
    )
    parser.add_argument(
        "--segment-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Collect activation/gradient summaries for model segments (enabled by default; "
        "use --no-segment-diagnostics to remove hooks entirely). By default, training "
        "samples one step per log interval; use --segment-diagnostics-every-step for "
        "exhaustive per-step scans.",
    )
    parser.add_argument(
        "--segment-diagnostics-every-step",
        action="store_true",
        help="Run segment activation/gradient reductions on every training step instead "
        "of sampling at the normal log cadence. This adds substantial work for long sequences.",
    )
    parser.add_argument(
        "--activation-offload-to-cpu",
        action="store_true",
        help=(
            "Offload tensors saved for autograd to pinned CPU memory during training. "
            "Preserves full BPTT and forward equations while reducing CUDA activation "
            "memory; increases host-RAM use and device-transfer time. CUDA only."
        ),
    )
    parser.add_argument(
        "--activation-offload-cpu-budget-mb",
        type=int,
        default=2048,
        metavar="MIB",
        help=(
            "Maximum saved-activation payload copied to pinned CPU memory per training "
            "step when --activation-offload-to-cpu is enabled. Additional saves stay "
            "on their original device; default: 2048 MiB."
        ),
    )
    parser.add_argument(
        "--fp32",
        action="store_true",
        help=(
            "Disable CUDA autocast and GradScaler; train the full model, including "
            "Mamba, in FP32. Uses more VRAM and may run slower."
        ),
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help=(
            "Use CUDA BF16 autocast for the backbone and output head. Workspace "
            "recurrence stays FP32 and GradScaler is disabled. Requires native "
            "BF16 GPU support; mutually exclusive with --fp32."
        ),
    )
    parser.add_argument(
        "--moe-placement",
        choices=("all", "backbone", "combiner"),
        default="all",
        help="For split-graph MoE, enable experts in both components (all), "
        "only the parallel backbone, or only the sequential combiner. Default: all.",
    )
    parser.add_argument(
        "--moe-backbone-block-isolation",
        type=int,
        default=None,
        metavar="INDEX",
        help="For split-graph backbone MoE, install a bank only after the selected "
        "zero-based backbone block; other blocks run without MoE. Use one run per "
        "block index in every backbone stage to isolate routing (requires --moe and "
        "--moe-placement backbone).",
    )
    parser.add_argument(
        "--moe-backbone-residual-scale",
        type=float,
        default=1.0,
        metavar="SCALE",
        help="Multiply each active split-graph backbone MoE delta by SCALE "
        "before adding it to the backbone residual (default: 1.0, unchanged). "
        "With --workspace, this also scales the final-bank broadcast contribution. "
        "Use with --moe-placement backbone or all; with all, combiner MoE "
        "residuals remain unscaled. In an isolation run, only the selected "
        "block's MoE residual is scaled.",
    )
    parser.add_argument(
        "--workspace",
        action="store_true",
        help="Phase 0 shared workspace: competitively write selected MoE expert outputs to persistent slots, then broadcast slots back to every specialist. Requires --split-graph and --moe.",
    )
    parser.add_argument(
        "--workspace-num-slots",
        type=int,
        default=WORKSPACE_NUM_SLOTS,
        help="Persistent workspace slot count (0 is the plumbing/bypass control).",
    )
    parser.add_argument(
        "--workspace-parallel-dense",
        action="store_true",
        help="Dense parallel workspace (chunked affine scan over all tokens) after block --workspace-block-index. Excludes --workspace; requires --split-graph mamba1 and --memory-type none. Uses --workspace-num-slots.",
    )
    parser.add_argument("--workspace-block-index", type=int, default=1)
    parser.add_argument("--workspace-key-dim", type=int, default=64)
    parser.add_argument(
        "--workspace-parallel-moe-feed",
        action="store_true",
        help="Phase C: parallel workspace writes from h + proj(routed MoE output) at block k (needs --moe, --workspace-parallel-dense).",
    )
    parser.add_argument(
        "--mod-route-code",
        action="store_true",
        help="Phase C: modulation head also sees the (B,T,E) MoE route code (needs --mod-source workspace and --workspace-parallel-moe-feed).",
    )
    parser.add_argument("--workspace-scan-chunk", type=int, default=32)
    parser.add_argument(
        "--modulation",
        action="store_true",
        help="Phase B: workspace-conditioned Mamba parameter modulation (needs --workspace-parallel-dense).",
    )
    parser.add_argument(
        "--mod-targets", nargs="+", choices=("dt", "a", "B", "C", "D"), default=["dt"]
    )
    parser.add_argument("--mod-blocks", nargs="+", type=int, default=[3])
    parser.add_argument(
        "--mod-source", choices=("workspace", "backbone", "static"), default="workspace"
    )
    parser.add_argument("--mod-rank", type=int, default=32)
    parser.add_argument("--mod-alpha-dt", type=float, default=0.5)
    parser.add_argument("--mod-alpha-a", type=float, default=0.5)
    parser.add_argument("--mod-alpha-B", type=float, default=0.3)
    parser.add_argument("--mod-alpha-C", type=float, default=0.3)
    parser.add_argument("--mod-alpha-D", type=float, default=0.3)
    parser.add_argument("--mod-lambda", type=float, default=0.0)
    parser.add_argument("--mod-temporal-lambda", type=float, default=0.0)
    parser.add_argument("--mod-responsiveness-max-log-gain", type=float, default=0.5)
    parser.add_argument("--mod-responsiveness-lambda", type=float, default=0.0)
    parser.add_argument("--mod-lr-scale", type=float, default=1.0)
    parser.add_argument("--workspace-probe-loss-weight", type=float, default=0.0)
    parser.add_argument("--workspace-lr-scale", type=float, default=1.0)
    parser.add_argument("--mod-alpha-warmup-steps", type=int, default=3000)
    parser.add_argument(
        "--eval-modulation-mode", choices=("checkpoint", "off", "shuffle"), default="checkpoint"
    )
    parser.add_argument(
        "--workspace-autoadaptive",
        action="store_true",
        help=(
            "Add a learned sparse bank of low-rank workspace skill pathways. "
            "The task loss trains the pathways and context router without task IDs "
            "or task-specific decoders. Requires --workspace."
        ),
    )
    parser.add_argument(
        "--workspace-autoadaptive-v2",
        action="store_true",
        help=(
            "Use adaptive workspace v2: per-skill low-rank output projections "
            "and a mutual-information routing objective. Mutually exclusive "
            "with --workspace-autoadaptive; requires --workspace."
        ),
    )
    parser.add_argument(
        "--workspace-autoadaptive-v2-num-skills",
        type=int,
        default=8,
        help="Number of independently projected adaptive workspace v2 pathways (default: 8).",
    )
    parser.add_argument(
        "--workspace-autoadaptive-v2-mi-weight",
        type=float,
        default=0.01,
        help=(
            "Weight for the v2 routing mutual-information objective, which "
            "encourages confident assignments and broad pathway use (default: 0.01)."
        ),
    )
    parser.add_argument(
        "--workspace-autoadaptive-v3",
        action="store_true",
        help=(
            "Enable the learned address-aware operator bank inside the workspace. "
            "Requires semantic entity addressing and key-value readout; mutually exclusive with V1/V2."
        ),
    )
    parser.add_argument("--workspace-autoadaptive-v3-rank", type=int, default=32)
    parser.add_argument(
        "--workspace-autoadaptive-v4",
        action="store_true",
        help="Adaptive workspace V4: primitive operators, set reductions, 2 sub-ops per event. Exclusive with V1/V2/V3; implies the V3 plumbing. Do not combine with --workspace-operation-executor.",
    )
    parser.add_argument(
        "--workspace-autoadaptive-v3-distillation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Distill V3 operation, operand-binding, destination, and output behavior from supported programs.",
    )
    parser.add_argument("--workspace-autoadaptive-v3-teacher-weight", type=float, default=1.0)
    parser.add_argument(
        "--workspace-autoadaptive-v3-teacher-anneal-steps",
        type=int,
        default=20000,
        help="Training steps used to lower teacher weight while the accuracy criterion holds; 0 keeps it fixed.",
    )
    parser.add_argument("--workspace-autoadaptive-v3-teacher-min-weight", type=float, default=0.1)
    parser.add_argument(
        "--workspace-autoadaptive-v3-teacher-accuracy-threshold", type=float, default=0.9
    )
    parser.add_argument(
        "--workspace-autoadaptive-v3-feature-off-probability", type=float, default=0.75
    )
    parser.add_argument(
        "--workspace-autoadaptive-v3-feature-off-tracks",
        nargs="+",
        default=("mixed_skill", "variable_binding"),
        help="Tracks where each episode independently has this probability of disabling the manual executor.",
    )
    parser.add_argument(
        "--workspace-autoadaptive-v3-always-feature-off-tracks",
        nargs="*",
        default=("variable_binding",),
        help="Tracks trained permanently without the manual executor while retaining teacher supervision.",
    )
    parser.add_argument(
        "--workspace-autoadaptive-v3-holdout-tracks",
        nargs="*",
        default=(),
        help="Tracks withheld from V3 teacher labels and always run without manual operations.",
    )
    parser.add_argument("--workspace-autoadaptive-v3-usage-floor-weight", type=float, default=0.0)
    parser.add_argument(
        "--workspace-autoadaptive-v3-readback-consistency-weight", type=float, default=0.0
    )
    parser.add_argument(
        "--workspace-autoadaptive-v3-attention-temperature",
        type=float,
        default=12.0,
        help="Initial learned inverse temperature for V3 address binding (1-32; default 12).",
    )
    parser.add_argument(
        "--workspace-autoadaptive-v3-temperature-binding",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable the learned inverse temperature for slot binding (default remains the original unscaled cosine scores).",
    )
    parser.add_argument(
        "--workspace-autoadaptive-v3-straight-through-binding",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use hard top-1 operand/destination routing in the forward pass with soft straight-through gradients.",
    )
    parser.add_argument(
        "--workspace-autoadaptive-v3-entity-destinations",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Predict semantic entity IDs for writes, then resolve existing or first-free slots using the workspace allocator.",
    )
    parser.add_argument(
        "--workspace-autoadaptive-v3-split-context-norm",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Normalize routed expert context and mean slot content separately before the V3 controller.",
    )
    parser.add_argument(
        "--workspace-autoadaptive-v3-use-backbone-context",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Append the final backbone residual stream to V3's input-derived controller context.",
    )
    parser.add_argument(
        "--workspace-autoadaptive-v3-teacher-forced-operator-outputs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Train each operator's output head on its own teacher-labeled examples, independently of router probability.",
    )
    parser.add_argument(
        "--workspace-autoadaptive-v3-class-balanced-operator-loss",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Average operation-selection teacher loss per represented operation class.",
    )
    parser.add_argument(
        "--workspace-autoadaptive-v3-compile-operators",
        action="store_true",
        help=(
            "Compile V3's pure low-rank operator-bank projection with torch.compile "
            "on first CUDA use; falls back to the equivalent eager kernel if Inductor "
            "cannot compile it. Can add startup latency; compare steady-state steps/s."
        ),
    )
    parser.add_argument("--workspace-autoadaptive-v3-learning-rate-scale", type=float, default=2.0)
    parser.add_argument(
        "--workspace-autoadaptive-v3-logit-diagnostics",
        action="store_true",
        help="On paired evaluation episodes, report answer-logit KL and prediction flips with V3 active vs bypassed (manual executor disabled for both sides).",
    )
    parser.add_argument(
        "--workspace-autoadaptive-v3-eval-episodes-per-track",
        type=int,
        default=128,
        help="Paired V3-on/off evaluation episodes per feature-off track.",
    )
    parser.add_argument(
        "--workspace-curriculum-eval-episodes-per-group",
        type=int,
        default=16,
        help=(
            "Balanced episodes per required track/stratum used by curriculum "
            "promotion checks; use 128 or more when diagnosing a multi-track stall."
        ),
    )
    parser.add_argument(
        "--eval-workspace-adaptive-bypass",
        action="store_true",
        help=(
            "Evaluation-only causal ablation: keep learned workspace memory active "
            "but disable the adaptive workspace pathway. Requires --eval-only and "
            "an adaptive workspace checkpoint (V1, V2, or V3)."
        ),
    )
    parser.add_argument(
        "--workspace-write-to-kv",
        action="store_true",
        help=(
            "Enable a causal workspace-to-KV side channel. A warm-up pass collects "
            "committed slot-content updates; a replay pass lets later tokens read "
            "earlier records between every Mamba block. Requires workspace, KV "
            "memory, and --memory-inter-layer-read-every-block. Adds a second "
            "backbone pass when enabled."
        ),
    )
    parser.add_argument(
        "--workspace-kv-read-scale",
        type=float,
        default=0.1,
        metavar="SCALE",
        help="Residual scale for workspace-written KV reads (default: 0.1).",
    )
    parser.add_argument(
        "--workspace-entity-keyed-writes",
        action="store_true",
        help=(
            "Use per-slot addresses for workspace writes and reads: by default addresses "
            "are learned from specialist representations; combine with "
            "--workspace-semantic-entity-addressing to use stable entity-token IDs "
            "for the permutation capability task."
        ),
    )
    parser.add_argument(
        "--workspace-semantic-entity-addressing",
        action="store_true",
        help=(
            "Use fixed one-hot entity-token addresses and causal event-only workspace "
            "writes for workspace-capability episodes. Tracks with entity-valued state "
            "provide entity-keyed event writes; retrieval_aggregation and all require "
            "at least 64 slots. "
            "Requires --workspace-entity-keyed-writes; payloads remain learned."
        ),
    )
    parser.add_argument(
        "--workspace-permutation-transactional",
        action="store_true",
        help=(
            "For permutation episodes, defer both swap writes and atomically exchange "
            "the two addressed slot payloads at the pair boundary; decode the final "
            "object/position query directly from workspace state. Requires semantic "
            "entity addressing and at least 16 slots."
        ),
    )
    parser.add_argument(
        "--workspace-semantic-state-diagnostics",
        action="store_true",
        help=(
            "At periodic and final evaluations, replay one permutation episode and log "
            "accepted entity slots plus model readback against the oracle state after "
            "initialization/swap events. Requires semantic entity addressing."
        ),
    )
    parser.add_argument(
        "--workspace-state-diagnostic-max-events",
        type=int,
        default=16,
        help=(
            "Maximum number of state transitions sampled per diagnostic episode; "
            "0 logs every transition (default: 16)."
        ),
    )
    parser.add_argument(
        "--workspace-state-loss-weight",
        type=float,
        default=0.0,
        metavar="WEIGHT",
        help=(
            "Auxiliary cross-entropy for decoding each initialized entity's position "
            "from its addressed workspace payload after every initialization/swap. "
            "Requires semantic entity addressing on the permutation track; default 0 disables it."
        ),
    )
    parser.add_argument(
        "--workspace-nth-farthest-exact-readout",
        action="store_true",
        help=(
            "Enable the Nth-farthest positive-control path: supervise quantized candidate "
            "vectors in entity-addressed workspace slots and rank their decoded vectors "
            "exactly at the query. Supports track nth_farthest or all."
        ),
    )
    parser.add_argument(
        "--workspace-nth-farthest-vector-loss-weight",
        type=float,
        default=0.1,
        metavar="WEIGHT",
        help=(
            "Auxiliary coordinate cross-entropy for each completed Nth-farthest vector "
            "write; required and positive with --workspace-nth-farthest-exact-readout."
        ),
    )
    parser.add_argument(
        "--workspace-retrieval-exact-readout",
        action="store_true",
        help=(
            "Enable entity-addressed scalar supervision and exact query-time recall/"
            "sum/count/parity readout for workspace-capability retrieval episodes. "
            "Supports track retrieval_aggregation or all."
        ),
    )
    parser.add_argument(
        "--workspace-retrieval-value-loss-weight",
        type=float,
        default=0.1,
        metavar="WEIGHT",
        help=(
            "Auxiliary cross-entropy for decoding the current scalar from each "
            "retrieval entity slot after every completed write; must be positive "
            "with --workspace-retrieval-exact-readout."
        ),
    )
    parser.add_argument(
        "--workspace-key-value-loss-weight",
        type=float,
        default=0.0,
        metavar="WEIGHT",
        help=(
            "Train a generic vocabulary decoder from semantic entity-addressed workspace "
            "reads. Supervises explicit event values and keyed answer queries, and routes "
            "those answer positions through retrieved slot values. Requires workspace, "
            "entity-keyed writes, and semantic entity addressing."
        ),
    )
    parser.add_argument(
        "--language-induction-binding-loss-weight",
        type=float,
        default=0.5,
        metavar="WEIGHT",
        help=(
            "Auxiliary token-level prediction loss for the PWS-oriented language induction "
            "track; it uses visible sequence context and does not require semantic workspace keys."
        ),
    )
    parser.add_argument(
        "--workspace-operation-executor",
        action="store_true",
        help=(
            "Execute supported mixed-skill and variable-binding lookup/copy/add/sort "
            "operations from semantic workspace slots, then commit intermediate results. "
            "Requires --workspace-key-value-loss-weight > 0 and semantic entity addressing."
        ),
    )
    parser.add_argument(
        "--workspace-operation-diagnostics",
        action="store_true",
        help=(
            "At evaluations, report per-operation operand read accuracy, destination commit "
            "rate, committed-value accuracy, and final mixed-skill/variable-binding answer "
            "accuracy. Requires --workspace-operation-executor."
        ),
    )
    parser.add_argument(
        "--workspace-exact-value-comparison",
        action="store_true",
        help=(
            "Compare the two retrieved location values by their hard categorical "
            "predictions for workspace equality/change-detection outputs; use a "
            "straight-through soft comparison gradient during training. Requires "
            "workspace key-value readout and semantic entity addressing."
        ),
    )
    parser.add_argument(
        "--workspace-exact-selection",
        action="store_true",
        help=(
            "Use the highest-scoring stored rule and selected scalar category for "
            "workspace selector outputs, with a soft straight-through training "
            "gradient. Intended for rule_switching; requires key-value readout and "
            "semantic entity addressing."
        ),
    )
    parser.add_argument(
        "--workspace-sparse-recurrence",
        "--workspace-parallel-readonly-spans",
        action="store_true",
        dest="workspace_sparse_recurrence",
        help=(
            "Vectorize workspace reads across consecutive tokens with no semantic "
            "write or state-side operation. State-changing events remain causal and "
            "use the normal recurrent transition. Requires entity-keyed semantic "
            "addressing; training telemetry and unsupported modes fall back to the "
            "standard per-token recurrence. Compatible with the allocator when "
            "--workspace-allocator-label-addresses-only disables predicted routing."
        ),
    )
    parser.add_argument(
        "--workspace-parallel-scan",
        action="store_true",
        dest="workspace_parallel_scan",
        help=(
            "Use an associative proposal-only scan for semantic entity-keyed slot writes. "
            "Requires key-value readout and top-k=1. Unsupported stateful features, "
            "allocator routing, workspace-to-KV writes, and diagnostics fall back to "
            "the sequential recurrence. This changes the write-gate function; it is "
            "opt-in and can be toggled when resuming the same checkpoint."
        ),
    )
    parser.add_argument(
        "--workspace-attentional-item-memory",
        action="store_true",
        help=(
            "Store every RSVP frame in a stream-order workspace slot, including "
            "distractors, and supervise its scalar value. The target positions are "
            "not exposed; the model must use cue-conditioned readback to answer. "
            "Requires workspace key-value readout and semantic entity addressing."
        ),
    )
    parser.add_argument(
        "--workspace-attentional-cue-readout",
        "--workspace-attentional-blink-readout",
        action="store_true",
        dest="workspace_attentional_cue_readout",
        help=(
            "Use the visible color/shape cue to retrieve the first two matching RSVP "
            "item values from workspace slots and decode T1/T2. Implies "
            "--workspace-attentional-item-memory; requires semantic entity addressing, "
            "positive key-value loss, and at least 26 slots."
        ),
    )
    parser.add_argument(
        "--workspace-rule-feedback-update",
        action="store_true",
        help=(
            "Supervise rule-slot updates from visible choice/feedback using a "
            "recency-decayed Bayesian evidence tracker; does not use hidden per-trial "
            "rule labels. Requires key-value readout and semantic entity addressing."
        ),
    )
    parser.add_argument(
        "--workspace-no-report-confidence-readout",
        action="store_true",
        help=(
            "Read the no-report evidence items from semantic workspace slots and "
            "apply an exact majority plus evidence-margin confidence readout. "
            "Requires key-value supervision and semantic entity addressing."
        ),
    )
    parser.add_argument(
        "--workspace-masked-prime-trace",
        action="store_true",
        help=(
            "Store the masked-prime EV_NOISE item in its dedicated semantic workspace "
            "slot and supervise its readback. This is an explicit ablation of the "
            "default non-broadcast masked condition."
        ),
    )
    parser.add_argument(
        "--workspace-functional-signature-diagnostics",
        action="store_true",
        help=(
            "At every tenth periodic and final evaluation, measure per-track workspace readback "
            "dependence and paired ablations of enabled task-specific workspace "
            "features. Writes feature_off/* rows to the workspace dependency CSV; "
            "requires --workspace on workspace-capability."
        ),
    )
    parser.add_argument(
        "--workspace-gnw-balanced-eval-per-cell",
        type=int,
        default=0,
        metavar="N",
        help=(
            "At final evaluation, run a deterministic balanced GNW probe with N episodes "
            "per cell: ignition strength×presence, blink lag×mask, masked-prime "
            "visibility×congruency, and confidence report×action-correctness. Requires "
            "workspace-capability track all or gnw_all; 0 disables the extra evaluation."
        ),
    )
    parser.add_argument(
        "--workspace-key-match-threshold",
        type=float,
        default=0.5,
        help=(
            "Cosine similarity below which an entity-keyed write allocates a free slot "
            "instead of overwriting the nearest occupied slot (default: 0.5)."
        ),
    )
    parser.add_argument(
        "--workspace-compile-recurrence",
        action="store_true",
        help=(
            "compile the causal workspace slot-update step with torch.compile/Inductor "
            "for CUDA; preserves sequential updates and supports continuous routed writes, "
            "learned entity-keyed addressing, reconsideration, and workspace write salience; "
            "does not support random-write or bistable modes"
        ),
    )
    parser.add_argument(
        "--workspace-token-id-input",
        action="store_true",
        help=(
            "Use compact token-ID batches for workspace-capability data and apply the "
            "existing split-graph input Linear as an equivalent embedding lookup. "
            "Keeps output targets and auxiliary prediction math unchanged; opt-in "
            "for one-hot versus compact-input A/B runs."
        ),
    )
    parser.add_argument(
        "--workspace-no-selection",
        action="store_true",
        help="Control: use random, unweighted specialist writes instead of MoE-selected writes.",
    )
    parser.add_argument(
        "--workspace-reset-each-step",
        action="store_true",
        help="Persistence ablation: reset workspace before each timestep's write/read cycle.",
    )
    parser.add_argument(
        "--workspace-train-mode",
        choices=["coadapted", "frozen"],
        default=WORKSPACE_TRAIN_MODE,
        help="coadapted trains the full model; frozen trains workspace parameters and freezes substrate/task-head parameters.",
    )
    parser.add_argument(
        "--workspace-train-scope",
        choices=("workspace", "gate"),
        default="workspace",
        help="With frozen mode, train all workspace parameters or only the active write gate. Gate-only supports matched continuous/bistable Phase 4 controls.",
    )
    parser.add_argument(
        "--workspace-gate-variant",
        choices=("continuous", "bistable"),
        default="continuous",
        help="Use the existing continuous update gate or the experimental recurrent stochastic bistable write gate.",
    )
    parser.add_argument(
        "--workspace-bistable-selection-scale",
        type=float,
        default=1.0,
        help="Scale the content-selection drive in the bistable gate; vary this for the preregistered selection-strength ablation.",
    )
    parser.add_argument(
        "--workspace-bistable-noise-scale",
        type=float,
        default=0.75,
        help="Independent background-noise scale for bistable ignition; set to 0 for the noise ablation.",
    )
    parser.add_argument(
        "--workspace-bistable-gradient-mode",
        choices=("truncated", "unrolled"),
        default="truncated",
        help=(
            "Backward mode for bistable settling. truncated preserves the full "
            "forward iteration but detaches intermediate settling states; "
            "unrolled backpropagates through every iteration."
        ),
    )
    parser.add_argument(
        "--workspace-bptt-horizon",
        type=int,
        default=0,
        metavar="STEPS",
        help=(
            "Truncate gradients carried by persistent workspace slots every STEPS "
            "sequence positions while preserving the forward trajectory; 0 keeps "
            "full-sequence BPTT."
        ),
    )
    parser.add_argument(
        "--workspace-reconsideration",
        action="store_true",
        help=(
            "Phase 5: reopen writes to previously occupied workspace slots when "
            "the current routed proposal has sufficiently high normalized "
            "content innovation. Uses no labels or future tokens."
        ),
    )
    parser.add_argument(
        "--workspace-reconsideration-surprise-threshold",
        type=float,
        default=0.5,
        metavar="THRESHOLD",
        help=(
            "Phase 5 normalized innovation threshold in [0, 1] for reconsidering "
            "an occupied slot (default: 0.5)."
        ),
    )
    parser.add_argument(
        "--workspace-reconsideration-trigger",
        choices=(
            "innovation",
            "random_rate_matched",
            "prediction_error",
            "prediction_error_random_rate_matched",
        ),
        default="innovation",
        help=(
            "Reconsider using normalized innovation or SGR prediction error; "
            "the random_rate_matched modes provide firing-rate-matched null controls."
        ),
    )
    parser.add_argument(
        "--workspace-bistable-deterministic",
        action="store_true",
        help="Disable independent gate noise for a deterministic diagnostic; normal bistable evaluation remains stochastic and seed-reproducible.",
    )
    parser.add_argument(
        "--bistable-debug",
        action="store_true",
        help=(
            "Print per-update bistable input conditioning, all settling iterations, "
            "raw gate gradients, clipping scale, parameter updates, and Adam moments. "
            "Diagnostic only; expect slower training and high console volume."
        ),
    )
    parser.add_argument(
        "--bistable-anomaly-detection",
        action="store_true",
        help=(
            "Enable PyTorch autograd anomaly detection for a bistable workspace run. "
            "Reports the forward callsite of the first backward operation returning "
            "NaN; diagnostic only and substantially slower."
        ),
    )
    parser.add_argument(
        "--bistable-anomaly-step",
        type=int,
        default=None,
        metavar="STEP",
        help=(
            "Restrict --bistable-anomaly-detection to one absolute training step. "
            "Use the failing step from the log to avoid the cost on earlier steps."
        ),
    )
    parser.add_argument(
        "--workspace-stability-max-activation",
        type=float,
        default=100_000.0,
        help="Phase 4 absolute activation maximum; abort before backward/update if any instrumented segment exceeds this value.",
    )
    parser.add_argument(
        "--moe-num-experts",
        type=int,
        default=MOE_NUM_EXPERTS,
        help="Number of experts per MoE block (>=4 enforced by SwitchMoE; "
        "roadmap recommends 8+, per Dead-End #45).",
    )
    parser.add_argument(
        "--moe-expert-dim",
        type=int,
        default=MOE_EXPERT_DIM,
        help="Hidden dim of each expert FFN. Defaults to 3x the controller's "
        "hidden_size (MoE-Mamba's own '3:3' active-parameter ratio) if omitted.",
    )
    parser.add_argument(
        "--moe-capacity-factor",
        type=float,
        default=MOE_CAPACITY_FACTOR,
        help="Switch-style expert capacity buffer above an even token split.",
    )
    parser.add_argument(
        "--moe-load-balance-alpha",
        type=float,
        default=MOE_LOAD_BALANCE_ALPHA,
        help="Weight on the Switch-style auxiliary load-balancing loss.",
    )
    parser.add_argument("--moe-top-k", type=int, default=MOE_TOP_K, help="Number of top-k")
    parser.add_argument(
        "--split-graph",
        action="store_true",
        help="Alternate Phase 3, Step 2, Option 5: enable the "
        "split-compute-graph controller (parallel Mamba backbone + "
        "sequential memory addressing). DISABLED unless this flag is "
        "passed -- roadmap flags this as untested/isolated-ablation-"
        "required. Overrides --controller entirely when set.",
    )
    parser.add_argument(
        "--split-graph-backbone-only",
        action="store_true",
        help=(
            "Build the split-graph backbone without DNC memory or its sequential "
            "read combiner. Keeps backbone MoE, workspace, task heads, and general "
            "training/evaluation features. DNC-specific memory/addressing options "
            "are unavailable. Requires --split-graph."
        ),
    )
    parser.add_argument(
        "--split-graph-variant",
        type=str,
        default=SPLIT_GRAPH_MAMBA_VARIANT,
        choices=["mamba1", "mamba2", "mamba3", "cfc", "mamba1+cfc", "mamba2+cfc", "mamba3+cfc"],
        help="Backbone variant for --split-graph. 'mamba2' requires "
        "mamba_ssm.modules.mamba2.Mamba2 to be importable. - same with 'mamba3'",
    )
    parser.add_argument(
        "--split-graph-num-blocks",
        type=int,
        default=SPLIT_GRAPH_NUM_BLOCKS,
        help="Number of stacked backbone blocks for --split-graph.",
    )
    parser.add_argument(
        "--split-graph-activation-checkpointing",
        action="store_true",
        help=(
            "Recompute Mamba backbone block activations during backward instead of "
            "retaining their full-sequence intermediates. Preserves full BPTT and "
            "task difficulty while trading extra compute for lower GPU memory."
        ),
    )
    parser.add_argument(
        "--split-graph-activation-checkpointing-min-seq-len",
        type=int,
        default=256,
        metavar="N",
        help="With activation checkpointing enabled, recompute blocks only for batches with sequence length >= N; set 0 to checkpoint every batch.",
    )
    parser.add_argument(
        "--split-graph-headdim",
        type=int,
        default=SPLIT_GRAPH_MAMBA_HEADDIM,
        help="Mamba2 headdim (mamba2 variant only).",
    )
    parser.add_argument(
        "--split-graph-no-combine",
        action="store_true",
        help="Built-in ablation for the roadmap's required 'read now, "
        "decide next hop' verification: disables the read-vector "
        "combiner entirely, so addressing never sees any read vector. "
        "Only meaningful with --split-graph-combiner-mode=linear.",
    )
    parser.add_argument(
        "--split-graph-combiner-mode",
        type=str,
        default=SPLIT_GRAPH_COMBINER_MODE,
        choices=["linear", "controller"],
        help="'linear' (default) is the original, already-efficient "
        "stateless combiner. 'controller' drives the sequential "
        "addressing step with a real interleaved Mamba controller "
        "cell instead (see --split-graph-combiner-variant).",
    )
    parser.add_argument(
        "--split-graph-combiner-variant",
        type=str,
        default=SPLIT_GRAPH_COMBINER_VARIANT,
        choices=[
            "mamba1",
            "mamba2",
            "mamba3",
            "cfc",
            "mamba+cfc",
            "mamba2+cfc",
            "mamba3+cfc",
            "cfc+mamba",
            "cfc+cfc",
            "mamba+mamba",
            "mamba2+mamba2",
            "mamba3+mamba3",
        ],
        help="v11: which controller drives the sequential combiner when "
        "--split-graph-combiner-mode=controller. 'mamba1' is the "
        "recommended/efficient choice; 'mamba2' is wired but not "
        "expected to be used (known inefficient, same reason plain "
        "--controller mamba2 runs aren't pursued). Same-kind stacks "
        "(e.g. 'cfc+cfc') isolate depth from cross-kind mixing -- "
        "hybrid_controller.py's STAGE_KINDS already supports "
        "duplicated kinds, this just widens the CLI's accepted list.",
    )
    parser.add_argument(
        "--split-graph-combiner-num-blocks",
        type=int,
        default=SPLIT_GRAPH_COMBINER_NUM_BLOCKS,
        help="Number of stacked blocks in the controller combiner "
        "(--split-graph-combiner-mode=controller only). Kept small "
        "by default -- this step is meant to stay cheap.",
    )
    parser.add_argument(
        "--memory-type",
        choices=("none", "dnc", "kv", "delta"),
        default="dnc",
        help=(
            "Memory module for split-graph controllers. KV and delta operate in parallel over "
            "controller features; DNC preserves the recurrent read/write path."
        ),
    )
    parser.add_argument("--memory-heads", type=int, default=4)
    parser.add_argument("--memory-dk", type=int, default=64)
    parser.add_argument("--memory-dv", type=int, default=64)
    parser.add_argument("--memory-read-lag", type=int, choices=(0, 1), default=1)
    parser.add_argument(
        "--memory-inter-layer-read",
        action="store_true",
        help=(
            "read KV/delta memory after Mamba-1 block 0 and before block 1; "
            "requires split-graph Mamba-1 with at least two blocks"
        ),
    )
    parser.add_argument(
        "--memory-inter-layer-read-every-block",
        action="store_true",
        help=(
            "read KV/delta memory after every non-final Mamba-1 block; "
            "with four blocks, reads occur after blocks 0, 1, and 2. "
            "Supports workspace/MoE and requires split-graph Mamba-1 with at least two blocks"
        ),
    )
    parser.add_argument(
        "--memory-inter-layer-read-scale",
        type=float,
        default=0.1,
        help=(
            "residual gain for each inter-layer KV/delta read injection; "
            "defaults to 0.1 to limit feedback amplification"
        ),
    )
    parser.add_argument("--memory-topk", type=int, default=None)
    parser.add_argument("--memory-position", choices=("none", "rope"), default="none")
    parser.add_argument("--delta-gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--delta-chunk", type=int, default=64)
    parser.add_argument("--delta-use-fla", action="store_true")
    parser.add_argument(
        "--dnc-read-variant",
        choices=["cosine", "relational-mlp", "relational-residual"],
        default=DNC_READ_VARIANT,
        help="Read content score for --split-graph. relational-mlp replaces "
        "cosine similarity; relational-residual adds a learned pairwise score "
        "to cosine and starts exactly at the DNC baseline. DNC write addressing "
        "and temporal links remain intact.",
    )
    parser.add_argument(
        "--dnc-read-residual-scale",
        type=float,
        default=DNC_READ_RESIDUAL_SCALE,
        help="Gain applied before tanh to the normalized, centered relational correction; "
        "ignored by other read variants. The correction is still bounded by the max-ratio.",
    )
    parser.add_argument(
        "--dnc-read-residual-max-ratio",
        type=float,
        default=DNC_READ_RESIDUAL_MAX_RATIO,
        help="Maximum absolute relational correction as a fraction of per-query cosine RMS; "
        "ignored by other read variants.",
    )
    parser.add_argument(
        "--dnc-write-variant",
        choices=["learned", "kanerva-closed-form"],
        default=DNC_WRITE_VARIANT,
        help="Write update for --split-graph. kanerva-closed-form performs an "
        "online Gaussian posterior update at each timestep.",
    )
    parser.add_argument(
        "--dnc-write-observation-variance",
        type=float,
        default=DNC_WRITE_OBSERVATION_VARIANCE,
        help="Fixed positive observation variance for the Kanerva-style write.",
    )
    parser.add_argument(
        "--dnc-link-sharpness",
        type=float,
        nargs="?",
        const=2.0,
        default=1.0,
        metavar="EXPONENT",
        help="Sharpen the shape of forward/backward temporal-link reads using a "
        "fixed exponent inspired by arXiv:1904.10278 while preserving each "
        "vector's original mass (default exponent 2 when specified; 1 leaves "
        "the DNC unchanged). Adds no parameters, so it can resume from a "
        "baseline checkpoint.",
    )
    parser.add_argument(
        "--dnc-allocation-topk",
        type=int,
        default=None,
        metavar="K",
        help="Approximate DNC allocation using only the K least-used cells. "
        "This can reduce allocation selection work, but omits allocation mass "
        "outside the selected cells and may change learning behavior.",
    )
    parser.add_argument(
        "--dnc-backward-trace",
        action="store_true",
        help="Trace the first non-finite gradient through DNC internals and report "
        "windowed memory/read/link magnitudes. Diagnostic only; adds synchronization.",
    )
    parser.add_argument(
        "--dnc-backward-trace-step",
        type=int,
        default=None,
        metavar="STEP",
        help=(
            "Restrict --dnc-backward-trace hooks to one absolute training step "
            "to reduce diagnostic overhead."
        ),
    )
    parser.add_argument(
        "--split-graph-numeric-trace-step",
        type=int,
        default=None,
        metavar="STEP",
        help=(
            "Trace finite counts, dtypes, shapes, and peak finite magnitudes at split-graph "
            "backbone/CfC/DNC boundaries for one absolute training step; stop at the first "
            "observed non-finite tensor. Writes run_<id>_splitgraph_forward_trace.csv. "
            "This diagnostic synchronizes CUDA and should be targeted at a replayable step."
        ),
    )
    parser.add_argument(
        "--split-graph-numeric-trace-on-error",
        action="store_true",
        help=(
            "Keep split-graph numeric tracing dormant during training. When an "
            "existing finite check detects a non-finite forward result, replay "
            "that same batch once and trace split-graph boundaries to the first "
            "non-finite tensor. Writes run_<id>_splitgraph_forward_trace.csv."
        ),
    )
    dnc_impl_group = parser.add_mutually_exclusive_group()
    dnc_impl_group.add_argument(
        "--base-dnc",
        dest="dnc_implementation",
        action="store_const",
        const="base",
        help="Use the upstream DNC allocation implementation (default).",
    )
    dnc_impl_group.add_argument(
        "--optimized-dnc",
        action=_OptimizedDNCAction,
        nargs=0,
        help="Enable exact fast allocation and compiled memory forward. For "
        "--split-graph, also enable top-64 allocation and exponent-2 temporal "
        "link sharpening as separate functional experiments.",
    )
    parser.set_defaults(dnc_implementation="base", _dnc_optimized_bundle=False)
    dnc_impl_group.add_argument(
        "--dnc-fast-allocation",
        dest="dnc_implementation",
        action="store_const",
        const="optimized",
        help="Use the exact allocation path with one usage-permutation sort removed (without compilation).",
    )
    parser.add_argument(
        "--dnc-compile-memory",
        action="store_true",
        help="Compile the DNC memory forward with torch.compile; keeps DNC equations unchanged.",
    )
    parser.add_argument(
        "--dataset-type",
        type=str,
        default=DATASET_TYPE,
        choices=[
            "graph",
            "text",
            "audio",
            "video",
            "multimodal",
            "surprise-recall",
            "workspace-capability",
        ],
        help="Dataset plugged into the core loop (data/dataset_registry.py).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Training episodes per microbatch (default: {BATCH_SIZE}); "
        "larger values may improve device utilization at higher memory use and "
        "change the effective gradient batch.",
    )
    parser.add_argument(
        "--workspace-length-bucket-microbatches",
        type=int,
        choices=(1, 2, 3, 4),
        default=1,
        metavar="N",
        help=(
            "For lang_* Stage 5 training, sample N times --batch-size episodes, "
            "sort within segment-chain-length buckets, and accumulate length-sorted "
            "microbatches into one optimizer step. 1 keeps the current batch behavior."
        ),
    )
    parser.add_argument(
        "--workspace-task-track",
        type=str,
        choices=[
            "all",
            "new_all",
            "gnw_all",
            "mixed_binding",
            "permutation",
            "entity_state",
            "relational_join",
            "nth_farthest",
            "retrieval_aggregation",
            "capacity_bottleneck",
            "belief_tracking",
            "mixed_skill",
            "rule_switching",
            "attentional_blink",
            "variable_binding",
            "ignition",
            "psychological_refractory",
            "masked_priming",
            "sustained_maintenance",
            "no_report_confidence",
            "bistable_perception",
            "trace_conditioning",
            "conditional_ops",
            "developmental",
            "developmental_production",
            "developmental_production_unkeyed",
            "developmental_production_aux",
            "developmental_lexical",
            "developmental_semantic",
            "developmental_production_semantic",
            "developmental_production_semantic_unkeyed",
            "lang_template",
            "lang_nlg",
            "lang_story_qa",
            "lang_dialogue",
            "lang_syntax_probes",
            "lang_open",
            "lang_parse",
            "lang_define",
            "lang_induce",
            "lang_induce_pws",
            "lang_logic",
            "lang_logic_pws",
            "lang_discourse",
            "lang_act",
            "lang_nlu_external",
            "lang_all",
            "lang-stage5",
        ],
        default="all",
        help=(
            "Track for --dataset-type workspace-capability. 'all' balances all eighteen "
            "tracks; 'new_all' balances the six added capability tracks; 'gnw_all' "
            "balances the eight GNW functional probes; 'mixed_binding' balances only "
            "mixed_skill and variable_binding for a focused interference check. Multi-track batches "
            "include each selected track when batch size is large enough. 'lang-stage5' selects "
            "only the Stage 5 language tracks that are available in the local corpus."
        ),
    )
    parser.add_argument(
        "--workspace-track-homogeneous-batches",
        action="store_true",
        help=(
            "For multi-track workspace-capability training, fill each optimizer "
            "batch from one track and cycle tracks by step. This can reduce sequence "
            "padding; it changes per-step task mixing and is an experimental opt-in."
        ),
    )
    parser.add_argument(
        "--sgr-pred-loss-weight",
        type=float,
        default=0.0,
        help="Enable the causal next-input predictor with this auxiliary-loss weight. "
        "Uses a categorical objective for surprise-recall and scale-normalized "
        "input prediction for other datasets; requires --split-graph.",
    )
    parser.add_argument(
        "--sgr-pred-eval-episodes",
        type=int,
        default=128,
        help="Fixed probe episodes per lesson for periodic active-lesson and final all-lesson "
        "Surprise Recall signal evaluation (default: 128).",
    )
    parser.add_argument(
        "--sgr-phase2-arm",
        choices=["content", "aux-only", "error", "blend", "shuffled", "oracle"],
        default=None,
        help="Run one isolated Phase 2 SGR arm with a true two-block Mamba-1 backbone and no DNC. "
        "Decoder arms (aux-only/error/blend/shuffled) require --sgr-pred-loss-weight > 0.",
    )
    parser.add_argument(
        "--sgr-phase2-signal",
        choices=["surprisal", "excess-surprise"],
        default="excess-surprise",
        help="Prediction-error signal used by Phase 2 error/blend/shuffled arms.",
    )
    parser.add_argument(
        "--sgr-dnc-write-salience",
        action="store_true",
        help="Add detached causal input-prediction error to DNC write-strength logits.",
    )
    parser.add_argument(
        "--sgr-workspace-write-salience",
        action="store_true",
        help="Add detached causal input-prediction error to workspace write-gate logits; requires --workspace.",
    )
    parser.add_argument(
        "--sgr-gate-eval-override",
        choices=["none", "zero", "shuffle"],
        default="none",
        help="Inference-only pathway-dependency ablation for Phase 2 gated arms.",
    )
    parser.add_argument(
        "--dataset-link",
        type=str,
        default=DATASET_LINK,
        help="Real training-data source for --dataset-type: a graph edge file "
        "(graph), a text file (text), an audio file (audio, needs torchaudio), "
        "or a video file (video, needs opencv-python). Omit (or 'graph-traversal' "
        "for graph) to keep the built-in synthetic data for that type.",
    )
    parser.add_argument(
        "--test-dataset-link",
        type=str,
        default=None,
        help="Path to a real held-out TEST source (a second text/audio/video file, "
        "or a graph edge file), used instead of the default synthetic/seeded "
        "held-out split -- the modality's analogue of the graph dataset's "
        "London Underground test graph. Omit to keep default behavior: for "
        "graph, the built-in London Underground; for text/audio/video, a "
        "disjoint-key held-out slice of --dataset-link (or the fully synthetic "
        "seeded table if --dataset-link is also omitted).",
    )
    parser.add_argument(
        "--ogs-weights",
        type=float,
        nargs=3,
        default=list(OGS_WEIGHTS),
        metavar=("OFFSET", "MEMORY", "PERFECT"),
        help="nonnegative OGS component weights in the order shown.",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        metavar="DIRECTORY",
        help="save the prepared dataset under DIRECTORY/<type>/<name> [prepared].",
    )
    parser.add_argument(
        "--load-prepared",
        type=str,
        default=None,
        metavar="DIRECTORY",
        help="load an already prepared dataset directory; --dataset-link is not needed.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="prepare and optionally save the dataset, then exit without training.",
    )
    parser.add_argument(
        "--workspace-teacher-forced-answers",
        action="store_true",
        help="Feed the gold previous answer token at answer positions t>0 (production tracks only).",
    )
    parser.add_argument(
        "--workspace-generation-eval",
        action="store_true",
        help="Report free-running generation vs teacher-forced metrics (production tracks).",
    )
    parser.add_argument(
        "--workspace-progression-eval-only",
        action="store_true",
        help="For workspace-capability lang_* runs, keep progression ID evaluations and the workspace dependency check; skip periodic/final OOD, generation, and language probe evaluations.",
    )
    parser.add_argument(
        "--workspace-eval-samples-per-group",
        type=int,
        default=2,
        metavar="N",
        help="Console samples (guess vs gold, failures first) per progression group at each developmental/production evaluation; 0 disables.",
    )
    parser.add_argument(
        "--workspace-scheduled-sampling",
        type=float,
        default=0.0,
        metavar="P",
        help="Max prob of replacing a gold previous token with the model argmax (needs teacher forcing + token-id input).",
    )
    parser.add_argument("--workspace-scheduled-sampling-steps", type=int, default=20_000)
    parser.add_argument(
        "--workspace-lexicon-mode",
        choices=("stable", "episodic"),
        default="stable",
        help="Stage 3: real stable word ids, or arbitrary per-episode ids (Stage 2 calibration arm).",
    )
    parser.add_argument(
        "--workspace-lexical-family",
        choices=("words", "senses", "all"),
        default="words",
        help="developmental_lexical groups: 3a words, 3b senses, or both.",
    )
    parser.add_argument(
        "--workspace-lexical-unkeyed",
        action="store_true",
        help="Stage 3a/3b/3c: drop workspace_output_keys (3d has *_unkeyed tracks).",
    )
    parser.add_argument(
        "--workspace-slot-readout",
        action="store_true",
        help="Stage 3d unkeyed: learned concept-pointer readout over workspace slots at answer positions.",
    )
    parser.add_argument(
        "--workspace-lang-annotator-free",
        action="store_true",
        help="Stage 4 control arm: no annotator (no keys, no fact markers, no slot supervision).",
    )
    parser.add_argument(
        "--workspace-lang-shuffled-context",
        action="store_true",
        help="Stage 4 control arm: context facts come from an unrelated world; gold answers unchanged.",
    )
    parser.add_argument(
        "--workspace-lang-external",
        action="store_true",
        help="Stage 4: mix in external corpora (nlg/story/accept jsonl built by tools/build_stage4_corpus.py).",
    )
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Load model weights only (fresh optimizer/curriculum), e.g. a Stage 1 checkpoint.",
    )
    parser.add_argument(
        "--workspace-semantic-entity-count",
        type=int,
        choices=(64, 128),
        default=64,
        help="Semantic key space (Stage 5: 128; needs --workspace-num-slots 128).",
    )
    parser.add_argument(
        "--workspace-allocator",
        action="store_true",
        help="Learned key allocator (Stage 5); labels distilled from generator, predicted keys annealed in.",
    )
    parser.add_argument("--workspace-allocator-anneal-steps", type=int, default=20000)
    parser.add_argument(
        "--workspace-allocator-label-addresses-only",
        action="store_true",
        help="Keep generator-provided workspace keys; train the allocator but never route writes through predicted keys.",
    )
    parser.add_argument(
        "--workspace-lang-identity",
        choices=("annotator", "truth"),
        default="truth",
        help="Stage 5 key labels: annotator (no pronoun/coreference labels) or generator ground truth.",
    )
    args = parser.parse_args()
    _prod = args.dataset_type == "workspace-capability" and args.workspace_task_track.replace(
        "-", "_"
    ).startswith(("developmental_production", "lang_"))
    if (
        args.workspace_teacher_forced_answers
        or args.workspace_generation_eval
        or args.workspace_scheduled_sampling > 0
    ) and not _prod:
        parser.error(
            "teacher forcing/generation/scheduled sampling require a "
            "developmental_production* or lang_* track"
        )
    if args.workspace_progression_eval_only and not (
        args.dataset_type == "workspace-capability"
        and args.workspace_task_track.replace("-", "_").startswith("lang_")
    ):
        parser.error(
            "--workspace-progression-eval-only requires --dataset-type workspace-capability and a lang_* task track"
        )
    if not 0.0 <= args.workspace_scheduled_sampling <= 1.0:
        parser.error("--workspace-scheduled-sampling must be in [0, 1]")
    if args.neuromod_range < 1.0:
        parser.error("--neuromod-range must be at least 1.0")
    if args.neuromod_every < 1:
        parser.error("--neuromod-every must be positive")
    if args.neuromod_slew < 0.0:
        parser.error("--neuromod-slew must be non-negative")
    if not 0.0 <= args.neuromod_clip_rate_threshold <= 1.0:
        parser.error("--neuromod-clip-rate-threshold must be in [0, 1]")
    if args.mod_responsiveness_max_log_gain <= 0.0:
        parser.error("--mod-responsiveness-max-log-gain must be positive")
    if args.mod_responsiveness_lambda < 0.0:
        parser.error("--mod-responsiveness-lambda must be nonnegative")
    if args.neuromod_consolidation_lambda < 0.0:
        parser.error("--neuromod-consolidation-lambda must be non-negative")
    if args.neuromod_gate_kappa <= 0.0:
        parser.error("--neuromod-gate-kappa must be positive")
    if not 0.0 <= args.neuromod_prediction_beta <= 0.5:
        parser.error("--neuromod-prediction-beta must be in [0, 0.5]")
    if args.neuromod_prediction_error_gating and args.sgr_pred_loss_weight <= 0.0:
        parser.error("--neuromod-prediction-error-gating requires --sgr-pred-loss-weight > 0")
    if args.neuromod_prediction_error_gating and (
        args.sgr_dnc_write_salience or args.sgr_workspace_write_salience
    ):
        parser.error("prediction-error gating must run separately from in-graph SGR write salience")
    if args.neuromod_prediction_error_gating and (
        args.neuromod_loss_outlier_gating
        or args.neuromod == "gate"
        or "gate" in args.neuromod_combine
    ):
        parser.error("prediction-error gating is a separate arm from gradient/loss gating")
    _configured_nm_arms = set(args.neuromod_combine)
    if args.neuromod != "off":
        _configured_nm_arms.add(args.neuromod)
    if "random" in _configured_nm_arms and len(_configured_nm_arms) > 1:
        parser.error("random multipliers cannot be combined with signal-driven arms")
    if "responsiveness" in _configured_nm_arms and not args.modulation:
        parser.error("responsiveness requires --modulation")
    if args.neuromod_retention_control and (
        not args.eval_earlier_lessons or "plasticity" not in _configured_nm_arms
    ):
        parser.error("--neuromod-retention-control requires plasticity and --eval-earlier-lessons")
    if args.workspace_scheduled_sampling > 0 and not (
        args.workspace_teacher_forced_answers and args.workspace_token_id_input
    ):
        parser.error(
            "scheduled sampling requires --workspace-teacher-forced-answers and --workspace-token-id-input"
        )
    if args.init_from and args.resume:
        parser.error("--init-from and --resume are mutually exclusive")
    _lang_text.configure(
        annotator=not args.workspace_lang_annotator_free,
        shuffled_context=args.workspace_lang_shuffled_context,
        external=args.workspace_lang_external,
        identity=args.workspace_lang_identity,
        stage5=args.workspace_semantic_entity_count == 128,
    )
    if (
        args.dataset_type == "workspace-capability"
        and args.workspace_task_track.replace("-", "_") in _lang_text.LANG_TRACK_NAMES
    ):
        if not args.workspace_token_id_input:
            parser.error("lang_* tracks require --workspace-token-id-input")

    if args.prepare_only and args.load_prepared:
        parser.error("--prepare-only cannot be combined with --load-prepared")
    if args.dataset_type == "workspace-capability":
        if not args.split_graph or args.split_graph_variant != "mamba1":
            parser.error("workspace-capability requires --split-graph --split-graph-variant mamba1")
        if args.memory_type not in {"none", "kv"}:
            parser.error(
                "workspace-capability primary comparisons support --memory-type none or kv"
            )
        if (
            any(
                value is not None
                for value in (
                    args.dataset_link,
                    args.test_dataset_link,
                    args.load_prepared,
                    args.save,
                )
            )
            or args.prepare_only
        ):
            parser.error(
                "workspace-capability is generated on demand; dataset links/prepared data are unsupported"
            )
    elif args.workspace_task_track not in ("all", "new_all", "gnw_all", "mixed_binding"):
        parser.error("--workspace-task-track requires --dataset-type workspace-capability")
    if args.workspace_token_id_input and args.dataset_type != "workspace-capability":
        parser.error("--workspace-token-id-input requires --dataset-type workspace-capability")
    if args.split_graph_activation_checkpointing and not (
        args.split_graph
        and any(
            kind.strip().lower().startswith("mamba") for kind in args.split_graph_variant.split("+")
        )
    ):
        parser.error(
            "--split-graph-activation-checkpointing requires --split-graph with a Mamba backbone"
        )
    if args.activation_offload_to_cpu and args.split_graph_activation_checkpointing:
        parser.error(
            "choose either --activation-offload-to-cpu or --split-graph-activation-checkpointing"
        )
    if args.dnc_write_observation_variance <= 0:
        parser.error("--dnc-write-observation-variance must be positive")
    if args._dnc_optimized_bundle and args.split_graph:
        if args.dnc_link_sharpness == 1.0:
            args.dnc_link_sharpness = 2.0
        if args.dnc_allocation_topk is None:
            args.dnc_allocation_topk = 64
    if args.dnc_link_sharpness <= 0:
        parser.error("--dnc-link-sharpness must be positive")
    if args.dnc_allocation_topk is not None and args.dnc_allocation_topk <= 0:
        parser.error("--dnc-allocation-topk must be positive")
    if args.dnc_allocation_topk is not None and not args.split_graph:
        parser.error("--dnc-allocation-topk requires --split-graph")
    if args.memory_type != "dnc" and not args.split_graph:
        parser.error("non-DNC memory types require --split-graph")
    if args.memory_inter_layer_read and args.memory_inter_layer_read_every_block:
        parser.error(
            "choose either --memory-inter-layer-read or --memory-inter-layer-read-every-block"
        )
    if (
        not math.isfinite(args.memory_inter_layer_read_scale)
        or args.memory_inter_layer_read_scale < 0
    ):
        parser.error("--memory-inter-layer-read-scale must be finite and >= 0")
    if (args.memory_inter_layer_read or args.memory_inter_layer_read_every_block) and (
        args.memory_type not in {"kv", "delta"}
        or not args.split_graph
        or args.split_graph_variant != "mamba1"
        or args.split_graph_num_blocks < 2
    ):
        parser.error(
            "inter-layer memory reads require KV/delta and split-graph Mamba-1 with at least two blocks"
        )
    if args.split_graph_backbone_only and args.memory_type != "dnc":
        parser.error("--split-graph-backbone-only cannot be combined with --memory-type")
    if args.memory_type != "dnc" and args.dynamic_n_mode:
        parser.error("--dynamic-n-mode is only supported with DNC memory")
    if min(args.memory_heads, args.memory_dk, args.memory_dv, args.delta_chunk) <= 0:
        parser.error("memory dimensions and --delta-chunk must be positive")
    if args.memory_topk is not None and args.memory_topk <= 0:
        parser.error("--memory-topk must be positive")
    if args.memory_topk is not None and args.memory_type != "kv":
        parser.error("--memory-topk requires --memory-type kv")
    if args.delta_use_fla and args.memory_type != "delta":
        parser.error("--delta-use-fla requires --memory-type delta")
    if args.delta_use_fla and args.delta_chunk not in {16, 32, 64}:
        parser.error("--delta-use-fla requires --delta-chunk 16, 32, or 64")
    if args.memory_type != "dnc" and (
        args.dnc_compile_memory or args.dnc_backward_trace or args.dnc_implementation != "base"
    ):
        parser.error("DNC compilation, tracing, and implementation flags require --memory-type dnc")
    if args.memory_type != "dnc" and (
        args.link_matrix_mode != "dense"
        or args.isolate_link_ablation
        or args.dnc_allocation_topk is not None
        or args.dnc_read_variant != "cosine"
        or args.dnc_write_variant != "learned"
        or args.dnc_read_residual_scale != 1.0
        or args.dnc_read_residual_max_ratio != 0.5
        or args.dnc_write_observation_variance != 1.0
        or args.dnc_link_sharpness != 1.0
        or args.dnc_backward_trace_step is not None
        or args.sgr_dnc_write_salience
    ):
        parser.error("DNC addressing and write-salience options require --memory-type dnc")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.bf16 and args.fp32:
        parser.error("--bf16 and --fp32 are mutually exclusive")
    if args.workspace_length_bucket_microbatches > 1 and not (
        args.dataset_type == "workspace-capability"
        and args.workspace_task_track.replace("-", "_").startswith("lang_")
    ):
        parser.error("--workspace-length-bucket-microbatches requires a lang_* track")
    if args.activation_offload_cpu_budget_mb <= 0:
        parser.error("--activation-offload-cpu-budget-mb must be positive")
    if args.log_every <= 0:
        parser.error("--log-every must be positive")
    if args.finite_check_interval <= 0:
        parser.error("--finite-check-interval must be positive")
    if args.split_graph_activation_checkpointing_min_seq_len < 0:
        parser.error("--split-graph-activation-checkpointing-min-seq-len must be non-negative")
    if args.dnc_link_sharpness != 1.0 and not args.split_graph:
        parser.error("--dnc-link-sharpness requires --split-graph")
    if args.dnc_backward_trace and not args.split_graph:
        parser.error("--dnc-backward-trace requires --split-graph")
    if args.dnc_backward_trace_step is not None and not args.dnc_backward_trace:
        parser.error("--dnc-backward-trace-step requires --dnc-backward-trace")
    if args.dnc_backward_trace_step is not None and args.dnc_backward_trace_step < 0:
        parser.error("--dnc-backward-trace-step must be >= 0")
    if args.split_graph_numeric_trace_step is not None and not args.split_graph:
        parser.error("--split-graph-numeric-trace-step requires --split-graph")
    if args.split_graph_numeric_trace_step is not None and args.split_graph_numeric_trace_step < 0:
        parser.error("--split-graph-numeric-trace-step must be >= 0")
    if args.split_graph_numeric_trace_step is not None and args.eval_only:
        parser.error("--split-graph-numeric-trace-step requires a training run")
    if args.split_graph_numeric_trace_on_error and not args.split_graph:
        parser.error("--split-graph-numeric-trace-on-error requires --split-graph")
    if args.split_graph_numeric_trace_on_error and args.eval_only:
        parser.error("--split-graph-numeric-trace-on-error requires a training run")
    if args.split_graph_numeric_trace_on_error and args.split_graph_numeric_trace_step is not None:
        parser.error(
            "--split-graph-numeric-trace-on-error cannot be combined with "
            "--split-graph-numeric-trace-step"
        )
    if args.dnc_read_residual_scale < 0:
        parser.error("--dnc-read-residual-scale must be non-negative")
    if args.dnc_read_residual_max_ratio < 0:
        parser.error("--dnc-read-residual-max-ratio must be non-negative")
    if args.split_graph_backbone_only:
        if not args.split_graph:
            parser.error("--split-graph-backbone-only requires --split-graph")
        if args.split_graph_combiner_mode != "linear":
            parser.error(
                "--split-graph-backbone-only has no sequential combiner; "
                "omit --split-graph-combiner-mode=controller"
            )
        if args.moe_placement == "combiner":
            parser.error("--split-graph-backbone-only supports backbone MoE, not combiner MoE")
        if (
            args.dynamic_n_mode
            or args.link_matrix_mode != "dense"
            or args.isolate_link_ablation
            or args.dnc_compile_memory
            or args.dnc_backward_trace
            or args.dnc_read_variant != "cosine"
            or args.dnc_write_variant != "learned"
            or args.dnc_read_residual_scale != 1.0
            or args.dnc_read_residual_max_ratio != 0.5
            or args.dnc_write_observation_variance != 1.0
            or args.dnc_link_sharpness != 1.0
            or args.dnc_allocation_topk is not None
            or args.dnc_implementation != "base"
            or args.sgr_dnc_write_salience
        ):
            parser.error(
                "--split-graph-backbone-only cannot be combined with DNC-specific "
                "memory, addressing, tracing, or write-salience options"
            )
        if args.sgr_phase2_arm is not None:
            parser.error(
                "Phase 2 SGR arms already use their dedicated backbone-only model; "
                "omit --split-graph-backbone-only"
            )
    if not args.split_graph and (
        args.dnc_read_variant != "cosine" or args.dnc_write_variant != "learned"
    ):
        parser.error("--dnc-read/write-variant require --split-graph")
    if args.prepare_only and not args.save:
        parser.error("--prepare-only requires --save DIRECTORY")
    if args.save and args.load_prepared:
        parser.error("--save and --load-prepared cannot be combined")
    if any(weight < 0 for weight in args.ogs_weights) or sum(args.ogs_weights) <= 0:
        parser.error("--ogs-weights must be nonnegative and at least one must be positive")
    if args.load_prepared and args.dataset_type == "multimodal":
        parser.error("--load-prepared currently supports graph, text, audio, and video datasets")
    prepared_dataset = None
    if args.load_prepared:
        prepared_dataset = load_prepared_dataset(args.load_prepared, args.dataset_type)
    elif args.save or args.prepare_only:
        if args.dataset_type == "multimodal":
            parser.error("prepared dataset saving currently supports graph, text, audio, and video")
        prepared_dataset = get_dataset(
            args.dataset_type,
            args.dataset_link,
            test_dataset_link=args.test_dataset_link,
            workspace_task_track=args.workspace_task_track,
            batch_size_hint=args.batch_size,
        )

        if args.save:
            save_prepared_dataset(prepared_dataset, args.save, args.dataset_type, args.dataset_link)
        if args.prepare_only:
            raise SystemExit(0)

    if args.resume is not None and args.beta is None:
        raise SystemExit(
            "--resume requires the beta positional arg too, e.g.:\n"
            f"  python3 {sys.argv[0]} 0.02 --resume checkpoints/beta_0p02_latest.pt"
        )
    if args.eval_only and args.resume is None:
        parser.error("--eval-only requires --resume <checkpoint.pt>")
    if not args.eval_only and args.eval_workspace_mode != "checkpoint":
        parser.error("--eval-workspace-mode is only valid with --eval-only")
    if args.eval_seed is not None and not args.eval_only:
        parser.error("--eval-seed is only valid with --eval-only")
    if args.sgr_phase2_arm is not None:
        if args.dataset_type != "surprise-recall":
            parser.error("--sgr-phase2-arm requires --dataset-type surprise-recall")
        if (
            not args.split_graph
            or args.split_graph_variant != "mamba1"
            or args.split_graph_num_blocks != 2
        ):
            parser.error(
                "Phase 2 requires --split-graph --split-graph-variant mamba1 --split-graph-num-blocks 2"
            )
        if args.moe or args.workspace or args.dynamic_n_mode or args.dnc_compile_memory:
            parser.error(
                "Phase 2 is backbone-only; disable MoE, workspace, Dynamic-N, and DNC compilation"
            )
        if (
            args.dnc_backward_trace
            or args.split_graph_numeric_trace_step is not None
            or args.split_graph_numeric_trace_on_error
        ):
            parser.error(
                "DNC/split-graph numeric tracing options are not applicable to the Phase 2 backbone-only model"
            )
        decoder_arm = args.sgr_phase2_arm in {"aux-only", "error", "blend", "shuffled"}
        if decoder_arm and args.sgr_pred_loss_weight <= 0:
            parser.error("Phase 2 decoder arms require --sgr-pred-loss-weight > 0")
        if not decoder_arm and args.sgr_pred_loss_weight != 0:
            parser.error("content/oracle Phase 2 arms require --sgr-pred-loss-weight 0")
        if args.sgr_gate_eval_override != "none" and args.sgr_phase2_arm == "aux-only":
            parser.error("--sgr-gate-eval-override is only meaningful for gated Phase 2 arms")
        if args.sgr_dnc_write_salience or args.sgr_workspace_write_salience:
            parser.error("Phase 2 arms cannot be combined with Phase 4 salience consumers")
        if args.workspace_reconsideration and args.sgr_pred_loss_weight > 0.0:
            parser.error("Phase 2 arms cannot be combined with Phase 4 workspace controls")
    elif args.sgr_gate_eval_override != "none":
        parser.error("--sgr-gate-eval-override requires --sgr-phase2-arm")
    sgr_phase4_requested = (
        args.sgr_dnc_write_salience
        or args.sgr_workspace_write_salience
        or (args.workspace_reconsideration and args.sgr_pred_loss_weight > 0.0)
    )
    if sgr_phase4_requested:
        if args.sgr_phase2_arm is not None:
            parser.error("Phase 2 arms cannot be combined with Phase 4 consumers or controls")
        if (
            not args.split_graph
            or args.split_graph_variant != "mamba1"
            or args.split_graph_num_blocks < 2
        ):
            parser.error(
                "prediction-error consumers require split-graph Mamba-1 with at least two blocks"
            )
        if args.sgr_pred_loss_weight <= 0:
            parser.error("prediction-error consumers require --sgr-pred-loss-weight > 0")
        if args.sgr_dnc_write_salience and args.dnc_compile_memory:
            parser.error(
                "--dnc-compile-memory does not compile the Phase 4 prediction-error write path"
            )
        if args.sgr_workspace_write_salience and not args.workspace:
            parser.error("--sgr-workspace-write-salience requires --workspace")
        if args.sgr_workspace_write_salience and args.workspace_num_slots < 1:
            parser.error("--sgr-workspace-write-salience requires --workspace-num-slots >= 1")
        if args.sgr_dnc_write_salience and args.workspace and args.workspace_train_mode == "frozen":
            parser.error(
                "DNC write salience cannot be learned with --workspace-train-mode frozen; "
                "use coadapted"
            )
        if (
            args.workspace_reconsideration_trigger.startswith("prediction_error")
            and args.workspace_reconsideration
            and args.workspace_num_slots < 1
        ):
            parser.error("prediction-error reconsideration requires --workspace-num-slots >= 1")
    if args.eval_only and args.eval_workspace_mode != "checkpoint" and not args.workspace:
        parser.error("non-default --eval-workspace-mode requires --workspace")
    if (
        sum(
            (
                args.workspace_autoadaptive,
                args.workspace_autoadaptive_v2,
                args.workspace_autoadaptive_v3,
            )
        )
        > 1
    ):
        parser.error("choose only one adaptive workspace architecture (V1, V2, or V3)")
    if args.workspace_autoadaptive_v4:
        if (
            args.workspace_autoadaptive
            or args.workspace_autoadaptive_v2
            or args.workspace_autoadaptive_v3
        ):
            parser.error("--workspace-autoadaptive-v4 is exclusive with V1/V2/V3")
        if args.workspace_operation_executor:
            parser.error("--workspace-autoadaptive-v4 replaces the manual operation executor")
        args.workspace_autoadaptive_v3 = True
    if (
        args.workspace_autoadaptive
        or args.workspace_autoadaptive_v2
        or args.workspace_autoadaptive_v3
    ) and not args.workspace:
        parser.error("adaptive workspace variants require --workspace")
    if args.workspace_autoadaptive_v3 and not (
        args.split_graph
        and args.workspace_num_slots >= 64
        and args.workspace_semantic_entity_addressing
        and args.workspace_key_value_loss_weight > 0
    ):
        parser.error(
            "--workspace-autoadaptive-v3 requires split-graph, at least 64 slots, semantic entity addressing, and positive key-value loss"
        )
    if args.workspace_autoadaptive_v3_compile_operators and not args.workspace_autoadaptive_v3:
        parser.error(
            "--workspace-autoadaptive-v3-compile-operators requires --workspace-autoadaptive-v3"
        )
    if args.workspace_autoadaptive_v3_rank < 1:
        parser.error("--workspace-autoadaptive-v3-rank must be positive")
    if args.workspace_autoadaptive_v3_teacher_anneal_steps < 0:
        parser.error("--workspace-autoadaptive-v3-teacher-anneal-steps must be non-negative")
    if args.workspace_autoadaptive_v3_teacher_min_weight < 0:
        parser.error("--workspace-autoadaptive-v3-teacher-min-weight must be non-negative")
    if (
        args.workspace_autoadaptive_v3_teacher_min_weight
        > args.workspace_autoadaptive_v3_teacher_weight
    ):
        parser.error("--workspace-autoadaptive-v3-teacher-min-weight cannot exceed teacher weight")
    if not 0 <= args.workspace_autoadaptive_v3_teacher_accuracy_threshold <= 1:
        parser.error("--workspace-autoadaptive-v3-teacher-accuracy-threshold must be in [0, 1]")
    if args.workspace_autoadaptive_v3_eval_episodes_per_track < 1:
        parser.error("--workspace-autoadaptive-v3-eval-episodes-per-track must be positive")
    if args.workspace_curriculum_eval_episodes_per_group < 1:
        parser.error("--workspace-curriculum-eval-episodes-per-group must be positive")
    if not 0 <= args.workspace_autoadaptive_v3_feature_off_probability <= 1:
        parser.error("--workspace-autoadaptive-v3-feature-off-probability must be in [0, 1]")
    if args.workspace_autoadaptive_v2_num_skills < 2:
        parser.error("--workspace-autoadaptive-v2-num-skills must be >= 2")
    if (
        not math.isfinite(args.workspace_autoadaptive_v2_mi_weight)
        or args.workspace_autoadaptive_v2_mi_weight < 0
    ):
        parser.error("--workspace-autoadaptive-v2-mi-weight must be finite and >= 0")
    if args.eval_workspace_adaptive_bypass and not (
        args.eval_only
        and (
            args.workspace_autoadaptive
            or args.workspace_autoadaptive_v2
            or args.workspace_autoadaptive_v3
        )
    ):
        parser.error(
            "--eval-workspace-adaptive-bypass requires --eval-only and "
            "an adaptive workspace variant"
        )
    if args.eval_only and args.run_id_suffix is None:
        args.run_id_suffix = f"eval-{args.eval_workspace_mode}"
        if args.eval_modulation_mode != "checkpoint":
            args.run_id_suffix += f"-mod{args.eval_modulation_mode}"
        if args.eval_seed is not None:
            args.run_id_suffix += f"-seed{args.eval_seed}"

    if args.link_matrix_mode == "sparse_topk" and args.link_matrix_topk is None:
        raise SystemExit("--link-matrix-mode=sparse_topk requires --link-matrix-topk")
    if args.workspace and not args.split_graph:
        parser.error("--workspace requires --split-graph")
    if args.workspace and not args.moe:
        parser.error("--workspace requires --moe")
    if not math.isfinite(args.workspace_kv_read_scale) or args.workspace_kv_read_scale < 0:
        parser.error("--workspace-kv-read-scale must be finite and >= 0")
    if args.workspace_write_to_kv and not (
        args.workspace
        and args.workspace_num_slots >= 1
        and args.memory_type == "kv"
        and args.memory_inter_layer_read_every_block
    ):
        parser.error(
            "--workspace-write-to-kv requires --workspace, --memory-type kv, and "
            "--memory-inter-layer-read-every-block with at least one workspace slot"
        )
    if args.moe_placement != "all" and not args.moe:
        parser.error("--moe-placement backbone/combiner requires --moe")
    if args.moe_placement != "all" and not args.split_graph:
        parser.error("--moe-placement backbone/combiner requires --split-graph")
    if args.moe_placement == "combiner" and args.split_graph_combiner_mode != "controller":
        parser.error("--moe-placement combiner requires --split-graph-combiner-mode controller")
    if args.moe_backbone_block_isolation is not None:
        if not args.moe or not args.split_graph:
            parser.error("--moe-backbone-block-isolation requires --moe and --split-graph")
        if args.moe_placement != "backbone":
            parser.error(
                "--moe-backbone-block-isolation requires --moe-placement backbone "
                "to keep combiner MoE out of the isolation run"
            )
        if args.workspace:
            parser.error("--moe-backbone-block-isolation cannot be combined with --workspace")
        if not 0 <= args.moe_backbone_block_isolation < args.split_graph_num_blocks:
            parser.error(
                "--moe-backbone-block-isolation must be in [0, "
                f"{args.split_graph_num_blocks - 1}] for the configured number of blocks"
            )
    if (
        not math.isfinite(args.moe_backbone_residual_scale)
        or args.moe_backbone_residual_scale < 0.0
    ):
        parser.error("--moe-backbone-residual-scale must be finite and >= 0")
    if args.moe_backbone_residual_scale != 1.0:
        if not args.moe or not args.split_graph:
            parser.error("--moe-backbone-residual-scale requires --moe and --split-graph")
        if args.moe_placement not in ("backbone", "all"):
            parser.error("--moe-backbone-residual-scale requires --moe-placement backbone or all")
    if args.workspace and args.moe_placement == "combiner":
        parser.error("--workspace requires backbone MoE; use --moe-placement backbone or all")
    if args.workspace_num_slots < 0:
        parser.error("--workspace-num-slots must be >= 0")
    if args.modulation:
        if not args.workspace_parallel_dense:
            parser.error("--modulation requires --workspace-parallel-dense")
        if (
            min(args.mod_blocks) <= args.workspace_block_index
            or max(args.mod_blocks) >= args.split_graph_num_blocks
        ):
            parser.error(
                "--mod-blocks must be > --workspace-block-index and < --split-graph-num-blocks"
            )
    if args.eval_modulation_mode != "checkpoint" and not (args.eval_only and args.modulation):
        parser.error("--eval-modulation-mode requires --eval-only --modulation")
    if args.workspace_entity_keyed_writes and (not args.workspace or args.workspace_num_slots < 1):
        parser.error("--workspace-entity-keyed-writes requires --workspace and at least one slot")
    if args.workspace_semantic_entity_addressing and not args.workspace_entity_keyed_writes:
        parser.error(
            "--workspace-semantic-entity-addressing requires --workspace-entity-keyed-writes"
        )
    if args.workspace_permutation_transactional:
        if not args.workspace:
            parser.error("--workspace-permutation-transactional requires --workspace")
        if not args.workspace_semantic_entity_addressing:
            parser.error(
                "--workspace-permutation-transactional requires "
                "--workspace-semantic-entity-addressing"
            )
        if args.workspace_num_slots < 16:
            parser.error(
                "--workspace-permutation-transactional requires --workspace-num-slots >= 16"
            )
        if args.dataset_type != "workspace-capability" or args.workspace_task_track.lower().replace(
            "-", "_"
        ) not in (
            "permutation",
            "all",
        ):
            parser.error(
                "--workspace-permutation-transactional requires workspace-capability "
                "permutation episodes"
            )
    if args.workspace_semantic_entity_addressing and args.dataset_type != "workspace-capability":
        parser.error(
            "--workspace-semantic-entity-addressing currently requires "
            "--dataset-type workspace-capability, whose tracks provide semantic entity IDs"
        )
    if (
        args.workspace_semantic_entity_addressing
        and args.workspace_task_track in ("all", "retrieval_aggregation")
        and args.workspace_num_slots < 64
    ):
        parser.error(
            "--workspace-semantic-entity-addressing with retrieval_aggregation/all "
            "requires --workspace-num-slots >= 64 to cover every entity ID"
        )
    if (
        args.workspace_semantic_entity_addressing
        and args.workspace_task_track in {"new_all", "belief_tracking"}
        and args.workspace_num_slots < 48
    ):
        parser.error(
            "--workspace-semantic-entity-addressing with belief_tracking/new_all requires "
            "--workspace-num-slots >= 48 to cover all agent/object belief keys"
        )
    if args.workspace_semantic_state_diagnostics and not args.workspace_semantic_entity_addressing:
        parser.error(
            "--workspace-semantic-state-diagnostics requires --workspace-semantic-entity-addressing"
        )
    if args.workspace_functional_signature_diagnostics and not (
        args.workspace and args.dataset_type == "workspace-capability"
    ):
        parser.error(
            "--workspace-functional-signature-diagnostics requires --workspace "
            "and --dataset-type workspace-capability"
        )
    if args.workspace_gnw_balanced_eval_per_cell < 0:
        parser.error("--workspace-gnw-balanced-eval-per-cell must be >= 0")
    if args.workspace_gnw_balanced_eval_per_cell and (
        args.dataset_type != "workspace-capability"
        or args.workspace_task_track not in {"gnw_all", "all"}
    ):
        parser.error(
            "--workspace-gnw-balanced-eval-per-cell requires workspace-capability "
            "with --workspace-task-track gnw_all or all"
        )
    if args.workspace_state_diagnostic_max_events < 0:
        parser.error("--workspace-state-diagnostic-max-events must be >= 0")
    if not math.isfinite(args.workspace_state_loss_weight) or args.workspace_state_loss_weight < 0:
        parser.error("--workspace-state-loss-weight must be finite and >= 0")
    if args.workspace_state_loss_weight > 0 and not args.workspace_semantic_entity_addressing:
        parser.error(
            "--workspace-state-loss-weight requires --workspace-semantic-entity-addressing"
        )
    if args.workspace_state_loss_weight > 0 and (
        args.dataset_type != "workspace-capability"
        or args.workspace_task_track not in ("permutation", "all")
    ):
        parser.error(
            "--workspace-state-loss-weight requires workspace-capability permutation episodes"
        )
    if (
        not math.isfinite(args.workspace_nth_farthest_vector_loss_weight)
        or args.workspace_nth_farthest_vector_loss_weight < 0
    ):
        parser.error("--workspace-nth-farthest-vector-loss-weight must be finite and >= 0")
    if args.workspace_nth_farthest_exact_readout:
        if not args.workspace or not args.workspace_semantic_entity_addressing:
            parser.error(
                "--workspace-nth-farthest-exact-readout requires --workspace and "
                "--workspace-semantic-entity-addressing"
            )
        if args.dataset_type != "workspace-capability" or args.workspace_task_track not in (
            "nth_farthest",
            "all",
        ):
            parser.error(
                "--workspace-nth-farthest-exact-readout requires workspace-capability "
                "track nth_farthest or all"
            )
        if args.workspace_num_slots < 16:
            parser.error(
                "--workspace-nth-farthest-exact-readout requires --workspace-num-slots >= 16"
            )
        if args.workspace_nth_farthest_vector_loss_weight <= 0:
            parser.error(
                "--workspace-nth-farthest-exact-readout requires a positive "
                "--workspace-nth-farthest-vector-loss-weight"
            )
    if (
        not math.isfinite(args.workspace_retrieval_value_loss_weight)
        or args.workspace_retrieval_value_loss_weight < 0
    ):
        parser.error("--workspace-retrieval-value-loss-weight must be finite and >= 0")
    if (
        not math.isfinite(args.workspace_key_value_loss_weight)
        or args.workspace_key_value_loss_weight < 0
    ):
        parser.error("--workspace-key-value-loss-weight must be finite and >= 0")
    if (
        not math.isfinite(args.language_induction_binding_loss_weight)
        or args.language_induction_binding_loss_weight < 0
    ):
        parser.error("--language-induction-binding-loss-weight must be finite and >= 0")
    if args.workspace_key_value_loss_weight > 0 and not (
        args.workspace
        and args.workspace_entity_keyed_writes
        and args.workspace_semantic_entity_addressing
        and args.dataset_type == "workspace-capability"
    ):
        parser.error(
            "--workspace-key-value-loss-weight requires --workspace, "
            "--workspace-entity-keyed-writes, --workspace-semantic-entity-addressing, "
            "and --dataset-type workspace-capability"
        )
    if args.workspace_operation_executor:
        if args.workspace_key_value_loss_weight <= 0:
            parser.error(
                "--workspace-operation-executor requires a positive "
                "--workspace-key-value-loss-weight"
            )
        if args.dataset_type != "workspace-capability" or args.workspace_task_track not in (
            "mixed_skill",
            "variable_binding",
            "new_all",
            "all",
        ):
            parser.error(
                "--workspace-operation-executor supports workspace-capability tracks "
                "mixed_skill, variable_binding, new_all, or all"
            )
    if args.workspace_operation_diagnostics and not args.workspace_operation_executor:
        parser.error("--workspace-operation-diagnostics requires --workspace-operation-executor")
    if args.workspace_exact_value_comparison:
        if not (
            args.workspace
            and args.workspace_key_value_loss_weight > 0
            and args.workspace_entity_keyed_writes
            and args.workspace_semantic_entity_addressing
        ):
            parser.error(
                "--workspace-exact-value-comparison requires --workspace, "
                "--workspace-key-value-loss-weight > 0, --workspace-entity-keyed-writes, "
                "and --workspace-semantic-entity-addressing"
            )
        if args.dataset_type != "workspace-capability" or args.workspace_task_track not in (
            "capacity_bottleneck",
            "new_all",
            "all",
        ):
            parser.error(
                "--workspace-exact-value-comparison supports workspace-capability "
                "tracks capacity_bottleneck, new_all, or all"
            )
    if args.workspace_exact_selection:
        if not (
            args.workspace
            and args.workspace_key_value_loss_weight > 0
            and args.workspace_entity_keyed_writes
            and args.workspace_semantic_entity_addressing
        ):
            parser.error(
                "--workspace-exact-selection requires workspace, "
                "--workspace-key-value-loss-weight > 0, entity-keyed writes, and "
                "semantic entity addressing"
            )
        if args.dataset_type != "workspace-capability" or args.workspace_task_track not in (
            "rule_switching",
            "new_all",
            "all",
        ):
            parser.error(
                "--workspace-exact-selection supports workspace-capability tracks "
                "rule_switching, new_all, or all"
            )
    if args.workspace_sparse_recurrence and not (
        args.workspace
        and args.workspace_entity_keyed_writes
        and args.workspace_semantic_entity_addressing
    ):
        parser.error(
            "--workspace-sparse-recurrence requires --workspace, "
            "--workspace-entity-keyed-writes, and "
            "--workspace-semantic-entity-addressing"
        )
    if args.workspace_parallel_scan and not (
        args.workspace
        and args.workspace_key_value_loss_weight > 0
        and args.workspace_entity_keyed_writes
        and args.workspace_semantic_entity_addressing
        and args.moe_top_k == 1
    ):
        parser.error(
            "--workspace-parallel-scan requires --workspace, "
            "--workspace-key-value-loss-weight > 0, "
            "--workspace-entity-keyed-writes, and "
            "--workspace-semantic-entity-addressing, with --moe-top-k 1"
        )
    if args.workspace_attentional_cue_readout:
        args.workspace_attentional_item_memory = True
    if args.workspace_attentional_item_memory:
        if not (
            args.workspace
            and args.workspace_key_value_loss_weight > 0
            and args.workspace_entity_keyed_writes
            and args.workspace_semantic_entity_addressing
        ):
            parser.error(
                "--workspace-attentional-item-memory requires workspace, "
                "--workspace-key-value-loss-weight > 0, entity-keyed writes, and "
                "semantic entity addressing"
            )
        if args.dataset_type != "workspace-capability" or args.workspace_task_track not in (
            "attentional_blink",
            "gnw_all",
            "new_all",
            "all",
        ):
            parser.error(
                "--workspace-attentional-item-memory supports workspace-capability "
                "tracks attentional_blink, gnw_all, new_all, or all"
            )
        if args.workspace_num_slots < 26:
            parser.error("--workspace-attentional-item-memory requires --workspace-num-slots >= 26")
    if args.workspace_rule_feedback_update and not (
        args.workspace
        and args.workspace_key_value_loss_weight > 0
        and args.workspace_entity_keyed_writes
        and args.workspace_semantic_entity_addressing
        and args.dataset_type == "workspace-capability"
        and args.workspace_task_track in {"rule_switching", "gnw_all", "new_all", "all"}
    ):
        parser.error(
            "--workspace-rule-feedback-update requires workspace key-value readout, "
            "semantic entity addressing, and rule_switching, gnw_all, new_all, or all"
        )
    for enabled, feature_name, supported_track in (
        (
            args.workspace_no_report_confidence_readout,
            "--workspace-no-report-confidence-readout",
            "no_report_confidence",
        ),
        (
            args.workspace_masked_prime_trace,
            "--workspace-masked-prime-trace",
            "masked_priming",
        ),
    ):
        if enabled and not (
            args.workspace
            and args.workspace_key_value_loss_weight > 0
            and args.workspace_entity_keyed_writes
            and args.workspace_semantic_entity_addressing
        ):
            parser.error(
                f"{feature_name} requires --workspace, positive key-value loss, "
                "entity-keyed writes, and semantic entity addressing"
            )
        if enabled and (
            args.dataset_type != "workspace-capability"
            or args.workspace_task_track not in (supported_track, "gnw_all", "all")
        ):
            parser.error(
                f"{feature_name} supports workspace-capability tracks "
                f"{supported_track}, gnw_all, or all"
            )
    if args.workspace_retrieval_exact_readout:
        if not args.workspace or not args.workspace_semantic_entity_addressing:
            parser.error(
                "--workspace-retrieval-exact-readout requires --workspace and "
                "--workspace-semantic-entity-addressing"
            )
        if args.dataset_type != "workspace-capability" or args.workspace_task_track not in (
            "retrieval_aggregation",
            "all",
        ):
            parser.error(
                "--workspace-retrieval-exact-readout requires workspace-capability "
                "track retrieval_aggregation or all"
            )
        if args.workspace_num_slots < 64:
            parser.error("--workspace-retrieval-exact-readout requires --workspace-num-slots >= 64")
        if args.workspace_retrieval_value_loss_weight <= 0:
            parser.error(
                "--workspace-retrieval-exact-readout requires a positive "
                "--workspace-retrieval-value-loss-weight"
            )
    if not math.isfinite(args.workspace_key_match_threshold) or not (
        -1.0 <= args.workspace_key_match_threshold <= 1.0
    ):
        parser.error("--workspace-key-match-threshold must be finite and in [-1, 1]")
    if args.workspace_semantic_entity_addressing and args.workspace_key_match_threshold <= 0:
        parser.error(
            "--workspace-semantic-entity-addressing requires a positive "
            "--workspace-key-match-threshold to keep distinct one-hot entity IDs separate"
        )
    if args.workspace_compile_recurrence and (
        not args.workspace
        or args.workspace_num_slots < 1
        or args.workspace_gate_variant != "continuous"
        or args.workspace_no_selection
    ):
        parser.error(
            "--workspace-compile-recurrence requires --workspace with at least one slot, "
            "continuous gate and routed writes; bistable gating and random writes are unsupported"
        )
    if args.workspace_bptt_horizon < 0:
        parser.error("--workspace-bptt-horizon must be >= 0")
    if (
        not math.isfinite(args.workspace_reconsideration_surprise_threshold)
        or not 0.0 <= args.workspace_reconsideration_surprise_threshold <= 1.0
    ):
        parser.error("--workspace-reconsideration-surprise-threshold must be finite and in [0, 1]")
    if args.workspace_reconsideration and not args.workspace:
        parser.error("--workspace-reconsideration requires --workspace")
    if (
        args.workspace_reconsideration_trigger != "innovation"
        and not args.workspace_reconsideration
    ):
        parser.error(
            "--workspace-reconsideration-trigger=random_rate_matched requires "
            "--workspace-reconsideration"
        )
    if args.workspace_reconsideration and not args.moe_diagnostics:
        parser.error("--workspace-reconsideration requires --moe-diagnostics for trigger telemetry")
    if args.workspace_train_scope == "gate" and not args.workspace:
        parser.error("--workspace-train-scope=gate requires --workspace")
    if args.workspace_gate_variant == "bistable" and (
        not args.workspace or args.workspace_num_slots < 2
    ):
        parser.error(
            "--workspace-gate-variant=bistable requires --workspace and at least two slots"
        )
    if args.workspace_gate_variant == "bistable" and not args.moe_diagnostics:
        parser.error("bistable gate histogram/diagnostics require --moe-diagnostics")
    if args.bistable_debug and args.workspace_gate_variant != "bistable":
        parser.error("--bistable-debug requires --workspace-gate-variant=bistable")
    if args.bistable_debug and (not args.workspace or not args.split_graph):
        parser.error("--bistable-debug requires --workspace and --split-graph")
    if args.bistable_anomaly_detection and args.workspace_gate_variant != "bistable":
        parser.error("--bistable-anomaly-detection requires --workspace-gate-variant=bistable")
    if args.bistable_anomaly_detection and (not args.workspace or not args.split_graph):
        parser.error("--bistable-anomaly-detection requires --workspace and --split-graph")
    if args.bistable_anomaly_step is not None and not args.bistable_anomaly_detection:
        parser.error("--bistable-anomaly-step requires --bistable-anomaly-detection")
    if args.bistable_anomaly_step is not None and args.bistable_anomaly_step < 0:
        parser.error("--bistable-anomaly-step must be >= 0")
    if (
        not math.isfinite(args.workspace_bistable_selection_scale)
        or args.workspace_bistable_selection_scale < 0
    ):
        parser.error("--workspace-bistable-selection-scale must be finite and >= 0")
    if (
        not math.isfinite(args.workspace_bistable_noise_scale)
        or args.workspace_bistable_noise_scale < 0
    ):
        parser.error("--workspace-bistable-noise-scale must be finite and >= 0")
    if (
        not math.isfinite(args.workspace_stability_max_activation)
        or args.workspace_stability_max_activation <= 0
    ):
        parser.error("--workspace-stability-max-activation must be finite and > 0")

    if args.beta is not None:
        betas_to_run = [args.beta]
        if args.beta not in BETAS_TO_SWEEP:
            print(
                f"WARNING: {args.beta} is not in the planned sweep "
                f"{BETAS_TO_SWEEP} -- running it anyway, but it won't be "
                f"picked up by the combined summary step below."
            )
    else:
        betas_to_run = BETAS_TO_SWEEP

    all_summaries = []
    if args.bistable_anomaly_detection:
        # Anomaly detection must cover both forward graph construction and
        # backward execution in order to print the originating forward stack.
        # Keep it opt-in because it retains extra graph metadata and is slow.
        if args.bistable_anomaly_step is None:
            print(
                "[bistable-anomaly] PyTorch autograd anomaly detection enabled "
                "for every step; the run will be substantially slower."
            )
            torch.autograd.set_detect_anomaly(True, check_nan=True)
        else:
            print(
                f"[bistable-anomaly] anomaly detection restricted to training "
                f"step {args.bistable_anomaly_step}; all other steps use normal autograd."
            )
    for beta in betas_to_run:
        # These are made to avoid checkpoint collisions between different types of runs.
        run_id = f"beta_{beta}_seed{args.seed}_learnedprior".replace(".", "p")
        if args.memory_type != "dnc":
            run_id = (
                f"{run_id}_mem{args.memory_type}_h{args.memory_heads}"
                f"_dk{args.memory_dk}_dv{args.memory_dv}_lag{args.memory_read_lag}"
            )
            if args.memory_type == "kv":
                run_id += "_gaussvalue"
                run_id += f"_{args.memory_position}"
                if args.memory_topk is not None:
                    run_id += f"_topk{args.memory_topk}"
            if args.memory_type == "delta":
                run_id += f"_chunk{args.delta_chunk}_{'gate' if args.delta_gate else 'nogate'}"
                if args.delta_use_fla:
                    run_id += "_fla"
            if args.memory_inter_layer_read_every_block:
                run_id += "_interlayer_everyblock"
            elif args.memory_inter_layer_read:
                run_id += "_interlayer"
        if args.memory_inter_layer_read or args.memory_inter_layer_read_every_block:
            run_id += f"_readscale{args.memory_inter_layer_read_scale:g}"
        if args.workspace_write_to_kv:
            run_id += f"_workspacekv_readscale{args.workspace_kv_read_scale:g}"
        if args.controller == "mamba":
            run_id = f"{run_id}_mambactrl"
        elif args.controller == "mamba2":
            run_id = f"{run_id}_mamba2ctrl"
        elif args.controller == "mamba3":
            run_id = f"{run_id}_mamba3ctrl"
        elif args.controller == "cfc":
            run_id = f"{run_id}_cfcctrl"
        elif "+" in args.controller:
            run_id = f"{run_id}_{args.controller.replace('+', '')}ctrl"
        if args.beta_mode == "dynamic":
            run_id = f"{run_id}_dynbeta"
        if args.link_matrix_mode != "dense":
            tag = (
                args.link_matrix_mode
                if args.link_matrix_mode != "sparse_topk"
                else f"sparsetopk{args.link_matrix_topk}"
            )
            run_id = f"{run_id}_link{tag}"
        if args.dynamic_n_mode:
            run_id = f"{run_id}_dynN"
        if args.moe:
            run_id = f"{run_id}_moe{args.moe_num_experts}e"
            if not args.moe_diagnostics:
                run_id += "_moediagoff"
            if args.split_graph and args.moe_placement != "all":
                run_id += f"_{args.moe_placement}only"
            if args.moe_backbone_block_isolation is not None:
                run_id += f"_backboneblock{args.moe_backbone_block_isolation}only"
            if args.moe_backbone_residual_scale != 1.0:
                run_id += f"_backbonerscale{args.moe_backbone_residual_scale:g}"
        if args.workspace:
            run_id += f"_workspace{args.workspace_num_slots}s_{args.workspace_train_mode}"
            if args.workspace_autoadaptive:
                run_id += "_autoadaptive"
            elif args.workspace_autoadaptive_v2:
                mi_tag = f"{args.workspace_autoadaptive_v2_mi_weight:g}".replace(".", "p")
                run_id += f"_autoadaptivev2_{args.workspace_autoadaptive_v2_num_skills}s_mi{mi_tag}"
            elif args.workspace_autoadaptive_v3:
                teacher_tag = f"{args.workspace_autoadaptive_v3_teacher_weight:g}".replace(".", "p")
                feature_off_tag = (
                    f"{args.workspace_autoadaptive_v3_feature_off_probability:g}".replace(".", "p")
                )
                always_off_tag = (
                    "-".join(args.workspace_autoadaptive_v3_always_feature_off_tracks) or "none"
                )
                run_id += (
                    f"_autoadaptive{'v4' if args.workspace_autoadaptive_v4 else 'v3'}_r{args.workspace_autoadaptive_v3_rank}"
                    f"_teacher{teacher_tag}_off{feature_off_tag}_always{always_off_tag}"
                )
            if args.workspace_entity_keyed_writes:
                key_threshold_tag = f"{args.workspace_key_match_threshold:g}".replace(
                    ".", "p"
                ).replace("-", "m")
                run_id += f"_entitykeyed{key_threshold_tag}"
            if args.workspace_semantic_entity_addressing:
                run_id += "_semanticentityaddr"
            if args.workspace_permutation_transactional:
                run_id += "_pairtransaction"
            if args.workspace_nth_farthest_exact_readout:
                vector_loss_tag = f"{args.workspace_nth_farthest_vector_loss_weight:g}".replace(
                    ".", "p"
                )
                run_id += f"_nthfarthestexact_vec{vector_loss_tag}"
            if args.workspace_retrieval_exact_readout:
                retrieval_loss_tag = f"{args.workspace_retrieval_value_loss_weight:g}".replace(
                    ".", "p"
                )
                run_id += f"_retrievalexact_val{retrieval_loss_tag}"
            if args.workspace_attentional_cue_readout:
                run_id += "_attncue"
            if args.workspace_rule_feedback_update:
                run_id += "_rulefb"
            if args.workspace_compile_recurrence:
                run_id += "_compiledrecurrence"
            if args.workspace_gate_variant != "continuous" or args.workspace_train_scope == "gate":
                run_id += f"_gate{args.workspace_gate_variant}_{args.workspace_train_scope}"
            if args.workspace_gate_variant == "bistable":
                run_id += (
                    f"_sel{args.workspace_bistable_selection_scale:g}"
                    f"_noise{args.workspace_bistable_noise_scale:g}"
                    f"_grad{args.workspace_bistable_gradient_mode}"
                )
                if args.workspace_bistable_deterministic:
                    run_id += "_detgate"
            if args.workspace_bptt_horizon:
                run_id += f"_wbptt{args.workspace_bptt_horizon}"
            if args.workspace_reconsideration:
                threshold_tag = f"{args.workspace_reconsideration_surprise_threshold:g}".replace(
                    ".", "p"
                ).replace("-", "m")
                trigger_tag = {
                    "innovation": "innovation",
                    "random_rate_matched": "randommatched",
                    "prediction_error": "prederror",
                    "prediction_error_random_rate_matched": "prederrormatched",
                }[args.workspace_reconsideration_trigger]
                run_id += f"_reconsider{trigger_tag}{threshold_tag}"
            if args.workspace_no_selection:
                run_id += "_randomwrite"
            if args.workspace_reset_each_step:
                run_id += "_resetstep"
        if args.split_graph:
            run_id = f"{run_id}_splitgraph_{args.split_graph_variant.replace('+', '')}"
            if args.split_graph_backbone_only:
                run_id += "_backboneonly"
            if args.dnc_backward_trace:
                run_id += "_dncbacktrace"
            if args.dnc_read_variant != "cosine" or args.dnc_write_variant != "learned":
                run_id += f"_read-{args.dnc_read_variant}_write-{args.dnc_write_variant}"
            if args.dnc_read_variant == "relational-residual":
                run_id += f"_rscale{args.dnc_read_residual_scale:g}"
                run_id += f"_rmax{args.dnc_read_residual_max_ratio:g}"
            if args.dnc_write_variant == "kanerva-closed-form":
                run_id += f"_obsvar{args.dnc_write_observation_variance:g}"
            if args.dnc_link_sharpness != 1.0:
                run_id += f"_linksharp{args.dnc_link_sharpness:g}"
            if args.dnc_allocation_topk is not None:
                run_id += f"_allocK{args.dnc_allocation_topk}"
            if args.split_graph_combiner_mode == "controller":
                run_id = f"{run_id}_combctrl{args.split_graph_combiner_variant.replace('+', '')}"
        if args.workspace_parallel_dense:
            run_id += f"_wpdense{args.workspace_num_slots}s_k{args.workspace_block_index}"
        if args.modulation:
            run_id += f"_mod{''.join(args.mod_targets)}_b{''.join(map(str, args.mod_blocks))}_{args.mod_source}"
        if args.workspace_parallel_moe_feed:
            run_id += "_moefeed"
        if args.mod_route_code:
            run_id += "_routecode"
        _run_nm_arms = set(args.neuromod_combine)
        if args.neuromod != "off":
            _run_nm_arms.add(args.neuromod)
        if _run_nm_arms:
            run_id += f"_nm{'+'.join(sorted(_run_nm_arms))}_r{args.neuromod_range:g}"
        if args.neuromod_loss_outlier_gating:
            run_id += "_n3lossoutlier"
        if args.neuromod_prediction_error_gating:
            run_id += f"_n3prederr_b{args.neuromod_prediction_beta:g}"
        if args.eval_earlier_lessons:
            run_id += "_earlierlessons"
        if args.neuromod_retention_control:
            run_id += "_retentionctrl"
        if args.dnc_implementation == "optimized":
            run_id += "_optimizeddnc" if args.dnc_compile_memory else "_dncfastalloc"
        elif args.dnc_compile_memory:
            run_id += "_dnccompiled"
        if args.dataset_type != "graph":
            run_id = f"{run_id}_ds{args.dataset_type}"
        if args.dataset_type == "workspace-capability":
            run_id += f"_track{args.workspace_task_track}"
            if args.workspace_track_homogeneous_batches:
                run_id += "_trackbatch"
            if args.workspace_task_track in _dev_lexicon.STAGE3_TRACKS:
                run_id += f"_lex{args.workspace_lexicon_mode}"
                if args.workspace_task_track == "developmental_lexical":
                    run_id += f"_fam{args.workspace_lexical_family}"
                if args.workspace_lexical_unkeyed:
                    run_id += "_unkeyed"
            if args.workspace_slot_readout:
                run_id += "_slotptr"
            if args.workspace_lang_annotator_free:
                run_id += "_annfree"
            if args.workspace_lang_shuffled_context:
                run_id += "_shufctx"
            if args.workspace_lang_external:
                run_id += "_langext"
            if args.workspace_semantic_entity_count == 128:
                run_id += "_k128"
            if args.workspace_allocator:
                run_id += "_alloc"
            if args.workspace_autoadaptive_v3_compile_operators:
                run_id += "_v3compile"
            if args.workspace_task_track in (
                "all",
                "gnw_all",
                "new_all",
                "mixed_skill",
                "mixed_binding",
            ):
                run_id += "_mixedops6"
        if args.sgr_pred_loss_weight > 0:
            pred_weight_tag = f"{args.sgr_pred_loss_weight:g}".replace(".", "p")
            run_id += (
                f"_sgrpred{pred_weight_tag}"
                if args.dataset_type == "surprise-recall"
                else f"_inputpred{pred_weight_tag}"
            )
        if args.sgr_phase2_arm is not None:
            run_id += f"_sgrphase2-{args.sgr_phase2_arm}_{args.sgr_phase2_signal}"
            if args.sgr_gate_eval_override != "none":
                run_id += f"_gateeval-{args.sgr_gate_eval_override}"
        if args.sgr_dnc_write_salience:
            signal_tag = (
                args.sgr_phase2_signal
                if args.dataset_type == "surprise-recall"
                else "input-relative"
            )
            run_id += f"_sgrdncwrite-{signal_tag}"
        if args.sgr_workspace_write_salience:
            signal_tag = (
                args.sgr_phase2_signal
                if args.dataset_type == "surprise-recall"
                else "input-relative"
            )
            run_id += f"_sgrworkspacewrite-{signal_tag}"
        if args.workspace_reconsideration_trigger.startswith("prediction_error"):
            signal_tag = (
                args.sgr_phase2_signal
                if args.dataset_type == "surprise-recall"
                else "input-relative"
            )
            run_id += f"_sgrreconsider-{args.workspace_reconsideration_trigger}_{signal_tag}"
        if args.batch_size != BATCH_SIZE:
            run_id += f"_bs{args.batch_size}"
        if args.bf16:
            run_id += "_bf16"
        if args.workspace_length_bucket_microbatches > 1:
            run_id += f"_lb{args.workspace_length_bucket_microbatches}"
        if args.run_id_suffix:
            run_id = f"{run_id}_{args.run_id_suffix}"
        # Keep execution-path tags at the end so the filesystem-safe ID
        # retains them when long architecture/config names are shortened.
        if args.workspace_token_id_input:
            run_id += "_tokenidinput"
        if args.split_graph_activation_checkpointing:
            run_id += "_actckpt"
        if args.workspace_operation_diagnostics:
            run_id += "_opdiag"
        if args.eval_workspace_adaptive_bypass:
            run_id += "_adaptive-bypass"
        if args.activation_offload_to_cpu:
            run_id += f"_actoffloadcpu{args.activation_offload_cpu_budget_mb}m"
        if args.fp32:
            run_id += "_fp32"
        summary = run(
            beta_target=beta,
            run_id=run_id,
            seed=args.seed,
            resume_from=args.resume,
            controller=args.controller,  # v7
            beta_mode=args.beta_mode,
            total_steps=(args.total_steps if args.total_steps is not None else TOTAL_STEPS),
            checkpoint_every=(
                args.checkpoint_every if args.checkpoint_every is not None else CHECKPOINT_EVERY
            ),
            log_every=args.log_every,
            finite_check_interval=args.finite_check_interval,
            link_matrix_mode=args.link_matrix_mode,
            link_matrix_topk=args.link_matrix_topk,
            isolate_link_ablation=args.isolate_link_ablation,
            dynamic_n_mode=args.dynamic_n_mode,
            dynamic_n_floor=args.dynamic_n_floor,
            dynamic_n_ceiling=args.dynamic_n_ceiling,
            dynamic_n_trigger_frac=args.dynamic_n_trigger_frac,
            dynamic_n_cooldown_steps=args.dynamic_n_cooldown_steps,
            moe_enabled=args.moe,
            moe_diagnostics_enabled=args.moe_diagnostics,
            segment_diagnostics_enabled=args.segment_diagnostics,
            segment_diagnostics_every_step=args.segment_diagnostics_every_step,
            activation_offload_to_cpu=args.activation_offload_to_cpu,
            activation_offload_cpu_budget_mb=args.activation_offload_cpu_budget_mb,
            fp32=args.fp32,
            bf16=args.bf16,
            split_graph_moe_placement=args.moe_placement,
            split_graph_moe_backbone_block_isolation=args.moe_backbone_block_isolation,
            split_graph_moe_backbone_residual_scale=args.moe_backbone_residual_scale,
            moe_num_experts=args.moe_num_experts,
            moe_expert_dim=args.moe_expert_dim,
            moe_capacity_factor=args.moe_capacity_factor,
            moe_load_balance_alpha=args.moe_load_balance_alpha,
            moe_top_k=args.moe_top_k,
            split_graph_enabled=args.split_graph,
            split_graph_backbone_only=args.split_graph_backbone_only,
            split_graph_variant=args.split_graph_variant,
            split_graph_num_blocks=args.split_graph_num_blocks,
            split_graph_activation_checkpointing=args.split_graph_activation_checkpointing,
            split_graph_activation_checkpointing_min_seq_len=(
                args.split_graph_activation_checkpointing_min_seq_len
            ),
            split_graph_headdim=args.split_graph_headdim,
            split_graph_combine_reads=not args.split_graph_no_combine,
            split_graph_combiner_mode=args.split_graph_combiner_mode,
            split_graph_combiner_variant=args.split_graph_combiner_variant,
            split_graph_combiner_num_blocks=args.split_graph_combiner_num_blocks,
            workspace_enabled=args.workspace,
            workspace_num_slots=args.workspace_num_slots,
            workspace_adaptive_enabled=args.workspace_autoadaptive,
            workspace_adaptive_v2_enabled=args.workspace_autoadaptive_v2,
            workspace_adaptive_v2_num_skills=args.workspace_autoadaptive_v2_num_skills,
            workspace_adaptive_v2_mi_weight=args.workspace_autoadaptive_v2_mi_weight,
            workspace_adaptive_v3_enabled=args.workspace_autoadaptive_v3,
            workspace_adaptive_v4_enabled=args.workspace_autoadaptive_v4,
            workspace_adaptive_v3_rank=args.workspace_autoadaptive_v3_rank,
            workspace_adaptive_v3_distillation=args.workspace_autoadaptive_v3_distillation,
            workspace_adaptive_v3_teacher_weight=args.workspace_autoadaptive_v3_teacher_weight,
            workspace_adaptive_v3_teacher_anneal_steps=args.workspace_autoadaptive_v3_teacher_anneal_steps,
            workspace_adaptive_v3_teacher_min_weight=args.workspace_autoadaptive_v3_teacher_min_weight,
            workspace_adaptive_v3_teacher_accuracy_threshold=args.workspace_autoadaptive_v3_teacher_accuracy_threshold,
            workspace_adaptive_v3_feature_off_probability=args.workspace_autoadaptive_v3_feature_off_probability,
            workspace_adaptive_v3_feature_off_tracks=tuple(
                args.workspace_autoadaptive_v3_feature_off_tracks
            ),
            workspace_adaptive_v3_always_feature_off_tracks=tuple(
                args.workspace_autoadaptive_v3_always_feature_off_tracks
            ),
            workspace_adaptive_v3_holdout_tracks=tuple(
                args.workspace_autoadaptive_v3_holdout_tracks
            ),
            workspace_adaptive_v3_eval_episodes_per_track=args.workspace_autoadaptive_v3_eval_episodes_per_track,
            workspace_curriculum_eval_episodes_per_group=(
                args.workspace_curriculum_eval_episodes_per_group
            ),
            workspace_adaptive_v3_usage_floor_weight=args.workspace_autoadaptive_v3_usage_floor_weight,
            workspace_adaptive_v3_readback_consistency_weight=args.workspace_autoadaptive_v3_readback_consistency_weight,
            workspace_adaptive_v3_attention_temperature=(
                args.workspace_autoadaptive_v3_attention_temperature
            ),
            workspace_adaptive_v3_temperature_enabled=(
                args.workspace_autoadaptive_v3_temperature_binding
            ),
            workspace_adaptive_v3_straight_through_binding=(
                args.workspace_autoadaptive_v3_straight_through_binding
            ),
            workspace_adaptive_v3_entity_destinations=(
                args.workspace_autoadaptive_v3_entity_destinations
            ),
            workspace_adaptive_v3_split_context_norm=(
                args.workspace_autoadaptive_v3_split_context_norm
            ),
            workspace_adaptive_v3_use_backbone_context=(
                args.workspace_autoadaptive_v3_use_backbone_context
            ),
            workspace_adaptive_v3_teacher_forced_operator_outputs=(
                args.workspace_autoadaptive_v3_teacher_forced_operator_outputs
            ),
            workspace_adaptive_v3_class_balanced_operator_loss=(
                args.workspace_autoadaptive_v3_class_balanced_operator_loss
            ),
            workspace_adaptive_v3_compile_operators=(
                args.workspace_autoadaptive_v3_compile_operators
            ),
            workspace_adaptive_v3_learning_rate_scale=args.workspace_autoadaptive_v3_learning_rate_scale,
            workspace_adaptive_v3_logit_diagnostics=args.workspace_autoadaptive_v3_logit_diagnostics,
            workspace_compile_recurrence=args.workspace_compile_recurrence,
            workspace_token_id_input=args.workspace_token_id_input,
            workspace_entity_keyed_writes=args.workspace_entity_keyed_writes,
            workspace_semantic_entity_addressing=(args.workspace_semantic_entity_addressing),
            workspace_permutation_transactional=(args.workspace_permutation_transactional),
            workspace_key_match_threshold=args.workspace_key_match_threshold,
            workspace_no_selection=args.workspace_no_selection,
            workspace_reset_each_step=args.workspace_reset_each_step,
            workspace_train_mode=args.workspace_train_mode,
            workspace_train_scope=args.workspace_train_scope,
            workspace_gate_variant=args.workspace_gate_variant,
            workspace_bistable_selection_scale=args.workspace_bistable_selection_scale,
            workspace_bistable_noise_scale=args.workspace_bistable_noise_scale,
            workspace_bistable_gradient_mode=args.workspace_bistable_gradient_mode,
            workspace_bistable_debug=args.bistable_debug,
            workspace_bistable_anomaly_detection=args.bistable_anomaly_detection,
            workspace_bistable_anomaly_step=args.bistable_anomaly_step,
            workspace_bptt_horizon=args.workspace_bptt_horizon,
            workspace_reconsideration_enabled=args.workspace_reconsideration,
            workspace_reconsideration_surprise_threshold=(
                args.workspace_reconsideration_surprise_threshold
            ),
            workspace_reconsideration_trigger_mode=(args.workspace_reconsideration_trigger),
            workspace_write_to_kv=args.workspace_write_to_kv,
            workspace_kv_read_scale=args.workspace_kv_read_scale,
            workspace_bistable_deterministic=args.workspace_bistable_deterministic,
            workspace_stability_max_activation=args.workspace_stability_max_activation,
            eval_only=args.eval_only,
            eval_workspace_mode=args.eval_workspace_mode,
            eval_workspace_adaptive_bypass=args.eval_workspace_adaptive_bypass,
            eval_seed=args.eval_seed,
            dnc_read_variant=args.dnc_read_variant,
            dnc_read_residual_scale=args.dnc_read_residual_scale,
            dnc_read_residual_max_ratio=args.dnc_read_residual_max_ratio,
            dnc_write_variant=args.dnc_write_variant,
            dnc_write_observation_variance=args.dnc_write_observation_variance,
            dnc_link_sharpness=args.dnc_link_sharpness,
            dnc_allocation_topk=args.dnc_allocation_topk,
            dnc_implementation=args.dnc_implementation,
            memory_type=args.memory_type,
            memory_heads=args.memory_heads,
            memory_dk=args.memory_dk,
            memory_dv=args.memory_dv,
            memory_read_lag=args.memory_read_lag,
            memory_inter_layer_read=args.memory_inter_layer_read,
            memory_inter_layer_read_every_block=args.memory_inter_layer_read_every_block,
            memory_inter_layer_read_scale=args.memory_inter_layer_read_scale,
            memory_topk=args.memory_topk,
            memory_position=args.memory_position,
            delta_gate=args.delta_gate,
            delta_chunk=args.delta_chunk,
            delta_use_fla=args.delta_use_fla,
            dnc_compile_memory=args.dnc_compile_memory,
            dnc_backward_trace=args.dnc_backward_trace,
            dnc_backward_trace_step=args.dnc_backward_trace_step,
            split_graph_numeric_trace_step=args.split_graph_numeric_trace_step,
            split_graph_numeric_trace_on_error=args.split_graph_numeric_trace_on_error,
            dataset_type=args.dataset_type,
            dataset_link=args.dataset_link,
            test_dataset_link=args.test_dataset_link,
            workspace_task_track=args.workspace_task_track,
            workspace_track_homogeneous_batches=(args.workspace_track_homogeneous_batches),
            workspace_semantic_state_diagnostics=args.workspace_semantic_state_diagnostics,
            workspace_state_diagnostic_max_events=args.workspace_state_diagnostic_max_events,
            workspace_state_loss_weight=args.workspace_state_loss_weight,
            workspace_nth_farthest_exact_readout=args.workspace_nth_farthest_exact_readout,
            workspace_nth_farthest_vector_loss_weight=args.workspace_nth_farthest_vector_loss_weight,
            workspace_retrieval_exact_readout=args.workspace_retrieval_exact_readout,
            workspace_retrieval_value_loss_weight=args.workspace_retrieval_value_loss_weight,
            workspace_key_value_loss_weight=args.workspace_key_value_loss_weight,
            language_induction_binding_loss_weight=args.language_induction_binding_loss_weight,
            workspace_operation_executor=args.workspace_operation_executor,
            workspace_operation_diagnostics=args.workspace_operation_diagnostics,
            workspace_exact_value_comparison=args.workspace_exact_value_comparison,
            workspace_exact_selection=args.workspace_exact_selection,
            workspace_rule_feedback_update=args.workspace_rule_feedback_update,
            workspace_sparse_recurrence=args.workspace_sparse_recurrence,
            workspace_parallel_scan=args.workspace_parallel_scan,
            workspace_attentional_item_memory=args.workspace_attentional_item_memory,
            workspace_attentional_cue_readout=args.workspace_attentional_cue_readout,
            workspace_no_report_confidence_readout=args.workspace_no_report_confidence_readout,
            workspace_masked_prime_trace=args.workspace_masked_prime_trace,
            workspace_functional_signature_diagnostics=(
                args.workspace_functional_signature_diagnostics
            ),
            workspace_gnw_balanced_eval_episodes_per_cell=(
                args.workspace_gnw_balanced_eval_per_cell
            ),
            prepared_dataset=prepared_dataset,
            ogs_weights=tuple(args.ogs_weights),
            batch_size=args.batch_size,
            workspace_length_bucket_microbatches=(args.workspace_length_bucket_microbatches),
            sgr_prediction_loss_weight=args.sgr_pred_loss_weight,
            sgr_prediction_eval_episodes=args.sgr_pred_eval_episodes,
            sgr_phase2_arm=args.sgr_phase2_arm,
            sgr_phase2_signal=args.sgr_phase2_signal,
            sgr_gate_eval_override=args.sgr_gate_eval_override,
            sgr_dnc_write_salience=args.sgr_dnc_write_salience,
            sgr_workspace_write_salience=args.sgr_workspace_write_salience,
            workspace_teacher_forced_answers=args.workspace_teacher_forced_answers,
            workspace_generation_eval=args.workspace_generation_eval,
            workspace_progression_eval_only=args.workspace_progression_eval_only,
            workspace_eval_samples_per_group=args.workspace_eval_samples_per_group,
            workspace_scheduled_sampling=args.workspace_scheduled_sampling,
            workspace_scheduled_sampling_steps=args.workspace_scheduled_sampling_steps,
            init_from=args.init_from,
            workspace_lexicon_mode=args.workspace_lexicon_mode,
            workspace_lexical_family=args.workspace_lexical_family,
            workspace_lexical_unkeyed=args.workspace_lexical_unkeyed,
            workspace_slot_readout=args.workspace_slot_readout,
            workspace_semantic_entity_count=args.workspace_semantic_entity_count,
            workspace_allocator=args.workspace_allocator,
            workspace_allocator_anneal_steps=args.workspace_allocator_anneal_steps,
            workspace_allocator_label_addresses_only=args.workspace_allocator_label_addresses_only,
            workspace_parallel_dense=args.workspace_parallel_dense,
            workspace_block_index=args.workspace_block_index,
            workspace_key_dim=args.workspace_key_dim,
            workspace_scan_chunk=args.workspace_scan_chunk,
            modulation_enabled=args.modulation,
            modulation_targets=tuple(args.mod_targets),
            modulation_blocks=tuple(args.mod_blocks),
            modulation_source=args.mod_source,
            modulation_rank=args.mod_rank,
            modulation_alphas={
                "dt": args.mod_alpha_dt,
                "a": args.mod_alpha_a,
                "B": args.mod_alpha_B,
                "C": args.mod_alpha_C,
                "D": args.mod_alpha_D,
            },
            modulation_lambda=args.mod_lambda,
            modulation_temporal_lambda=args.mod_temporal_lambda,
            modulation_responsiveness_max_log_gain=(
                args.mod_responsiveness_max_log_gain
            ),
            modulation_responsiveness_lambda=args.mod_responsiveness_lambda,
            modulation_lr_scale=args.mod_lr_scale,
            workspace_probe_loss_weight=args.workspace_probe_loss_weight,
            workspace_lr_scale=args.workspace_lr_scale,
            neuromod=args.neuromod,
            neuromod_range=args.neuromod_range,
            neuromod_every=args.neuromod_every,
            neuromod_slew=args.neuromod_slew,
            neuromod_clip_rate_threshold=args.neuromod_clip_rate_threshold,
            neuromod_groups=tuple(args.neuromod_groups),
            neuromod_seed=args.neuromod_seed,
            neuromod_consolidation_lambda=args.neuromod_consolidation_lambda,
            neuromod_loss_outlier_gating=args.neuromod_loss_outlier_gating,
            neuromod_prediction_error_gating=args.neuromod_prediction_error_gating,
            neuromod_gate_kappa=args.neuromod_gate_kappa,
            neuromod_prediction_beta=args.neuromod_prediction_beta,
            neuromod_combine=tuple(args.neuromod_combine),
            eval_earlier_lessons=args.eval_earlier_lessons,
            neuromod_retention_control=args.neuromod_retention_control,
            modulation_alpha_warmup_steps=args.mod_alpha_warmup_steps,
            workspace_parallel_moe_feed=args.workspace_parallel_moe_feed,
            modulation_route_code=args.mod_route_code,
            eval_modulation_mode=args.eval_modulation_mode,
        )
        all_summaries.append(summary)

    print("\n===== Sweep summary (this process) =====")
    for s in all_summaries:
        print(s)

    # Per-process partial summary - when running one beta per process, each
    # writes its own file; merge them by hand (or a short follow-up script)
    # once all processes finish. Only the no-arg (full sequential) path
    # produces a complete combined summary in one file.
    summary_suffix = "_".join(f"b{b}".replace(".", "p") for b in betas_to_run)
    summary_path = os.path.join(LOG_DIR, f"gate_sweep_summary_{summary_suffix}.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_summaries[0].keys()))
        w.writeheader()
        for s in all_summaries:
            w.writerow(s)
    print(f"\nWrote summary to {summary_path}")
