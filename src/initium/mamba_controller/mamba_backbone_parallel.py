"""
file: mamba_backbone_parallel.py

Alternate Phase 3, Step 2, Option 5 ("split the compute graph, don't try to
parallelize the addressing itself") -- see Experiment-Roadmap.md.

This module implements ONLY the "(a) Mamba backbone" half of the Option 5
split: a stack of Mamba (v1) or Mamba-2 blocks driven over the WHOLE
sequence at once via each block's own native, library-provided forward()
(the fast, parallel-scan / SSD path), with NO per-timestep interleaving of
memory reads.

This is a deliberate, much simpler sibling to mamba_controller.py's
MambaControllerCell/Block/Wrapper (Alternative Phase 3, Step 1). That file
had to hand-roll a BPTT-safe manual step() specifically because the DNC's
per-timestep interleaving loop needed to call the controller one token at a
time while chaining (conv_state, ssm_state) through a Python loop under
full backprop, and mamba_ssm's own .step() mutates its state tensors
in-place (fatal for BPTT -- see that file's module docstring for the full
diagnosis).

Option 5's entire point is to remove that constraint for the backbone: since
this backbone's per-token computation has NO dependency on M_{t-1} (the
memory's state at the previous timestep) -- it only ever consumes the raw
input sequence X, never a read vector -- there is nothing forcing it into a
sequential Python loop. It can therefore call mamba_ssm's OWN whole-sequence
forward() directly, which already uses the fast parallel selective-scan
(Mamba-1) or the chunked, matmul-based SSD algorithm (Mamba-2, Dao & Gu
2024) -- no custom step function, no in-place-op workaround needed, because
nothing here is chained through a live memory-state Python loop.

The other half of the Option 5 split -- the "genuinely sequential, but much
smaller and cheaper, memory read/write/addressing step" that consumes this
backbone's parallel output as an input stream -- lives in
split_graph_dnc.py, not here. This file only produces H = backbone(X); it
has no notion of DNC, Memory, or read vectors at all, by design (see
Concept 6 / LB-9's caution about structural-vs-functional separation --
keeping this file's API surface structurally incapable of touching memory
state is a guarantee, not just a convention).

Supports two variants, both from the mamba-ssm package (per the roadmap's
"add Mamba-2 first if Option 5 needs it, otherwise Mamba-1 is already
implemented" instruction -- Option 5 benefits directly from Mamba-2's own
SSD chunked-scan algorithm, since that algorithm is specifically optimized
for exactly the "process the whole sequence at once" call pattern Option 5
newly unlocks for the backbone -- see the SSD paper, Sections 6 and 9.3,
already in corpus):

  - "mamba1": mamba_ssm.modules.mamba_simple.Mamba
  - "mamba2": mamba_ssm.modules.mamba2.Mamba2

Both are used exactly as their own package intends (whole-sequence
forward(hidden_states) call, batch_first (B, L, D) tensors) -- this file
does not reimplement or bypass anything of either class, unlike
mamba_controller.py's cell.

NOTE on Mamba2 kwargs: mamba_ssm's Mamba2 additionally requires `headdim`
(d_model must be divisible by it -- SSD paper's own convention is
head_dim in {64, 128}). This has no analogue in Mamba-1 and is therefore
a new, Mamba2-only constructor argument here, same pattern as
mamba_d_state/mamba_d_conv/mamba_expand having no LSTM analogue in
mamba_controller.py.
"""

from __future__ import annotations

import os as _os
from typing import cast

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from initium.mamba_controller.numerical_stability import limit_mixer_residual_rms
from initium.MoE.moe_layer import MoEBlock
from initium.workspace.broadcast import WorkspaceBroadcast
from initium.workspace.parallel_moe_broadcast import ParallelMoEWorkspaceBroadcast

try:
    from einops import rearrange
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except ImportError:  # pragma: no cover - optional CUDA extension
    rearrange = None
    selective_scan_fn = None

_MAMBA1_IMPORT_ERROR: str | None
_MAMBA2_IMPORT_ERROR: str | None
_MAMBA3_IMPORT_ERROR: str | None

try:
    from mamba_ssm.modules.mamba_simple import Mamba as Mamba1
except ImportError as _mamba1_err:  # pragma: no cover - environment-dependent
    Mamba1 = None
    _MAMBA1_IMPORT_ERROR = (
        "mamba_backbone_parallel.py requires the `mamba-ssm` package for "
        f"variant='mamba1'. Original import error: {_mamba1_err}"
    )
else:
    _MAMBA1_IMPORT_ERROR = None

try:
    from mamba_ssm.modules.mamba2 import Mamba2
except ImportError as _mamba2_err:  # pragma: no cover - environment-dependent
    Mamba2 = None
    _MAMBA2_IMPORT_ERROR = (
        "mamba_backbone_parallel.py requires the `mamba-ssm` package "
        "(with Mamba-2 support -- mamba_ssm.modules.mamba2.Mamba2) for "
        f"variant='mamba2'. Original import error: {_mamba2_err}"
    )
else:
    _MAMBA2_IMPORT_ERROR = None

try:
    from mamba_ssm.modules.mamba3 import Mamba3
except ImportError as _mamba3_err:  # pragma: no cover - environment-dependent
    Mamba3 = None
    _MAMBA3_IMPORT_ERROR = (
        "mamba_backbone_parallel.py: variant='mamba3' needs mamba-ssm installed from GitHub main "
        f"(Mamba3 is not in the v2.3.1 wheel). Original import error: {_mamba3_err}"
    )
else:
    _MAMBA3_IMPORT_ERROR = None

# bf16 (the repo's own precision) when the GPU supports it; otherwise the fp32-under-fp16-autocast trick.
_MAMBA3_BF16_OK = (
    torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] >= 8
    and _os.environ.get("MAMBA3_FORCE_FP32", "0") != "1"
)


def _require_variant(variant: str) -> None:
    if variant == "mamba1" and Mamba1 is None:
        raise ImportError(_MAMBA1_IMPORT_ERROR)
    if variant == "mamba2" and Mamba2 is None:
        raise ImportError(_MAMBA2_IMPORT_ERROR)
    if variant == "mamba3" and Mamba3 is None:
        raise ImportError(_MAMBA3_IMPORT_ERROR)
    if variant not in ("mamba1", "mamba2", "mamba3"):
        raise ValueError(
            f"mamba_backbone_parallel: unknown variant {variant!r}, expected 'mamba1' or 'mamba2'."
        )


class _ParallelBlock(nn.Module):
    """Pre-norm residual wrapper around one whole-sequence Mamba block,
    mirroring mamba_ssm's own Block (Add -> LN -> Mixer) and
    mamba_controller.py's MambaControllerBlock, but calling the mixer's own
    forward() over the full (B, L, D) sequence at once instead of a
    per-timestep step(). No custom state threading of any kind -- the
    mixer manages its own internal scan/chunking entirely within this one
    call.
    """

    def __init__(
        self,
        d_model: int,
        variant: str,
        mamba_kwargs: dict,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        sgr_delta_error_gating: bool = False,
    ):
        super().__init__()
        _require_variant(variant)
        self.norm = nn.LayerNorm(d_model, device=device, dtype=dtype)
        self.variant = variant
        self.sgr_delta_error_gating = bool(sgr_delta_error_gating)
        self.error_to_delta = None
        if self.sgr_delta_error_gating:
            if variant != "mamba1":
                raise ValueError("SGR delta-error gating currently supports only Mamba-1")
            inner_size = int(d_model * mamba_kwargs.get("expand", 2))
            self.error_to_delta = nn.Linear(1, inner_size, bias=False, device=device, dtype=dtype)
            nn.init.zeros_(self.error_to_delta.weight)
        if variant == "mamba3":
            self.mixer = Mamba3(d_model=d_model, device=device, dtype=dtype, **mamba_kwargs)
        elif variant == "mamba1":
            self.mixer = Mamba1(d_model=d_model, device=device, dtype=dtype, **mamba_kwargs)
        else:
            self.mixer = Mamba2(d_model=d_model, device=device, dtype=dtype, **mamba_kwargs)

    def forward(
        self, x: torch.Tensor, *, prediction_error: torch.Tensor | None = None
    ) -> torch.Tensor:
        # x: (B, L, D). mamba_ssm's own forward() handles the whole
        # sequence's parallel scan / SSD chunked-scan internally -- this is
        # the entire mechanism that makes Option 5 different from
        # mamba_controller.py: one call per block, not one call per DNC
        # timestep.
        #
        # FIX (chronic grad_norm nan under fp16 AMP, Mamba-2 variant only in
        # practice but applied to both for symmetry): same wrapper trick
        # already used by mamba_controller.py's MambaControllerCell.step()
        # and mamba2_controller.py's Mamba2ControllerCell.step() -- force
        # this call to run in real fp32, outside ambient fp16 autocast,
        # rather than reimplementing the mixer's internal math by hand the
        # way those cells do for their own per-timestep step(). Unlike those
        # cells, self.mixer here is the library's own whole-sequence
        # forward() (that's the entire point of the parallel backbone), so
        # we can't insert clamps mid-computation the way step() does --
        # instead we just deny it fp16 entirely. Mamba-2's SSD algorithm
        # computes exp() of a cumulative sum of (dt * A) over a whole chunk
        # (paper Section 6, Listing 1's segsum), which is far more prone to
        # fp16 underflow/overflow than Mamba-1's fused selective-scan
        # kernel -- this is the direct cause of the amp_scale-collapse-to-
        # 0.0 pattern observed in mamba2-backbone split-graph runs that
        # mamba1-backbone runs didn't show. Costs some speed relative to
        # running under fp16 (this block no longer benefits from tensor-core
        # fp16 matmuls), but matches every other Mamba SSM computation path
        # in this project, all of which already force fp32 for this reason.
        if prediction_error is not None:
            return self.forward_with_prediction_error(x, prediction_error)
        numeric_observer = getattr(self, "_initium_forward_numeric_observer", None)
        if (
            self.variant == "mamba3"
            and _MAMBA3_BF16_OK
            and torch.is_autocast_enabled(device_type=x.device.type)
        ):
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=True):
                normed = self.norm(x.float()).to(torch.bfloat16)
                if numeric_observer is not None:
                    numeric_observer("normalized_input", normed)
                out = self.mixer(normed)
        else:
            with torch.autocast(device_type=x.device.type, enabled=False):
                normed = self.norm(x.float())
                if numeric_observer is not None:
                    numeric_observer("normalized_input", normed)
                out = self.mixer(normed)
        if numeric_observer is not None:
            numeric_observer("mixer_output", out)
            numeric_observer("residual_branch_before_rms_limit", out)
        # Keep the residual stream in fp32. Mamba's mixer runs outside
        # autocast and can produce values beyond fp16's finite range; casting
        # its output back to an autocast fp16 input can turn a finite mixer
        # result into inf before the next block or the final normalization.
        residual = limit_mixer_residual_rms(out)
        if numeric_observer is not None:
            numeric_observer("residual_branch_after_rms_limit", residual)
        result = x.float() + residual
        if numeric_observer is not None:
            numeric_observer("residual_output", result)
        return result

    def forward_with_prediction_error(
        self, x: torch.Tensor, prediction_error: torch.Tensor
    ) -> torch.Tensor:
        """Run Mamba-1's selective scan with an inter-layer error term on Δ.

        The injected scalar is transformed into a per-channel additive bias
        on the pre-softplus Δ projection. The zero-initialized projection
        makes the initial forward function equal to the ordinary block. This
        intentionally uses the unfused selective-scan path because the fused
        Mamba-1 kernel does not expose a per-position Δ override.
        """
        if self.variant != "mamba1" or self.error_to_delta is None:
            raise RuntimeError("prediction-error injection requires a configured Mamba-1 block")
        if rearrange is None or selective_scan_fn is None:
            raise RuntimeError(
                "SGR delta-error gating requires einops and mamba_ssm's selective_scan_fn"
            )
        if prediction_error.ndim != 2 or prediction_error.shape != x.shape[:2]:
            raise ValueError("prediction_error must have shape (batch, sequence)")

        numeric_observer = getattr(self, "_initium_forward_numeric_observer", None)
        with torch.autocast(device_type=x.device.type, enabled=False):
            normed = self.norm(x.float())
            mixer = self.mixer
            batch, sequence, _ = normed.shape
            xz = mixer.in_proj(normed).transpose(1, 2)
            x_branch, z = xz.chunk(2, dim=1)
            x_branch = mixer.act(mixer.conv1d(x_branch)[..., :sequence])
            projected = mixer.x_proj(rearrange(x_branch, "b d l -> (b l) d"))
            dt_low_rank, B, C = torch.split(
                projected, [mixer.dt_rank, mixer.d_state, mixer.d_state], dim=-1
            )
            dt = mixer.dt_proj.weight @ dt_low_rank.transpose(0, 1)
            dt = rearrange(dt, "d (b l) -> b d l", b=batch, l=sequence)
            error_bias = self.error_to_delta(prediction_error.float().unsqueeze(-1))
            dt = dt + error_bias.transpose(1, 2).to(dtype=dt.dtype)
            B = rearrange(B, "(b l) n -> b n l", b=batch, l=sequence).contiguous()
            C = rearrange(C, "(b l) n -> b n l", b=batch, l=sequence).contiguous()
            A = -torch.exp(mixer.A_log.float())
            if numeric_observer is not None:
                numeric_observer("delta_pre_softplus", dt)
                numeric_observer("prediction_error", prediction_error)
            y = selective_scan_fn(
                x_branch,
                dt,
                A,
                B,
                C,
                mixer.D.float(),
                z=z,
                delta_bias=mixer.dt_proj.bias.float(),
                delta_softplus=True,
            )
            y = rearrange(y, "b d l -> b l d")
            mixer_output = torch.nn.functional.linear(
                y,
                mixer.out_proj.weight.float(),
                None if mixer.out_proj.bias is None else mixer.out_proj.bias.float(),
            )
        # Match the standard block path: retain fp32 residual state rather
        # than narrowing a potentially large mixer output to the input dtype.
        residual = limit_mixer_residual_rms(mixer_output)
        if numeric_observer is not None:
            numeric_observer("mixer_output", mixer_output)
            numeric_observer("residual_branch_after_rms_limit", residual)
        return x.float() + residual

    def forward_modulated(self, x: torch.Tensor, mod: dict):
        """Mamba-1 block with per-token modulation (values pre-scaled by ModulationHead).

        mod keys (optional): dt (B,L,d_inner) log-mult; a (B,L) log-mult (scalar A-scale);
        B, C (B,L,d_state) and D (B,L,d_inner) additive offsets. All-zero mod == normal block.
        """
        if self.variant != "mamba1" or rearrange is None or selective_scan_fn is None:
            raise RuntimeError("modulated blocks require Mamba-1 with einops and selective_scan_fn")
        _F = torch.nn.functional
        with torch.autocast(device_type=x.device.type, enabled=False):
            mixer = self.mixer
            normed = self.norm(x.float())
            batch, seq, _ = normed.shape
            xb, z = mixer.in_proj(normed).transpose(1, 2).chunk(2, dim=1)
            xb = mixer.act(mixer.conv1d(xb)[..., :seq])
            dtl, Bm, Cm = torch.split(
                mixer.x_proj(rearrange(xb, "b d l -> (b l) d")),
                [mixer.dt_rank, mixer.d_state, mixer.d_state],
                dim=-1,
            )
            dt = rearrange(
                mixer.dt_proj.weight @ dtl.transpose(0, 1), "d (b l) -> b d l", b=batch, l=seq
            )
            dt = _F.softplus(dt + mixer.dt_proj.bias.float().view(1, -1, 1))
            dt_base = dt
            Bm = rearrange(Bm, "(b l) n -> b n l", b=batch, l=seq)
            Cm = rearrange(Cm, "(b l) n -> b n l", b=batch, l=seq)
            if mod.get("dt") is not None:
                dt_scale = torch.exp(mod["dt"])
                dt = dt * dt_scale.transpose(1, 2)
            else:
                dt_scale = None
            if mod.get("a") is not None:
                a_scale = torch.exp(mod["a"])
                s = a_scale.unsqueeze(1)  # (b,1,l): A_bar=exp(s*dt*A), B_bar=dt*B unchanged
                dt = dt * s
                Bm = Bm / s
            else:
                a_scale = None
            if mod.get("B") is not None:
                B_scale = 1 + mod["B"]
                Bm = Bm * B_scale.transpose(1, 2)
            else:
                B_scale = None
            if mod.get("C") is not None:
                C_scale = 1 + mod["C"]
                Cm = Cm * C_scale.transpose(1, 2)
            else:
                C_scale = None
            dt = dt.clamp(1e-6, 100.0).contiguous()
            Bm, Cm = Bm.contiguous(), Cm.contiguous()
            A = -torch.exp(mixer.A_log.float())
            if mod.get("D") is not None:
                D_scale = 1 + mod["D"]
                y, last = selective_scan_fn(
                    xb,
                    dt,
                    A,
                    Bm,
                    Cm,
                    None,
                    z=None,
                    delta_bias=None,
                    delta_softplus=False,
                    return_last_state=True,
                )
                y = (y + mixer.D.float().view(1, -1, 1) * D_scale.transpose(1, 2) * xb) * _F.silu(z)
            else:
                D_scale = None
                y, last = selective_scan_fn(
                    xb,
                    dt,
                    A,
                    Bm,
                    Cm,
                    mixer.D.float(),
                    z=z,
                    delta_bias=None,
                    delta_softplus=False,
                    return_last_state=True,
                )
            y = rearrange(y, "b d l -> b l d")
            out = _F.linear(
                y,
                mixer.out_proj.weight.float(),
                None if mixer.out_proj.bias is None else mixer.out_proj.bias.float(),
            )
        result = x.float() + limit_mixer_residual_rms(out)
        stats = {
            "last_state_norm": last.detach().float().flatten(1).norm(dim=1).mean(),
            "eff_dt_mean": dt.detach().mean(),
            "output_absmax": result.detach().abs().max(),
        }
        effective_dt_scale = dt.detach() / dt_base.detach().clamp_min(1e-6)
        effective_dt_scale = effective_dt_scale.transpose(1, 2)
        effective_B_scale = torch.ones_like(Bm.transpose(1, 2))
        if B_scale is not None:
            effective_B_scale = effective_B_scale * B_scale
        if a_scale is not None:
            effective_B_scale = effective_B_scale / a_scale.unsqueeze(-1)
        for target, scale in (
            ("dt", effective_dt_scale),
            ("a", a_scale),
            ("B", effective_B_scale if B_scale is not None or a_scale is not None else None),
            ("C", C_scale),
            ("D", D_scale),
        ):
            if scale is not None:
                scale = scale.detach().float()
                stats[f"{target}_scale_mean"] = scale.mean()
                stats[f"{target}_scale_rms"] = scale.square().mean().sqrt()
                stats[f"{target}_scale_min"] = scale.min()
                stats[f"{target}_scale_max"] = scale.max()
        return result, stats


class MambaBackboneParallel(nn.Module):
    """Stack of `num_blocks` whole-sequence Mamba blocks. Pure sequence-to-
    sequence map (B, L, in_dim) -> (B, L, d_model), with NO awareness of
    DNC, Memory, or read vectors -- see module docstring.

    variant: "mamba1" (mamba_ssm.modules.mamba_simple.Mamba, default
        Mamba-1 hyperparameters d_state=16/d_conv=4/expand=2, this
        project's original Alternate-Phase-3 choice) or "mamba2"
        (mamba_ssm.modules.mamba2.Mamba2, needs `headdim` in addition;
        default 64, matching the SSD paper's own convention of head_dim in
        {64, 128}).
    """

    def __init__(
        self,
        in_dim: int,
        d_model: int,
        num_blocks: int = 2,
        variant: str = "mamba1",
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,  # mamba2-only
        moe_enabled: bool = False,
        moe_num_experts: int = 8,
        moe_expert_dim: int | None = None,
        moe_top_k: int = 1,
        moe_capacity_factor: float = 1.5,
        moe_load_balance_alpha: float = 0.01,
        moe_residual_scale: float = 1.0,
        moe_block_isolation: int | None = None,
        moe_active_blocks: tuple[int, ...] | None = None,
        workspace_broadcast_blocks: tuple[int, ...] = (),
        workspace_broadcast_update_mode: str = "recurrent",
        workspace_broadcast_slots: int = 0,
        workspace_broadcast_key_dim: int = 64,
        workspace_broadcast_chunk: int = 32,
        workspace_broadcast_write_topk: int = 2,
        workspace_broadcast_compile_recurrence: bool = False,
        workspace_broadcast_training_diagnostics: bool = False,
        activation_checkpointing: bool = False,
        sgr_delta_error_gating: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        _require_variant(variant)
        self.variant = variant
        self.input_dim = int(in_dim)
        self.d_model = d_model
        self.moe_enabled = moe_enabled
        self.activation_checkpointing = bool(activation_checkpointing)
        self.moe_blocks: nn.ModuleList | None = None
        self.workspace_broadcast_blocks = tuple(int(i) for i in workspace_broadcast_blocks)
        self.workspace_broadcast_training_diagnostics = bool(
            workspace_broadcast_training_diagnostics
        )
        if workspace_broadcast_update_mode not in ("recurrent", "parallel_affine"):
            raise ValueError("workspace broadcast update mode must be recurrent or parallel_affine")
        if (
            workspace_broadcast_compile_recurrence
            and workspace_broadcast_update_mode != "recurrent"
        ):
            raise ValueError("compiled recurrence applies only to recurrent MoE workspace updates")
        if any(i < 0 or i >= num_blocks for i in self.workspace_broadcast_blocks):
            raise ValueError("workspace broadcast block index is outside the backbone")
        if self.workspace_broadcast_blocks and (not moe_enabled or workspace_broadcast_slots < 1):
            raise ValueError("workspace broadcast blocks require MoE and positive workspace slots")
        self.workspace_broadcast: WorkspaceBroadcast | ParallelMoEWorkspaceBroadcast | None
        if self.workspace_broadcast_blocks and workspace_broadcast_update_mode == "parallel_affine":
            self.workspace_broadcast = ParallelMoEWorkspaceBroadcast(
                d_model,
                moe_num_experts,
                workspace_broadcast_slots,
                key_dim=workspace_broadcast_key_dim,
                chunk=workspace_broadcast_chunk,
                write_topk=workspace_broadcast_write_topk,
            )
        elif self.workspace_broadcast_blocks:
            self.workspace_broadcast = WorkspaceBroadcast(
                d_model,
                moe_num_experts,
                workspace_broadcast_slots,
                compile_recurrence=workspace_broadcast_compile_recurrence,
            )
        else:
            self.workspace_broadcast = None
        self.last_workspace_broadcast_diagnostics: dict[str, torch.Tensor] = {}
        if moe_block_isolation is not None and not 0 <= moe_block_isolation < num_blocks:
            raise ValueError(
                f"moe_block_isolation={moe_block_isolation} is outside "
                f"the configured backbone block range [0, {num_blocks - 1}]"
            )

        # Same role as MambaControllerWrapper's in_adapter: DNC's raw
        # per-timestep input (input_size) generally differs from
        # hidden_size/d_model. Unlike the interleaved wrapper, this is
        # applied to the WHOLE sequence at once (a single
        # (B, L, in_dim) -> (B, L, d_model) matmul), not per-timestep.
        self.in_adapter: nn.Module = (
            nn.Identity()
            if in_dim == d_model
            else nn.Linear(in_dim, d_model, device=device, dtype=dtype)
        )

        mamba_kwargs = dict(d_state=d_state, d_conv=d_conv, expand=expand)
        if variant == "mamba2":
            mamba_kwargs["headdim"] = headdim
        if variant == "mamba3":
            mamba_kwargs["headdim"] = headdim
            mamba_kwargs["chunk_size"] = (
                64 if _MAMBA3_BF16_OK else 32
            )  # repo: 64 bf16 / 32 otherwise

        self.blocks = nn.ModuleList(
            [
                _ParallelBlock(
                    d_model,
                    variant,
                    mamba_kwargs,
                    device=device,
                    dtype=dtype,
                    sgr_delta_error_gating=sgr_delta_error_gating and i == 1,
                )
                for i in range(num_blocks)
            ]
        )
        # Match the standard pre-norm SSM stack contract: normalize the
        # residual stream after the final mixer before exposing features to
        # downstream modules. This is deliberately non-affine, so activation
        # scale cannot be relearned to an unsafe range and existing checkpoint
        # state dicts remain load-compatible (no parameters or buffers).
        self.output_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        if moe_enabled:
            active_blocks = (
                set(range(num_blocks))
                if moe_active_blocks is None
                else {int(i) for i in moe_active_blocks}
            )
            if any(i < 0 or i >= num_blocks for i in active_blocks):
                raise ValueError("active MoE block index is outside the backbone")
            self.moe_blocks = nn.ModuleList(
                [
                    (
                        MoEBlock(
                            d_model,
                            num_experts=moe_num_experts,
                            expert_dim=moe_expert_dim,
                            top_k=moe_top_k,
                            capacity_factor=moe_capacity_factor,
                            load_balance_alpha=moe_load_balance_alpha,
                            residual_scale=moe_residual_scale,
                            device=device,
                            dtype=dtype,
                        )
                        if (
                            (moe_active_blocks is not None and i in active_blocks)
                            or (
                                moe_active_blocks is None
                                and (moe_block_isolation is None or i == moe_block_isolation)
                            )
                        )
                        else nn.Identity()
                    )
                    for i in range(num_blocks)
                ]
            )

    def _run_block(
        self,
        block: nn.Module,
        *args: torch.Tensor,
        **kwargs: torch.Tensor,
    ) -> torch.Tensor:
        # Numeric observers are intentionally not replayed during backward's
        # recomputation; keep their instrumented passes eager and single-shot.
        has_numeric_observer = getattr(block, "_initium_forward_numeric_observer", None) is not None
        if (
            self.activation_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and not has_numeric_observer
        ):
            function = block if not kwargs else lambda *inputs: block(*inputs, **kwargs)
            return checkpoint(
                function,
                *args,
                use_reentrant=False,
                preserve_rng_state=True,
            )
        return block(*args, **kwargs)

    def _adapt_input(
        self,
        x: torch.Tensor,
        *,
        input_token_ids: torch.Tensor | None = None,
        input_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_token_ids is None:
            return self.in_adapter(x)
        if input_token_ids.ndim != 2:
            raise ValueError("input_token_ids must have shape (batch, time)")
        if input_valid_mask is None:
            input_valid_mask = input_token_ids.ne(0)
        if input_valid_mask.shape != input_token_ids.shape:
            raise ValueError("input_valid_mask must match input_token_ids")
        if isinstance(self.in_adapter, nn.Identity):
            # There is no projection to turn into a gather when in_dim ==
            # d_model; materialize the one-hot values only for this degenerate
            # configuration, preserving the public input feature shape.
            encoded = torch.nn.functional.one_hot(input_token_ids, num_classes=self.input_dim).to(
                dtype=torch.float32
            )
            return encoded.masked_fill(~input_valid_mask.unsqueeze(-1), 0)
        if not isinstance(self.in_adapter, nn.Linear):
            raise RuntimeError("token-ID input requires a Linear or Identity input adapter")

        # Linear(one_hot(id), W, b) == embedding(id, W.T) + b. Cast weights
        # exactly as autocast would cast the Linear operands; this avoids
        # materializing the one-hot sequence while keeping the same parameters.
        weight = self.in_adapter.weight
        bias_parameter = self.in_adapter.bias
        bias_value: torch.Tensor | None = bias_parameter
        if torch.is_autocast_enabled(x.device.type):
            autocast_dtype = torch.get_autocast_dtype(x.device.type)
            weight = weight.to(dtype=autocast_dtype)
            if bias_value is not None:
                bias_value = bias_value.to(dtype=autocast_dtype)
        embedding_weight = weight.transpose(0, 1).contiguous()
        adapted = torch.nn.functional.embedding(input_token_ids, embedding_weight)
        # The established collator represents padding as an all-zero feature
        # row, whose Linear output is bias (not zero). Apply the same semantics:
        # mask the gathered weight contribution, then add the shared bias.
        adapted = adapted.masked_fill(~input_valid_mask.unsqueeze(-1), 0)
        if bias_value is not None:
            adapted = adapted + bias_value
        return adapted

    def forward(
        self,
        x: torch.Tensor,
        *,
        token_mask: torch.Tensor | None = None,
        input_token_ids: torch.Tensor | None = None,
        input_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (B, L, in_dim) -> (B, L, d_model). Called EXACTLY ONCE per
        # training step (not once per DNC timestep, unlike
        # MambaControllerWrapper) -- this single call is the entire
        # "backbone half" of the Option 5 split.
        h = self._adapt_input(x, input_token_ids=input_token_ids, input_valid_mask=input_valid_mask)
        numeric_observer = getattr(self, "_initium_forward_numeric_observer", None)
        if numeric_observer is not None:
            numeric_observer("input_adapter.output", h)
        moe_blocks = self.moe_blocks
        for i, block in enumerate(self.blocks):
            h = self._run_block(block, h)
            if numeric_observer is not None:
                numeric_observer(f"block.{i}.output", h)
            if moe_blocks is not None and isinstance(moe_blocks[i], MoEBlock):
                h = moe_blocks[i](h, token_mask=token_mask)
                if numeric_observer is not None:
                    numeric_observer(f"block.{i}.moe_output", h)
        return self.normalize_output(h)

    def forward_with_intermediate(
        self,
        x: torch.Tensor,
        *,
        token_mask: torch.Tensor | None = None,
        intermediate_observer=None,
        input_token_ids: torch.Tensor | None = None,
        input_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the normal stack and expose block-0 features without a second pass."""
        h = self._adapt_input(x, input_token_ids=input_token_ids, input_valid_mask=input_valid_mask)
        numeric_observer = getattr(self, "_initium_forward_numeric_observer", None)
        if numeric_observer is not None:
            numeric_observer("input_adapter.output", h)
        for index, block in enumerate(self.blocks):
            h = self._run_block(block, h)
            if numeric_observer is not None:
                numeric_observer(f"block.{index}.output", h)
            if index == 0 and intermediate_observer is not None:
                intermediate_observer(h)
            if self.moe_blocks is not None and isinstance(self.moe_blocks[index], MoEBlock):
                h = self.moe_blocks[index](h, token_mask=token_mask)
                if numeric_observer is not None:
                    numeric_observer(f"block.{index}.moe_output", h)
        return self.normalize_output(h)

    def forward_with_inter_layer_memory(
        self,
        x: torch.Tensor,
        *,
        inter_layer_read,
        inter_layer_read_every_block: bool = False,
        token_mask: torch.Tensor | None = None,
        intermediate_observer=None,
        input_token_ids: torch.Tensor | None = None,
        input_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Inject sequence-memory reads between parallel backbone blocks.

        By default the callback runs once after block 0. With
        ``inter_layer_read_every_block``, it runs after each non-final block.
        The callback receives features after that block's MoE residual and
        returns features of the same shape. It is deliberately separate from
        ``forward`` so the default split-graph path remains unchanged.
        """
        if len(self.blocks) < 2:
            raise ValueError("inter-layer memory requires at least two backbone blocks")
        h = self._adapt_input(x, input_token_ids=input_token_ids, input_valid_mask=input_valid_mask)
        numeric_observer = getattr(self, "_initium_forward_numeric_observer", None)
        if numeric_observer is not None:
            numeric_observer("input_adapter.output", h)
        moe_blocks = self.moe_blocks
        for index, block in enumerate(self.blocks):
            h = self._run_block(block, h)
            if numeric_observer is not None:
                numeric_observer(f"block.{index}.output", h)
            if moe_blocks is not None and isinstance(moe_blocks[index], MoEBlock):
                h = moe_blocks[index](h, token_mask=token_mask)
                if numeric_observer is not None:
                    numeric_observer(f"block.{index}.moe_output", h)
            if index == 0 or (inter_layer_read_every_block and index < len(self.blocks) - 1):
                if index == 0 and intermediate_observer is not None:
                    intermediate_observer(h)
                h = inter_layer_read(h, index)
                if numeric_observer is not None:
                    numeric_observer("inter_layer_memory.output", h)
        return self.normalize_output(h)

    def forward_with_parallel_workspace(
        self,
        x: torch.Tensor,
        *,
        workspace=None,
        ws_block: int,
        ws_state: torch.Tensor | None,
        moe_workspace_states: dict[int, torch.Tensor] | None = None,
        token_mask: torch.Tensor | None = None,
        input_token_ids: torch.Tensor | None = None,
        input_valid_mask: torch.Tensor | None = None,
        bypass: bool = False,
        shuffle_readback: bool = False,
        permute_readback: bool = False,
        modulation_fn=None,
        mod_blocks=(),
        interlayer_modulation_refresh: bool = False,
        inter_layer_read=None,
        inter_layer_read_every_block: bool = False,
        collect_workspace_kv_records: bool = False,
    ):
        """Run the dense workspace and/or recurrent MoE broadcast paths.

        MoE broadcast layers each retain their own causal slot state while
        sharing the learned broadcast module. Their enriched hidden output is
        passed into the next backbone layer.
        """
        h = self._adapt_input(x, input_token_ids=input_token_ids, input_valid_mask=input_valid_mask)
        aux: dict = {}
        mod = None
        mod_context = None
        mod_stats: dict = {}
        routed = route_code = None
        competition_sources: dict[int, torch.Tensor] = {}
        intermediate_write_stages = (
            () if workspace is None else getattr(workspace, "intermediate_write_stages", ())
        )
        intermediate_sources: list[dict[int, torch.Tensor]] = [
            {} for _ in intermediate_write_stages
        ]
        stage_end_to_index = {
            max(stage): index for index, stage in enumerate(intermediate_write_stages)
        }
        incoming_workspace_state = ws_state
        moe_workspace_states = dict(moe_workspace_states or {})
        recurrent_feedback = bool(
            workspace is not None and getattr(workspace, "recurrent_feedback", False)
        )
        feedback_start = min(workspace.feedback_broadcast_blocks) if recurrent_feedback else None
        feedback_replay_input = None
        feedback_reader_outputs = []
        feedback_reader_inputs = {}
        feedback_reader_messages = {}
        feedback_reader_outputs_by_block = {}
        reader_ignition_probabilities = {}
        reader_ignition_gates = {}
        self.last_workspace_broadcast_diagnostics = {}
        if self.workspace_broadcast is not None:
            self.workspace_broadcast.set_diagnostics_enabled(
                not self.training or self.workspace_broadcast_training_diagnostics
            )
        for i, block in enumerate(self.blocks):
            if recurrent_feedback and i == feedback_start:
                # Save the pre-reader input; the one feedback round replays the
                # receiving suffix from this point after refining workspace activity.
                feedback_replay_input = h
            if (
                workspace is not None
                and i in workspace.broadcast_blocks
                and aux.get("slots") is not None
            ):
                if recurrent_feedback and i in workspace.feedback_broadcast_blocks:
                    feedback_reader_inputs[i] = h
                first_pass_gate = (
                    None if workspace.ignition_feedback_only else aux.get("broadcast_gate")
                )
                workspace_message = workspace.broadcast_read(
                    workspace.broadcast_blocks.index(i),
                    h,
                    aux["slots"],
                    bypass=bypass,
                    gate=first_pass_gate,
                )
                if recurrent_feedback and i in workspace.feedback_broadcast_blocks:
                    feedback_reader_messages[i] = workspace_message
                h = h + workspace_message.to(h.dtype)
            if mod is not None and i in mod_blocks:
                parallel_block = cast(_ParallelBlock, block)
                h, st = parallel_block.forward_modulated(h, mod[i])
                for k, v in st.items():
                    mod_stats[f"b{i}_{k}"] = v
            else:
                h = self._run_block(block, h)
            moe_block = None if self.moe_blocks is None else self.moe_blocks[i]
            if isinstance(moe_block, MoEBlock):
                if self.workspace_broadcast is not None and i in self.workspace_broadcast_blocks:
                    base = h
                    _routed, selected, indices, weights = moe_block(
                        h, return_selected_details=True, token_mask=token_mask
                    )
                    prior = moe_workspace_states.get(i)
                    if prior is None:
                        prior = self.workspace_broadcast.init_state(
                            h.shape[0], device=h.device, dtype=torch.float32
                        )
                    broadcast_delta, next_state = self.workspace_broadcast(
                        selected.float() * moe_block.residual_scale,
                        indices,
                        weights,
                        prior,
                        selected_specialists_only=True,
                        bypass_broadcast=bypass,
                        shuffle_readback_across_batch=shuffle_readback,
                    )
                    moe_workspace_states[i] = next_state
                    h = base + broadcast_delta.to(base.dtype)
                    mod_context = broadcast_delta
                    self.last_workspace_broadcast_diagnostics.update(
                        {
                            f"block{i}_{key}": value
                            for key, value in self.workspace_broadcast.last_diagnostics().items()
                        }
                    )
                elif (
                    i == ws_block
                    and workspace is not None
                    and getattr(workspace, "moe_feed", False)
                ):
                    moe_result = moe_block(h, return_selected_details=True, token_mask=token_mask)
                    h, _ex, _ix, _wt = cast(
                        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
                        moe_result,
                    )
                    routed = (_ex * _wt.unsqueeze(-1).to(_ex.dtype)).sum(
                        2
                    ) * moe_block.residual_scale
                    route_code = torch.zeros(
                        (*_ix.shape[:2], moe_block.moe.num_experts),
                        device=_ix.device,
                        dtype=torch.float32,
                    ).scatter_add_(2, _ix.long(), _wt.float())
                else:
                    h = moe_block(h, token_mask=token_mask)
            if inter_layer_read is not None and (
                i == 0 or (inter_layer_read_every_block and i < len(self.blocks) - 1)
            ):
                h = inter_layer_read(h, i)
            if workspace is not None and i in getattr(workspace, "competition_blocks", ()):
                # Capture this block's contextual representation before the
                # workspace injects its readback at ws_block.
                competition_sources[i] = h
            if workspace is not None:
                for stage_index, stage_blocks in enumerate(intermediate_write_stages):
                    if i in stage_blocks:
                        # A stage block may already have read the preceding
                        # workspace version. Capturing after its block makes
                        # read/write overlap causal and explicit.
                        intermediate_sources[stage_index][i] = h
            if workspace is not None and i == ws_block:
                source_blocks = getattr(workspace, "competition_blocks", ())
                for source_block in source_blocks:
                    if source_block not in competition_sources:
                        raise RuntimeError(
                            f"writer competition source block {source_block} was not captured"
                        )
                source_states = (
                    torch.stack([competition_sources[b] for b in source_blocks], dim=2)
                    if source_blocks
                    else None
                )
                delta, ws_state, aux = workspace(
                    h,
                    ws_state,
                    valid_mask=input_valid_mask,
                    bypass=bypass,
                    shuffle_readback=shuffle_readback,
                    permute_readback=permute_readback,
                    routed=routed,
                    competition_sources=source_states,
                    collect_kv_records=collect_workspace_kv_records,
                )
                if route_code is not None:
                    aux["route_code"] = route_code
                h = h + delta.to(h.dtype)
                mod_context = aux.get("readout", mod_context)
                if modulation_fn is not None and not interlayer_modulation_refresh:
                    mod = modulation_fn(h, aux)
            if workspace is not None and i in stage_end_to_index:
                stage_index = stage_end_to_index[i]
                stage_blocks = intermediate_write_stages[stage_index]
                if any(block not in intermediate_sources[stage_index] for block in stage_blocks):
                    raise RuntimeError(
                        f"intermediate workspace writer stage {stage_index + 1} "
                        "was not fully captured"
                    )
                stage_candidates = torch.stack(
                    [intermediate_sources[stage_index][block] for block in stage_blocks],
                    dim=2,
                )
                ws_state, stage_slots, write_factors, stage_diagnostics = (
                    workspace.update_from_competition_sources(
                        h,
                        incoming_workspace_state,
                        valid_mask=input_valid_mask,
                        competition_sources=stage_candidates,
                        expected_sources=len(stage_blocks),
                        write_factors=aux.get("write_factors", ()),
                        shuffle_readback=shuffle_readback,
                    )
                )
                aux["slots"] = stage_slots
                if stage_index + 1 < len(intermediate_write_stages):
                    aux["write_factors"] = write_factors
                else:
                    aux.pop("write_factors", None)
                for name, value in stage_diagnostics.items():
                    workspace.last_diag[f"writer_stage_{stage_index + 1}_{name}"] = value
            if (
                interlayer_modulation_refresh
                and modulation_fn is not None
                and i < len(self.blocks) - 1
            ):
                # Refresh controls from the current hidden state and the most
                # recent workspace broadcast. This keeps modulation causal
                # while making the global message, rather than a duplicate
                # copy of the local hidden state, its workspace context.
                mod = modulation_fn(h, {"readout": mod_context if mod_context is not None else h})
            if recurrent_feedback and i in workspace.broadcast_blocks:
                feedback_reader_outputs.append(h)
                if i in workspace.feedback_broadcast_blocks:
                    feedback_reader_outputs_by_block[i] = h
        if recurrent_feedback:
            if feedback_replay_input is None or not feedback_reader_outputs:
                raise RuntimeError("recurrent workspace feedback did not capture its readers")
            if workspace.reader_conditioned_ignition:
                ordered_feedback_blocks = workspace.feedback_broadcast_blocks
                if any(
                    block not in feedback_reader_inputs
                    or block not in feedback_reader_messages
                    or block not in feedback_reader_outputs_by_block
                    for block in ordered_feedback_blocks
                ):
                    raise RuntimeError(
                        "reader-conditioned ignition did not capture every selected reader"
                    )
                for block in ordered_feedback_blocks:
                    probability, gate, _fired = workspace.reader_conditioned_ignition_gate(
                        block,
                        feedback_reader_inputs[block],
                        feedback_reader_messages[block],
                        feedback_reader_outputs_by_block[block],
                        valid_mask=input_valid_mask,
                    )
                    reader_ignition_probabilities[block] = probability
                    reader_ignition_gates[block] = gate
                workspace.add_reader_ignition_rate_loss(
                    [reader_ignition_probabilities[b] for b in ordered_feedback_blocks],
                    valid_mask=input_valid_mask,
                )
                with torch.no_grad():
                    mask = (
                        torch.ones_like(next(iter(reader_ignition_probabilities.values())))
                        if input_valid_mask is None
                        else input_valid_mask.float()
                    )
                    denominator = mask.sum().clamp_min(1.0)
                    probability_stack = torch.stack(
                        [
                            reader_ignition_probabilities[b].detach().float()
                            for b in ordered_feedback_blocks
                        ]
                    )
                    gate_stack = torch.stack(
                        [reader_ignition_gates[b].detach().float() for b in ordered_feedback_blocks]
                    )
                    probability_mean = (probability_stack * mask.unsqueeze(0)).sum() / (
                        denominator * len(ordered_feedback_blocks)
                    )
                    workspace.last_diag.update(
                        {
                            "ignition_probability_mean": probability_mean,
                            "ignition_probability_std": torch.sqrt(
                                (
                                    (probability_stack - probability_mean).square()
                                    * mask.unsqueeze(0)
                                ).sum()
                                / (denominator * len(ordered_feedback_blocks))
                            ),
                            "ignition_probability_entropy": (
                                -(
                                    probability_stack.clamp(1e-6, 1.0 - 1e-6)
                                    * probability_stack.clamp(1e-6, 1.0 - 1e-6).log()
                                    + (1.0 - probability_stack.clamp(1e-6, 1.0 - 1e-6))
                                    * (1.0 - probability_stack.clamp(1e-6, 1.0 - 1e-6)).log()
                                )
                                * mask.unsqueeze(0)
                            ).sum()
                            / (denominator * len(ordered_feedback_blocks)),
                            "ignition_fire_rate": (gate_stack * mask.unsqueeze(0)).sum()
                            / (denominator * len(ordered_feedback_blocks)),
                            "ignition_token_fire_rate": (gate_stack * mask.unsqueeze(0)).sum()
                            / (denominator * len(ordered_feedback_blocks)),
                        }
                    )
                    for block in ordered_feedback_blocks:
                        block_probability = reader_ignition_probabilities[block].detach().float()
                        block_gate = reader_ignition_gates[block].detach().float()
                        workspace.last_diag[f"ignition_reader_block_{block}_probability_mean"] = (
                            block_probability * mask
                        ).sum() / denominator
                        workspace.last_diag[f"ignition_reader_block_{block}_fire_rate"] = (
                            block_gate * mask
                        ).sum() / denominator
            original_slots = aux["slots"]
            if workspace.reader_conditioned_ignition:
                feedback_outputs = [
                    feedback_reader_outputs_by_block[b] for b in workspace.feedback_broadcast_blocks
                ]
                feedback_gates = [
                    reader_ignition_gates[b] for b in workspace.feedback_broadcast_blocks
                ]
                refine_gate = feedback_gates
            else:
                feedback_outputs = feedback_reader_outputs
                feedback_gates = None
                refine_gate = aux["broadcast_gate"]
            refined_slots, feedback, feedback_gain = workspace.refine_slots_from_feedback(
                original_slots,
                feedback_outputs,
                refine_gate,
                valid_mask=input_valid_mask,
            )
            aux["slots"] = refined_slots
            with torch.no_grad():
                workspace.last_diag.update(
                    {
                        "feedback_gain": feedback_gain.detach(),
                        "feedback_rms": feedback.detach().float().square().mean().sqrt(),
                        "feedback_slot_delta_rms": (
                            refined_slots.detach().float() - original_slots.detach().float()
                        )
                        .square()
                        .mean()
                        .sqrt(),
                    }
                )

            # One additional pass through the receiving suffix: readers process
            # the refined broadcast, but there is deliberately no second feedback.
            h = feedback_replay_input
            feedback_mod = mod
            if interlayer_modulation_refresh and modulation_fn is not None:
                feedback_mod = modulation_fn(
                    h, {"readout": mod_context if mod_context is not None else feedback}
                )
            if feedback_start is None:
                raise RuntimeError("recurrent feedback replay has no starting block")
            for i in range(feedback_start, len(self.blocks)):
                block = self.blocks[i]
                if i in workspace.feedback_broadcast_blocks:
                    second_pass_gate = (
                        reader_ignition_gates[i]
                        if workspace.reader_conditioned_ignition
                        else aux.get("broadcast_gate")
                    )
                    h = h + workspace.broadcast_read(
                        workspace.broadcast_blocks.index(i),
                        h,
                        refined_slots,
                        bypass=bypass,
                        gate=second_pass_gate,
                    ).to(h.dtype)
                if feedback_mod is not None and i in mod_blocks:
                    parallel_block = cast(_ParallelBlock, block)
                    h, stats = parallel_block.forward_modulated(h, feedback_mod[i])
                    for key, value in stats.items():
                        mod_stats[f"feedback_b{i}_{key}"] = value
                else:
                    h = self._run_block(block, h)
                moe_block = None if self.moe_blocks is None else self.moe_blocks[i]
                if isinstance(moe_block, MoEBlock):
                    h = moe_block(h, token_mask=token_mask)
                if (
                    interlayer_modulation_refresh
                    and modulation_fn is not None
                    and i < len(self.blocks) - 1
                ):
                    feedback_mod = modulation_fn(
                        h, {"readout": mod_context if mod_context is not None else feedback}
                    )
        self.last_modulation_stats = mod_stats
        return self.normalize_output(h), ws_state, aux, moe_workspace_states

    def forward_sgr(
        self,
        x: torch.Tensor,
        *,
        arm: str,
        decoder: nn.Module | None = None,
        signal_mode: str = "excess-surprise",
        stream_lengths: list[int] | None = None,
        oracle_flags: torch.Tensor | None = None,
        gate_override: str = "none",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]]:
        """Forward for the isolated SGR Phase 2 experiment arms."""
        valid_arms = {"content", "aux-only", "error", "blend", "shuffled", "oracle"}
        if arm not in valid_arms:
            raise ValueError(f"unknown SGR Phase 2 arm {arm!r}")
        if self.variant != "mamba1" or len(self.blocks) != 2:
            raise ValueError("SGR Phase 2 requires exactly two Mamba-1 blocks")
        if gate_override not in {"none", "zero", "shuffle"}:
            raise ValueError("gate_override must be none, zero, or shuffle")
        if arm in {"aux-only", "error", "blend", "shuffled"} and decoder is None:
            raise ValueError(f"Phase 2 arm {arm!r} requires the prediction decoder")

        # Phase 2's Mamba mixers run in fp32, and its second block can produce
        # large residuals while the error-to-delta gate is being learned.
        # Preserve the residual stream in fp32 as well: casting a large mixer
        # residual back to the autocast input dtype (fp16) can overflow near
        # 65,504 even when the fp32 computation itself remains finite.
        h = self.in_adapter(x).float()
        first_features = self._run_block(self.blocks[0], h)
        batch, sequence, _ = first_features.shape
        token_ids = x.argmax(dim=-1)
        if stream_lengths is None:
            positions = torch.arange(sequence, device=x.device).unsqueeze(0)
            lengths = torch.where(token_ids.eq(20), positions, sequence).amin(dim=1)
        else:
            if len(stream_lengths) != batch:
                raise ValueError("stream_lengths must contain one value per batch row")
            if any(not 0 <= int(length) <= sequence for length in stream_lengths):
                raise ValueError("stream_lengths must be valid lengths for each batch row")
            lengths = torch.as_tensor(stream_lengths, device=x.device)
        stream_mask = torch.arange(sequence, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)

        def shuffle_valid_stream(values: torch.Tensor) -> torch.Tensor:
            positions = torch.arange(sequence, device=x.device).unsqueeze(0)
            reversed_positions = (lengths.unsqueeze(1) - 1 - positions).clamp_min(0)
            indices = torch.where(positions < lengths.unsqueeze(1), reversed_positions, positions)
            return values.gather(1, indices.expand_as(values))

        logits = None
        error_signal = first_features.new_zeros((batch, sequence), dtype=torch.float32)
        if decoder is not None:
            logits = decoder(first_features[:, :-1]).float()
            log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
            target = token_ids[:, 1:]
            raw = -log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
            if signal_mode == "surprisal":
                score = raw
            elif signal_mode == "excess-surprise":
                probs = log_probs.exp()
                entropy = -(probs * log_probs).sum(dim=-1)
                score = raw - entropy
            else:
                raise ValueError("Phase 2 signal must be surprisal or excess-surprise")
            error_signal[:, 1:] = torch.tanh(score.detach())
            # NaNs on query/answer/padding positions must not leak through a
            # zero multiplier (NaN * 0 is still NaN).
            error_signal = error_signal.masked_fill(~stream_mask, 0.0)

        alert_mask = x[..., 16:20].sum(dim=-1).gt(0).to(dtype=error_signal.dtype)
        if arm == "content":
            gate_signal = alert_mask
        elif arm == "oracle":
            if oracle_flags is None or oracle_flags.shape != (batch, sequence):
                raise ValueError("oracle arm requires oracle_flags with shape (batch, sequence)")
            gate_signal = oracle_flags.to(device=x.device, dtype=error_signal.dtype)
        elif arm == "error":
            gate_signal = error_signal
        elif arm == "blend":
            gate_signal = 0.5 * (error_signal + alert_mask)
        elif arm == "shuffled":
            gate_signal = shuffle_valid_stream(error_signal)
        else:
            gate_signal = None  # auxiliary-only preserves the ungated backbone

        if gate_override == "zero":
            gate_signal = None
        elif gate_override == "shuffle" and gate_signal is not None:
            gate_signal = shuffle_valid_stream(gate_signal)
        if gate_signal is not None:
            # Keep every intervention on the observed stream. In particular,
            # temporal-shuffle controls must not move signal into query,
            # answer, or right-padding positions.
            gate_signal = gate_signal.masked_fill(~stream_mask, 0.0)
            h = self._run_block(self.blocks[1], first_features, prediction_error=gate_signal)
        else:
            h = self._run_block(self.blocks[1], first_features)
        h = self.normalize_output(h)
        diagnostics = {
            "prediction_error": error_signal.detach(),
            "gate_signal": (
                gate_signal.detach()
                if gate_signal is not None
                else error_signal.new_zeros(error_signal.shape)
            ),
        }
        return h, first_features, logits, diagnostics

    def normalize_output(self, h: torch.Tensor) -> torch.Tensor:
        """Normalize the final residual stream before exposing backbone features."""
        numeric_observer = getattr(self, "_initium_forward_numeric_observer", None)
        if numeric_observer is not None:
            numeric_observer("output_norm.input", h)
        # Keep normalization math in fp32 even when the caller is under AMP;
        # return the incoming dtype to preserve the backbone's public dtype
        # contract and mixed-precision memory/output paths.
        with torch.autocast(device_type=h.device.type, enabled=False):
            normalized = self.output_norm(h.float()).to(dtype=h.dtype)
        if numeric_observer is not None:
            numeric_observer("output_norm.output", normalized)
        return normalized

    def forward_with_specialists(
        self,
        x: torch.Tensor,
        *,
        token_mask: torch.Tensor | None = None,
        intermediate_observer=None,
        inter_layer_read=None,
        inter_layer_read_every_block: bool = False,
        selected_specialists_only: bool = True,
        input_token_ids: torch.Tensor | None = None,
        input_valid_mask: torch.Tensor | None = None,
    ):
        """Return final MoE candidates and sparse routes for workspace use.

        Earlier backbone/MoE blocks remain unchanged unless an explicit
        ``inter_layer_read`` callback is supplied. The callback runs after
        block 0 by default, or after each non-final block when
        ``inter_layer_read_every_block`` is true. The final MoE block exposes expert deltas before routing so
        the workspace can broadcast context to every specialist, then reuse
        the original sparse route. The split-graph caller applies this
        block's configured residual scale to the combined routed and
        broadcast delta.
        """
        if not self.moe_enabled or self.moe_blocks is None:
            raise RuntimeError("workspace broadcast requires an enabled MoE expert pool")
        h = self._adapt_input(x, input_token_ids=input_token_ids, input_valid_mask=input_valid_mask)
        numeric_observer = getattr(self, "_initium_forward_numeric_observer", None)
        if numeric_observer is not None:
            numeric_observer("input_adapter.output", h)
        final_index = len(self.blocks) - 1
        if not isinstance(self.moe_blocks[final_index], MoEBlock):
            raise RuntimeError(
                "workspace broadcast requires the final backbone block to have an active MoE bank"
            )
        if inter_layer_read is not None and final_index < 1:
            raise ValueError("inter-layer workspace reads require at least two backbone blocks")
        for i, block in enumerate(self.blocks):
            h = self._run_block(block, h)
            if i == 0 and intermediate_observer is not None:
                intermediate_observer(h)
            if numeric_observer is not None:
                numeric_observer(f"block.{i}.output", h)
            if i == final_index:
                base = h
                _, experts, indices, weights = self.moe_blocks[i](
                    h,
                    return_details=not selected_specialists_only,
                    return_selected_details=selected_specialists_only,
                    token_mask=token_mask,
                )
                if numeric_observer is not None:
                    numeric_observer(f"block.{i}.specialists", experts)
                    numeric_observer(f"block.{i}.route_weights", weights)
                return base, experts, indices, weights
            if isinstance(self.moe_blocks[i], MoEBlock):
                h = self.moe_blocks[i](h, token_mask=token_mask)
                if numeric_observer is not None:
                    numeric_observer(f"block.{i}.moe_output", h)
            if (
                inter_layer_read is not None
                and i < final_index
                and (i == 0 or inter_layer_read_every_block)
            ):
                h = inter_layer_read(h, i)
                if numeric_observer is not None:
                    numeric_observer("inter_layer_memory.output", h)
        raise RuntimeError("parallel backbone has no blocks")
