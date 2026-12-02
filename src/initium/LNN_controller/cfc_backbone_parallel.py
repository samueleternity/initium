"""
file: LNN_controller/cfc_backbone_parallel.py -- v1

CfC as a whole-sequence backbone for SplitGraphDNC, plus a factory that
builds ANY parallel backbone (or a stack of them) from a variant string.

CfCBackboneParallel: (B, L, in_dim) -> (B, L, d_model), same contract as
mamba_backbone_parallel.MambaBackboneParallel, and like it has NO notion of
DNC/Memory/read vectors (it only ever sees the raw input stream X).
NOTE: ncps' CfC loops over time internally (no parallel scan) and its backbone
MLP consumes the previous hidden state, so this is sequential inside. The
split-graph benefit is structural (backbone can never see reads), not a
Mamba-style scan speedup.
Block = pre-norm residual (Add -> LN -> CfC). Runs in real fp32 by default
(force_fp32=True), same policy as mamba_backbone_parallel._ParallelBlock.

build_parallel_backbone(variant=...): variant is "mamba1" | "mamba2" |
"mamba3" | "cfc", or a "+"-joined stack such as "mamba2+cfc" (stage 0 maps
in_dim -> d_model, later stages d_model -> d_model). num_blocks applies PER
STAGE. This is the single dispatch point for new parallel backbones.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from initium.LNN_controller.cfc_controller import CfC, _require_ncps
from initium.mamba_controller.mamba_backbone_parallel import MambaBackboneParallel
from initium.MoE.moe_layer import MoEBlock

_BACKBONE_KINDS = ("mamba1", "mamba2", "mamba3", "cfc")


class _CfCParallelBlock(nn.Module):
    def __init__(
        self,
        d_model,
        units,
        mode,
        backbone_units,
        backbone_layers,
        backbone_dropout,
        activation,
        mixed_memory,
        residual,
        force_fp32,
        device=None,
        dtype=None,
    ):
        super().__init__()
        _require_ncps()
        units = d_model if units is None else units
        self.residual, self.force_fp32 = residual, force_fp32
        self.norm = nn.LayerNorm(d_model, device=device, dtype=dtype)
        self.cfc = CfC(
            input_size=d_model,
            units=units,
            proj_size=None if units == d_model else d_model,
            return_sequences=True,
            batch_first=True,
            mixed_memory=mixed_memory,
            mode=mode,
            activation=activation,
            backbone_units=backbone_units,
            backbone_layers=backbone_layers,
            backbone_dropout=backbone_dropout,
        )
        if device is not None or dtype is not None:
            self.cfc.to(device=device, dtype=dtype)

    def _forward_with_timespans(self, x: torch.Tensor, timespans: torch.Tensor) -> torch.Tensor:
        """Run the ncps cell with batch-safe per-example elapsed times.

        ncps' sequence wrapper squeezes each ``(B,)`` time slice before
        passing it to CfCCell, which does not broadcast that shape against
        ``(B, H)`` for batches larger than one. Calling the same registered
        cell directly with ``(B, 1)`` spans avoids that upstream shape bug
        while preserving the package's recurrence and learned parameters.
        """
        batch, sequence, _ = x.shape
        h_state = x.new_zeros((batch, self.cfc.state_size), dtype=torch.float32)
        c_state = torch.zeros_like(h_state) if self.cfc.use_mixed else None
        outputs = []
        for step in range(sequence):
            step_input = x[:, step]
            if self.cfc.use_mixed:
                assert c_state is not None
                h_state, c_state = self.cfc.lstm(step_input, (h_state, c_state))
            step_output, h_state = self.cfc.rnn_cell(
                step_input,
                h_state,
                timespans[:, step : step + 1],
            )
            outputs.append(self.cfc.fc(step_output))
        return torch.stack(outputs, dim=1)

    def forward(self, x, *, timespans: torch.Tensor | None = None):  # x: (B, L, D)
        if self.force_fp32:
            with torch.autocast(device_type=x.device.type, enabled=False):
                normalized = self.norm(x.float())
                if timespans is None:
                    out, _ = self.cfc(normalized)
                else:
                    out = self._forward_with_timespans(normalized, timespans)
        else:
            normalized = self.norm(x)
            if timespans is None:
                out, _ = self.cfc(normalized)
            else:
                out = self._forward_with_timespans(normalized, timespans)
        out = out.to(x.dtype)
        return x + out if self.residual else out


class CfCBackboneParallel(nn.Module):
    supports_timespans = True

    def __init__(
        self,
        in_dim,
        d_model,
        num_blocks=2,
        units=None,
        mode="default",
        backbone_units=512,
        backbone_layers=1,
        backbone_dropout=0.0,
        activation="lecun_tanh",
        mixed_memory=False,
        residual=True,
        force_fp32=True,
        moe_enabled: bool = False,
        moe_num_experts: int = 8,
        moe_expert_dim: int | None = None,
        moe_top_k: int = 1,
        moe_capacity_factor: float = 1.5,
        moe_load_balance_alpha: float = 0.01,
        moe_residual_scale: float = 1.0,
        moe_block_isolation: int | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.d_model = d_model
        self.in_adapter: nn.Module = (
            nn.Identity()
            if in_dim == d_model
            else nn.Linear(in_dim, d_model, device=device, dtype=dtype)
        )
        self.blocks: nn.ModuleList = nn.ModuleList(
            [
                _CfCParallelBlock(
                    d_model,
                    units,
                    mode,
                    backbone_units,
                    backbone_layers,
                    backbone_dropout,
                    activation,
                    mixed_memory,
                    residual,
                    force_fp32,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(num_blocks)
            ]
        )
        # External interleave, applied to the WHOLE (B, L, d_model) sequence
        # after each block (SwitchMoE reshapes any leading dims to a flat
        # token batch, so this costs nothing extra to support here).
        self.moe_enabled = moe_enabled
        self.moe_blocks: nn.ModuleList | None = None
        if moe_block_isolation is not None and not 0 <= moe_block_isolation < num_blocks:
            raise ValueError(
                f"moe_block_isolation={moe_block_isolation} is outside "
                f"the configured backbone block range [0, {num_blocks - 1}]"
            )
        if moe_enabled:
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
                        if moe_block_isolation is None or i == moe_block_isolation
                        else nn.Identity()
                    )
                    for i in range(num_blocks)
                ]
            )

    def forward(
        self,
        x,
        *,
        token_mask: torch.Tensor | None = None,
        timespans: torch.Tensor | None = None,
    ):  # (B, L, in_dim) -> (B, L, d_model), called ONCE per training step
        timespans = self._normalize_timespans(timespans, x)
        h = self.in_adapter(x)
        moe_blocks = self.moe_blocks
        for i, block in enumerate(self.blocks):
            h = block(h, timespans=timespans)
            if moe_blocks is not None and isinstance(moe_blocks[i], MoEBlock):
                h = moe_blocks[i](h, token_mask=token_mask)
        return h

    @staticmethod
    def _normalize_timespans(
        timespans: torch.Tensor | None, x: torch.Tensor
    ) -> torch.Tensor | None:
        if timespans is None:
            return None
        timespans = torch.as_tensor(timespans, device=x.device, dtype=torch.float32)
        batch, sequence = x.shape[:2]
        if timespans.ndim == 1 and timespans.shape[0] == sequence:
            timespans = timespans.unsqueeze(0).expand(batch, -1)
        elif timespans.ndim == 2 and timespans.shape == (1, sequence):
            timespans = timespans.expand(batch, -1)
        elif timespans.ndim != 2 or timespans.shape != (batch, sequence):
            raise ValueError(
                "CfC timespans must have shape (sequence,), (1, sequence), "
                f"or (batch, sequence); got {tuple(timespans.shape)} for input {tuple(x.shape[:2])}"
            )
        return timespans

    def forward_with_timespans(
        self,
        x: torch.Tensor,
        timespans: torch.Tensor,
        *,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Explicit elapsed-time entry point for composing mixed backbones."""
        return self.forward(x, token_mask=token_mask, timespans=timespans)

    def forward_with_specialists(
        self,
        x: torch.Tensor,
        *,
        token_mask: torch.Tensor | None = None,
        timespans: torch.Tensor | None = None,
        intermediate_observer=None,
        selected_specialists_only: bool = True,
    ):
        """Return final MoE candidates and routes for shared-workspace use."""
        if not self.moe_enabled or self.moe_blocks is None:
            raise RuntimeError("workspace broadcast requires an enabled MoE expert pool")
        timespans = self._normalize_timespans(timespans, x)
        h = self.in_adapter(x)
        final_index = len(self.blocks) - 1
        if not isinstance(self.moe_blocks[final_index], MoEBlock):
            raise RuntimeError(
                "workspace broadcast requires the final backbone block to have an active MoE bank"
            )
        for i, block in enumerate(self.blocks):
            h = block(h, timespans=timespans)
            if i == 0 and intermediate_observer is not None:
                intermediate_observer(h)
            if i == final_index:
                base = h
                _, experts, indices, weights = self.moe_blocks[i](
                    h,
                    return_details=not selected_specialists_only,
                    return_selected_details=selected_specialists_only,
                    token_mask=token_mask,
                )
                return base, experts, indices, weights
            if isinstance(self.moe_blocks[i], MoEBlock):
                h = self.moe_blocks[i](h, token_mask=token_mask)
        raise RuntimeError("CfC parallel backbone has no blocks")


def build_parallel_backbone(
    in_dim,
    d_model,
    num_blocks=2,
    variant="mamba1",
    d_state=16,
    d_conv=4,
    expand=2,
    headdim=64,
    cfc_kwargs=None,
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
    device=None,
    dtype=None,
):
    kinds = [k.strip().lower() for k in variant.split("+")]
    bad = [k for k in kinds if k not in _BACKBONE_KINDS]
    if bad:
        raise ValueError(
            f"build_parallel_backbone: unknown variant part(s) {bad} in {variant!r}, "
            f"expected '+'-joined parts of {_BACKBONE_KINDS}"
        )
    stages: list[nn.Module] = []
    cur = in_dim
    for kind in kinds:
        if kind == "cfc":
            stages.append(
                CfCBackboneParallel(
                    cur,
                    d_model,
                    num_blocks=num_blocks,
                    device=device,
                    dtype=dtype,
                    moe_enabled=moe_enabled,
                    moe_num_experts=moe_num_experts,
                    moe_expert_dim=moe_expert_dim,
                    moe_top_k=moe_top_k,
                    moe_capacity_factor=moe_capacity_factor,
                    moe_load_balance_alpha=moe_load_balance_alpha,
                    moe_residual_scale=moe_residual_scale,
                    moe_block_isolation=moe_block_isolation,
                    **(cfc_kwargs or {}),
                )
            )
        else:
            stages.append(
                MambaBackboneParallel(
                    in_dim=cur,
                    d_model=d_model,
                    num_blocks=num_blocks,
                    variant=kind,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    headdim=headdim,
                    device=device,
                    dtype=dtype,
                    moe_enabled=moe_enabled,
                    moe_num_experts=moe_num_experts,
                    moe_expert_dim=moe_expert_dim,
                    moe_top_k=moe_top_k,
                    moe_capacity_factor=moe_capacity_factor,
                    moe_load_balance_alpha=moe_load_balance_alpha,
                    moe_residual_scale=moe_residual_scale,
                    moe_block_isolation=moe_block_isolation,
                    moe_active_blocks=moe_active_blocks,
                    workspace_broadcast_blocks=workspace_broadcast_blocks,
                    workspace_broadcast_update_mode=workspace_broadcast_update_mode,
                    workspace_broadcast_slots=workspace_broadcast_slots,
                    workspace_broadcast_key_dim=workspace_broadcast_key_dim,
                    workspace_broadcast_chunk=workspace_broadcast_chunk,
                    workspace_broadcast_write_topk=workspace_broadcast_write_topk,
                    workspace_broadcast_compile_recurrence=workspace_broadcast_compile_recurrence,
                    workspace_broadcast_training_diagnostics=workspace_broadcast_training_diagnostics,
                    activation_checkpointing=activation_checkpointing,
                )
            )
        cur = d_model
    return stages[0] if len(stages) == 1 else nn.Sequential(*stages)


def collect_backbone_moe_layers(backbone: nn.Module) -> list:
    """Flat list of every installed MoE sublayer on a backbone built by
    build_parallel_backbone -- a single stage or a '+'-stacked nn.Sequential
    of stages, each of which self-reports via .moe_enabled/.moe_blocks (same
    convention every controller wrapper in this project uses)."""
    stages = list(backbone) if isinstance(backbone, nn.Sequential) else [backbone]
    moe_layers: list[nn.Module] = []
    for stage in stages:
        if getattr(stage, "moe_enabled", False):
            blocks = stage.moe_blocks
            if not isinstance(blocks, nn.ModuleList):
                raise TypeError(
                    "MoE-enabled backbone stages must expose a ModuleList of moe_blocks"
                )
            moe_layers.extend(
                block for block in blocks if callable(getattr(block, "pop_aux_loss", None))
            )
    return moe_layers


if (
    __name__ == "__main__"
):  # smoke test: python -m LNN_controller.cfc_backbone_parallel (from project root)
    B, L, in_dim, d = 4, 12, 40, 32
    for variant in ("cfc", "cfc+cfc"):
        m = build_parallel_backbone(
            in_dim, d, num_blocks=1, variant=variant, cfc_kwargs=dict(backbone_units=64)
        )
        y = m(torch.randn(B, L, in_dim))
        assert y.shape == (B, L, d), y.shape
        y.pow(2).mean().backward()
        print(f"{variant}: OK")
    print("For mamba1/2/3+cfc stacks, run the pilot below on a GPU (Mamba kernels need CUDA).")
