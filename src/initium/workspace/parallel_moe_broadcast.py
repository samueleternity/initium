"""Sequence-parallel affine slot updates for MoE specialist broadcasts.

Each accepted specialist proposes a content-addressed slot write. Write
addresses and gates depend on the current specialist output, not on the
previous slot contents, so every token induces an affine slot transform and
the causal slot trajectory can be computed with a parallel prefix scan.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from initium.workspace.parallel_workspace import _affine_scan


class ParallelMoEWorkspaceBroadcast(nn.Module):
    """Affine-scan workspace for routed specialist outputs ``(B,T,K,D)``.

    The route-weighted specialists determine slot proposals. A learned
    competitive distribution selects slots, and a learned write gate controls
    how strongly each token updates them. Slot writes are causal and ordered
    by prefix scan; readback is computed from each prefix state and enriched
    specialist outputs are routed back into the backbone residual stream.
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        num_slots: int,
        *,
        key_dim: int = 64,
        chunk: int = 32,
        write_topk: int = 2,
        diagnostics_enabled: bool = True,
    ):
        super().__init__()
        if min(d_model, num_experts, num_slots, key_dim, chunk) < 1:
            raise ValueError("parallel MoE workspace dimensions must be positive")
        self.d_model = int(d_model)
        self.num_experts = int(num_experts)
        self.num_slots = int(num_slots)
        self.key_dim = int(key_dim)
        self.chunk = int(chunk)
        self.write_topk = int(write_topk)
        if not 0 <= self.write_topk <= self.num_slots:
            raise ValueError("parallel MoE workspace write_topk must be in [0,num_slots]")
        self.scale = key_dim**-0.5

        self.slot_keys = nn.Parameter(torch.randn(num_slots, key_dim))
        self.read_keys = nn.Parameter(torch.randn(num_slots, key_dim))
        self.write_key = nn.Linear(d_model, key_dim, bias=False)
        self.write_value = nn.Linear(d_model, d_model, bias=False)
        self.write_gate = nn.Linear(d_model, num_slots)
        self.read_query = nn.Linear(d_model, key_dim, bias=False)
        self.read_value = nn.Linear(d_model, d_model, bias=False)
        self.read_gate = nn.Parameter(torch.zeros(()))
        nn.init.constant_(self.read_gate, 4.0)
        self.read_gate.requires_grad_(False)
        self.output = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.output.weight, std=0.02)

        self.register_buffer(
            "_scan_tril_mask",
            torch.ones(chunk, chunk, dtype=torch.bool).tril(),
            persistent=False,
        )
        self.diagnostics_enabled = bool(diagnostics_enabled)
        self._last_diag: dict[str, torch.Tensor] = {}

    def init_state(self, batch: int, *, device, dtype=torch.float32) -> torch.Tensor:
        return torch.zeros(batch, self.num_slots, self.d_model, device=device, dtype=dtype)

    def set_diagnostics_enabled(self, enabled: bool) -> None:
        self.diagnostics_enabled = bool(enabled)
        if not enabled:
            self._last_diag = {}

    def last_diagnostics(self) -> dict[str, torch.Tensor]:
        return dict(self._last_diag)

    def forward(
        self,
        specialist_deltas: torch.Tensor,
        route_indices: torch.Tensor,
        route_weights: torch.Tensor,
        state: torch.Tensor,
        *,
        selected_specialists_only: bool = False,
        bypass_broadcast: bool = False,
        shuffle_readback_across_batch: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not selected_specialists_only:
            raise ValueError("parallel MoE broadcast expects selected specialist outputs")
        if specialist_deltas.ndim != 4:
            raise ValueError("specialist_deltas must have shape (batch,time,top_k,d_model)")
        batch, time, top_k, width = specialist_deltas.shape
        if width != self.d_model or route_indices.shape != (batch, time, top_k):
            raise ValueError("specialist output and route shapes do not match configuration")
        if route_weights.shape != route_indices.shape:
            raise ValueError("route_weights must match route_indices")
        if state.shape != (batch, self.num_slots, self.d_model):
            raise ValueError("parallel MoE workspace state has an invalid shape")
        if time == 0:
            self._last_diag = {}
            return specialist_deltas.new_zeros(batch, 0, width), state

        with torch.autocast(device_type=specialist_deltas.device.type, enabled=False):
            specialists = specialist_deltas.float()
            weights = route_weights.float().clamp_min(0.0)
            route_mass = weights.sum(dim=2, keepdim=True).clamp(max=1.0)
            normalized_routes = weights / weights.sum(dim=2, keepdim=True).clamp_min(1e-8)
            pooled = (specialists * normalized_routes.unsqueeze(-1)).sum(dim=2)

            write_keys = self.write_key(specialists)
            slot_scores = torch.einsum("btkd,sd->btks", write_keys, self.slot_keys) * self.scale
            expert_slot_weights = slot_scores.softmax(dim=-1)
            slot_weights = (expert_slot_weights * normalized_routes.unsqueeze(-1)).sum(dim=2)
            if self.write_topk:
                # Apply competition after route-weighted expert aggregation so
                # each token writes to at most K total slots, not K per expert.
                top_values, top_indices = slot_weights.topk(self.write_topk, dim=-1)
                slot_weights = torch.zeros_like(slot_weights).scatter(-1, top_indices, top_values)
                slot_weights = slot_weights / slot_weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            update = torch.sigmoid(self.write_gate(pooled)) * slot_weights * route_mass
            update = update.clamp(max=0.05)
            write_values = self.write_value(pooled)
            write_terms = update.unsqueeze(-1) * write_values.unsqueeze(2)
            memory_sequence = _affine_scan(
                1.0 - update,
                write_terms,
                state.float(),
                self.chunk,
                self._scan_tril_mask,
            )
            next_state = memory_sequence[:, -1]
            prior_sequence = torch.cat((state.float().unsqueeze(1), memory_sequence[:, :-1]), dim=1)
            read_state = (
                prior_sequence.roll(1, dims=0)
                if shuffle_readback_across_batch and batch > 1
                else prior_sequence
            )
            if shuffle_readback_across_batch and batch == 1 and self.num_slots > 1:
                read_state = read_state.roll(1, dims=2)

            read_queries = self.read_query(specialists)
            read_scores = torch.einsum("btkd,sd->btks", read_queries, self.read_keys) * self.scale
            read_weights = read_scores.softmax(dim=-1)
            projected_values = self.read_value(
                torch.nn.functional.layer_norm(read_state, (self.d_model,))
            )
            readback = torch.einsum("btks,btsd->btkd", read_weights, projected_values)
            if bypass_broadcast:
                routed_output = (specialists * weights.unsqueeze(-1)).sum(dim=2)
            else:
                # Preserve the selected specialist residual and add the shared
                # workspace message through a separately learned output path.
                routed_output = (specialists * weights.unsqueeze(-1)).sum(dim=2) + torch.sigmoid(
                    self.read_gate
                ) * self.output((readback * weights.unsqueeze(-1)).sum(dim=2)) * (
                    specialists * weights.unsqueeze(-1)
                ).sum(dim=2).detach().square().mean(-1, keepdim=True).sqrt()

            if self.diagnostics_enabled:
                with torch.no_grad():
                    slot_usage = (slot_weights * route_mass).sum(dim=(0, 1))
                    slot_usage = slot_usage / slot_usage.sum().clamp_min(1e-8)
                    read_usage = (read_weights * normalized_routes.unsqueeze(-1)).sum(dim=(0, 1, 2))
                    read_usage = read_usage / read_usage.sum().clamp_min(1e-8)
                    hard_write_usage = torch.nn.functional.one_hot(
                        slot_weights.detach().argmax(dim=-1), self.num_slots
                    ).float()
                    hard_write_usage = (hard_write_usage * route_mass.detach()).sum(dim=(0, 1))
                    hard_write_usage = hard_write_usage / hard_write_usage.sum().clamp_min(1e-8)
                    slot_rms = memory_sequence.detach().square().mean().sqrt()
                    specialist_rms = specialists.detach().square().mean().sqrt()
                    broadcast_rms = (
                        (
                            torch.sigmoid(self.read_gate.detach())
                            * self.output((readback * weights.unsqueeze(-1)).sum(dim=2)).detach()
                        )
                        .square()
                        .mean()
                        .sqrt()
                    )
                    def entropy(probabilities):
                        return -(
                            probabilities * probabilities.clamp_min(1e-8).log()
                        ).sum(-1)
                    self._last_diag = {
                        "write_mass": route_mass.detach().mean(),
                        "active_write_frac": (route_mass.detach().squeeze(-1) > 0).float().mean(),
                        "write_gate_mean": update.detach().mean(),
                        "slot_rms": slot_rms,
                        "broadcast_rms": broadcast_rms,
                        "broadcast_to_specialist_ratio": (
                            broadcast_rms / specialist_rms.clamp_min(1e-8)
                        ),
                        "specialist_rms": specialist_rms,
                        "Wo_rms": self.output.weight.detach().square().mean().sqrt(),
                        "write_token_entropy": (
                            entropy(slot_weights.detach()) / math.log(max(self.num_slots, 2))
                        ).mean(),
                        "write_usage_entropy": (
                            entropy(slot_usage.unsqueeze(0)) / math.log(max(self.num_slots, 2))
                        ).mean(),
                        "write_hard_slot_use_entropy": (
                            entropy(hard_write_usage.unsqueeze(0))
                            / math.log(max(self.num_slots, 2))
                        ).mean(),
                        "write_active_slot_fraction": (hard_write_usage > 0).float().mean(),
                        "read_token_entropy": (
                            entropy(read_weights.detach()) / math.log(max(self.num_slots, 2))
                        ).mean(),
                        "read_usage_entropy": (
                            entropy(read_usage.unsqueeze(0)) / math.log(max(self.num_slots, 2))
                        ).mean(),
                        "read_active_slot_fraction": (read_usage > 0).float().mean(),
                        "read_gate": torch.sigmoid(self.read_gate.detach()),
                    }
            else:
                self._last_diag = {}
        return routed_output, next_state
