"""Minimal reusable optimizer-step orchestration for interleaved objectives.

The dataset-specific collators supply objective names and batches; the model
adapter supplies forward computations returning ``LossBundle``. Keeping that
boundary explicit lets the established episodic loop remain unchanged while
the broad-language pipeline evolves independently.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn

from initium.data.language.config import LossWeights
from initium.data.language.objectives import LossBundle


@dataclass
class StepResult:
    step: int
    loss: float
    components: dict[str, float]
    grad_norm: float = 0.0
    clipped: bool = False
    gradient_gate_applied: bool = False
    loss_gate_applied: bool = False
    clip_threshold: float | None = None
    clip_scale: float = 1.0


@dataclass(frozen=True)
class AccumulatedBatches:
    """Several microbatches for one objective, averaged into one optimizer step."""

    batches: tuple[object, ...]

    def __post_init__(self):
        if not self.batches:
            raise ValueError("an accumulated optimizer step needs at least one microbatch")


class ExponentialMovingAverage:
    """EMA shadow of model state, swapped into the live model for evaluation."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1)")
        self.decay = float(decay)
        self.shadow = {
            name: value.detach().clone() for name, value in self._live_tensors(model).items()
        }

    @staticmethod
    def _live_tensors(model: nn.Module):
        return {**dict(model.named_parameters()), **dict(model.named_buffers())}

    @torch.no_grad()
    def update(self, model: nn.Module):
        state = self._live_tensors(model)
        if state.keys() != self.shadow.keys():
            raise ValueError("EMA model state no longer matches the shadow state")
        for name, value in state.items():
            shadow = self.shadow[name]
            source = value.detach().to(device=shadow.device)
            if shadow.is_floating_point() or shadow.is_complex():
                shadow.lerp_(source.to(dtype=shadow.dtype), 1.0 - self.decay)
            else:
                shadow.copy_(source)

    @torch.no_grad()
    def reset(self, model: nn.Module):
        state = self._live_tensors(model)
        self.shadow = {name: value.detach().clone() for name, value in state.items()}

    def state_dict(self):
        return {"decay": self.decay, "shadow": dict(self.shadow)}

    def load_state_dict(self, state):
        if "shadow" in state:
            self.decay = float(state["decay"])
            state = state["shadow"]
        if state.keys() != self.shadow.keys():
            raise ValueError("saved EMA state does not match the current model")
        self.shadow = {
            name: value.detach()
            .to(device=self.shadow[name].device, dtype=self.shadow[name].dtype)
            .clone()
            for name, value in state.items()
        }

    @contextmanager
    def average_parameters(self, model: nn.Module):
        """Temporarily swap EMA tensors with live tensors without a second backup."""
        live_state = self._live_tensors(model)
        if live_state.keys() != self.shadow.keys():
            raise ValueError("EMA model state no longer matches the live model")
        swapped = []
        try:
            with torch.no_grad():
                for name, value in live_state.items():
                    value.data, self.shadow[name] = self.shadow[name], value.data
                    swapped.append(name)
            yield
        finally:
            with torch.no_grad():
                for name in reversed(swapped):
                    value = live_state[name]
                    value.data, self.shadow[name] = self.shadow[name], value.data


class InterleavedTrainer:
    """Shared optimizer loop with LR modulation, gradient gates, and consolidation."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        weights: LossWeights | None = None,
        grad_clip: float | None = 3.0,
        neuromodulator=None,
        base_lr: float = 3e-4,
        min_lr: float = 3e-5,
        total_steps: int = 130_000,
        warmup_steps: int = 1_000,
        lr_schedule: str = "cosine",
        lr_decay_steps: int = 10_000,
        lr_decay_start_step: int | None = None,
        adaptive_clip_factor: float | None = None,
        loss_outlier_gating: bool = False,
        gate_kappa: float = 2.0,
        consolidation_lambda: float = 0.1,
        consolidation_enabled: bool = False,
        gradient_gating: bool = False,
        modulation_alpha_warmup_steps: int = 3000,
        workspace_diagnostics_every: int = 0,
    ):
        self.model, self.optimizer = model, optimizer
        self.weights, self.grad_clip = weights or LossWeights(), grad_clip
        self.neuromodulator = neuromodulator
        self.base_lr, self.min_lr = float(base_lr), float(min_lr)
        self.total_steps, self.warmup_steps = int(total_steps), int(warmup_steps)
        if lr_schedule not in ("cosine", "warmup_stable_decay"):
            raise ValueError("lr_schedule must be cosine or warmup_stable_decay")
        if lr_decay_steps < 1:
            raise ValueError("lr_decay_steps must be positive")
        self.lr_schedule = lr_schedule
        self.lr_decay_steps = int(lr_decay_steps)
        self.lr_decay_start_step = (
            int(lr_decay_start_step)
            if lr_decay_start_step is not None
            else max(self.warmup_steps, self.total_steps - self.lr_decay_steps)
        )
        self.adaptive_clip_factor = adaptive_clip_factor
        self.grad_norm_ema: float | None = None
        self.loss_outlier_gating, self.gate_kappa = loss_outlier_gating, float(gate_kappa)
        self.consolidation_lambda = float(consolidation_lambda)
        self.consolidation_enabled = consolidation_enabled
        self.gradient_gating = gradient_gating
        self.modulation_alpha_warmup_steps = max(0, int(modulation_alpha_warmup_steps))
        self.workspace_diagnostics_every = int(workspace_diagnostics_every)
        if self.workspace_diagnostics_every < 0:
            raise ValueError("workspace_diagnostics_every must be >= 0")
        self.step_index = 0
        self._pending_lesson_event = False
        self._pending_eval_signals: dict[str, float] = {}
        self.last_gradient_group_norms: dict[str, torch.Tensor] = {}
        self.last_workspace_parameter_diagnostics: dict[str, dict[str, float | None]] = {}
        self.consolidation_anchor = (
            {
                name: value.detach().float().clone()
                for name, value in model.named_parameters()
                if value.requires_grad
            }
            if consolidation_enabled
            else {}
        )
        self.consolidation_importance = (
            {
                name: torch.zeros_like(value, dtype=torch.float32)
                for name, value in model.named_parameters()
                if value.requires_grad
            }
            if consolidation_enabled
            else {}
        )

    def _scheduled_lr(self, step: int) -> float:
        if self.warmup_steps and step < self.warmup_steps:
            return self.base_lr * (step + 1) / self.warmup_steps
        if self.lr_schedule == "warmup_stable_decay":
            if step < self.lr_decay_start_step:
                return self.base_lr
            progress = float(min(max(step - self.lr_decay_start_step, 0), self.lr_decay_steps))
            progress /= self.lr_decay_steps
            return self.base_lr + (self.min_lr - self.base_lr) * progress
        progress = float(
            min(max(step - self.warmup_steps, 0), max(self.total_steps - self.warmup_steps, 1))
        )
        progress /= max(self.total_steps - self.warmup_steps, 1)
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))

    def _set_learning_rates(self, step: int):
        scale = self.neuromodulator.multipliers() if self.neuromodulator else {}
        base = self._scheduled_lr(step)
        for group in self.optimizer.param_groups:
            group["lr"] = (
                base
                * float(group.get("lr_multiplier", 1.0))
                * scale.get(group.get("nm_group", "backbone"), 1.0)
            )
        modulation = getattr(getattr(self.model, "backbone", None), "modulation_head", None)
        if modulation is not None:
            modulation.alpha_scale = min(1.0, step / max(1, self.modulation_alpha_warmup_steps))

    def _consolidation_penalty(self):
        if not self.neuromodulator or not self.consolidation_enabled:
            return next(self.model.parameters()).new_zeros(())
        multipliers = self.neuromodulator.multipliers()
        penalty = next(self.model.parameters()).new_zeros((), dtype=torch.float32)
        for name, parameter in self.model.named_parameters():
            if name not in self.consolidation_anchor:
                continue
            group = self._parameter_group(name)
            factor = multipliers.get(group, 1.0)
            if self.neuromodulator.mode != "consolidation":
                factor *= (
                    self.neuromodulator.r if group == "backbone" else 1.0 / self.neuromodulator.r
                )
            penalty = (
                penalty
                + factor
                * self.consolidation_importance[name]
                .to(parameter.device)
                .mul(
                    (
                        parameter.float() - self.consolidation_anchor[name].to(parameter.device)
                    ).square()
                )
                .sum()
            )
        return 0.5 * self.consolidation_lambda * penalty

    @staticmethod
    def _parameter_group(name: str) -> str:
        if (
            ".parallel_workspace." in name
            or ".workspace_broadcast." in name
            or ".workspace." in name
        ):
            return "workspace"
        if ".modulation_head." in name:
            return "modulation"
        if name.startswith(("objective_heads.", "workspace_kv_answer_head.")):
            return "task_head"
        return "backbone"

    def refresh_consolidation_anchor(self):
        """Start a new consolidation interval after a checkpoint/eval boundary."""
        self.consolidation_anchor = {
            name: value.detach().float().clone()
            for name, value in self.model.named_parameters()
            if value.requires_grad
        }
        for value in self.consolidation_importance.values():
            value.zero_()

    def state_dict(self):
        return {
            "step_index": self.step_index,
            "grad_norm_ema": self.grad_norm_ema,
            "consolidation_anchor": self.consolidation_anchor,
            "consolidation_importance": self.consolidation_importance,
            "neuromodulator": self.neuromodulator.state_dict() if self.neuromodulator else None,
            "pending_lesson_event": self._pending_lesson_event,
            "pending_eval_signals": self._pending_eval_signals,
        }

    def load_state_dict(self, state):
        self.step_index = int(state["step_index"])
        self.grad_norm_ema = state.get("grad_norm_ema")
        parameters = dict(self.model.named_parameters())
        self.consolidation_anchor = {
            name: value.to(parameters[name].device)
            for name, value in state["consolidation_anchor"].items()
        }
        self.consolidation_importance = {
            name: value.to(parameters[name].device)
            for name, value in state["consolidation_importance"].items()
        }
        if self.neuromodulator and state.get("neuromodulator"):
            self.neuromodulator.load_state_dict(state["neuromodulator"])
        self._pending_lesson_event = bool(state.get("pending_lesson_event", False))
        self._pending_eval_signals = dict(state.get("pending_eval_signals", {}))

    def step(
        self,
        objective_batches: dict[str, object],
        forward_loss: Callable[[str, object], LossBundle],
        *,
        lesson_event: bool = False,
        eval_signals: dict | None = None,
    ) -> StepResult:
        """Run one optimizer step from any supplied objective batches.

        ``forward_loss(name, batch)`` executes the shared model and relevant
        prediction head(s), returning scalar losses in ``LossBundle``. Batches
        can include multiple objectives, so their losses share one backward
        pass and update the same encoder.
        """
        if not objective_batches:
            raise ValueError("an optimizer step needs at least one objective batch")
        capture_workspace_parameters = (
            self.workspace_diagnostics_every > 0
            and (self.step_index + 1) % self.workspace_diagnostics_every == 0
        )
        if not capture_workspace_parameters:
            self.last_workspace_parameter_diagnostics = {}
        self.model.train()
        self._set_learning_rates(self.step_index)
        self.optimizer.zero_grad(set_to_none=True)
        accumulated = len(objective_batches) == 1 and isinstance(
            next(iter(objective_batches.values())), AccumulatedBatches
        )
        if accumulated:
            objective = next(iter(objective_batches))
            accumulated_batch = objective_batches[objective]
            if not isinstance(accumulated_batch, AccumulatedBatches):
                raise TypeError("accumulated optimizer steps require AccumulatedBatches")
            microbatches = accumulated_batch.batches
            component_sums: dict[str, torch.Tensor] = {}
            objective_total = None
            for batch in microbatches:
                bundle = forward_loss(objective, batch)
                micro_total = bundle.total(self.weights)
                if not torch.isfinite(micro_total):
                    self.optimizer.zero_grad(set_to_none=True)
                    raise FloatingPointError(
                        f"non-finite language objective at step {self.step_index + 1}"
                    )
                (micro_total / len(microbatches)).backward()
                objective_total = (
                    micro_total.detach() / len(microbatches)
                    if objective_total is None
                    else objective_total + micro_total.detach() / len(microbatches)
                )
                for name in (
                    "text",
                    "same_state",
                    "transition",
                    "logic",
                    "dialogue",
                    "workspace_kv",
                    "auxiliary",
                ):
                    value = getattr(bundle, name)
                    if value is not None:
                        component_sums[name] = component_sums.get(
                            name, torch.zeros_like(value.detach(), dtype=torch.float32)
                        ) + value.detach().float() / len(microbatches)
            means = component_sums
            consolidation = self._consolidation_penalty()
            if not torch.isfinite(consolidation):
                self.optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(
                    f"non-finite consolidation penalty at step {self.step_index + 1}"
                )
            if consolidation.requires_grad:
                consolidation.backward()
            total = objective_total + consolidation.detach()
        else:
            losses = [forward_loss(name, batch) for name, batch in objective_batches.items()]
            components: dict[str, list[torch.Tensor]] = {}
            for bundle in losses:
                for name in (
                    "text",
                    "same_state",
                    "transition",
                    "logic",
                    "dialogue",
                    "workspace_kv",
                    "auxiliary",
                ):
                    value = getattr(bundle, name)
                    if value is not None:
                        components.setdefault(name, []).append(value)
            means = {name: torch.stack(values).mean() for name, values in components.items()}
            total = LossBundle(**means).total(self.weights) + self._consolidation_penalty()
            if not torch.isfinite(total):
                raise FloatingPointError(
                    f"non-finite language objective at step {self.step_index + 1}"
                )
            total.backward()
        params = [parameter for parameter in self.model.parameters() if parameter.grad is not None]
        all_grad_norms = []
        grouped_grad_norms: dict[str, list[torch.Tensor]] = {}
        for name, parameter in self.model.named_parameters():
            if parameter.grad is None:
                continue
            grad_norm_part = parameter.grad.detach().float().norm(2)
            all_grad_norms.append(grad_norm_part)
            grouped_grad_norms.setdefault(self._parameter_group(name), []).append(grad_norm_part)
        if self.neuromodulator and self.consolidation_enabled:
            for name, parameter in self.model.named_parameters():
                if name in self.consolidation_importance and parameter.grad is not None:
                    grad = parameter.grad.detach().float()
                    self.consolidation_importance[name].mul_(0.99).addcmul_(grad, grad, value=0.01)
        grad_norm = (
            torch.linalg.vector_norm(torch.stack(all_grad_norms))
            if all_grad_norms
            else total.new_zeros(())
        )
        grad_norm_value = float(grad_norm.detach())
        if not math.isfinite(grad_norm_value):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f"non-finite gradient norm at step {self.step_index + 1}")
        self.last_gradient_group_norms = {
            group: torch.linalg.vector_norm(torch.stack(norms)).detach()
            for group, norms in grouped_grad_norms.items()
        }
        workspace_parameter_snapshots = {}
        workspace_parameter_stats = {}
        if capture_workspace_parameters:
            probes = (
                ".Wo.weight",
                ".Wo.bias",
                ".Wk.weight",
                ".Wv.weight",
                ".Wu.weight",
                ".Wq.weight",
                ".slot_keys",
                ".read_keys",
                ".read_gate",
                ".retrieval_query.weight",
                ".retrieval_value.weight",
                ".bc_Wo.",
            )
            for name, parameter in self.model.named_parameters():
                if ".parallel_workspace." not in name or not any(p in name for p in probes):
                    continue
                before = parameter.detach().float().clone()
                parameter_grad = parameter.grad
                workspace_parameter_snapshots[name] = before
                workspace_parameter_stats[name] = {
                    "parameter_rms_before": float(before.square().mean().sqrt()),
                    "gradient_rms_preclip": (
                        float(parameter_grad.detach().float().square().mean().sqrt())
                        if parameter_grad is not None
                        else None
                    ),
                    "gradient_rms_postclip": None,
                    "update_rms": None,
                    "update_to_parameter_rms": None,
                    "parameter_rms_after": None,
                    "gradient_present": float(grad is not None),
                }
        clip_threshold = self.grad_clip
        if self.adaptive_clip_factor is not None and self.grad_norm_ema is not None:
            clip_threshold = self.adaptive_clip_factor * self.grad_norm_ema
        clipped = clip_threshold is not None and grad_norm_value > clip_threshold
        gradient_gate_applied = False
        loss_gate_applied = False
        if clip_threshold is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_threshold)
        clip_scale = (
            min(clip_threshold / max(grad_norm_value, 1e-12), 1.0) if clip_threshold else 1.0
        )
        if self.neuromodulator and self.gradient_gating:
            if self.neuromodulator.gn_ema is not None and grad_norm_value > self.gate_kappa * max(
                self.neuromodulator.gn_ema, 1e-8
            ):
                for parameter in params:
                    if parameter.grad is not None:
                        parameter.grad.mul_(0.25)
                gradient_gate_applied = True
        loss_value = float(total.detach())
        if (
            self.neuromodulator
            and self.loss_outlier_gating
            and self.neuromodulator.loss_observations >= 2
            and self.neuromodulator.loss_fast is not None
        ):
            loss_std = math.sqrt(max(self.neuromodulator.loss_var or 0.0, 0.0))
            if loss_value > self.neuromodulator.loss_fast + 3.0 * loss_std:
                for parameter in params:
                    if parameter.grad is not None:
                        parameter.grad.mul_(0.25)
                loss_gate_applied = True
        if capture_workspace_parameters:
            for name, parameter in self.model.named_parameters():
                if name not in workspace_parameter_stats:
                    continue
                parameter_grad = parameter.grad
                workspace_parameter_stats[name]["gradient_rms_postclip"] = (
                    float(parameter_grad.detach().float().square().mean().sqrt())
                    if parameter_grad is not None
                    else None
                )
        self.optimizer.step()
        self.grad_norm_ema = (
            grad_norm_value
            if self.grad_norm_ema is None
            else 0.98 * self.grad_norm_ema + 0.02 * grad_norm_value
        )
        if capture_workspace_parameters:
            for name, parameter in self.model.named_parameters():
                if name not in workspace_parameter_stats:
                    continue
                before = workspace_parameter_snapshots[name]
                after = parameter.detach().float()
                update_rms = (after - before).square().mean().sqrt()
                parameter_rms = before.square().mean().sqrt()
                workspace_parameter_stats[name]["update_rms"] = float(update_rms)
                workspace_parameter_stats[name]["update_to_parameter_rms"] = float(
                    update_rms / parameter_rms.clamp_min(1e-12)
                )
                workspace_parameter_stats[name]["parameter_rms_after"] = float(
                    after.square().mean().sqrt()
                )
            self.last_workspace_parameter_diagnostics = {
                name.split("parallel_workspace.", 1)[-1]: values
                for name, values in workspace_parameter_stats.items()
            }
        self.step_index += 1
        if self.neuromodulator:
            if lesson_event:
                self._pending_lesson_event = True
            if eval_signals:
                self._pending_eval_signals.update(eval_signals)
            self.neuromodulator.observe(loss_value, grad_norm_value, clipped)
            self.neuromodulator.update(
                self.step_index,
                lesson_event=self._pending_lesson_event,
                eval_signals=self._pending_eval_signals,
            )
            if self.step_index % self.neuromodulator.update_every == 0:
                self._pending_lesson_event = False
                self._pending_eval_signals = {}
        return StepResult(
            self.step_index,
            float(total.detach()),
            {name: float(value.detach()) for name, value in means.items()},
            grad_norm=grad_norm_value,
            clipped=clipped,
            gradient_gate_applied=gradient_gate_applied,
            loss_gate_applied=loss_gate_applied,
            clip_threshold=clip_threshold,
            clip_scale=clip_scale,
        )

    def train(
        self,
        batches: Iterable[dict[str, object]],
        forward_loss: Callable[[str, object], LossBundle],
        *,
        max_steps: int | None = None,
    ):
        for objective_batches in batches:
            if max_steps is not None and self.step_index >= max_steps:
                break
            yield self.step(objective_batches, forward_loss)
