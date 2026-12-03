"""Dense, fully parallel workspace: per-token slot writes via a chunked affine scan."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _affine_scan(
    a: torch.Tensor,
    b: torch.Tensor,
    c0: torch.Tensor,
    chunk: int,
    tril_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """c_t = a_t * c_{t-1} + b_t. a: (B,T,S), b: (B,T,S,D), c0: (B,S,D) -> (B,T,S,D)."""
    B, T, S, D = b.shape
    pad = (-T) % chunk
    if pad:  # identity padding at the end (a=1, b=0)
        a = F.pad(a, (0, 0, 0, pad), value=1.0)
        b = F.pad(b, (0, 0, 0, 0, 0, pad))
    n = (T + pad) // chunk
    L = a.log().clamp_min(-9.0).view(B, n, chunk, S).cumsum(2)
    diff = L.unsqueeze(3) - L.unsqueeze(2)  # (B,n,i,j,S) = L_i - L_j
    if tril_mask is None:
        tril_mask = torch.ones(chunk, chunk, dtype=torch.bool, device=b.device).tril()
    tril = tril_mask.view(1, 1, chunk, chunk, 1)
    decay = diff.masked_fill(~tril, float("-inf")).exp()
    loc = torch.einsum("bnijs,bnjsd->bnisd", decay, b.view(B, n, chunk, S, D))
    tot, ends = L[:, :, -1].exp(), loc[:, :, -1]
    prev, carry = [], c0
    for i in range(n):  # n = T/chunk iterations only
        prev.append(carry)
        carry = tot[:, i, :, None] * carry + ends[:, i]
    c = loc + L.exp().unsqueeze(-1) * torch.stack(prev, 1).unsqueeze(2)
    return c.reshape(B, n * chunk, S, D)[:, :T]


class ParallelWorkspace(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_slots: int = 5,
        key_dim: int = 64,
        chunk: int = 32,
        write_topk: int = 0,
        moe_feed: bool = False,
        readback_prediction_lambda: float = 0.0,
        read_before_write: bool = False,
        retrieval_lambda: float = 0.0,
        retrieval_mode: str = "lag",
        retrieval_min_lag: int = 8,
        retrieval_max_lag: int = 128,
        retrieval_queries: int = 8,
        retrieval_negatives: int = 31,
        retrieval_temperature: float = 0.1,
        ignition: bool = False,
        ignition_rate: float = 0.1,
        ignition_lambda: float = 0.1,
        broadcast_blocks: tuple = (),
    ):
        super().__init__()
        if min(d_model, num_slots, key_dim, chunk) < 1:
            raise ValueError("parallel workspace dimensions must be positive")
        if not 0 <= write_topk <= num_slots:
            raise ValueError("write_topk must be between zero and num_slots")
        if not math.isfinite(readback_prediction_lambda) or readback_prediction_lambda < 0:
            raise ValueError("readback prediction loss weight must be finite and nonnegative")
        if not math.isfinite(retrieval_lambda) or retrieval_lambda < 0:
            raise ValueError("retrieval loss weight must be finite and nonnegative")
        if retrieval_mode not in {"lag", "content", "key_value"}:
            raise ValueError("retrieval mode must be one of: lag, content, key_value")
        if min(retrieval_min_lag, retrieval_queries, retrieval_negatives) < 1:
            raise ValueError("retrieval lag, query count, and negative count must be positive")
        if retrieval_max_lag <= retrieval_min_lag:
            raise ValueError("retrieval max lag must exceed min lag to provide negatives")
        if not math.isfinite(retrieval_temperature) or retrieval_temperature <= 0:
            raise ValueError("retrieval temperature must be finite and positive")
        self.d_model, self.num_slots, self.key_dim, self.chunk = d_model, num_slots, key_dim, chunk
        self.write_topk = int(write_topk)
        self.ignition = bool(ignition)
        self.ignition_rate = float(ignition_rate)
        self.ignition_lambda = float(ignition_lambda)
        self.Ws = nn.Linear(d_model, 1) if self.ignition else None
        self.broadcast_blocks = tuple(int(b) for b in broadcast_blocks)
        _nb = len(self.broadcast_blocks)
        self.bc_Wq = nn.ModuleList(nn.Linear(d_model, key_dim) for _ in range(_nb))
        self.bc_Wo = nn.ModuleList(nn.Linear(d_model, d_model) for _ in range(_nb))
        for _m in self.bc_Wo:
            nn.init.zeros_(_m.weight)
            nn.init.zeros_(_m.bias)
        self.scale = key_dim**-0.5
        # This mask is invariant across batches and steps. A non-persistent
        # buffer follows .to(device) without changing checkpoint state dicts.
        self.register_buffer(
            "_scan_tril_mask",
            torch.ones(chunk, chunk, dtype=torch.bool).tril(),
            persistent=False,
        )
        self.slot_keys = nn.Parameter(torch.randn(num_slots, key_dim))
        self.read_keys = nn.Parameter(torch.randn(num_slots, key_dim))
        self.Wk = nn.Linear(d_model, key_dim)
        self.Wv = nn.Linear(d_model, d_model)
        self.Wu = nn.Linear(d_model, num_slots)
        self.Wq = nn.Linear(d_model, key_dim)
        self.Wo = nn.Linear(d_model, d_model)
        self.read_gate = nn.Parameter(torch.zeros(()))
        self.readout_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.probe = nn.Linear(d_model, 16)
        nn.init.zeros_(self.Wo.weight)
        nn.init.zeros_(self.Wo.bias)
        self.moe_feed = bool(moe_feed)
        self.read_before_write = bool(read_before_write)
        self.readback_prediction_lambda = float(readback_prediction_lambda)
        self.readback_predictor = (
            nn.Linear(d_model, d_model, bias=False)
            if self.readback_prediction_lambda > 0 else None
        )
        self.retrieval_lambda = float(retrieval_lambda)
        self.retrieval_mode = retrieval_mode
        self.retrieval_min_lag = int(retrieval_min_lag)
        self.retrieval_max_lag = int(retrieval_max_lag)
        self.retrieval_queries = int(retrieval_queries)
        self.retrieval_negatives = int(retrieval_negatives)
        self.retrieval_temperature = float(retrieval_temperature)
        self.retrieval_query = (
            nn.Linear(d_model + (32 if retrieval_mode == "lag" else 0), d_model, bias=False)
            if self.retrieval_lambda > 0 else None
        )
        self.retrieval_key = (
            nn.Linear(d_model, d_model, bias=False)
            if self.retrieval_lambda > 0 else None
        )
        self.retrieval_lag_embedding = (
            nn.Embedding(self.retrieval_max_lag + 1, 32)
            if self.retrieval_lambda > 0 and retrieval_mode == "lag" else None
        )
        self.retrieval_value = (
            nn.Linear(d_model, d_model, bias=False)
            if self.retrieval_lambda > 0 and retrieval_mode == "key_value" else None
        )
        self._aux_loss: torch.Tensor | None = None
        self.last_retrieval_readout: torch.Tensor | None = None
        self.last_retrieval_hidden: torch.Tensor | None = None
        if self.moe_feed:
            self.moe_norm = nn.LayerNorm(d_model)
            self.Wm = nn.Linear(d_model, d_model, bias=False)
            nn.init.zeros_(self.Wm.weight)

    def init_state(self, batch: int, device=None) -> torch.Tensor:
        return torch.zeros(batch, self.num_slots, self.d_model, device=device, dtype=torch.float32)

    def broadcast_read(self, k, h, slots, bypass=False):
        """Block-k reader over the shared slot trajectory (B,T,S,D)."""
        if bypass:
            return torch.zeros_like(h)
        with torch.autocast(device_type=h.device.type, enabled=False):
            alpha = (self.bc_Wq[k](h.float()) @ self.read_keys.t() * self.scale).softmax(-1)
            return self.bc_Wo[k](torch.einsum("bts,btsd->btd", alpha, slots))

    def forward(self, h, state, valid_mask=None, bypass=False, shuffle_readback=False, routed=None):
        self._aux_loss = None
        self.last_retrieval_readout = None
        self.last_retrieval_hidden = None
        seg = 128
        if torch.is_grad_enabled() or h.shape[1] <= seg or self.broadcast_blocks:
            result = self._forward_seg(h, state, valid_mask, bypass, shuffle_readback, routed)
            self.last_retrieval_readout = result[2].get("retrieval_readout")
            self.last_retrieval_hidden = result[2].get("retrieval_hidden")
            if (not self.training and self.retrieval_query is not None
                    and result[2].get("retrieval_readout") is not None):
                retrieval_loss = self._retrieval_objective(
                    h, result[2]["retrieval_readout"], valid_mask, deterministic=True
                )
                if retrieval_loss is not None:
                    self.last_diag["retrieval_loss"] = retrieval_loss.detach()
            return result
        deltas, readouts, retrieval_readouts, retrieval_hiddens = [], [], [], []
        diagnostic_sums: dict[str, torch.Tensor] = {}
        diagnostic_weight = h.new_zeros((), dtype=torch.float32)
        for s in range(0, h.shape[1], seg):
            segment_mask = None if valid_mask is None else valid_mask[:, s : s + seg]
            d, state, aux = self._forward_seg(
                h[:, s : s + seg],
                state,
                segment_mask,
                bypass,
                shuffle_readback,
                None if routed is None else routed[:, s : s + seg],
            )
            deltas.append(d)
            if "readout" in aux:
                readouts.append(aux["readout"])
            if "retrieval_readout" in aux:
                retrieval_readouts.append(aux["retrieval_readout"])
            if "retrieval_hidden" in aux:
                retrieval_hiddens.append(aux["retrieval_hidden"])
            if self.last_diag:
                weight = (
                    segment_mask.float().sum()
                    if segment_mask is not None else h.new_tensor(float(d.shape[0] * d.shape[1]))
                ).clamp_min(1.0)
                diagnostic_weight = diagnostic_weight + weight
                for name, value in self.last_diag.items():
                    if torch.is_tensor(value) and value.numel() == 1:
                        diagnostic_sums[name] = diagnostic_sums.get(
                            name, torch.zeros_like(value, dtype=torch.float32)
                        ) + value.detach().float() * weight
        if diagnostic_sums:
            self.last_diag = {
                name: value / diagnostic_weight for name, value in diagnostic_sums.items()
            }
        full_readout = torch.cat(readouts, 1) if readouts else None
        self.last_retrieval_readout = (
            torch.cat(retrieval_readouts, 1) if retrieval_readouts else None
        )
        self.last_retrieval_hidden = (
            torch.cat(retrieval_hiddens, 1) if retrieval_hiddens else None
        )
        if self.retrieval_query is not None and self.last_retrieval_readout is not None:
            retrieval_loss = self._retrieval_objective(
                h, self.last_retrieval_readout, valid_mask, deterministic=True
            )
            if retrieval_loss is not None:
                self.last_diag["retrieval_loss"] = retrieval_loss.detach()
                if self.Ws is not None:
                    self.last_diag["ignition_rate"] = masked_mean(gate.detach().round())
                    self.last_diag["ignition_salience"] = masked_mean(sal.detach())
        aux = {"readout": full_readout} if full_readout is not None else {}
        if self.last_retrieval_readout is not None:
            aux["retrieval_readout"] = self.last_retrieval_readout
            aux["retrieval_hidden"] = self.last_retrieval_hidden
        return torch.cat(deltas, 1), state, aux

    def _retrieval_objective(self, h, readout, valid_mask, *, deterministic: bool):
        """Run the selected lag, content-cued, or key/value retrieval objective."""
        if self.retrieval_query is None:
            return None
        if self.retrieval_mode in {"content", "key_value"}:
            return self._content_retrieval_objective(
                h, readout, valid_mask, deterministic=deterministic,
                key_value=self.retrieval_mode == "key_value",
            )
        with torch.autocast(device_type=h.device.type, enabled=False):
            h, readout = h.float(), readout.float()
            valid = (
                torch.ones(h.shape[:2], device=h.device, dtype=torch.bool)
                if valid_mask is None else valid_mask.to(device=h.device, dtype=torch.bool)
            )
            anchor_batch, anchor_positions, positive_lags, candidate_positions = [], [], [], []
            required_negatives = min(
                self.retrieval_negatives,
                self.retrieval_max_lag - self.retrieval_min_lag,
            )
            first_anchor = self.retrieval_min_lag + required_negatives
            if required_negatives < 1:
                return None
            for batch_index in range(h.shape[0]):
                valid_length = int(valid[batch_index].sum().item())
                if valid_length <= first_anchor:
                    continue
                eligible = valid_length - first_anchor
                query_count = min(self.retrieval_queries, eligible)
                if deterministic:
                    sampled_anchors = torch.linspace(
                        first_anchor, valid_length - 1, steps=query_count
                    ).round().long().unique().tolist()
                else:
                    sampled_anchors = (
                        torch.randperm(eligible, device="cpu")[:query_count] + first_anchor
                    ).tolist()
                for anchor in sampled_anchors:
                    max_lag = min(self.retrieval_max_lag, anchor)
                    available_lags = list(range(self.retrieval_min_lag, max_lag + 1))
                    if deterministic:
                        positive_index = (anchor * 1103515245 + batch_index) % len(available_lags)
                    else:
                        positive_index = int(torch.randint(len(available_lags), (), device="cpu"))
                    positive_lag = available_lags[positive_index]
                    negative_lags = [
                        lag for index, lag in enumerate(available_lags)
                        if index != positive_index
                    ]
                    negative_count = required_negatives
                    if deterministic:
                        chosen = torch.linspace(
                            0, len(negative_lags) - 1, steps=negative_count
                        ).round().long().unique().tolist()
                        negative_lags = [negative_lags[index] for index in chosen]
                    else:
                        chosen = torch.randperm(len(negative_lags), device="cpu")[:negative_count].tolist()
                        negative_lags = [negative_lags[index] for index in chosen]
                    anchor_batch.append(batch_index)
                    anchor_positions.append(anchor)
                    positive_lags.append(positive_lag)
                    candidate_positions.append(
                        [anchor - positive_lag, *(anchor - lag for lag in negative_lags)]
                    )
            if not anchor_positions:
                return None
            batch_indices = torch.tensor(anchor_batch, device=h.device, dtype=torch.long)
            anchor_indices = torch.tensor(anchor_positions, device=h.device, dtype=torch.long)
            positive_lag_tensor = torch.tensor(positive_lags, device=h.device, dtype=torch.long)
            candidate_indices = torch.tensor(candidate_positions, device=h.device, dtype=torch.long)
            lag_code = self.retrieval_lag_embedding(positive_lag_tensor)
            query = self.retrieval_query(torch.cat((
                readout[batch_indices, anchor_indices], lag_code
            ), dim=-1))
            keys = self.retrieval_key(h[batch_indices[:, None], candidate_indices].detach())
            logits = (
                F.normalize(query, dim=-1).unsqueeze(1)
                * F.normalize(keys, dim=-1)
            ).sum(-1) / self.retrieval_temperature
            return F.cross_entropy(
                logits, torch.zeros(logits.shape[0], dtype=torch.long, device=h.device)
            )

    def _content_retrieval_objective(self, h, readout, valid_mask, *, deterministic, key_value):
        """Retrieve the content-matched past item, optionally its paired next-state value."""
        with torch.autocast(device_type=h.device.type, enabled=False):
            h, readout = h.float(), readout.float()
            valid = (torch.ones(h.shape[:2], device=h.device, dtype=torch.bool)
                     if valid_mask is None else valid_mask.to(device=h.device, dtype=torch.bool))
            rows = []
            needed_negatives = min(
                self.retrieval_negatives,
                self.retrieval_max_lag - self.retrieval_min_lag,
            )
            for batch_index in range(h.shape[0]):
                valid_length = int(valid[batch_index].sum().item())
                # Key/value mode uses the token after the key as its associated value.
                first_anchor = self.retrieval_min_lag + needed_negatives + int(key_value)
                if valid_length <= first_anchor:
                    continue
                eligible = valid_length - first_anchor
                count = min(self.retrieval_queries, eligible)
                if deterministic:
                    anchors = torch.linspace(
                        first_anchor, valid_length - 1, steps=count
                    ).round().long().unique().tolist()
                else:
                    anchors = (torch.randperm(eligible, device="cpu")[:count] + first_anchor).tolist()
                for anchor in anchors:
                    max_lag = min(self.retrieval_max_lag, anchor - int(key_value))
                    positions = list(range(anchor - max_lag, anchor - self.retrieval_min_lag + 1))
                    if not positions:
                        continue
                    cue = h[batch_index, anchor].detach()
                    candidate_keys = h[batch_index, positions].detach()
                    # The cue defines a deterministic content-based positive. This label is
                    # stop-gradient; the workspace readout must learn to recover it.
                    positive_i = int((
                        F.normalize(candidate_keys, dim=-1) @ F.normalize(cue, dim=-1)
                    ).argmax())
                    negative_positions = [p for i, p in enumerate(positions) if i != positive_i]
                    negative_count = min(needed_negatives, len(negative_positions))
                    if negative_count == 0:
                        continue
                    if deterministic:
                        indices = torch.linspace(
                            0, len(negative_positions) - 1, steps=negative_count
                        ).round().long().unique().tolist()
                    else:
                        indices = torch.randperm(len(negative_positions), device="cpu")[:negative_count].tolist()
                    selected = [positions[positive_i], *(negative_positions[i] for i in indices)]
                    rows.append((batch_index, anchor, selected, cue))
            if not rows:
                return None
            batch_ids = torch.tensor([row[0] for row in rows], device=h.device, dtype=torch.long)
            anchor_ids = torch.tensor([row[1] for row in rows], device=h.device, dtype=torch.long)
            candidate_ids = torch.tensor([row[2] for row in rows], device=h.device, dtype=torch.long)
            cues = torch.stack([row[3] for row in rows])
            # The cue defines the positive index and is used by workspace attention;
            # it is deliberately absent from the retrieval scoring head input.
            query = self.retrieval_query(readout[batch_ids, anchor_ids])
            if key_value:
                # Candidate positions encode keys; their following states are values.
                values = self.retrieval_value(h[batch_ids[:, None], candidate_ids + 1].detach())
                logits = (F.normalize(query, dim=-1).unsqueeze(1)
                          * F.normalize(values, dim=-1)).sum(-1) / self.retrieval_temperature
            else:
                keys = self.retrieval_key(h[batch_ids[:, None], candidate_ids].detach())
                logits = (F.normalize(query, dim=-1).unsqueeze(1)
                          * F.normalize(keys, dim=-1)).sum(-1) / self.retrieval_temperature
            return F.cross_entropy(
                logits, torch.zeros(logits.shape[0], dtype=torch.long, device=h.device)
            )

    def _forward_seg(
        self, h, state, valid_mask=None, bypass=False, shuffle_readback=False, routed=None
    ):
        """h: (B,T,D); state: (B,S,D). Returns (delta (B,T,D) fp32, new_state, aux)."""
        with torch.autocast(device_type=h.device.type, enabled=False):
            h = h.float()
            rd = None if routed is None else self.Wm(self.moe_norm(routed.detach().float()))
            src = h
            w = (self.Wk(h) @ self.slot_keys.t() * self.scale).softmax(-1)
            if self.write_topk:
                values, indices = w.topk(self.write_topk, dim=-1)
                w = torch.zeros_like(w).scatter(-1, indices, values)
                w = w / w.sum(-1, keepdim=True).clamp_min(torch.finfo(w.dtype).tiny)
            u = (torch.sigmoid(self.Wu(h)) * w).clamp(max=1.0 - 1e-3)
            if self.Ws is not None:
                sal = torch.sigmoid(self.Ws(h).squeeze(-1))
                gate = (sal > 0.5).to(sal.dtype) + sal - sal.detach()
                u = u * gate.unsqueeze(-1)
            if valid_mask is not None:  # padding never writes
                u = u * valid_mask.unsqueeze(-1).to(u.dtype)
            c = _affine_scan(
                1.0 - u,
                u.unsqueeze(-1) * self.Wv(src).unsqueeze(2),
                state.float(),
                self.chunk,
                self._scan_tril_mask,
            )
            new_state = c[:, -1]
            previous_c = torch.cat((state.float().unsqueeze(1), c[:, :-1]), dim=1)
            cr_after_write = self.readout_norm(c)
            cr_before_write = self.readout_norm(previous_c)
            if shuffle_readback:
                if cr_after_write.shape[0] > 1:
                    cr_after_write = cr_after_write.roll(1, 0)
                    cr_before_write = cr_before_write.roll(1, 0)
                elif self.num_slots > 1:
                    cr_after_write = cr_after_write.roll(1, 2)
                    cr_before_write = cr_before_write.roll(1, 2)
            alpha = (
                self.Wq(h if rd is None else h + rd) @ self.read_keys.t() * self.scale
            ).softmax(-1)
            readout_after_write = torch.einsum("bts,btsd->btd", alpha, cr_after_write)
            readout_before_write = torch.einsum("bts,btsd->btd", alpha, cr_before_write)
            r = readout_before_write if self.read_before_write else readout_after_write
            delta = (
                torch.zeros_like(h) if bypass
                else torch.sigmoid(self.read_gate) * self.Wo(r)
            )
            causal_retrieval = (
                self.read_before_write or self.retrieval_mode in {"content", "key_value"}
            )
            retrieval_readout = (
                torch.zeros_like(readout_before_write)
                if bypass else (readout_before_write if causal_retrieval else r)
            )
            readback_prediction_loss = None
            retrieval_loss = None
            auxiliary_terms = []
            if self.training and self.readback_predictor is not None:
                if h.shape[1] > 1:
                    prediction = F.layer_norm(
                        self.readback_predictor(r[:, :-1]), (self.d_model,)
                    )
                    target = F.layer_norm(h[:, 1:].detach(), (self.d_model,))
                    pair_mask = (
                        torch.ones(h.shape[:2], device=h.device, dtype=torch.float32)
                        if valid_mask is None
                        else valid_mask.to(device=h.device, dtype=torch.float32)
                    )
                    pair_mask = pair_mask[:, :-1] * pair_mask[:, 1:]
                    per_position = (prediction - target).square().mean(-1)
                    readback_prediction_loss = (
                        (per_position * pair_mask).sum() / pair_mask.sum().clamp_min(1.0)
                    )
                else:
                    readback_prediction_loss = r.sum() * 0.0
                auxiliary_terms.append(
                    self.readback_prediction_lambda * readback_prediction_loss
                )
            if self.training and self.retrieval_query is not None:
                retrieval_loss = self._retrieval_objective(
                    h, retrieval_readout, valid_mask, deterministic=False
                )
                if retrieval_loss is not None:
                    auxiliary_terms.append(self.retrieval_lambda * retrieval_loss)
            if self.training and self.Ws is not None:
                _m = (torch.ones(h.shape[:2], device=h.device) if valid_mask is None
                      else valid_mask.float())
                _rate = (sal * _m).sum() / _m.sum().clamp_min(1.0)
                auxiliary_terms.append(
                    self.ignition_lambda * (_rate - self.ignition_rate).square()
                )
            self._aux_loss = (
                sum(auxiliary_terms[1:], auxiliary_terms[0]) if auxiliary_terms else None
            )
            with torch.no_grad():
                mask = (
                    torch.ones(h.shape[:2], device=h.device, dtype=torch.float32)
                    if valid_mask is None else valid_mask.to(device=h.device, dtype=torch.float32)
                )
                denom = mask.sum().clamp_min(1.0)

                def masked_mean(value):
                    return (value.float() * mask).sum() / denom

                def masked_rms(value):
                    expanded = mask.unsqueeze(-1)
                    return ((value.detach().float().square() * expanded).sum()
                            / (denom * value.shape[-1])).sqrt()

                def normalized_entropy(probability):
                    entropy = -(probability.float() * probability.float().clamp_min(1e-8).log()).sum(-1)
                    return entropy / max(math.log(max(self.num_slots, 2)), 1e-8)

                write_usage = (w.detach().float() * mask.unsqueeze(-1)).sum((0, 1))
                write_usage = write_usage / write_usage.sum().clamp_min(1e-8)
                read_usage = (alpha.detach().float() * mask.unsqueeze(-1)).sum((0, 1))
                read_usage = read_usage / read_usage.sum().clamp_min(1e-8)
                hard_usage = torch.nn.functional.one_hot(
                    w.detach().argmax(-1), self.num_slots
                ).float()
                hard_usage = (hard_usage * mask.unsqueeze(-1)).sum((0, 1)) / denom
                average_write = (u.detach().float() * mask.unsqueeze(-1)).sum((0, 1)) / denom
                self.last_diag = {
                    "delta_rms": masked_rms(delta),
                    "delta_to_hidden_rms": (
                        masked_rms(delta) / masked_rms(h).clamp_min(1e-8)
                    ),
                    "Wo_rms": self.Wo.weight.detach().square().mean().sqrt(),
                    "read_gate": torch.sigmoid(self.read_gate.detach()),
                    "write_token_entropy": masked_mean(normalized_entropy(w.detach())),
                    "write_usage_entropy": normalized_entropy(write_usage.unsqueeze(0)).mean(),
                    "write_hard_slot_use_entropy": normalized_entropy(
                        (hard_usage / hard_usage.sum().clamp_min(1e-8)).unsqueeze(0)
                    ).mean(),
                    "write_active_slot_fraction": (hard_usage > 0).float().mean(),
                    "write_mass_active_slot_fraction": (
                        average_write > average_write.sum().clamp_min(1e-8)
                        / self.num_slots * 0.05
                    ).float().mean(),
                    "write_gate_mean": masked_mean(u.detach().sum(-1)),
                    "read_token_entropy": masked_mean(normalized_entropy(alpha.detach())),
                    "read_usage_entropy": normalized_entropy(read_usage.unsqueeze(0)).mean(),
                    "read_active_slot_fraction": (
                        read_usage > read_usage.sum().clamp_min(1e-8)
                        / self.num_slots * 0.05
                    ).float().mean(),
                    **(
                        {"Wm_rms": self.Wm.weight.detach().square().mean().sqrt()}
                        if self.moe_feed
                        else {}
                    ),
                    **(
                        {"readback_prediction_loss": readback_prediction_loss.detach()}
                        if readback_prediction_loss is not None else {}
                    ),
                    **(
                        {"retrieval_loss": retrieval_loss.detach()}
                        if retrieval_loss is not None else {}
                    ),
                }
        aux = {
            "readout": r,
            "retrieval_readout": retrieval_readout,
            "retrieval_hidden": h,
            **({"slots": cr_before_write if self.read_before_write else cr_after_write}
               if self.broadcast_blocks else {}),
        }
        if torch.is_grad_enabled():
            si = w.argmax(-1)
            aux["written"] = c.gather(
                2, si[..., None, None].expand(-1, -1, 1, c.shape[-1])
            ).squeeze(2)
        return delta, new_state, aux

    def pop_aux_loss(self) -> torch.Tensor | None:
        loss, self._aux_loss = self._aux_loss, None
        return loss
