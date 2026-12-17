"""Interactive chat for checkpoints produced by the language training pipeline.

Run with ``python -m initium.data.language.chat --checkpoint PATH``. Dialogue
training is causal, so response tokens are generated autoregressively. Optional
candidate batching evaluates several complete continuations concurrently; it
does not imply a separately trained planning head.
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import fields
from pathlib import Path

import torch

from initium.data.language.checkpoint import file_sha256
from initium.data.language.config import ArchitectureConfig, LanguageRunConfig, LossWeights
from initium.data.language.model import LanguageWorldModel
from initium.data.language.tokenizer import load_tokenizer


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="language checkpoint, best snapshot, or legacy model file",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        help="defaults to the tokenizer path saved in the checkpoint config",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="fallback run config for legacy checkpoints without embedded config",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument(
        "--candidates",
        type=int,
        default=1,
        help="parallel sampled replies; best mean log-probability is shown",
    )
    parser.add_argument("--system-prompt", default="You are a helpful assistant.")
    parser.add_argument(
        "--weights",
        choices=("raw", "ema"),
        default="ema",
        help="EMA is used when available; legacy files fall back to raw",
    )
    return parser.parse_args()


def _config_from_payload(payload, fallback_path):
    raw = payload.get("config") or payload.get("run_config")
    if not isinstance(raw, dict):
        if fallback_path is None:
            raise ValueError("legacy checkpoint has no run config; supply --config")
        return LanguageRunConfig.load(fallback_path), {}

    arch_raw = dict(raw.get("architecture", {}))
    tuple_fields = {
        "neuromod_combine",
        "neuromod_groups",
        "modulation_targets",
        "modulation_blocks",
        "workspace_moe_broadcast_blocks",
        "workspace_broadcast_blocks",
        "workspace_competition_blocks",
        "workspace_feedback_broadcast_blocks",
    }
    for key in tuple_fields & arch_raw.keys():
        arch_raw[key] = tuple(arch_raw[key])
    if "workspace_intermediate_write_stages" in arch_raw:
        arch_raw["workspace_intermediate_write_stages"] = tuple(
            tuple(stage) for stage in arch_raw["workspace_intermediate_write_stages"]
        )
    valid_arch = {item.name for item in fields(ArchitectureConfig)}
    unknown_arch = set(arch_raw) - valid_arch
    if unknown_arch:
        warnings.warn(
            f"ignoring legacy architecture settings: {sorted(unknown_arch)}", stacklevel=2
        )
        arch_raw = {key: value for key, value in arch_raw.items() if key in valid_arch}
    root_names = {
        item.name
        for item in fields(LanguageRunConfig)
        if item.name not in {"architecture", "loss_weights"}
    }
    root = {key: value for key, value in raw.items() if key in root_names}
    loss_names = {item.name for item in fields(LossWeights)}
    loss = {key: value for key, value in raw.get("loss_weights", {}).items() if key in loss_names}
    return LanguageRunConfig(
        **root, architecture=ArchitectureConfig(**arch_raw), loss_weights=LossWeights(**loss)
    ), raw


def _state_dict(payload, weight_kind):
    if weight_kind == "ema":
        extra = payload.get("extra_state", {})
        ema = extra.get("ema") if isinstance(extra, dict) else None
        if isinstance(ema, dict) and isinstance(ema.get("shadow"), dict):
            return ema["shadow"], "ema"
        # A best-EMA inference snapshot has its EMA tensors under `model`.
        if payload.get("weight_kind") == "ema" and isinstance(payload.get("model"), dict):
            return payload["model"], "ema"
    for key in ("model", "model_state_dict", "state_dict"):
        value = payload.get(key)
        if isinstance(value, dict) and value and all(torch.is_tensor(v) for v in value.values()):
            return value, "raw"
    if payload and all(torch.is_tensor(v) for v in payload.values()):
        return payload, "raw"
    raise ValueError("checkpoint contains no recognized model state dictionary")


class LanguageChat:
    def __init__(
        self,
        model,
        tokenizer,
        device,
        *,
        max_new_tokens=128,
        temperature=0.8,
        top_p=0.95,
        candidates=1,
        system_prompt="",
        max_sequence_tokens=2048,
    ):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.candidates = candidates
        self.system_prompt = system_prompt.strip()
        self.max_sequence_tokens = int(max_sequence_tokens)
        self.messages: list[tuple[str, str]] = []
        self.pad_id = tokenizer.token_to_id("<pad>")
        self.eos_id = tokenizer.token_to_id("<eos>")
        self.turn_end_id = tokenizer.token_to_id("<turn_end>")
        self.roles = {
            role: tokenizer.token_to_id(f"<{role}>") for role in ("system", "user", "assistant")
        }

    def _encoded_prefix(self, pending_user):
        tokens = []
        if self.system_prompt:
            tokens.extend(
                (
                    self.roles["system"],
                    *self.tokenizer.encode(self.system_prompt, add_special_tokens=False).ids,
                    self.turn_end_id,
                )
            )
        for role, text in (*self.messages, ("user", pending_user)):
            tokens.extend(
                (
                    self.roles[role],
                    *self.tokenizer.encode(text, add_special_tokens=False).ids,
                    self.turn_end_id,
                )
            )
        tokens.append(self.roles["assistant"])
        # Keep the most recent context within the model's trained window.
        limit = self.max_sequence_tokens
        if len(tokens) > limit - 1:
            tokens = tokens[-(limit - 1) :]
        return tokens

    @staticmethod
    def _pad(sequences, pad_id, device):
        width = max(map(len, sequences))
        batch = torch.full((len(sequences), width), pad_id, dtype=torch.long, device=device)
        lengths = []
        for i, sequence in enumerate(sequences):
            lengths.append(len(sequence))
            batch[i, : len(sequence)] = torch.as_tensor(sequence, dtype=torch.long, device=device)
        return batch, lengths

    def _sample(self, logits):
        logits = logits.float() / self.temperature
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        remove = probs.cumsum(dim=-1) - probs > self.top_p
        sorted_logits[remove] = -torch.inf
        filtered = torch.full_like(logits, -torch.inf)
        filtered.scatter_(1, sorted_indices, sorted_logits)
        probabilities = torch.softmax(filtered, dim=-1)
        sampled = torch.multinomial(probabilities, num_samples=1).squeeze(1)
        log_prob = torch.log_softmax(logits, dim=-1).gather(1, sampled[:, None]).squeeze(1)
        return sampled, log_prob

    @torch.inference_mode()
    def reply(self, text):
        prefix = self._encoded_prefix(text)
        sequences = [prefix.copy() for _ in range(self.candidates)]
        scores = [0.0] * self.candidates
        score_counts = [0] * self.candidates
        finished = [False] * self.candidates
        for _ in range(self.max_new_tokens):
            inputs = [sequence[-self.max_sequence_tokens :] for sequence in sequences]
            batch, lengths = self._pad(inputs, self.pad_id, self.device)
            output = self.model(batch)
            rows = torch.arange(len(sequences), device=self.device)
            logits = output.logits[rows, torch.tensor(lengths, device=self.device) - 1]
            next_ids, log_probs = self._sample(logits)
            for i, token in enumerate(next_ids.tolist()):
                if finished[i]:
                    continue
                if token in (self.eos_id, self.turn_end_id):
                    finished[i] = True
                    continue
                sequences[i].append(token)
                scores[i] += float(log_probs[i])
                score_counts[i] += 1
            if all(finished):
                break

        ranked = [scores[i] / max(1, score_counts[i]) for i in range(len(sequences))]
        best = max(range(len(ranked)), key=ranked.__getitem__)
        response_ids = sequences[best][len(prefix) :]
        response = self.tokenizer.decode(response_ids, skip_special_tokens=True).strip()
        self.messages.extend((("user", text), ("assistant", response)))
        return response, ranked[best]

    def reset(self):
        self.messages.clear()


def main():
    args = _arguments()
    if args.max_new_tokens < 1 or args.candidates < 1:
        raise SystemExit("--max-new-tokens and --candidates must be positive")
    if args.temperature <= 0 or not 0 < args.top_p <= 1:
        raise SystemExit("--temperature must be positive and --top-p must be in (0, 1]")

    checkpoint_path = args.checkpoint.expanduser().resolve()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config, raw_config = _config_from_payload(payload, args.config)
    tokenizer_path = args.tokenizer_path or Path(config.tokenizer_path)
    tokenizer_path = tokenizer_path.expanduser()
    if not tokenizer_path.is_absolute():
        tokenizer_path = (Path.cwd() / tokenizer_path).resolve()
    if payload.get("tokenizer_sha256"):
        digest = file_sha256(tokenizer_path)
        if digest != payload["tokenizer_sha256"]:
            raise SystemExit("selected tokenizer does not match checkpoint tokenizer hash")
    tokenizer = load_tokenizer(tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size != config.vocab_size:
        raise SystemExit(
            f"checkpoint vocab size {config.vocab_size} != tokenizer size {vocab_size}"
        )

    model = LanguageWorldModel(
        vocab_size,
        hidden_size=config.hidden_size,
        architecture=config.architecture,
        pad_token_id=tokenizer.token_to_id("<pad>"),
        workspace_kv_direct_answer_head=config.workspace_kv_direct_answer_weight > 0,
    )
    state, kind = _state_dict(payload, args.weights)
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        warnings.warn(
            "legacy checkpoint loaded non-strictly: "
            f"missing={incompatible.missing_keys[:8]}, unexpected={incompatible.unexpected_keys[:8]}",
            stacklevel=2,
        )
    device = torch.device(args.device)
    model.to(device=device, dtype=torch.float32)
    model.backbone.workspace_eval_bypass = bool(raw_config.get("workspace_null", False))
    print(
        f"Loaded {checkpoint_path.name} (step={payload.get('step', 'unknown')}, "
        f"weights={kind}, device={device}, blocks={config.architecture.split_graph_num_blocks})."
    )
    if args.candidates > 1:
        print(
            f"Generating {args.candidates} candidate replies in parallel; ranking by mean model log-probability."
        )
    del payload

    chat = LanguageChat(
        model,
        tokenizer,
        device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        candidates=args.candidates,
        system_prompt=args.system_prompt,
        max_sequence_tokens=config.max_sequence_tokens,
    )
    print("Chat ready. Commands: /reset, /quit")
    while True:
        try:
            message = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not message:
            continue
        if message.lower() in {"/quit", "/exit"}:
            break
        if message.lower() == "/reset":
            chat.reset()
            print("Conversation reset.")
            continue
        try:
            answer, score = chat.reply(message)
            print(f"assistant> {answer}")
            if args.candidates > 1:
                print(f"[selected mean log-probability: {score:.3f}]")
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("Generation ran out of GPU memory. Reduce --candidates or --max-new-tokens.")


if __name__ == "__main__":
    main()
