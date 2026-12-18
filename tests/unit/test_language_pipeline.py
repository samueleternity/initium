"""Essential contracts for the language training task family."""

import json
import random

import numpy as np
import pytest
import torch

from initium.data.language.batch_stream import JsonlBatchStream
from initium.data.language.collators import LanguageCollator
from initium.data.language.config import ArchitectureConfig, LanguageRunConfig, LossWeights
from initium.data.language.corpus import iter_token_shards, stable_split
from initium.data.language.dialogue import encode_dialogue, read_dialogues
from initium.data.language.objectives import (
    LossBundle,
    causal_lm_loss,
    chunked_lm_loss,
    logic_state_loss,
    same_state_loss,
    transition_loss,
)
from initium.data.language.packed_stream import PackedTokenBatchStream
from initium.data.language.schema import Dialogue, DialogueTurn
from initium.data.language.state_data import apply_action, make_view_pair, sample_world
from initium.data.language.state_records import write_synthetic_state_data
from initium.data.language.workspace_key_value import (
    answer_accuracy,
    candidate_answer_metrics,
    key_value_retrieval_loss,
)


class TinyTokenizer:
    """Word tokenizer with the language pipeline's special-token contract."""

    specials = [
        "<pad>",
        "<unk>",
        "<bos>",
        "<eos>",
        "<system>",
        "<user>",
        "<assistant>",
        "<tool>",
        "<turn_end>",
        "<state>",
        "<action>",
        "<memory>",
        "<refusal>",
    ]

    def __init__(self):
        self.ids = {token: i for i, token in enumerate(self.specials)}
        self.words = {i: token for token, i in self.ids.items()}

    def token_to_id(self, token):
        return self.ids.get(token)

    def get_vocab_size(self):
        return len(self.ids)

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        tokens = text.split()
        ids = []
        for token in tokens:
            if token not in self.ids:
                index = len(self.ids)
                self.ids[token] = index
                self.words[index] = token
            ids.append(self.ids[token])
        return type("Encoding", (), {"ids": ids})()

    def decode(self, ids, skip_special_tokens=True):
        values = [self.words[int(index)] for index in ids]
        if skip_special_tokens:
            values = [value for value in values if value not in self.specials]
        return " ".join(values)


@pytest.fixture
def tokenizer():
    return TinyTokenizer()


def test_state_transition_and_paraphrase_pair_preserve_world_facts():
    state = sample_world(random.Random(7))
    repeated = sample_world(random.Random(7))
    assert state == repeated

    subject = state.relations[0].subject
    old_place = state.relations[0].object
    new_place = next(
        place
        for place in (
            "the kitchen",
            "the garden",
            "the office",
            "the hallway",
            "the studio",
            "the library",
            "the workshop",
            "the balcony",
            "the attic",
            "the cellar",
            "the lobby",
            "the garage",
        )
        if place != old_place
    )
    valid = apply_action(state, f"move {subject} to {new_place}")
    assert valid.valid
    assert valid.after.time == state.time + 1
    assert any(f.subject == subject and f.object == new_place for f in valid.after.relations)
    assert any(f.subject != subject and f.object == old_place for f in valid.after.relations)

    invalid = apply_action(state, f"move {subject} to the moon")
    assert not invalid.valid
    assert invalid.after.relations == state.relations

    pair = make_view_pair(state, seed=3, split="validation")
    assert pair.state_id == state.state_id
    assert pair.first != pair.second
    assert pair.split == "validation"


def test_synthetic_state_files_have_split_task_rows(tmp_path):
    paths = write_synthetic_state_data(tmp_path, count=3, seed=19)
    views = [json.loads(line) for line in open(paths["state_views"], encoding="utf-8")]
    transitions = [json.loads(line) for line in open(paths["transitions"], encoding="utf-8")]
    logic = [json.loads(line) for line in open(paths["logic"], encoding="utf-8")]
    assert len(views) == len(transitions) == 3
    assert len(logic) == 24
    state_ids = [
        *(row["state_id"] for row in views),
        *(row["before"]["state_id"] for row in transitions),
        *(row["state_id"] for row in logic),
    ]
    assert all(
        row["split"] == stable_split(state_id)
        for row, state_id in zip(views + transitions + logic, state_ids)
    )
    assert {row["label"] for row in logic} == {
        "valid_transition",
        "invalid_transition",
        "relation_composition_true",
        "relation_composition_false",
        "contradiction",
        "consistent",
        "counterfactual_changed",
        "counterfactual_unchanged",
    }


def test_dialogue_encoder_supervises_assistant_turns_only(tokenizer):
    dialogue = Dialogue(
        "conv-1",
        (
            DialogueTurn("system", "be brief"),
            DialogueTurn("user", "hello there"),
            DialogueTurn("assistant", "hello back"),
        ),
    )
    encoded = encode_dialogue(dialogue, tokenizer)
    role_ids = [tokenizer.token_to_id(f"<{role}>") for role in ("system", "user", "assistant")]
    assert encoded["input_ids"][0] == role_ids[0]
    assert encoded["input_ids"][4] == role_ids[1]
    assert encoded["input_ids"][8] == role_ids[2]
    assert encoded["labels"][:8] == [-100] * 8
    assert encoded["labels"][8:] == encoded["input_ids"][8:]


def test_dialogue_reader_rejects_empty_turns_and_unknown_roles(tmp_path):
    path = tmp_path / "dialogue.jsonl"
    path.write_text(
        json.dumps(
            {
                "conversation_id": "x",
                "turns": [
                    {"role": "alien", "content": "hello"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid roles"):
        list(read_dialogues(path))
    path.write_text(
        json.dumps(
            {
                "conversation_id": "x",
                "turns": [
                    {"role": "user", "content": "  "},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="empty turn"):
        list(read_dialogues(path))


def test_collators_build_all_language_task_shapes_and_masks(tokenizer):
    collator = LanguageCollator(tokenizer, max_length=32)
    text = collator.text([{"input_ids": [13, 14, 15]}, {"input_ids": [16]}])
    assert text["input_ids"].shape == (2, 3)
    assert text["labels"][1, 1:].tolist() == [-100, -100]

    same = collator.same_state(
        [
            {"state_id": "s1", "first": "Mira in kitchen", "second": "Mira kitchen"},
            {"state_id": "s2", "first": "key on desk", "second": "desk holds key"},
        ]
    )
    assert same["first_ids"].shape == same["second_ids"].shape
    assert same["state_ids"] == ["s1", "s2"]
    with pytest.raises(ValueError, match="state_id"):
        collator.same_state([{"first": "one", "second": "two"}])

    state = {
        "time": 0,
        "entities": ["Mira"],
        "relations": [
            {"subject": "Mira", "relation": "is in", "object": "the kitchen"},
        ],
    }
    transition = collator.transition(
        [
            {
                "before": state,
                "after": state,
                "action": "move Mira to the garden",
                "valid": True,
            }
        ]
    )
    assert transition["action_ids"].shape == (1,)
    assert transition["valid"].tolist() == [True]

    logic = collator.logic(
        [
            {"query": "is move valid", "label": "valid_transition"},
            {"query": "is move valid", "label": "contradiction"},
        ]
    )
    assert logic["labels"].tolist() == [0, 4]
    with pytest.raises(ValueError, match="unknown logic label"):
        collator.logic([{"query": "q", "label": "unknown"}])

    dialogue = collator.dialogue(
        [
            {
                "input_ids": [4, 17, 8, 6, 18, 8],
                "labels": [-100, -100, -100, 6, 18, 8],
            }
        ]
    )
    assert dialogue["labels"].tolist() == [[-100, -100, -100, 6, 18, 8]]


def test_workspace_kv_collator_preserves_bindings_and_single_answer_target(tokenizer):
    collator = LanguageCollator(tokenizer, max_length=8)
    batch = collator.workspace_key_value(
        [
            {
                "input_ids": [20, 21, 22, 23, 24, 25, 26, 27, 28, 29],
                "value_positions": [1, 3],
                "query_position": 7,
                "answer_position": 8,
                "answer_token_id": 29,
                "target_index": 1,
            }
        ]
    )
    assert batch["input_ids"].shape == (1, 8)
    assert batch["value_positions"].tolist() == [[1, 3]]
    assert batch["query_positions"].tolist() == [5]
    assert batch["answer_positions"].tolist() == [6]
    assert batch["labels"][0, 6].item() == 29
    assert (batch["labels"] != -100).sum().item() == 1


def test_language_objective_losses_are_finite_masked_and_differentiable():
    torch.manual_seed(5)
    logits = torch.randn(2, 4, 7, requires_grad=True)
    tokens = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 0]])
    tokens[1, 3] = -100
    full = causal_lm_loss(logits, tokens)
    hidden = torch.randn(2, 4, 5, requires_grad=True)
    weight = torch.randn(7, 5, requires_grad=True)
    chunked = chunked_lm_loss(hidden, weight, tokens, chunk=2)
    reference = causal_lm_loss(torch.nn.functional.linear(hidden, weight), tokens)
    assert torch.allclose(chunked, reference, atol=1e-6)
    (full + chunked).backward()
    assert hidden.grad is not None and weight.grad is not None
    assert causal_lm_loss(logits.detach(), torch.full((2, 4), -100)).item() == 0

    first = torch.randn(4, 6, requires_grad=True)
    second = first.detach().clone().requires_grad_()
    agreement = same_state_loss(first, second)
    assert torch.isfinite(agreement)
    assert transition_loss(first, first.detach()).item() >= 0
    logic_logits = torch.randn(3, 8, requires_grad=True)
    logic_loss = logic_state_loss(logic_logits, torch.tensor([0, 3, 7]))
    bundle = LossBundle(text=full.detach(), logic=logic_loss)
    combined = bundle.total(LossWeights(text=1.0, logic=0.5))
    combined.backward()
    assert torch.isfinite(combined)


def test_workspace_kv_losses_and_answer_metrics_use_target_positions():
    readout = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    candidate_hidden = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
    batch = {
        "query_positions": torch.tensor([1]),
        "value_positions": torch.tensor([[0, 2]]),
        "target_indices": torch.tensor([0]),
    }
    loss, accuracy, scores = key_value_retrieval_loss(readout, candidate_hidden, batch)
    assert loss.item() < 0.001
    assert accuracy.item() == 1.0
    assert scores.shape == (1, 2)
    with pytest.raises(RuntimeError, match="did not expose"):
        key_value_retrieval_loss(None, candidate_hidden, batch)

    tokens = torch.tensor([[4, 8, 9]])
    answer_batch = batch | {
        "input_ids": tokens,
        "target_indices": torch.tensor([1]),
        "answer_positions": torch.tensor([2]),
        "answer_token_ids": torch.tensor([9]),
    }
    logits = torch.zeros(1, 3, 12)
    logits[0, 1, 9] = 4
    assert answer_accuracy(logits, answer_batch).item() == 1.0
    candidate_loss, candidate_acc, margin = candidate_answer_metrics(logits, answer_batch)
    assert torch.isfinite(candidate_loss)
    assert candidate_acc.item() == 1.0
    assert margin.item() == 4.0


def test_jsonl_and_packed_streams_resume_at_the_same_next_batch(tmp_path):
    shard = tmp_path / "rows.jsonl"
    shard.write_text(
        "".join(json.dumps({"id": i, "split": "train"}) + "\n" for i in range(7)), encoding="utf-8"
    )
    stream = JsonlBatchStream([shard], batch_size=2, seed=23)
    stream.next_batch()
    state = stream.state_dict()
    expected = stream.next_batch()
    resumed = JsonlBatchStream([shard], batch_size=2, seed=23, state=state)
    assert resumed.next_batch() == expected

    packed_path = tmp_path / "tokens.u16"
    np.arange(50, dtype=np.uint16).astype("<u2").tofile(packed_path)
    packed = PackedTokenBatchStream(
        packed_path,
        token_count=50,
        batch_size=2,
        sequence_length=8,
        seed=31,
    )
    packed.next_batch()
    packed_state = packed.state_dict()
    next_batch = packed.next_batch()
    packed_resumed = PackedTokenBatchStream(
        packed_path,
        token_count=50,
        batch_size=2,
        sequence_length=8,
        seed=31,
        state=packed_state,
    )
    assert packed_resumed.next_batch() == next_batch
    assert all(len(row["input_ids"]) == 8 for row in next_batch)


def test_token_shards_split_and_config_validation(tmp_path):
    shard = tmp_path / "tokens.jsonl"
    shard.write_text(
        json.dumps({"input_ids": [1, 2, 3, 4, 5], "split": "train", "doc_id": "doc-a"}) + "\n",
        encoding="utf-8",
    )
    assert [row["input_ids"] for row in iter_token_shards([shard], max_length=3)] == [
        [1, 2, 3],
        [4, 5],
    ]
    assert stable_split("same-doc") == stable_split("same-doc")
    assert stable_split("same-doc") in {"train", "validation", "test"}

    config = LanguageRunConfig(vocab_size=320, hidden_size=16, batch_size=2)
    assert config.architecture.workspace_parallel_dense
    with pytest.raises(ValueError, match="inter-layer memory reads require"):
        ArchitectureConfig(memory_inter_layer_read=True)
    with pytest.raises(ValueError, match="at least one objective"):
        LossWeights(text=0, same_state=0, transition=0, logic=0, dialogue=0, workspace_kv=0)
