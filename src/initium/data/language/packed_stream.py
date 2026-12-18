"""Random fixed-length batches from a flat little-endian uint16 token shard."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np


class PackedTokenBatchStream:
    """Memory-map a packed split and sample causal windows without JSON decoding."""

    def __init__(
        self,
        path,
        *,
        token_count: int,
        batch_size: int,
        sequence_length: int,
        seed: int,
        state=None,
        eos_id: int | None = None,
    ):
        self.path = Path(path)
        self.token_count = int(token_count)
        self.batch_size = int(batch_size)
        self.sequence_length = int(sequence_length)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        if self.path.stat().st_size != self.token_count * 2:
            raise ValueError(
                f"{self.path}: expected {self.token_count * 2} bytes for uint16 tokens, "
                f"found {self.path.stat().st_size}"
            )
        if self.token_count < self.sequence_length or self.batch_size < 1:
            raise ValueError("packed shard needs at least one sequence and a positive batch size")
        self.tokens = np.memmap(self.path, mode="r", dtype="<u2", shape=(self.token_count,))
        self.rng = random.Random(seed)
        if state is not None:
            self.rng.setstate(state["rng_state"])
        self.windows_sampled = int((state or {}).get("windows_sampled", 0))
        self.eos_id = eos_id

    def _doc_start(self, max_start):
        """Start of a document that fills the whole window (no EOS inside); falls back to random."""
        length = self.sequence_length
        for _ in range(64):
            probe = self.rng.randint(0, max_start)
            hits = np.flatnonzero(self.tokens[probe : probe + 4096] == self.eos_id)
            if not hits.size:
                continue
            start = probe + int(hits[0]) + 1
            if (
                start <= max_start
                and not (self.tokens[start : start + length] == self.eos_id).any()
            ):
                return start
        return self.rng.randint(0, max_start)

    def next_batch(self):
        max_start = self.token_count - self.sequence_length
        sequences = []
        for _ in range(self.batch_size):
            start = (
                self._doc_start(max_start)
                if self.eos_id is not None
                else self.rng.randint(0, max_start)
            )
            end = start + self.sequence_length
            sequences.append(self.tokens[start:end].astype(np.int64, copy=True).tolist())
        self.windows_sampled += self.batch_size
        return [{"input_ids": sequence, "split": "train"} for sequence in sequences]

    def state_dict(self):
        return {"rng_state": self.rng.getstate(), "windows_sampled": self.windows_sampled}

    def load_state_dict(self, state):
        self.rng.setstate(state["rng_state"])
        self.windows_sampled = int(state.get("windows_sampled", 0))
