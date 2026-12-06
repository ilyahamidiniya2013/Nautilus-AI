"""
Byte-Pair Encoding (BPE) tokenizer, written from scratch.

Same idea as GPT-2's tokenizer:
  1. Split text into raw UTF-8 bytes (256 base tokens).
  2. Repeatedly find the most frequent adjacent pair of tokens and merge it
     into a new token, until the vocabulary reaches the target size.
  3. Encoding = replay the learned merges in order of priority.
  4. Decoding = concatenate each token's bytes and UTF-8 decode.

No external dependencies beyond the standard library.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from typing import Dict, List, Tuple


def get_stats(tokens: List[int], counts: Counter | None = None) -> Counter:
    """Count occurrences of each adjacent token pair in a token sequence."""
    counts = Counter() if counts is None else counts
    for pair in zip(tokens, tokens[1:]):
        counts[pair] += 1
    return counts


def merge(tokens: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
    """Replace every occurrence of `pair` inside `tokens` with `new_id`.

    Runs left-to-right so overlapping occurrences like "aaa" with pair (a, a)
    merge greedily as (aa), a.
    """
    out: List[int] = []
    i = 0
    n = len(tokens)
    while i < n:
        if i < n - 1 and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


class BPETokenizer:
    """A minimal, correct, saveable byte-level BPE tokenizer."""

    def __init__(self) -> None:
        # pair -> new token id, in the order the merges were learned.
        # Training must apply merges in this exact order when encoding.
        self.merges: Dict[Tuple[int, int], int] = {}
        # token id -> raw bytes. Ids 0..255 are the byte alphabet.
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Learn `vocab_size - 256` merges from `text`."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 (the byte alphabet)")
        if vocab_size > 256 + 2**23:
            raise ValueError("vocab_size is unreasonably large")

        tokens: List[int] = list(text.encode("utf-8"))
        num_merges = vocab_size - 256

        for step in range(num_merges):
            counts = get_stats(tokens)
            if not counts:
                break  # corpus exhausted: nothing left to merge

            pair, freq = max(counts.items(), key=lambda kv: kv[1])
            if freq < 2:
                break  # merging pairs that occur once adds noise, not compression

            new_id = 256 + step
            tokens = merge(tokens, pair, new_id)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

            if verbose and step % 50 == 0:
                print(
                    f"merge {step:>6}/{num_merges}: {pair} -> {new_id}"
                    f" (freq {freq}, vocab '{self.vocab[new_id]!r}')"
                )

    # ------------------------------------------------------------------ #
    # Encoding / decoding
    # ------------------------------------------------------------------ #

    def encode(self, text: str) -> List[int]:
        """Encode text into token ids by replaying learned merges in order."""
        tokens: List[int] = list(text.encode("utf-8"))
        while len(tokens) >= 2:
            # Choose the merge with the lowest (earliest-learned) rank,
            # exactly like GPT-2's encoding procedure.
            pair = min(
                zip(tokens, tokens[1:]),
                key=lambda p: self.merges.get(p, float("inf")),
            )
            if pair not in self.merges:
                break  # no more known pairs: done
            tokens = merge(tokens, pair, self.merges[pair])
        return tokens

    def decode(self, ids: List[int]) -> str:
        """Decode token ids back into a string."""
        try:
            raw = b"".join(self.vocab[i] for i in ids)
        except KeyError as e:
            raise KeyError(f"unknown token id: {e.args[0]}") from None
        return raw.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    def save(self, path: str) -> None:
        """Save vocab/merges as JSON (human-inspectable, safe to commit)."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "type": "nautilus.bpe",
            "version": 1,
            # store merges as "a b": new_id with a, b as token ids
            "merges": {f"{a} {b}": v for (a, b), v in self.merges.items()},
            "vocab": {str(k): v.hex() for k, v in self.vocab.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        tok = cls()
        tok.merges = {
            (int(a), int(b)): int(v)
            for key, v in payload["merges"].items()
            for a, b in [key.split(" ")]
        }
        tok.vocab = {int(k): bytes.fromhex(v) for k, v in payload["vocab"].items()}
        return tok

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def roundtrip_ok(self, text: str) -> bool:
        """Sanity check: decode(encode(x)) == x for arbitrary text."""
        return self.decode(self.encode(text)) == text


if __name__ == "__main__":
    # Tiny self-test
    tok = BPETokenizer()
    corpus = "the nautilus drifted deeper. the nautilus glowed. deeper, deeper!"
    tok.train(corpus, vocab_size=280, verbose=True)
    sample = "the nautilus drifted deeper!"
    ids = tok.encode(sample)
    print("ids:", ids)
    print("decoded:", repr(tok.decode(ids)))
    assert tok.roundtrip_ok(sample), "roundtrip failed"
    assert tok.roundtrip_ok("unicode test: 🐚 حباب 🫧"), "unicode roundtrip failed"
    print(f"OK | vocab size: {tok.vocab_size}, compression: "
          f"{len(sample.encode('utf-8'))} bytes -> {len(ids)} tokens")
