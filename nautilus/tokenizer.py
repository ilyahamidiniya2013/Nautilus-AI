"""
NAUTILUS BPE tokenizer — trained from scratch on project data.

Token id layout:
    0..3    special tokens: <pad> <unk> <bos> <eos>
    4..259  the 256 raw UTF-8 byte tokens (byte-level fallback guarantees
            lossless roundtrip for ANY language: Persian, English, code, math)
    260..   learned BPE merges (target vocabulary: 65536)

Training is line-pretokenized (merges never cross document lines) and stops
early when no adjacent pair occurs twice — the honest behavior on limited
data. Full 65536 vocab is reached with real corpora scale (see DATA_SOURCES.md).
"""

from __future__ import annotations

import json
import os
from collections import Counter
from typing import Dict, List, Tuple

from .architecture import SPECIAL_TOKENS, BYTE_ALPHABET_OFFSET


def _pair_counts(tokens: List[int], counts: Counter | None = None) -> Counter:
    counts = Counter() if counts is None else counts
    for pair in zip(tokens, tokens[1:]):
        counts[pair] += 1
    return counts


def _merge(tokens: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
    out: List[int] = []
    i, n = 0, len(tokens)
    while i < n:
        if i < n - 1 and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


class NautilusTokenizer:
    def __init__(self, vocab_size: int = 65536) -> None:
        self.target_vocab_size = vocab_size
        self.merges: Dict[Tuple[int, int], int] = {}
        offset = BYTE_ALPHABET_OFFSET
        # ids 4..259 map to bytes 0..255 (lossless fallback for any language)
        self.vocab: Dict[int, bytes] = {offset + i: bytes([i]) for i in range(256)}
        self.special_to_id: Dict[str, int] = {
            tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        self.id_to_special: Dict[int, str] = {
            i: tok for i, tok in enumerate(SPECIAL_TOKENS)}

    # -------------------------------------------------------------- train #

    def train(self, text: str, verbose: bool = False) -> None:
        """Learn merges on line-pretokenized text until target vocab or
        no pair occurs >= 2 times."""
        offset = BYTE_ALPHABET_OFFSET
        assert self.target_vocab_size >= offset + 256

        segments: List[List[int]] = [
            list(seg.encode("utf-8")) for seg in text.split("\n") if seg]

        num_merges = self.target_vocab_size - (offset + 256)
        next_id = offset + 256
        for step in range(num_merges):
            counts: Counter = Counter()
            for seg in segments:
                _pair_counts(seg, counts)
            if not counts:
                break
            pair, freq = max(counts.items(), key=lambda kv: kv[1])
            if freq < 2:
                break
            for idx, seg in enumerate(segments):
                segments[idx] = _merge(seg, pair, next_id)
            self.merges[pair] = next_id
            self.vocab[next_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            next_id += 1
            if verbose and step % 500 == 0:
                print(f"  merge {step}: {pair} -> {next_id-1} (freq {freq})")
        self._actual_vocab_size = offset + 256 + len(self.merges)

    # ------------------------------------------------------- encode/decode #

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.special_to_id["<bos>"])
        lines = text.split("\n")
        for li, line in enumerate(lines):
            toks: List[int] = [BYTE_ALPHABET_OFFSET + b for b in line.encode("utf-8")]
            while len(toks) >= 2:
                pair = min(
                    zip(toks, toks[1:]),
                    key=lambda p: self.merges.get(p, float("inf")))
                if pair not in self.merges:
                    break
                toks = _merge(toks, pair, self.merges[pair])
            ids.extend(toks)
            if li < len(lines) - 1:
                ids.append(BYTE_ALPHABET_OFFSET + 10)  # newline between lines
        if add_eos:
            ids.append(self.special_to_id["<eos>"])
        return ids

    def decode(self, ids: List[int]) -> str:
        chunks: List[bytes] = []
        for i in ids:
            if i in self.id_to_special:
                chunks.append(self.id_to_special[i].encode("utf-8"))
                continue
            if i not in self.vocab:
                raise KeyError(f"unknown token id {i}")
            chunks.append(self.vocab[i])
        return b"".join(chunks).decode("utf-8", errors="replace")

    # --------------------------------------------------------- persistence #

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "format": "nautilus.bpe.v2",
            "target_vocab_size": self.target_vocab_size,
            "actual_vocab_size": getattr(self, "_actual_vocab_size",
                                         BYTE_ALPHABET_OFFSET + 256 + len(self.merges)),
            "special_tokens": SPECIAL_TOKENS,
            "merges": {f"{a} {b}": v for (a, b), v in self.merges.items()},
            "vocab_hex": {str(k): v.hex() for k, v in self.vocab.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "NautilusTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        tok = cls(payload["target_vocab_size"])
        tok._actual_vocab_size = payload["actual_vocab_size"]
        tok.merges = {
            (int(a), int(b)): int(v)
            for key, v in payload["merges"].items()
            for a, b in [key.split(" ")]
        }
        tok.vocab = {int(k): bytes.fromhex(v) for k, v in payload["vocab_hex"].items()}
        return tok

    # -------------------------------------------------------------- helpers #

    @property
    def vocab_size(self) -> int:
        return getattr(self, "_actual_vocab_size",
                       BYTE_ALPHABET_OFFSET + 256 + len(self.merges))

    def roundtrip_ok(self, text: str) -> bool:
        ids = self.encode(text, add_bos=True, add_eos=True)
        decoded = self.decode(ids)
        for tok in SPECIAL_TOKENS:
            decoded = decoded.replace(tok, "")
        return decoded == text


if __name__ == "__main__":
    tok = NautilusTokenizer(vocab_size=2048)
    corpus = (
        "The nautilus drifted through the deep ocean. 2 + 2 = 4, x**2 - 1 = (x-1)(x+1).\n"
        "def add(a, b):\n    return a + b  # the little robot blinked and said hello\n"
        "ناتیلوس در اعماق اقیانوس شنا می‌کند. ریاضیات: ۱۲ × ۳ = ۳۶. او گفت: سلام!\n"
        "Вода была тёмной и холодной. La mer était calme. 数式 y = mx + b.\n"
    ) * 40
    tok.train(corpus, verbose=True)
    tests = [
        "the nautilus drifted deeper!",
        "ناتیلوس در اعماق اقیانوس شنا می‌کند. سلام دنیا! 🐚",
        "def solve(x):\n    return x**2 - 1",
        "數學 123 + ٤٥٦ = خ",
    ]
    for t in tests:
        assert tok.roundtrip_ok(t), f"roundtrip failed: {t!r}"
        ids = tok.encode(t)
        print(f"OK ({len(t.encode('utf-8')):3d}B -> {len(ids):3d} tok): {t[:40]!r}")
    print("special ids:", tok.special_to_id, "| vocab size:", tok.vocab_size)
    print("ALL TOKENIZER TESTS PASSED")
