#!/usr/bin/env python3
"""
prepare_data.py — run the full data pipeline and train the BPE tokenizer.

Usage:
  python scripts/prepare_data.py --pipeline                 # raw -> splits
  python scripts/prepare_data.py --train-tokenizer --vocab 65536
  python scripts/prepare_data.py --pipeline --train-tokenizer --vocab 2048
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nautilus.data_pipeline import run_pipeline
from nautilus.tokenizer import NautilusTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_FILES = [
    ("data/raw/tiny_en_stories.txt",
     "TinyStories (Eldan & Li 2023), 5000-story subset",
     "CDLA-Sharing-1.0", "stories"),
    ("data/raw/nautilus_persian_seed.txt",
     "NAUTILUS hand-written Persian seed (demo)",
     "CC0-1.0", "language_fa"),
    ("data/raw/demo_en.jsonl",
     "TinyStories demo records (project)",
     "CDLA-Sharing-1.0", "stories"),
]


def run() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", action="store_true")
    ap.add_argument("--train-tokenizer", action="store_true")
    ap.add_argument("--vocab", type=int, default=65536)
    ap.add_argument("--sample-chars", type=int, default=150_000)
    ap.add_argument("--tokenizer-out", default="checkpoints/tokenizer.json")
    args = ap.parse_args()

    os.chdir(ROOT)

    if args.pipeline:
        stats = run_pipeline(RAW_FILES)
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        with open("logs/data_pipeline_stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

    if args.train_tokenizer:
        train_text = open("data/train/train.txt", encoding="utf-8").read()
        if len(train_text) > args.sample_chars:
            train_text = train_text[:args.sample_chars]
        tok = NautilusTokenizer(vocab_size=args.vocab)
        print(f"training BPE on {len(train_text):,} chars -> vocab {args.vocab}")
        tok.train(train_text)
        tok.save(args.tokenizer_out)
        report = {
            "target_vocab_size": args.vocab,
            "actual_vocab_size": tok.vocab_size,
            "merges_learned": len(tok.merges),
            "train_chars": len(train_text),
        }
        print(json.dumps(report, indent=2))
        with open("logs/tokenizer_training.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    run()
