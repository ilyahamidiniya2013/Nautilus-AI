#!/usr/bin/env python3
"""
train.py — train NAUTILUS from random initialization.

Usage:
  python scripts/train.py --config configs/nautilus_tiny.json \
      --train-config configs/training_tiny.json \
      --tokenizer checkpoints/tokenizer.json \
      --resume checkpoints/tiny/ckpt.pt   # optional
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from nautilus.architecture import NautilusConfig, count_parameters
from nautilus.tokenizer import NautilusTokenizer
from nautilus.training import Trainer, TrainConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/nautilus_tiny.json")
    ap.add_argument("--train-config", default="configs/training_tiny.json")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--train-data", default="data/train/train.txt")
    ap.add_argument("--val-data", default="data/validation/validation.txt")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--max-iters", type=int, default=None)
    args = ap.parse_args()

    os.chdir(ROOT)

    mcfg = NautilusConfig.load(args.config)
    with open(args.train_config, encoding="utf-8") as f:
        tcfg_kwargs = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    if args.max_iters is not None:
        tcfg_kwargs["max_iters"] = args.max_iters
    tcfg = TrainConfig(**tcfg_kwargs)

    rep = count_parameters(mcfg)
    print(f"model: {rep['total']:,} parameters ({rep['total']/1e9:.3f}B)")
    print(f"from-scratch random init: seed {tcfg.seed}, no pretrained weights")

    tokenizer = NautilusTokenizer.load(args.tokenizer)

    if mcfg.vocab_size != tokenizer.vocab_size:
        print(f"[warn] config vocab {mcfg.vocab_size} != tokenizer vocab "
              f"{tokenizer.vocab_size}; using tokenizer's")
        mcfg.vocab_size = tokenizer.vocab_size

    trainer = Trainer(mcfg, tcfg)
    if args.resume and os.path.exists(args.resume):
        trainer.resume(args.resume)

    if mcfg.vocab_size > 65535:
        raise SystemExit("vocab too large for uint16 token cache")

    data = {
        "train": trainer.load_tokens(args.train_data, tokenizer),
        "validation": trainer.load_tokens(args.val_data, tokenizer),
    }
    print(f"train tokens: {len(data['train']):,} | val tokens: {len(data['validation']):,}")

    t0 = time.time()
    result = trainer.train(data)
    result["wall_seconds"] = round(time.time() - t0, 1)
    result["tokens_seen"] = (result["final_step"] * tcfg.batch_size *
                             tcfg.grad_accum * tcfg.block_size)
    print(json.dumps(result, indent=2))
    with open("logs/last_run.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
