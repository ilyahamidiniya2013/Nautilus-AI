#!/usr/bin/env python3
"""
evaluate.py — per-domain perplexity + quiz accuracy -> EVALUATION inputs.

Usage:
  python scripts/evaluate.py --checkpoint checkpoints/tiny/ckpt_best.pt \
      --config configs/nautilus_tiny.json --tokenizer checkpoints/tokenizer.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from nautilus.architecture import NautilusConfig
from nautilus.evaluation import full_report, write_report, load_quiz, run_quiz
from nautilus.export import load_safetensors
from nautilus.tokenizer import NautilusTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model(ckpt_path: str, config: str, device: str):
    mcfg = NautilusConfig.load(config)
    model = load_safetensors(ckpt_path, mcfg)
    return model.to(device).eval(), mcfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/tiny/model.safetensors")
    ap.add_argument("--config", default="configs/nautilus_tiny.json")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    os.chdir(ROOT)
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    model, _ = load_model(args.checkpoint, args.config, device)
    tokenizer = NautilusTokenizer.load(args.tokenizer)

    domain_texts: dict[str, list[str]] = {}
    val_path = "data/validation/validation.txt"
    if os.path.exists(val_path):
        paras = [p.strip() for p in open(val_path, encoding="utf-8").read().split("\n\n") if p.strip()]
        domain_texts["validation"] = paras
        fa = [p for p in paras if any("\u0600" <= c <= "\u06FF" for c in p)]
        if fa:
            domain_texts["persian"] = fa

    report = full_report(model, tokenizer, domain_texts, device=device)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    out = "logs/evaluation_results.json"
    write_report(report, out)


if __name__ == "__main__":
    main()
