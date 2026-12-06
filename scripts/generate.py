#!/usr/bin/env python3
"""
generate.py — text generation with the trained NAUTILUS checkpoint.

Usage:
  python scripts/generate.py --checkpoint checkpoints/tiny/model.safetensors \
      --prompt "یک قصه درباره ناتیلوس بنویس" --max-new-tokens 120
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from nautilus.architecture import NautilusConfig
from nautilus.export import load_safetensors
from nautilus.safety import safety_wrap, postprocess
from nautilus.tokenizer import NautilusTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/tiny/model.safetensors")
    ap.add_argument("--config", default="configs/nautilus_tiny.json")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    args = ap.parse_args()

    os.chdir(ROOT)
    allowed, refusal = safety_wrap(args.prompt)
    if not allowed:
        print(refusal)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mcfg = NautilusConfig.load(args.config)
    model = load_safetensors(args.checkpoint, mcfg).to(device).eval()
    tokenizer = NautilusTokenizer.load(args.tokenizer)

    idx = torch.tensor([tokenizer.encode(args.prompt, add_bos=True)], device=device)
    out = model.generate(
        idx, args.max_new_tokens, temperature=args.temperature,
        top_k=args.top_k, top_p=args.top_p,
        repetition_penalty=args.repetition_penalty, eos_token_id=3)
    text = tokenizer.decode(out[0].tolist()).replace("<bos>", "").replace("<eos>", "")
    print(postprocess(text.strip()))


if __name__ == "__main__":
    main()
