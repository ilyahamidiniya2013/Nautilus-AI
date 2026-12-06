"""
Generate text from a trained checkpoint.

Examples:
    python3 generate.py --prompt "Once upon a time" --max-new-tokens 200
    python3 generate.py --ckpt checkpoints/ckpt_best.pt --temperature 0.7 --top-k 50
    python3 generate.py --prompt ""            # empty prompt: sample from scratch
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nautilus.bpe import BPETokenizer        # noqa: E402
from nautilus.model import GPT, GPTConfig    # noqa: E402


def find_tokenizer(ckpt_path: str) -> BPETokenizer:
    """Look for tokenizer.json next to the data used for training."""
    candidates = [
        os.path.join(os.path.dirname(ckpt_path), "..", "data", "tokenizer.json"),
        os.path.join(os.path.dirname(ckpt_path), "tokenizer.json"),
        os.path.join("data", "tokenizer.json"),
        os.path.join("sample_data", "tokenizer.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            print(f"[tokenizer] {path}")
            return BPETokenizer.load(path)
    raise FileNotFoundError(
        "tokenizer.json not found; run train.py first (it saves one)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with Nautilus")
    parser.add_argument("--ckpt", default="checkpoints/ckpt_best.pt")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=1)
    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        # fall back to the last checkpoint if best doesn't exist yet
        fallback = "checkpoints/ckpt.pt"
        if os.path.exists(fallback):
            args.ckpt = fallback
        else:
            raise SystemExit(f"no checkpoint found ({args.ckpt}); run train.py first")

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    tokenizer = find_tokenizer(args.ckpt)
    if config.vocab_size != tokenizer.vocab_size:
        raise SystemExit(
            f"checkpoint vocab ({config.vocab_size}) != tokenizer vocab "
            f"({tokenizer.vocab_size}); pass --ckpt that matches the tokenizer"
        )

    model = GPT(config)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    print(f"[model] {args.ckpt} @ iter {ckpt['iter']} | device: {device}\n")

    start_ids = tokenizer.encode(args.prompt) if args.prompt else [0]
    x = torch.tensor([start_ids], dtype=torch.long, device=device)

    for i in range(args.num_samples):
        y = model.generate(
            x,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
        text = tokenizer.decode(y[0].tolist())
        print(f"--- sample {i + 1} " + "-" * 50)
        print(text[len(args.prompt):] if args.prompt else text)
        print()


if __name__ == "__main__":
    main()
