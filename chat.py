"""
Chat with Nautilus in the terminal.

Wraps your message in the chat template from persona.py and samples a reply.
History is kept so the model has conversational context (within block_size).

Example:
    python3 chat.py --ckpt checkpoints/ckpt_best.pt
    python3 chat.py --temperature 0.7 --show-token-budget
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nautilus.bpe import BPETokenizer                      # noqa: E402
from nautilus.model import GPT, GPTConfig                  # noqa: E402
from nautilus.persona import BOT_TAG, build_prompt         # noqa: E402
from generate import find_tokenizer                        # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with Nautilus")
    parser.add_argument("--ckpt", default="checkpoints/ckpt_best.pt")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        fallback = "checkpoints/ckpt.pt"
        if os.path.exists(fallback):
            args.ckpt = fallback
        else:
            raise SystemExit(f"no checkpoint found ({args.ckpt}); run train.py first")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    tokenizer = find_tokenizer(args.ckpt)

    model = GPT(config)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    print("=" * 60)
    print("  Nautilus chat  |  type 'quit' to exit, 'reset' to clear history")
    print("=" * 60)

    history: list[tuple[str, str]] = []
    while True:
        try:
            user_message = input("\nyou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye!")
            break
        if not user_message:
            continue
        if user_message.lower() == "quit":
            print("bye!")
            break
        if user_message.lower() == "reset":
            history = []
            print("[history cleared]")
            continue

        prompt = build_prompt(history, user_message)
        ids = tokenizer.encode(prompt)
        budget = config.block_size - args.max_new_tokens
        if len(ids) > budget:
            ids = ids[-budget:]  # keep the most recent context
        x = torch.tensor([ids], dtype=torch.long, device=device)

        y = model.generate(
            x,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
        )
        full = tokenizer.decode(y[0].tolist())
        # the reply is everything after the BOT_TAG we appended
        reply = full.rsplit(BOT_TAG, 1)[-1].strip()
        # stop at the next turn tag if the model continues the dialogue
        for stop in ("\n<human>", "\n<nautilus>"):
            if stop in reply:
                reply = reply.split(stop)[0].strip()

        print(f"nautilus > {reply}")
        history.append((user_message, reply))


if __name__ == "__main__":
    main()
