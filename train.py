"""
Train the Nautilus LLM from scratch.

Full pipeline:
  1. Read corpus text -> train (or load) a BPE tokenizer -> encode corpus once
     into a flat token file (much faster than re-encoding every epoch).
  2. Sample random training batches of (inputs, targets) where targets are the
     inputs shifted by one position.
  3. AdamW + cosine LR schedule with linear warmup + gradient clipping +
     gradient accumulation (to simulate large batches on small GPUs).
  4. Periodic validation loss / perplexity, checkpointing, and resume support.

Usage examples:
    # quick CPU smoke test on the bundled sample corpus
    python3 train.py --data sample --max-iters 200

    # real run on TinyStories (works on a free Colab T4)
    python3 data/prepare_data.py --n-stories 50000
    python3 train.py --data data --max-iters 20000

    # resume an interrupted run
    python3 train.py --data data --resume checkpoints/ckpt.pt
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nautilus.bpe import BPETokenizer          # noqa: E402
from nautilus.model import GPT, GPTConfig      # noqa: E402


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def encode_corpus(text_path: str, tokenizer_path: str, cache_path: str,
                  vocab_size: int, tokenizer_sample_chars: int) -> torch.Tensor:
    """Encode a text file to one flat uint16 tensor, with a disk cache.

    uint16 works because our vocab sizes fit in 16 bits (<= 65535).
    Tokenizer training uses only the first `tokenizer_sample_chars` characters
    (standard practice: merge statistics converge long before the full corpus)
    and encoding happens line-by-line, which also prevents merges from
    crossing story boundaries.
    """
    if os.path.exists(cache_path):
        print(f"[data] using cached tokens: {cache_path}")
        return torch.load(cache_path)

    with open(text_path, "r", encoding="utf-8") as f:
        text = f.read()

    if os.path.exists(tokenizer_path):
        tokenizer = BPETokenizer.load(tokenizer_path)
        print(f"[data] loaded tokenizer with vocab {tokenizer.vocab_size}")
    else:
        train_slice = text[:tokenizer_sample_chars]
        print(f"[data] training BPE tokenizer on {len(train_slice):,} chars "
              f"(vocab_size={vocab_size}) ...")
        tokenizer = BPETokenizer()
        tokenizer.train(train_slice, vocab_size=vocab_size)
        tokenizer.save(tokenizer_path)

    ids: list[int] = []
    for line in text.splitlines():
        ids.extend(tokenizer.encode(line))
        ids.extend(tokenizer.encode("\n"))
    max_id = tokenizer.vocab_size - 1
    dtype = torch.uint16 if max_id < 2**16 else torch.int32
    tokens = torch.tensor(ids, dtype=dtype)
    torch.save(tokens, cache_path)
    print(f"[data] encoded {len(text):,} chars -> {len(ids):,} tokens "
          f"({len(text.encode('utf-8')) / max(len(ids), 1):.2f} bytes/token)")
    return tokens


def get_batch(data: torch.Tensor, block_size: int, batch_size: int,
              device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Random (inputs, targets) batch; targets are inputs shifted by one."""
    max_start = len(data) - block_size - 1
    if max_start <= 0:
        raise ValueError(
            f"corpus too small: need > {block_size + 1} tokens, got {len(data)}"
        )
    ix = torch.randint(max_start, (batch_size,))
    x = torch.stack([data[i:i + block_size].long() for i in ix])
    y = torch.stack([data[i + 1:i + 1 + block_size].long() for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model: GPT, train_data: torch.Tensor, val_data: torch.Tensor,
                  args, device: str) -> dict[str, float]:
    """Average loss over eval_iters batches for each split."""
    model.eval()
    out: dict[str, float] = {}
    for name, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            x, y = get_batch(data, args.block_size, args.batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


# --------------------------------------------------------------------------- #
# LR schedule: linear warmup -> cosine decay to min_lr
# --------------------------------------------------------------------------- #

def get_lr(it: int, warmup_iters: int, max_iters: int, max_lr: float,
           min_lr: float) -> float:
    if it < warmup_iters:
        return max_lr * (it + 1) / warmup_iters
    if it >= max_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Nautilus LLM")
    # data
    parser.add_argument("--data", default="data",
                        help="'data' (real corpus dir) or 'sample' (bundled corpus)")
    parser.add_argument("--vocab-size", type=int, default=2048,
                        help="BPE vocab size (>= 256)")
    parser.add_argument("--tokenizer-sample-chars", type=int, default=500_000,
                        help="chars used to train the BPE tokenizer")
    # model
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=6)
    parser.add_argument("--n-embd", type=int, default=192)
    parser.add_argument("--block-size", type=int, default=256,
                        help="context length in tokens")
    parser.add_argument("--dropout", type=float, default=0.1)
    # optimization
    parser.add_argument("--max-iters", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=1,
                        help="simulate batch_size * grad_accum sequences per step")
    parser.add_argument("--max-lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-iters", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    # bookkeeping
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-iters", type=int, default=50)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--resume", default=None, help="checkpoint path to resume")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_type = "cuda" if device == "cuda" else "cpu"
    print(f"[train] device: {device}")

    # ---------------- data ----------------
    if args.data == "sample":
        text_path = os.path.join("sample_data", "tiny_corpus.txt")
        cache_path = os.path.join("sample_data", "tokens.pt")
        tokenizer_path = os.path.join("sample_data", "tokenizer.json")
    else:
        text_path = os.path.join(args.data, "train.txt")
        cache_path = os.path.join(args.data, "tokens_train.pt")
        tokenizer_path = os.path.join(args.data, "tokenizer.json")

    train_data = encode_corpus(text_path, tokenizer_path, cache_path,
                               args.vocab_size, args.tokenizer_sample_chars)
    if args.data == "sample":
        val_data = train_data  # tiny corpus: reuse (smoke test only)
    else:
        val_text = open(os.path.join(args.data, "val.txt"), encoding="utf-8").read()
        tokenizer = BPETokenizer.load(tokenizer_path)
        val_ids: list[int] = []
        for line in val_text.splitlines():
            val_ids.extend(tokenizer.encode(line))
            val_ids.extend(tokenizer.encode("\n"))
        val_data = torch.tensor(val_ids, dtype=train_data.dtype)
    print(f"[data] train tokens: {len(train_data):,} | val tokens: {len(val_data):,}")

    # ---------------- model ----------------
    config = GPTConfig(
        vocab_size=2048,  # updated below from the tokenizer actually used
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    tok = BPETokenizer.load(tokenizer_path)
    config.vocab_size = tok.vocab_size

    model = GPT(config).to(device)
    optimizer = model.configure_optimizers(
        weight_decay=args.weight_decay,
        learning_rate=args.max_lr,
        betas=(0.9, 0.95),
        device_type=device_type,
    )

    start_iter = 0
    best_val = float("inf")
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_iter = ckpt["iter"] + 1
        best_val = ckpt.get("best_val", best_val)
        print(f"[train] resumed from {args.resume} at iter {start_iter}")

    os.makedirs(args.out_dir, exist_ok=True)

    # ---------------- training loop ----------------
    model.train()
    t0 = time.time()
    running_loss = 0.0

    for it in range(start_iter, args.max_iters):
        lr = get_lr(it, args.warmup_iters, args.max_iters, args.max_lr, args.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, args.block_size, args.batch_size, device)
            _, loss = model(x, y)
            (loss / args.grad_accum).backward()
            running_loss += loss.item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if it % args.log_interval == 0:
            dt = time.time() - t0
            t0 = time.time()
            avg = running_loss / max(args.log_interval, 1) if it > start_iter else loss.item()
            running_loss = 0.0
            tok_per_sec = (args.batch_size * args.grad_accum * args.block_size
                           * args.log_interval) / max(dt, 1e-6)
            print(f"iter {it:>6}/{args.max_iters} | loss {avg:.4f} | ppl "
                  f"{math.exp(avg):8.2f} | lr {lr:.2e} | {dt:5.2f}s | "
                  f"{tok_per_sec:,.0f} tok/s")

        if (it + 1) % args.eval_interval == 0 or it == args.max_iters - 1:
            losses = estimate_loss(model, train_data, val_data, args, device)
            print(f"[eval ] iter {it + 1}: train {losses['train']:.4f} "
                  f"({math.exp(losses['train']):.2f} ppl) | val {losses['val']:.4f} "
                  f"({math.exp(losses['val']):.2f} ppl)")
            ckpt = {
                "iter": it,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": vars(config),
                "args": vars(args),
                "best_val": best_val,
            }
            torch.save(ckpt, os.path.join(args.out_dir, "ckpt.pt"))
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save(ckpt, os.path.join(args.out_dir, "ckpt_best.pt"))
                print(f"[ckpt ] new best val loss {best_val:.4f} -> ckpt_best.pt")

    final = os.path.join(args.out_dir, "ckpt.pt")
    print(f"[train] done in {(time.time() - t0):.1f}s (last interval) | final ckpt: {final}")


if __name__ == "__main__":
    main()
