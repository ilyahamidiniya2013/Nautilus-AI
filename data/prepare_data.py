"""
Download and prepare a real training corpus.

Default corpus: TinyStories (Eldan & Li, 2023) — simple English stories that
small models (10-30M params) can actually learn to imitate. This is the
recommended first dataset for a from-scratch LLM.

Usage:
    python3 data/prepare_data.py --n-stories 20000
    python3 data/prepare_data.py --use-sample          # offline tiny corpus

Output:
    data/train.txt
    data/val.txt
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import urllib.error
import urllib.request

TINY_STORIES_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
    "TinyStories-train.txt"
)
SAMPLE_PATH = os.path.join(os.path.dirname(__file__), "..", "sample_data", "tiny_corpus.txt")
OUT_DIR = os.path.join(os.path.dirname(__file__))


def prepare_sample(val_fraction: float = 0.1) -> None:
    """Split the bundled offline corpus (for smoke tests only)."""
    with open(SAMPLE_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    random.Random(1337).shuffle(lines)
    n_val = max(1, int(len(lines) * val_fraction))
    val, train = lines[:n_val], lines[n_val:]

    with open(os.path.join(OUT_DIR, "train.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(train))
    with open(os.path.join(OUT_DIR, "val.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(val))
    print(f"[sample] train: {len(train)} lines, val: {len(val)} lines")


def prepare_tinystories(n_stories: int, val_fraction: float = 0.005) -> None:
    """Stream TinyStories from HuggingFace and split into train/val.

    The full dataset is ~2 GB of text; we keep the first `n_stories`
    stories so this works on a laptop.
    """
    stories: list[str] = []
    buf: list[str] = []
    downloaded = 0

    print(f"[tinystories] streaming up to {n_stories} stories ...")
    with urllib.request.urlopen(TINY_STORIES_URL) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if line == "<|endoftext|>":
                if buf:
                    stories.append("\n".join(buf))
                    buf = []
                    downloaded += 1
                    if downloaded % 5000 == 0:
                        print(f"  ... {downloaded} stories")
                    if downloaded >= n_stories:
                        break
            elif line:
                buf.append(line)
    if buf and downloaded < n_stories:
        stories.append("\n".join(buf))

    if len(stories) < 100:
        print("[tinystories] too few stories downloaded; falling back to sample corpus")
        prepare_sample()
        return

    random.Random(1337).shuffle(stories)
    n_val = max(100, int(len(stories) * val_fraction))
    val, train = stories[:n_val], stories[n_val:]

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "train.txt"), "w", encoding="utf-8") as f:
        f.write("\n<|endoftext|>\n".join(train))
    with open(os.path.join(OUT_DIR, "val.txt"), "w", encoding="utf-8") as f:
        f.write("\n<|endoftext|>\n".join(val))

    meta = {"source": "TinyStories", "n_train": len(train), "n_val": len(val)}
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"[tinystories] done: train={len(train):,} stories, val={len(val):,} stories")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare training data")
    parser.add_argument("--n-stories", type=int, default=20_000,
                        help="how many TinyStories stories to keep")
    parser.add_argument("--use-sample", action="store_true",
                        help="use the bundled tiny corpus (offline smoke test)")
    args = parser.parse_args()

    if args.use_sample:
        prepare_sample()
        return
    try:
        prepare_tinystories(args.n_stories)
    except (urllib.error.URLError, OSError) as e:
        print(f"[warn] download failed ({e}); using sample corpus instead")
        prepare_sample()


if __name__ == "__main__":
    sys.exit(main())
