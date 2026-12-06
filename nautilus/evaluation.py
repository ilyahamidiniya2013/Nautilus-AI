"""
NAUTILUS evaluation harness.

Two measurement modes, both honest and reproducible:

1. Per-domain language-modeling loss/perplexity on held-out text.
   Each domain gets its own eval file; low perplexity on a domain only
   means the model models that text distribution well.

2. Multiple-choice quizzes (17 subjects from the spec). Exact-match
   accuracy with deterministic scoring. On a tiny model these numbers
   are reported as-is, even when they are near random chance.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter

import torch

EVALUATION_DIR = "evaluation"
DOMAINS = [
    "persian", "english", "reading_comprehension", "math", "physics",
    "chemistry", "biology", "history", "geography", "programming",
    "logic", "reasoning", "visual_arts", "music", "literature",
    "cinema", "architecture",
]

# ---------------------------------------------------------------------------
# 1) held-out perplexity per domain
# ---------------------------------------------------------------------------

@torch.no_grad()
def domain_perplexity(model, tokenizer, texts: list[str], block_size: int = 128,
                      max_batches: int = 20, device: str = "cpu") -> dict:
    if not texts:
        return {"loss": None, "perplexity": None, "tokens": 0}
    model.eval()
    total_nll, total_tok = 0.0, 0
    for _ in range(max_batches):
        seqs = []
        while len(seqs) < max(1, len(texts) // max_batches + 1):
            t = texts[torch.randint(len(texts), (1,)).item()]
            ids = tokenizer.encode(t)[:block_size + 1]
            if len(ids) > block_size // 2:
                seqs.append(ids)
            if len(seqs) >= 4:
                break
        if not seqs:
            continue
        bl = min(len(s) - 1 for s in seqs)
        x = torch.tensor([s[:bl] for s in seqs], device=device)
        y = torch.tensor([s[1:bl + 1] for s in seqs], device=device)
        _, loss = model(x, y)
        total_nll += loss.item() * bl * len(seqs)
        total_tok += bl * len(seqs)
        if total_tok >= block_size * 4 * max_batches:
            break
    if total_tok == 0:
        return {"loss": None, "perplexity": None, "tokens": 0}
    loss = total_nll / total_tok
    return {"loss": loss, "perplexity": math.exp(min(loss, 20)), "tokens": total_tok}


# ---------------------------------------------------------------------------
# 2) multiple-choice quizzes
# ---------------------------------------------------------------------------

def load_quiz(domain: str) -> list[dict]:
    path = os.path.join(EVALUATION_DIR, f"{domain}.jsonl")
    if not os.path.exists(path):
        return []
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


@torch.no_grad()
def answer_mcq(model, tokenizer, question: str, choices: list[str],
               device: str = "cpu") -> int:
    """Score each choice by the model's mean NLL of ' <choice>' after the
    prompt; pick the lowest. Deterministic, no sampling."""
    model.eval()
    prompt_ids = tokenizer.encode(question, add_bos=True)
    scores = []
    for choice in choices:
        cid = tokenizer.encode(" " + choice)
        x = torch.tensor([prompt_ids + cid], device=device)
        y = torch.tensor([[-100] * len(prompt_ids) + cid], device=device)
        _, loss = model(x, y)  # cross_entropy ignores the -100 prompt targets
        scores.append(loss.item())
    return int(min(range(len(scores)), key=lambda i: scores[i]))


def run_quiz(model, tokenizer, domain: str, device: str = "cpu",
             max_items: int | None = None) -> dict:
    items = load_quiz(domain)
    if max_items:
        items = items[:max_items]
    if not items:
        return {"domain": domain, "n": 0, "accuracy": None, "correct": 0}
    correct = 0
    for it in items:
        pred = answer_mcq(model, tokenizer, it["question"], it["choices"], device)
        if pred == it["answer"]:
            correct += 1
    n = len(items)
    return {"domain": domain, "n": n, "correct": correct, "accuracy": correct / n,
            "random_baseline": 1.0 / len(items[0]["choices"])}


# ---------------------------------------------------------------------------
# full report
# ---------------------------------------------------------------------------

def full_report(model, tokenizer, domain_texts: dict[str, list[str]],
                device: str = "cpu") -> dict:
    report = {"perplexity_by_domain": {}, "quiz_accuracy": {}}
    for dom, texts in domain_texts.items():
        report["perplexity_by_domain"][dom] = domain_perplexity(
            model, tokenizer, texts, device=device)
    quiz_domains = sorted(
        os.path.splitext(f)[0] for f in os.listdir(EVALUATION_DIR)
        if f.endswith(".jsonl")) if os.path.isdir(EVALUATION_DIR) else []
    for dom in quiz_domains:
        report["quiz_accuracy"][dom] = run_quiz(model, tokenizer, dom, device)
    accs = [r["accuracy"] for r in report["quiz_accuracy"].values() if r["accuracy"] is not None]
    report["mean_quiz_accuracy"] = sum(accs) / len(accs) if accs else None
    return report


def write_report(report: dict, path: str = "logs/evaluation_results.json") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"evaluation results written to {path}")
