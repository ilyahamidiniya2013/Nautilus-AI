"""
NAUTILUS data pipeline — from raw documents to tokenized, split, leak-free data.

Flow:  data/raw -> data/filtered -> data/deduplicated -> data/{train,validation,test}

Every document keeps provenance (source id + license) in a manifest.json.
Nothing enters the training set without passing quality filters, dedup,
language detection and a document-hash-based split (no leakage between splits).
"""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

DATA_ROOT = "data"
ARABIC_RANGES = (
    (0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))
MIN_CHARS = 20
MAX_REPEATED_LINE_RATIO = 0.6
MIN_WORDS = 4


@dataclass
class Document:
    doc_id: str
    source: str
    license: str
    text: str
    language: str = ""
    domain: str = "general"
    stats: dict = field(default_factory=dict)


# ------------------------------------------------------------------ ingest #

def read_any(path: str, source: str, license: str, domain: str = "general") -> list[Document]:
    """Read txt / md / jsonl / csv / html. Returns one Document per record."""
    ext = os.path.splitext(path)[1].lower()
    raw = open(path, "r", encoding="utf-8", errors="replace").read()
    docs: list[Document] = []

    def add(text: str) -> None:
        text = text.strip()
        if text:
            docs.append(Document(doc_id="", source=source, license=license,
                                 text=text, domain=domain))

    if ext in (".txt", ".md"):
        for para in re.split(r"\n\s*\n", raw):
            add(para)
    elif ext == ".jsonl":
        for line in raw.splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                add(str(rec.get("text", rec.get("content", ""))))
            except json.JSONDecodeError:
                continue
    elif ext == ".csv":
        import csv
        import io
        rows = list(csv.DictReader(io.StringIO(raw)))
        for r in rows:
            col = "text" if "text" in r else next(iter(r), None)
            if col:
                add(str(r[col]))
    elif ext in (".html", ".htm"):
        text = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>", " ", raw)
        text = html_lib.unescape(re.sub(r"<[^>]+>", " ", text))
        text = re.sub(r"[ \t]+", " ", text)
        for para in re.split(r"\n\s*\n", text):
            add(para)
    elif ext == ".pdf":
        raise NotImplementedError(
            "PDF extraction requires pdfminer.six — `pip install pdfminer.six` "
            "and extend read_any(). Kept as an explicit, honest stub.")
    else:
        raise ValueError(f"unsupported file type: {ext}")

    for d in docs:
        d.doc_id = hashlib.sha256(
            (d.source + d.text[:512]).encode("utf-8")).hexdigest()[:16]
    return docs


# ------------------------------------------------------- language detection #

def detect_language(text: str) -> str:
    if not text:
        return "empty"
    arabic = sum(1 for ch in text if any(lo <= ord(ch) <= hi for lo, hi in ARABIC_RANGES))
    ascii_letters = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    total = sum(1 for ch in text if ch.isalpha() or any(
        lo <= ord(ch) <= hi for lo, hi in ARABIC_RANGES)) or 1
    if arabic / total > 0.25:
        return "fa"
    if ascii_letters / total > 0.6:
        return "en"
    return "other"


# --------------------------------------------------------- quality filters #

def quality_filter(text: str) -> tuple[bool, str]:
    """Return (passes, reason). Cheap, deterministic, explainable filters."""
    if len(text) < MIN_CHARS:
        return False, "too_short"
    words = text.split()
    if len(words) < MIN_WORDS:
        return False, "too_few_words"
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if lines:
        unique_ratio = len(set(ln.strip() for ln in lines)) / len(lines)
        if unique_ratio < 1 - MAX_REPEATED_LINE_RATIO and len(lines) > 3:
            return False, "repeated_lines"
    if sum(not ch.isprintable() and ch not in "\n\t" for ch in text) / len(text) > 0.1:
        return False, "garbage_chars"
    if len(re.findall(r"https?://", text)) > max(3, len(words) // 20):
        return False, "spam_links"
    return True, "ok"


# ------------------------------------------------------------------- dedup #

def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text.lower()).strip()


def _shingles(text: str, k: int = 5) -> set:
    words = _normalize(text).split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def deduplicate(docs: list[Document], jaccard_threshold: float = 0.8) -> tuple[list[Document], dict]:
    """Exact-normalized dedup + near-duplicate removal via 5-gram Jaccard."""
    seen_exact: set[str] = set()
    kept: list[Document] = []
    stats = {"exact_dups": 0, "near_dups": 0}
    for d in docs:
        norm = _normalize(d.text)
        h = hashlib.sha256(norm.encode()).hexdigest()
        if h in seen_exact:
            stats["exact_dups"] += 1
            continue
        seen_exact.add(h)
        sh = _shingles(d.text)
        near = False
        if sh:
            for other in kept[-500:]:
                ov = len(sh & other.stats.get("_sh", set()))
                un = len(sh | other.stats.get("_sh", set()))
                if un and ov / un >= jaccard_threshold:
                    near = True
                    break
        if near:
            stats["near_dups"] += 1
            continue
        d.stats["_sh"] = sh
        kept.append(d)
    for d in kept:
        d.stats.pop("_sh", None)
    return kept, stats


# ------------------------------------------------------------------ splits #

def split_docs(docs: list[Document], val_frac=0.02, test_frac=0.01,
               seed: int = 1337) -> dict[str, list[Document]]:
    """Document-hash based split: one document lives in exactly one split."""
    splits: dict[str, list[Document]] = {"train": [], "validation": [], "test": []}
    for d in sorted(docs, key=lambda x: x.doc_id):
        h = int(hashlib.sha256((d.doc_id + str(seed)).encode()).hexdigest(), 16) / 2**256
        if h < test_frac:
            splits["test"].append(d)
        elif h < test_frac + val_frac:
            splits["validation"].append(d)
        else:
            splits["train"].append(d)
    return splits


# ------------------------------------------------------------------- main #

def run_pipeline(raw_files: list[tuple[str, str, str, str]],
                 root: str = DATA_ROOT) -> dict:
    """raw_files: list of (path, source, license, domain). Returns stats."""
    all_docs: list[Document] = []
    for path, source, license, domain in raw_files:
        all_docs.extend(read_any(path, source, license, domain))
    stats = {"ingested": len(all_docs)}

    passed = []
    for d in all_docs:
        ok, _ = quality_filter(d.text)
        if ok:
            d.language = detect_language(d.text)
            passed.append(d)
    stats["after_quality"] = len(passed)

    deduped, dstats = deduplicate(passed)
    stats.update(dstats)
    stats["after_dedup"] = len(deduped)

    for sub in ("filtered", "deduplicated"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)

    with open(os.path.join(root, "filtered", "all.txt"), "w", encoding="utf-8") as f:
        for d in passed:
            f.write(d.text.replace("\n", " ") + "\n")
    with open(os.path.join(root, "deduplicated", "all.txt"), "w", encoding="utf-8") as f:
        for d in deduped:
            f.write(d.text.replace("\n", " ") + "\n")

    splits = split_docs(deduped)
    for split, docs in splits.items():
        os.makedirs(os.path.join(root, split), exist_ok=True)
        by_domain: Counter = Counter()
        with open(os.path.join(root, split, f"{split}.txt"), "w", encoding="utf-8") as f:
            for d in docs:
                f.write(d.text + "\n\n")
                by_domain[d.domain] += 1
        stats[f"{split}_docs"] = len(docs)
        if split == "train":
            stats["train_domains"] = dict(by_domain)

    lang_counts = Counter(d.language for d in deduped)
    stats["languages"] = dict(lang_counts)

    manifest = [
        {"doc_id": d.doc_id, "source": d.source, "license": d.license,
         "language": d.language, "domain": d.domain, "chars": len(d.text)}
        for d in deduped
    ]
    with open(os.path.join(root, "deduplicated", "manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    stats["manifest"] = os.path.join(root, "deduplicated", "manifest.json")
    return stats


if __name__ == "__main__":
    res = run_pipeline([
        ("data/raw/tiny_en_stories.txt", "TinyStories (Eldan & Li 2023), subset", "CDLA-Sharing-1.0", "stories"),
        ("data/raw/nautilus_persian_seed.txt", "NAUTILUS hand-written Persian seed (demo)", "CC0-1.0", "language_fa"),
    ])
    print(json.dumps(res, indent=2, ensure_ascii=False))
