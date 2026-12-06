#!/usr/bin/env python3
"""
export.py — export trained weights to safetensors (native + HF-Llama layout).

Usage:
  python scripts/export.py --checkpoint checkpoints/tiny/ckpt_best.pt \
      --config configs/nautilus_tiny.json --out-dir checkpoints/tiny
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from nautilus.architecture import NautilusConfig
from nautilus.export import (export_safetensors, export_hf_llama,
                             write_gguf_instructions, load_safetensors)
from nautilus.tokenizer import NautilusTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--with-tokenizer", action="store_true",
                    help="copy tokenizer.json into the HF export dir")
    args = ap.parse_args()

    os.chdir(ROOT)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    mcfg = NautilusConfig.load(args.config)
    from nautilus.architecture import NautilusLLM
    model = NautilusLLM(mcfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    native = export_safetensors(model, os.path.join(args.out_dir, "model.safetensors"))
    hf_dir = os.path.join(args.out_dir, "hf_llama")
    hf = export_hf_llama(model, mcfg, hf_dir)
    gguf_doc = write_gguf_instructions(hf_dir)

    if args.with_tokenizer and os.path.exists("checkpoints/tokenizer.json"):
        import shutil
        shutil.copy("checkpoints/tokenizer.json", os.path.join(hf_dir, "tokenizer.json"))

    reload_ok = load_safetensors(native["path"], mcfg) is not None
    result = {
        "safetensors": native,
        "hf_llama_dir": hf["dir"],
        "hf_tensors": hf["tensors"],
        "gguf_instructions": gguf_doc,
        "reload_verified": bool(reload_ok),
        "checkpoint_step": ckpt.get("step"),
    }
    print(json.dumps(result, indent=2))
    with open(os.path.join(args.out_dir, "export_manifest.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
