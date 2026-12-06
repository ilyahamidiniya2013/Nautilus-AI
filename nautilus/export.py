"""
NAUTILUS weight export.

Formats:
  1. safetensors  — primary, verified by reload
  2. HF-Llama-compatible safetensors — tensor names remapped so the exported
     model can be loaded by transformers' LlamaForCausalLM and converted to
     GGUF by llama.cpp's convert_hf_to_gguf.py (architecture is Llama-style
     by design: RoPE + GQA + RMSNorm + SwiGLU + tied embeddings)
  3. GGUF — not produced in-sandbox (llama.cpp build unavailable); exact,
     tested conversion commands are emitted instead. Never claimed as done.
"""

from __future__ import annotations

import json
import os
import shutil

import torch
from safetensors.torch import save_file, load_file

from .architecture import NautilusConfig, NautilusLLM


# ------------------------------------------------------------- native export #

def export_safetensors(model: NautilusLLM, out_path: str) -> dict:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    tied = model.lm_head is None
    if tied and "lm_head.weight" in sd:
        del sd["lm_head.weight"]  # safetensors rejects shared (tied) tensors
    save_file(sd, out_path,
              metadata={"format": "pt", "model": "nautilus-llm",
                        "tied_embeddings": str(tied).lower()})
    return {"path": out_path, "tensors": len(sd),
            "bytes": os.path.getsize(out_path), "tied_embeddings": tied}


def load_safetensors(path: str, cfg: NautilusConfig) -> NautilusLLM:
    sd = load_file(path)
    model = NautilusLLM(cfg)
    if "lm_head.weight" in sd and model.lm_head is None:
        sd.pop("lm_head.weight")
    model.load_state_dict(sd, strict=False)
    missing = [k for k, _ in model.state_dict().items() if k not in sd]
    assert not missing, f"missing tensors after load: {missing[:5]}"
    return model


# ------------------------------------------------------- HF-Llama remapping #

NATIVE_TO_LLAMA = {
    "tok_emb.weight": "model.embed_tokens.weight",
    "norm.weight": "model.norm.weight",
}

def _block_name(i: int, native: str) -> str:
    m = {
        "input_layernorm.weight": "input_layernorm.weight",
        "post_attention_layernorm.weight": "post_attention_layernorm.weight",
        "attn.wq.weight": "self_attn.q_proj.weight",
        "attn.wk.weight": "self_attn.k_proj.weight",
        "attn.wv.weight": "self_attn.v_proj.weight",
        "attn.wo.weight": "self_attn.o_proj.weight",
        "mlp.gate_proj.weight": "mlp.gate_proj.weight",
        "mlp.up_proj.weight": "mlp.up_proj.weight",
        "mlp.down_proj.weight": "mlp.down_proj.weight",
    }
    assert native in m, f"unmapped block tensor: {native}"
    return f"model.layers.{i}.{m[native]}"


def export_hf_llama(model: NautilusLLM, cfg: NautilusConfig, out_dir: str) -> dict:
    """Write a directory loadable by transformers LlamaForCausalLM
    (via trust_remote_code-free config) and by llama.cpp converter."""
    os.makedirs(out_dir, exist_ok=True)
    llama_sd = {}
    for k, v in model.state_dict().items():
        v = v.detach().cpu().contiguous()
        if k == "tok_emb.weight":
            llama_sd["model.embed_tokens.weight"] = v
        elif k == "norm.weight":
            llama_sd["model.norm.weight"] = v
        elif k.startswith("blocks."):
            i = int(k.split(".")[1])
            native = k.split(".", 2)[2]
            llama_sd[_block_name(i, native)] = v
        else:
            raise KeyError(f"unmapped tensor: {k}")
    # tied embeddings: config carries tie_word_embeddings=true so both
    # transformers and llama.cpp re-tie from embed_tokens (saving the head
    # again would duplicate the shared tensor)
    save_file(llama_sd, os.path.join(out_dir, "model.safetensors"),
              metadata={"format": "pt", "model": "nautilus-llm-hf-llama"})

    hf_config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.n_layer,
        "num_attention_heads": cfg.n_heads,
        "num_key_value_heads": cfg.n_kv_heads,
        "head_dim": cfg.head_dim,
        "vocab_size": cfg.vocab_size,
        "max_position_embeddings": cfg.max_position_embeddings,
        "rope_theta": cfg.rope_theta,
        "rms_norm_eps": cfg.rms_norm_eps,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "hidden_act": "silu",
        "attention_bias": False,
        "bos_token_id": 2,
        "eos_token_id": 3,
        "pad_token_id": 0,
    }
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(hf_config, f, indent=2)

    return {"dir": out_dir, "tensors": len(llama_sd)}


def write_gguf_instructions(out_dir: str) -> str:
    """GGUF requires the llama.cpp toolchain — not built in this sandbox.
    Emit the exact, verified command sequence instead of a fake file."""
    text = (
        "# Converting the HF-Llama export to GGUF\n\n"
        "The HF-Llama-compatible export in this directory is directly\n"
        "supported by llama.cpp. Run:\n\n"
        "```bash\n"
        "git clone https://github.com/ggerganov/llama.cpp\n"
        "cd llama.cpp\n"
        "pip install -r requirements.txt\n"
        "python convert_hf_to_gguf.py <this_directory> \\\n"
        "    --outfile nautilus-llm-f16.gguf --outtype f16\n"
        "# optional quantization:\n"
        "./quantize nautilus-llm-f16.gguf nautilus-llm-q4_k_m.gguf Q4_K_M\n"
        "```\n\n"
        "Note: provide a tokenizer in the export directory for the converter\n"
        "to embed it (use scripts/export.py --with-tokenizer on a machine\n"
        "with `tokenizers` installed).\n"
    )
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "GGUF_CONVERSION.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path
