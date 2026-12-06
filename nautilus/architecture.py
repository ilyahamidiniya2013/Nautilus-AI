"""
NAUTILUS LLM architecture: decoder-only transformer.

Llama-style modern stack, implemented from scratch (no pretrained weights,
no nn.Transformer):
  - Token embedding (tied with LM head)
  - RMSNorm (pre-norm, eps configurable)
  - Rotary Positional Embedding (RoPE, full head_dim rotation)
  - Grouped Query Attention (n_heads query heads, n_kv_heads key/value heads)
  - Causal masking via scaled_dot_product_attention(is_causal=True)
    (uses Flash/efficient kernels automatically when the backend supports them)
  - SwiGLU feed-forward: down( silu(gate(x)) * up(x) )
  - Residual connections, final RMSNorm, tied LM head

`count_parameters(config)` computes the exact parameter count analytically
(without materializing a 14.8B-parameter tensor set), and `build_model`
instantiates the model. A test asserts the 14.8B config lands in
[14e9, 15e9] as required by the project spec.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict, field

import torch
import torch.nn as nn
import torch.nn.functional as F

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]
BYTE_ALPHABET_OFFSET = len(SPECIAL_TOKENS)  # ids 4..259 are raw bytes


@dataclass
class NautilusConfig:
    vocab_size: int = 65536
    n_layer: int = 37
    hidden_size: int = 6144
    intermediate_size: int = 16384
    n_heads: int = 48
    n_kv_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 8192
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_word_embeddings: bool = True
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        assert self.hidden_size % self.n_heads == 0, "hidden_size % n_heads != 0"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads % n_kv_heads != 0"
        assert self.n_heads * self.head_dim == self.hidden_size, (
            "n_heads * head_dim must equal hidden_size"
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "NautilusConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls(**{k: v for k, v in json.load(f).items()
                          if not k.startswith("_")})


def count_parameters(cfg: NautilusConfig) -> dict:
    """Exact analytic parameter count, matching the module structure below.

    Breakdown (all Linear/LayerNorm-free RMSNorm weights included):
      embed:      vocab_size * hidden_size            (LM head tied -> counted once)
      per layer:  q:    hidden * heads*head_dim       (= hidden * hidden)
                  k,v:  hidden * kv_heads*head_dim
                  o:    heads*head_dim * hidden       (= hidden * hidden)
                  gate: hidden * intermediate
                  up:   hidden * intermediate
                  down: intermediate * hidden
                  2 x RMSNorm: 2 * hidden
      final norm: hidden
    """
    d, i = cfg.hidden_size, cfg.intermediate_size
    nq, nkv = cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim

    embed = cfg.vocab_size * d
    q, k, v, o = d * nq, d * nkv, d * nkv, nq * d
    gate, up, down = d * i, d * i, i * d
    norms = 2 * d
    per_layer = q + k + v + o + gate + up + down + norms
    total = embed + cfg.n_layer * per_layer + d
    tied_head = 0 if cfg.tie_word_embeddings else cfg.vocab_size * d

    return {
        "total": total + tied_head,
        "unique": total,
        "embed_tokens": embed,
        "lm_head": tied_head,
        "per_layer": per_layer,
        "per_layer_breakdown": {
            "attn_q": q, "attn_k": k, "attn_v": v, "attn_o": o,
            "ffn_gate": gate, "ffn_up": up, "ffn_down": down, "rmsnorms": norms,
        },
        "n_layers": cfg.n_layer,
    }


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def build_rope_cache(seq_len: int, head_dim: int, theta: float = 10000.0,
                     device: str = "cpu", dtype: torch.dtype = torch.float32):
    """Precompute cos/sin tables (T, head_dim/2) for half-split rotary rotation."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)                       # (T, head_dim/2)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, n_heads, T, head_dim); cos/sin: (T, head_dim/2).
    Pairs dimension i with dimension i + head_dim/2 (Llama rotate_half convention):
      out = [x1*cos - x2*sin, x2*cos + x1*sin] with x1, x2 = halves of x.
    """
    x1, x2 = x.chunk(2, dim=-1)
    cos, sin = cos[None, None, :, :], sin[None, None, :, :]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: NautilusConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads

        self.wq = nn.Linear(cfg.hidden_size, cfg.n_heads * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.hidden_size, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.hidden_size, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.hidden_size, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if self.n_rep > 1:  # GQA: repeat each KV head across its query group
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: NautilusConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: NautilusConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.input_layernorm(x), cos, sin))
        x = x + self.dropout(self.mlp(self.post_attention_layernorm(x)))
        return x


class NautilusLLM(nn.Module):
    """The full model. Use NautilusConfig.n_layer etc. to scale 2.5M .. 14.8B."""

    def __init__(self, cfg: NautilusConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.blocks = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg.n_layer))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        if cfg.tie_word_embeddings:
            self.lm_head = None  # weight tying: use tok_emb.weight
        else:
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        self._cos, self._sin = build_rope_cache(
            cfg.max_position_embeddings, cfg.head_dim, cfg.rope_theta)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, RMSNorm):
            nn.init.ones_(m.weight)

    def _head_weight(self) -> torch.Tensor:
        return self.tok_emb.weight if self.lm_head is None else self.lm_head.weight

    def gradient_checkpointing_enable(self) -> None:
        self.cfg.gradient_checkpointing = True

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        assert T <= self.cfg.max_position_embeddings, "sequence longer than context"
        cos = self._cos[:T].to(idx.device)
        sin = self._sin[:T].to(idx.device)

        x = self.tok_emb(idx)
        for block in self.blocks:
            if self.cfg.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, cos, sin, use_reentrant=False)
            else:
                x = block(x, cos, sin)
        x = self.norm(x)

        if targets is not None:
            logits = F.linear(x, self._head_weight())
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.reshape(-1))
            return logits, loss
        logits = F.linear(x[:, [-1], :], self._head_weight())
        return logits, None

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=None,
                 top_p=None, repetition_penalty=1.0, eos_token_id=None):
        pad = 0
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_position_embeddings:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :].float() / max(temperature, 1e-8)

            if repetition_penalty != 1.0:
                for b in range(idx.size(0)):
                    seen = torch.unique(idx[b])
                    seen = seen[seen != pad]
                    logits[b, seen] /= repetition_penalty
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                thresh = torch.topk(logits, k, dim=-1).values[:, -1, None]
                logits = logits.masked_fill(logits < thresh, float("-inf"))
            if top_p is not None and 0.0 < top_p < 1.0:
                sl, si = torch.sort(logits, descending=True, dim=-1)
                cum = F.softmax(sl, dim=-1).cumsum(dim=-1)
                mask = cum - F.softmax(sl, dim=-1) >= top_p
                sl[mask] = float("-inf")
                logits = torch.full_like(logits, float("-inf")).scatter_(-1, si, sl)

            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            idx = torch.cat((idx, nxt), dim=1)
            if eos_token_id is not None and (nxt == eos_token_id).all():
                break
        return idx

    def configure_optimizers(self, weight_decay=0.1, lr=3e-4, betas=(0.9, 0.95)):
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if (p.ndim < 2 or "tok_emb" in name) else decay).append(p)
        return torch.optim.AdamW(
            [{"params": decay, "weight_decay": weight_decay},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=lr, betas=betas)


def build_model(cfg: NautilusConfig, device: str = "cpu") -> NautilusLLM:
    return NautilusLLM(cfg).to(device)


def param_report(cfg: NautilusConfig) -> dict:
    rep = count_parameters(cfg)
    return rep


if __name__ == "__main__":
    # spec check: the 14.8B config must land in [14B, 15B]
    spec = NautilusConfig()  # defaults == the 14.8B target spec
    rep = count_parameters(spec)
    print(json.dumps(rep, indent=2))
    assert 14e9 <= rep["total"] <= 15e9, f"param count out of range: {rep['total']:,}"
    print(f"OK: {rep['total']/1e9:.3f}B parameters (target 14-15B)")

    torch.manual_seed(0)
    tiny = NautilusConfig(vocab_size=512, n_layer=2, hidden_size=64,
                          intermediate_size=176, n_heads=2, n_kv_heads=1,
                          head_dim=32, max_position_embeddings=64)
    m = build_model(tiny)
    x = torch.randint(4, 512, (2, 16))
    y = torch.randint(4, 512, (2, 16))
    logits, loss = m(x, y)
    print(f"tiny smoke: logits {tuple(logits.shape)}, loss {loss.item():.3f}")
    out = m.generate(x[:1], max_new_tokens=8, top_k=20)
    print(f"generate: {tuple(out.shape)} | OK")
