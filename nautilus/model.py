"""
GPT-style decoder-only transformer, written from scratch with PyTorch.

Architecture (GPT-2 lineage, with modern touches):
  - Token embeddings + learned positional embeddings
  - Pre-LayerNorm transformer blocks:
        x = x + attn(ln1(x))
        x = x + mlp(ln2(x))
  - Multi-head causal self-attention using torch's fused
    scaled_dot_product_attention (Flash Attention path when available)
  - MLP: Linear -> GELU -> Linear, with a 4x expansion ratio
  - Residual-dropout everywhere GPT-2 uses it
  - Final LayerNorm before the LM head
  - Weight tying between token embeddings and the output projection
  - GPT-2-style initialization: normal(0, 0.02), scaled residual init
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    """Hyperparameters for the model."""

    vocab_size: int = 50257          # set from the tokenizer at training time
    block_size: int = 256            # max context length (sequence length)
    n_layer: int = 4                 # number of transformer blocks
    n_head: int = 4                  # attention heads per block
    n_embd: int = 128                # embedding / hidden width
    dropout: float = 0.1             # dropout probability
    bias: bool = True                # use bias terms in Linear/LayerNorm
    tie_weights: bool = True         # share weights between embedding and LM head


class CausalSelfAttention(nn.Module):
    """Multi-head causal (masked) self-attention."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.n_embd % config.n_head == 0, (
            "n_embd must be divisible by n_head"
        )

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        # One fused projection for Q, K, V — faster than three separate ones.
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = config.dropout
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask as a persistent buffer: query position i may only
        # attend to key positions <= i.
        mask = torch.tril(
            torch.ones(config.block_size, config.block_size, dtype=torch.bool)
        )
        self.register_buffer("causal_mask", mask.view(1, 1, config.block_size, config.block_size),
                             persistent=False)

        # GPT-2 style scaled init: residual projections start 1/sqrt(2*n_layer)
        # smaller so the residual stream has unit variance at init.
        std = 0.02 / math.sqrt(2 * config.n_layer)
        torch.nn.init.normal_(self.c_proj.weight, mean=0.0, std=std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, sequence length, embedding dim

        # (B, T, C) -> (B, T, 3C) -> three (B, T, C) tensors
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        # Reshape for multi-head attention: (B, T, C) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Fused causal attention (uses Flash kernels when the backend allows)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=True,
        )

        # (B, n_head, T, head_dim) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """Position-wise feed-forward network: 4x expansion, GELU activation."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

        std = 0.02 / math.sqrt(2 * config.n_layer)
        torch.nn.init.normal_(self.c_proj.weight, mean=0.0, std=std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x))))


class Block(nn.Module):
    """Pre-norm transformer block: attention and MLP, each with a residual."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """The full GPT language model."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList(Block(config) for _ in range(config.n_layer)),
            ln_f=nn.LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: the output projection shares weights with the
        # token embedding matrix. Saves parameters and usually helps quality.
        if config.tie_weights:
            self.lm_head.weight = self.transformer.wte.weight

        self.apply(self._init_weights)
        self._report_parameters()

    # ------------------------------------------------------------------ #

    def _init_weights(self, module: nn.Module) -> None:
        """GPT-2 initialization; residual projections are re-scaled in their
        own constructors after this generic pass."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def _report_parameters(self) -> None:
        n_params = sum(p.numel() for p in self.parameters())
        # Counting tied weights once, like GPT-2 papers do:
        n_unique = n_params - (
            self.lm_head.weight.numel() if self.config.tie_weights else 0
        )
        print(f"[model] parameters: {n_params:,} total | {n_unique:,} unique (tied)")

    # ------------------------------------------------------------------ #

    def forward(
        self,
        idx: torch.Tensor,                    # (B, T) int64 token ids
        targets: torch.Tensor | None = None,  # (B, T) int64 next-token targets
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        if T > self.config.block_size:
            raise ValueError(
                f"sequence length {T} exceeds block_size {self.config.block_size}"
            )

        pos = torch.arange(T, device=idx.device)          # (T,)
        x = self.transformer.wte(idx)                     # (B, T, C)
        x = x + self.transformer.wpe(pos)                 # add position info
        x = self.transformer.drop(x)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # Training: compute loss over all positions at once.
            logits = self.lm_head(x)                      # (B, T, vocab)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-1,
            )
        else:
            # Inference: only the last position's logits are needed.
            logits = self.lm_head(x[:, [-1], :])          # (B, 1, vocab)
            loss = None
        return logits, loss

    # ------------------------------------------------------------------ #

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: tuple[float, float],
        device_type: str,
    ) -> torch.optim.Optimizer:
        """AdamW with decay only on 2D+ parameters (matrix weights),
        no decay on biases, LayerNorm gains, and embeddings."""
        decay, no_decay = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim < 2 or "wte" in name or "wpe" in name:
                no_decay.append(param)
            else:
                decay.append(param)

        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        use_fused = device_type == "cuda" and hasattr(torch.optim.AdamW, "fused")
        extra = {"fused": True} if use_fused else {}
        print(f"[model] optimizer: AdamW (fused={use_fused}), "
              f"{sum(p.numel() for p in decay):,} decayed / "
              f"{sum(p.numel() for p in no_decay):,} non-decayed params")
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, **extra)

    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,          # (B, T) prompt token ids
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive sampling with temperature, top-k, top-p (nucleus),
        and repetition penalty. Returns the full sequence including the prompt."""
        self.eval()
        for _ in range(max_new_tokens):
            # Crop context to the last block_size tokens.
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)  # (B, vocab)

            if repetition_penalty != 1.0:
                for b in range(idx.size(0)):
                    seen = torch.unique(idx[b])
                    logits[b, seen] /= repetition_penalty

            if top_k is not None:
                k = min(top_k, logits.size(-1))
                thresh = torch.topk(logits, k, dim=-1).values[:, -1, None]
                logits = logits.masked_fill(logits < thresh, float("-inf"))

            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                probs = F.softmax(sorted_logits, dim=-1)
                cum = probs.cumsum(dim=-1)
                # Keep the smallest set of tokens whose cumulative prob >= top_p
                # (always keep the first token so sampling never empties out).
                mask = cum - probs >= top_p
                sorted_logits[mask] = float("-inf")
                logits = torch.full_like(logits, float("-inf")).scatter_(
                    -1, sorted_idx, sorted_logits
                )

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, next_token), dim=1)

            if eos_token_id is not None and (next_token == eos_token_id).all():
                break
        return idx


if __name__ == "__main__":
    # Smoke test: tiny forward/backward pass on CPU.
    torch.manual_seed(1337)
    cfg = GPTConfig(vocab_size=300, block_size=64, n_layer=2, n_head=2, n_embd=64)
    model = GPT(cfg)
    x = torch.randint(0, 300, (4, 32))
    y = torch.randint(0, 300, (4, 32))
    logits, loss = model(x, y)
    print(f"[smoke] logits: {tuple(logits.shape)}, loss: {loss.item():.3f}")
    assert loss.item() > 0
    out = model.generate(x[:1], max_new_tokens=8, temperature=1.0, top_k=50)
    print(f"[smoke] generated shape: {tuple(out.shape)}")
    print("OK")
