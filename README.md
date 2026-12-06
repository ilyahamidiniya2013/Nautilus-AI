# NAUTILUS LLM v1.0

A decoder-only LLM built **completely from scratch** — no pretrained weights
from any model. Architecture: Llama-style Transformer (RoPE + Grouped-Query
Attention + RMSNorm + SwiGLU + tied embeddings), PyTorch only.

- Target model: **14,835,714,048 parameters (14.836B)** — `configs/nautilus_14_8b.json`
- Trained in this build: a **tiny verification model** of the same architecture
  class (1.18M params, real 3,000-step training run, val ppl 3.56)
- **Honest status:** the 14.8B model is NOT trained. Exact remaining compute
  and the launch recipe: `documentation/TRAINING_REPORT.md`

## Layout

```
nautilus/
  architecture.py   NautilusConfig, RoPE, GQA, RMSNorm, SwiGLU, NautilusLLM
  tokenizer.py      from-scratch BPE (specials 0-3, bytes 4-259, merges 260+)
  data_pipeline.py  ingest -> filter -> dedup -> language/domain -> leak-free splits
  training.py       AdamW, warmup+cosine, AMP, grad-accum/clip/checkpointing,
                    FSDP path, checkpoint resume, JSONL logging, early stopping
  evaluation.py     per-domain perplexity + 17-domain MCQ quiz harness
  export.py         safetensors + HF-Llama-compatible export + GGUF instructions
  safety.py         refusal policy, uncertainty rules, secret redaction
scripts/            prepare_data.py train.py evaluate.py generate.py export.py final_test.py
tests/run_all.py    10 unit tests (all passing)
configs/            nautilus_14_8b.json, nautilus_tiny.json, training_tiny.json
evaluation/         17 quiz files (persian, math, visual_arts, music, ...)
checkpoints/        tiny/ckpt.pt, tiny/ckpt_best.pt, tiny/model.safetensors, tiny/hf_llama/
data/               raw -> filtered -> deduplicated -> train/validation/test
documentation/      TRAINING_REPORT.md, EVALUATION_REPORT.md, DATA_SOURCES.md
logs/               training JSONL logs, pipeline stats, evaluation_results.json
```

## Quickstart

```bash
pip install -r requirements.txt

python -m tests.run_all                       # 10/10 tests
python scripts/final_test.py                  # 8/8 release checks

python scripts/prepare_data.py --pipeline --train-tokenizer --vocab 2048
python scripts/train.py --config configs/nautilus_tiny.json \
    --train-config configs/training_tiny.json --tokenizer checkpoints/tokenizer.json
python scripts/export.py --checkpoint checkpoints/tiny/ckpt_best.pt \
    --config configs/nautilus_tiny.json --out-dir checkpoints/tiny --with-tokenizer
python scripts/evaluate.py --checkpoint checkpoints/tiny/model.safetensors \
    --config configs/nautilus_tiny.json --tokenizer checkpoints/tokenizer.json
python scripts/generate.py --checkpoint checkpoints/tiny/model.safetensors \
    --config configs/nautilus_tiny.json --tokenizer checkpoints/tokenizer.json \
    --prompt "The little robot walked" --max-new-tokens 60
```

## Parameter count verification (analytic, exact)

`python nautilus/architecture.py` recomputes and asserts the 14.8B spec lands
in [14B, 15B]:

```
embed_tokens (tied head)  65536 × 6144              =   402,653,184
per layer                 attn q/k/v/o              =  37,748,736 + 6,291,456
                            + 6,291,456 + 37,748,736 =    88,080,384
                          SwiGLU gate/up/down        = 3 × 100,663,296 = 301,989,888
                          2 × RMSNorm                =      12,288
                          per_layer total            = 390,082,560
37 layers                                           = 14,433,054,720
final RMSNorm                                       =        6,144
TOTAL                                               = 14,835,714,048  ✅
```

The script prints the exact module-by-module breakdown;
verified result: **14,835,714,048** (see also `tests/run_all.py::test_param_count_14_8b`).

## Scaling to the real 14.8B training

See `documentation/TRAINING_REPORT.md` §3: ~2.67e21 FLOPs for 30B tokens,
~9.7 days on 8×H100, ~$4.6–5K cloud cost, ≥4×80GB GPUs needed for optimizer
states with FSDP/ZeRO-3 (implemented in `nautilus/training.py`).
