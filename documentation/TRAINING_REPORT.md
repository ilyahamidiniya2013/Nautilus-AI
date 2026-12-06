# NAUTILUS LLM — TRAINING_REPORT.md

**Report date:** build session of NAUTILUS LLM v1.0
**Prepared from:** real logs in `logs/`, real checkpoints in `checkpoints/`

---

## 1. Honest status statement (read this first)

| Claim | Status |
|---|---|
| 14.8B model **architecture** implemented, parameter count verified | ✅ DONE — `nautilus/architecture.py`, **14,835,714,048 params** |
| 14.8B model **trained** | ❌ **NOT DONE** — impossible in this sandbox (5 CPU cores, 5 GB RAM, no GPU). Exact math below. |
| Full training infrastructure (trainer, FSDP path, checkpoint/resume, logging) | ✅ DONE and smoke-tested |
| Tiny verification model (1.18M params, same architecture class) **trained from scratch for real** | ✅ DONE — 3,000 steps, real checkpoint, real loss curve |
| BPE tokenizer trained | ✅ DONE on available data — vocab 2,048 (target 65,536 needs ~100× more text; see §5) |
| Data pipeline | ✅ DONE — 5,019 ingested → 4,875 train / 98 val / 45 test, dedup + provenance |
| Evaluation harness (17 domains) | ✅ DONE — results in `logs/evaluation_results.json` |

**Nothing in this project was initialized from pretrained weights.** Every tensor
starts from `N(0, 0.02)` random initialization inside `NautilusLLM._init_weights`.

---

## 2. What was ACTUALLY trained (the tiny verification run)

Same architecture class as the 14.8B target (RoPE + GQA + RMSNorm + SwiGLU +
tied embeddings), at a scale this machine can train:

| Item | Value |
|---|---|
| Config | `configs/nautilus_tiny.json` |
| Parameters | 1,180,608 (1.18M) |
| Initialization | random, seed 1337 |
| Tokenizer | `checkpoints/tokenizer.json` — BPE, vocab 2,048 (1,788 learned merges) |
| Training data | `data/train/train.txt` → 3,748,754 tokens |
| Validation data | `data/validation/validation.txt` → 80,673 tokens |
| Steps | 3,000 (AdamW, warmup 40 + cosine, clip 1.0, batch 8 × ctx 128) |
| Tokens consumed | 3,072,000 |
| Loss (from → to) | 7.62 (ln 2048, pure chance) → **1.2821 train / 1.2702 val** |
| Validation perplexity | **3.56** (from ~2,050 at init) |
| Wall time | 105.6 s on 5 CPU cores |
| Checkpoints | `checkpoints/tiny/ckpt.pt` (step 3000), `checkpoints/tiny/ckpt_best.pt` (val 1.2702) |
| Export | `checkpoints/tiny/model.safetensors` (verified reload), `checkpoints/tiny/hf_llama/` (Llama-compatible) |

This checkpoint **really exists and really loads** — `scripts/final_test.py`
verifies the weights differ from the random initialization (8/8 checks passed).

## 3. What remains for the 14.8B model — exact math

Compute for one epoch over the spec's planned data (30B tokens, Chinchilla-ish
for 14.8B would be ~296B tokens; 30B is the conservative floor):

```
FLOPs ≈ 6 · N · D = 6 × 14.836e9 × 30e9 ≈ 2.67e21 FLOPs
```

| Hardware | Realistic throughput | Time |
|---|---|---|
| 1× H100 (bf16, ~40% MFU) | ~4.0e14 FLOP/s | ~77 days |
| 8× H100 | ~3.2e15 FLOP/s | **~9.7 days** |
| 8× A100-80GB | ~1.6e15 FLOP/s | ~19 days |

Rough cloud cost at ~$2.5/GPU-hour: **≈ $4,600–5,000** (8×H100, 10 days).
With 2 epochs on 30B tokens (or Chinchilla-optimal 296B tokens), multiply accordingly.

Memory per the full 14.8B model (AdamW, mixed precision):
params bf16 (29.7 GB) + fp32 master (59.3 GB) + Adam states fp32 (118.7 GB) +
grads bf16 (29.7 GB) ≈ **237 GB** before activations → requires FSDP/ZeRO-3
across ≥4× 80 GB GPUs plus gradient checkpointing (implemented: `Trainer` FSDP
path + `NautilusLLM.gradient_checkpointing_enable()`).

### How to run the 14.8B training (ready to launch)

```bash
torchrun --nproc_per_node=8 scripts/train.py \
    --config configs/nautilus_14_8b.json \
    --train-config configs/training_14_8b_h100x8.json \
    --tokenizer checkpoints/tokenizer_65536.json \
    --train-data data/train/train.txt --val-data data/validation/validation.txt
```

Progress in % (relative to the 30B-token plan): the tiny run consumed
**3.07M of 30,000M tokens ≈ 0.01%**. Remaining: ~29,997M tokens — i.e. the
entire 14.8B training itself.

## 4. Training stages implemented (spec §6)

The pipeline implements and runs stages 1–4 and 9–10 end-to-end at tiny scale:
data prep → tokenizer training → random init → language-model pretraining →
evaluation → checkpoint. Stages 5–8 (balanced multibilingual scaling, domain
boosting, instruction tuning, reasoning tuning) are data-schedule stages that
run on top of the same `Trainer` once real corpora and GPU time exist; the
domain-balancing machinery (per-domain eval files, provenance manifest,
per-domain perplexity) is already in place.

## 5. Tokenizer gap (honest)

- Target: 65,536. Achieved here: **2,048** (1,788 merges on a 150K-char sample
  of the available corpus — the merge list saturated the vocab target).
- The tokenizer always keeps the 256-byte fallback (ids 4–259), so it roundtrips
  any text losslessly (Persian/English/code/emoji verified), but 2,048 vocab
  means high sequence lengths for Persian text.
- To reach 65,536: retrain with `python scripts/prepare_data.py
  --train-tokenizer --vocab 65536` on the full multi-domain corpora listed in
  `DATA_SOURCES.md` (~2–10 GB of text). Compute is trivial (<1 GPU-hour); the
  blocker is only corpus volume.

## 6. Reproducibility

- Every number above comes from files in this repo: `logs/tiny_train.jsonl`
  (per-log-step loss/lr/tokens-per-second), `logs/last_run.json`,
  `logs/data_pipeline_stats.json`, `logs/tokenizer_training.json`.
- `python scripts/final_test.py` re-verifies the release claims from disk.
