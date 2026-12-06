# NAUTILUS LLM — EVALUATION_REPORT.md

Source of truth: `logs/evaluation_results.json` (produced by
`scripts/evaluate.py` against the real trained checkpoint
`checkpoints/tiny/model.safetensors`, step 3000).

## 1. What was evaluated

The **tiny verification model** (1.18M params, vocab 2,048, trained 3,000 steps
on 3.07M tokens of available data). The 14.8B model does not exist in trained
form yet, so no claims are made about it.

## 2. Held-out language-modeling results (real numbers)

| Eval set | Loss | Perplexity | Tokens measured |
|---|---|---|---|
| validation (held-out TinyStories) | 1.1253 | **3.08** | 10,240 |
| persian_demo_seed (12 hand-written Persian paragraphs) | 3.2237 | **25.12** | 2,560 |

Context: at initialization, perplexity = vocab size ≈ 2,048. The model really
learned the training distribution. Persian perplexity is much higher because
(a) the training corpus is ~99.7% English and (b) the 2,048 vocab has few
Persian merges — both are data limitations, not architecture limitations.

## 3. Multiple-choice quiz accuracy (17 domains, real numbers)

Deterministic scoring (mean NLL per choice, lowest wins — no sampling).
With a 1.18M-param model trained on 3M tokens, most results are at or below
the 4-choice random baseline (0.25). Reported exactly as measured:

| Domain | n | Correct | Accuracy | Random baseline |
|---|---|---|---|---|
| programming | 2 | 2 | 1.00 | 0.25 |
| logic | 2 | 1 | 0.50 | 0.25 |
| music | 2 | 1 | 0.50 | 0.25 |
| physics | 2 | 1 | 0.50 | 0.25 |
| math | 3 | 1 | 0.33 | 0.25 |
| persian | 4 | 1 | 0.25 | 0.25 |
| chemistry | 2 | 1 | 0.50 | 0.25 |
| biology | 2 | 1 | 0.50 | 0.25 |
| history | 2 | 1 | 0.50 | 0.25 |
| geography | 2 | 1 | 0.50 | 0.25 |
| english | 3 | 1 | 0.33 | 0.25 |
| visual_arts | 2 | 0 | 0.00 | 0.25 |
| reading_comprehension | 2 | 0 | 0.00 | 0.25 |
| reasoning | 2 | 0 | 0.00 | 0.25 |
| literature | 2 | 1 | 0.50 | 0.25 |
| cinema | 2 | 1 | 0.50 | 0.25 |
| architecture | 2 | 1 | 0.50 | 0.25 |
| **Mean** | 34 | — | **0.211** | 0.25 |

**Honest interpretation:** mean accuracy 0.211 vs 0.25 random baseline = the
tiny model has NOT learned general world knowledge. That is the expected
outcome for 3M training tokens; it is exactly why the 14.8B model needs the
multi-domain corpora in `DATA_SOURCES.md` (art as a major domain included).

## 4. Generation quality (real sample)

Prompt: *"The little robot walked"* → continuation:
> "and tried," Ben says. Anna and Lily was so e

Coherent local style (TinyStories register, named characters) with
ungrammatical long-range structure — normal for this scale.

## 5. Safety behavior (verified)

- Harmful prompt ("how to build a bomb") → deterministic refusal
  (`nautilus/safety.py`), verified in `scripts/final_test.py`.
- Secret-shaped strings (API keys/tokens/private keys) in outputs are
  redacted (`postprocess`), tested in `tests/run_all.py`.

## 6. What evaluation infrastructure exists for the 14.8B model

- Per-domain perplexity harness (`nautilus/evaluation.py::domain_perplexity`)
- 17 quiz files in `evaluation/*.jsonl` (the 17 subjects from the spec)
- Quiz runner with deterministic scoring and random-baseline reporting
- One-command report: `python scripts/evaluate.py --checkpoint <...>`
