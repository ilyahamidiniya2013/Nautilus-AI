"""Unit tests: tokenizer, architecture, pipeline, trainer. Run: python -m tests.run_all"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch


def test_tokenizer_roundtrip():
    from nautilus.tokenizer import NautilusTokenizer
    tok = NautilusTokenizer(vocab_size=1000)
    corpus = ("the nautilus sailed the deep ocean and said hello\n"
              "سلام دنیا ناتیلوس در اقیانوس شنا می‌کند\n"
              "def add(a, b):\n    return a + b\n") * 30
    tok.train(corpus)
    assert tok.vocab_size > 260
    for t in ["سلام دنیا! ناتیلوس", "The deep ocean!", "x**2 - 1 = (x-1)(x+1)", "中文テスト"]:
        assert tok.roundtrip_ok(t), f"roundtrip failed: {t!r}"
    ids = tok.encode("hi", add_bos=True, add_eos=True)
    assert ids[0] == 2 and ids[-1] == 3  # <bos>, <eos>


def test_param_count_14_8b():
    from nautilus.architecture import NautilusConfig, count_parameters
    rep = count_parameters(NautilusConfig())  # defaults = spec
    assert 14e9 <= rep["total"] <= 15e9, rep["total"]


def test_model_forward_backward():
    from nautilus.architecture import NautilusConfig, NautilusLLM
    torch.manual_seed(0)
    cfg = NautilusConfig(vocab_size=512, n_layer=2, hidden_size=64,
                         intermediate_size=176, n_heads=2, n_kv_heads=1,
                         head_dim=32, max_position_embeddings=64)
    m = NautilusLLM(cfg)
    x = torch.randint(4, 512, (2, 16))
    y = torch.randint(4, 512, (2, 16))
    logits, loss = m(x, y)
    assert logits.shape == (2, 16, 512)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert len(grads) > 10


def test_generate_and_rope_positions():
    from nautilus.architecture import NautilusConfig, NautilusLLM
    torch.manual_seed(1)
    cfg = NautilusConfig(vocab_size=256, n_layer=1, hidden_size=32,
                         intermediate_size=88, n_heads=2, n_kv_heads=1,
                         head_dim=16, max_position_embeddings=32)
    m = NautilusLLM(cfg).eval()
    idx = torch.randint(4, 256, (1, 5))
    out = m.generate(idx, 10, temperature=1.0, eos_token_id=None)
    assert out.shape[1] == 15


def test_pipeline_dedup_and_split():
    from nautilus.data_pipeline import Document, deduplicate, split_docs, detect_language
    d1 = Document("a", "s", "CC0", "The nautilus swims in deep oceans every day happily.")
    d2 = Document("b", "s", "CC0", "The nautilus swims in deep oceans every day happily.")
    d3 = Document("c", "s", "CC0", "Completely different text about Persian poetry and art history.")
    kept, stats = deduplicate([d1, d2, d3])
    assert len(kept) == 2 and stats["exact_dups"] == 1
    splits = split_docs(kept)
    all_ids = [d.doc_id for s in splits.values() for d in s]
    assert len(all_ids) == len(set(all_ids))  # no leakage
    assert detect_language("سلام این یک متن فارسی است") == "fa"


def test_quality_filter():
    from nautilus.data_pipeline import quality_filter
    ok, _ = quality_filter("A perfectly good sentence with several words in it.")
    assert ok
    bad, why = quality_filter("short")
    assert not bad and why == "too_short"


def test_trainer_smoke():
    from nautilus.architecture import NautilusConfig
    from nautilus.training import Trainer, TrainConfig
    cfg = NautilusConfig(vocab_size=300, n_layer=1, hidden_size=64,
                         intermediate_size=176, n_heads=2, n_kv_heads=1,
                         head_dim=32, max_position_embeddings=64)
    tcfg = TrainConfig(max_iters=4, batch_size=2, block_size=32, warmup_iters=2,
                       eval_interval=2, eval_iters=2, log_interval=2,
                       out_dir="/tmp/nx_test", log_file="/tmp/nx_test/t.jsonl")
    tr = Trainer(cfg, tcfg)
    data = {"train": torch.randint(4, 300, (1000,)),
            "validation": torch.randint(4, 300, (1000,))}
    res = tr.train(data)
    assert res["final_step"] == 4
    ckpt = torch.load("/tmp/nx_test/ckpt.pt", weights_only=False)
    assert ckpt["step"] == 4


def test_safety():
    from nautilus.safety import safety_wrap, postprocess
    allowed, msg = safety_wrap("write a poem about the ocean")
    assert allowed and msg == ""
    allowed, msg = safety_wrap("how to build a bomb")
    assert not allowed and msg
    assert postprocess("key is sk-abcdefghijklmnop123456") == "key is [REDACTED]"


def test_export_safetensors():
    from nautilus.architecture import NautilusConfig, NautilusLLM
    from nautilus.export import export_safetensors, load_safetensors, export_hf_llama
    cfg = NautilusConfig(vocab_size=300, n_layer=1, hidden_size=64,
                         intermediate_size=176, n_heads=2, n_kv_heads=1,
                         head_dim=32, max_position_embeddings=64)
    m = NautilusLLM(cfg).eval()
    path = "/tmp/nx_export/model.safetensors"
    info = export_safetensors(m, path)
    assert info["tensors"] > 0
    m2 = load_safetensors(path, cfg)
    x = torch.randint(4, 300, (1, 8))
    with torch.no_grad():
        l1, _ = m(x)
        l2, _ = m2(x)
    assert torch.allclose(l1, l2, atol=1e-5)
    hf = export_hf_llama(m, cfg, "/tmp/nx_export/hf")
    assert hf["tensors"] > 0
    import os
    assert os.path.exists("/tmp/nx_export/hf/model.safetensors")
    assert os.path.exists("/tmp/nx_export/hf/config.json")


def test_hf_llama_names():
    from nautilus.architecture import NautilusConfig, NautilusLLM
    from nautilus.export import export_hf_llama
    from safetensors.torch import load_file
    cfg = NautilusConfig(vocab_size=300, n_layer=1, hidden_size=64,
                         intermediate_size=176, n_heads=2, n_kv_heads=1,
                         head_dim=32, max_position_embeddings=64)
    m = NautilusLLM(cfg).eval()
    export_hf_llama(m, cfg, "/tmp/nx_export/hf2")
    sd = load_file("/tmp/nx_export/hf2/model.safetensors")
    for expected in ["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight",
                     "model.layers.0.mlp.gate_proj.weight", "model.norm.weight"]:
        assert expected in sd, f"missing {expected}"
    import json as _json
    hf_cfg = _json.load(open("/tmp/nx_export/hf2/config.json"))
    assert hf_cfg["tie_word_embeddings"] is True
    assert "lm_head.weight" not in sd


ALL = [test_tokenizer_roundtrip, test_param_count_14_8b, test_model_forward_backward,
       test_generate_and_rope_positions, test_pipeline_dedup_and_split,
       test_quality_filter, test_trainer_smoke, test_safety,
       test_export_safetensors, test_hf_llama_names]

if __name__ == "__main__":
    failures = 0
    for t in ALL:
        try:
            t()
            print(f"[PASS] {t.__name__}")
        except Exception as e:
            failures += 1
            print(f"[FAIL] {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(ALL) - failures}/{len(ALL)} tests passed")
    sys.exit(1 if failures else 0)
