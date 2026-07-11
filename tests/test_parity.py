from __future__ import annotations

import pytest
import torch

from tinyllm.config import Config
from tinyllm.model import Llama


def _cfg() -> Config:
    return Config.from_dict(
        {
            "name": "parity",
            "model": {
                "d_model": 64,
                "n_layer": 2,
                "n_head": 8,
                "n_kv_heads": 4,
                "vocab_size": 128,
                "multiple_of": 4,
                "tie_embedding": True,
                "dropout": 0.0,
                "max_seq_len": 64,
                "rope_theta": 10000.0,
                "rmsnorm_eps": 1e-6,
            },
            "train": {"batch_size": 1, "block_size": 16, "iters": 1, "lr": 1e-3, "warmup_iters": 0},
        }
    )


def _hf_config(cfg: Config):
    from transformers import LlamaConfig as HFLlamaConfig

    m = cfg.model
    return HFLlamaConfig(
        vocab_size=m.vocab_size,
        hidden_size=m.d_model,
        intermediate_size=m.hidden_dim,
        num_hidden_layers=m.n_layer,
        num_attention_heads=m.n_head,
        num_key_value_heads=m.n_kv_heads,
        max_position_embeddings=m.max_seq_len,
        rms_norm_eps=m.rmsnorm_eps,
        rope_theta=m.rope_theta,
        hidden_act="silu",
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=m.tie_embedding,
    )


def _state_for_hf(model: Llama, n_layer: int, tied: bool) -> dict:
    sd = model.state_dict()
    out = {
        "model.embed_tokens.weight": sd["tok_emb.weight"],
        "model.norm.weight": sd["norm_f.weight"],
    }
    if "lm_head.weight" in sd:
        out["lm_head.weight"] = sd["lm_head.weight"]
    elif tied:
        out["lm_head.weight"] = sd["tok_emb.weight"]
    for i in range(n_layer):
        p = f"model.layers.{i}."
        out[p + "input_layernorm.weight"] = sd[f"blocks.{i}.norm1.weight"]
        out[p + "post_attention_layernorm.weight"] = sd[f"blocks.{i}.norm2.weight"]
        out[p + "self_attn.q_proj.weight"] = sd[f"blocks.{i}.attn.wq.weight"]
        out[p + "self_attn.k_proj.weight"] = sd[f"blocks.{i}.attn.wk.weight"]
        out[p + "self_attn.v_proj.weight"] = sd[f"blocks.{i}.attn.wv.weight"]
        out[p + "self_attn.o_proj.weight"] = sd[f"blocks.{i}.attn.wo.weight"]
        out[p + "mlp.gate_proj.weight"] = sd[f"blocks.{i}.mlp.gate.weight"]
        out[p + "mlp.up_proj.weight"] = sd[f"blocks.{i}.mlp.up.weight"]
        out[p + "mlp.down_proj.weight"] = sd[f"blocks.{i}.mlp.down.weight"]
    return out


@pytest.mark.optional
def test_hf_llama_logits_parity():
    """Our forward matches HuggingFace LlamaForCausalLM (half-split RoPE, GQA, SwiGLU) < 1e-4."""
    pytest.importorskip("transformers")
    from transformers import LlamaForCausalLM

    torch.manual_seed(0)
    cfg = _cfg()
    ours = Llama(cfg).eval()
    hf = LlamaForCausalLM(_hf_config(cfg)).eval()
    sd = _state_for_hf(ours, cfg.model.n_layer, cfg.model.tie_embedding)
    info = hf.load_state_dict(sd, strict=False)
    assert not info.missing_keys, info.missing_keys
    idx = torch.tensor([[1, 5, 17, 42, 3, 99, 7, 11, 23, 8, 64, 2]])
    with torch.no_grad():
        a = ours(idx)[0]
        b = hf(idx).logits
    diff = (a - b).abs().max().item()
    assert torch.isfinite(b).all()
    assert diff < 1e-4, f"max logits diff {diff}"
