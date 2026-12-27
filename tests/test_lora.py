"""P1 LoRA adapter tests (PLAN §16.1): zero-init, gradients, save/load, merge."""

from __future__ import annotations

import torch

from tinyllm.lora import (
    LoRALinear,
    apply_lora,
    load_adapter,
    lora_state_dict,
    save_adapter,
)
from tinyllm.model import Llama
from tinyllm.sft import load_sft_config
from tinyllm.train import seed_everything


def test_apply_lora_freezes_base_and_counts_params(make_cfg):
    cfg = make_cfg()
    seed_everything(0)
    model = Llama(cfg)
    x = torch.randint(3, 20, (2, 16))
    with torch.no_grad():
        base_out = model(x)[0].clone()
    stats = apply_lora(model, rank=4, alpha=8.0, targets=("wq", "wk", "wv", "wo"))
    # tiny config (d_model 64, 4 KV heads, head_dim 8): q/o are 64x64, k/v are 32x64;
    # per block at rank 4: 512 + 384 + 384 + 512 = 1792, two blocks = 3584.
    assert stats["trainable_params"] == 2 * (512 + 384 + 384 + 512)
    assert stats["modules"] == 8
    assert 0 < stats["trainable_fraction"] < 0.2
    assert all(not p.requires_grad for p in model.blocks[0].attn.wq.base.parameters())
    # B starts at zero, so the wrapped model is exactly the base model at step 0.
    with torch.no_grad():
        out = model(x)[0]
    assert out.shape == base_out.shape
    assert torch.allclose(out, base_out, atol=1e-6)


def test_lora_zero_init_and_merge_equivalence(make_cfg):
    cfg = make_cfg()
    seed_everything(1)
    base = Llama(cfg)
    x = torch.randint(3, 20, (2, 16))
    with torch.no_grad():
        y_base = base(x)[0]
    apply_lora(base, rank=4, alpha=8.0)
    with torch.no_grad():
        y_lora = base(x)[0]
    assert torch.allclose(y_base, y_lora, atol=1e-6)
    layer = base.blocks[0].attn.wq
    assert isinstance(layer, LoRALinear)
    # Make A/B non-zero and compare the merged linear against the wrapped forward.
    with torch.no_grad():
        layer.lora_B.normal_(0, 0.1)
    xin = torch.randn(3, 64)
    y_wrapped = layer(xin)
    y_merged = torch.nn.functional.linear(xin, layer.merged_weight())
    assert torch.allclose(y_wrapped, y_merged, atol=1e-5)


def test_lora_gradients_only_touch_adapters_and_serialize(make_cfg, tmp_path):
    cfg = make_cfg()
    seed_everything(2)
    model = Llama(cfg)
    apply_lora(model, rank=4, alpha=8.0)
    x = torch.randint(3, 20, (2, 16))
    _, loss, _ = model(x, labels=x)
    loss.backward()
    adapters = [p for p in model.parameters() if p.requires_grad]
    assert adapters and all(p.grad is not None for p in adapters)
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)

    path = tmp_path / "adapter.pt"
    meta = save_adapter(
        path, model, step=7, lora={"rank": 4, "alpha": 8.0, "dropout": 0.0,
                                   "targets": ("wq", "wk", "wv", "wo")},
        base_checkpoint="base.pt", base_checkpoint_sha256="abc",
        tokenizer_sha256="tok", manifest_sha256="man", config=cfg.to_dict(),
    )
    assert meta["bytes"] == path.stat().st_size and len(meta["sha256"]) == 64
    assert len(lora_state_dict(model)) == 16  # 2 blocks x 4 projections x (A, B)

    fresh = Llama(cfg)
    # load_adapter attaches the adapter spec and then loads the saved A/B tensors.
    loaded = load_adapter(fresh, path)
    assert loaded["step"] == 7 and loaded["n_tensors"] == 16
    for k, v in lora_state_dict(model).items():
        assert torch.allclose(v, lora_state_dict(fresh)[k])


def test_lora_config_block_parsed(repo_root):
    cfg, sft_cfg = load_sft_config(repo_root / "configs" / "sft-c11m-100k-lora.yaml")
    assert cfg.name == "sft-c11m-100k-lora"
    assert sft_cfg["lora"]["rank"] == 8
    assert sft_cfg["lora"]["alpha"] == 16.0
    assert sft_cfg["lora"]["targets"] == ["wq", "wk", "wv", "wo"]
