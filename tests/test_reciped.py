"""Recipe D helpers: partial backbone unfreeze, SFT anchor plumbing, selection."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch
import yaml

from tinyllm.reward import RewardModel, configure_trainable
from tinyllm.train import build_optimizer, seed_everything

ROOT = Path(__file__).resolve().parents[1]


def test_configure_trainable_unfreezes_only_last_blocks_and_head(tiny_cfg):
    seed_everything(0)
    rm = RewardModel(tiny_cfg)
    n_unfrozen = configure_trainable(rm, freeze_backbone=True, unfreeze_last_n=1)
    assert n_unfrozen == 1
    # embeddings and earlier blocks stay frozen; last block and reward head trainable
    assert all(not p.requires_grad for p in rm.llama.tok_emb.parameters())
    assert all(not p.requires_grad for p in rm.llama.norm_f.parameters())
    if len(rm.llama.blocks) > 1:
        assert all(not p.requires_grad for p in rm.llama.blocks[0].parameters())
    assert all(p.requires_grad for p in rm.llama.blocks[-1].parameters())
    assert all(p.requires_grad for p in rm.head.parameters())
    opt = build_optimizer(rm, tiny_cfg)
    opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    expected = {id(p) for p in rm.head.parameters()} | {
        id(p) for p in rm.llama.blocks[-1].parameters()
    }
    assert opt_ids == expected


def test_configure_trainable_none_keeps_head_only(tiny_cfg):
    seed_everything(0)
    rm = RewardModel(tiny_cfg)
    n_unfrozen = configure_trainable(rm, freeze_backbone=True, unfreeze_last_n=0)
    assert n_unfrozen == 0
    assert all(not p.requires_grad for p in rm.llama.parameters())
    assert all(p.requires_grad for p in rm.head.parameters())


def test_anchor_loss_is_finite_with_frozen_backbone(tiny_cfg, tmp_path):
    seed_everything(0)
    rm = RewardModel(tiny_cfg)
    configure_trainable(rm, freeze_backbone=True, unfreeze_last_n=1)
    x = torch.randint(3, 100, (8, 16))
    labels = x.clone()
    labels[:, :6] = -1
    _, anchor_loss, _ = rm.llama(x, labels=labels)
    assert anchor_loss is not None and torch.isfinite(anchor_loss)
    # anchor gradient reaches the unfrozen last block but not a frozen early block
    anchor_loss.backward()
    assert any(p.grad is not None for p in rm.llama.blocks[-1].parameters())
    if len(rm.llama.blocks) > 1:
        assert all(p.grad is None for p in rm.llama.blocks[0].parameters())


def test_recipe_d_configs_and_selection(tmp_path):
    for p in sorted((ROOT / "configs").glob("recipeD-rm-d*.yaml")):
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        r = raw["reward"]
        assert r["freeze_backbone"] is True
        assert r["anchor_weight"] > 0
        assert r["anchor_file"] == "data/processed/sft_train_100k.jsonl"
        assert r["dev_accuracy_min"] == 0.95
        assert r["dev_family_min"] == 0.70
        assert r["dev_ratio_limit"] == 1.03
        assert isinstance(raw["train"]["lr"], float)

    spec = importlib.util.spec_from_file_location(
        "select_reciped", ROOT / "scripts" / "select_reciped.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    def write(tag, acc, ratio, eligible):
        d = tmp_path / f"2026-12-25-recipeD-rm-{tag}"
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(
            json.dumps(
                {
                    "dev": {
                        "accuracy": acc,
                        "families": {
                            "shuffle_sentences": {"accuracy": 0.99},
                            "swap_last_two": {"accuracy": 0.9},
                            "truncated": {"accuracy": 0.99},
                            "wrong_story": {"accuracy": 0.8},
                        },
                    },
                    "dev_sft_loss": 0.94,
                    "dev_sft_loss_ratio": ratio,
                    "unfreeze_last_n": 1,
                    "anchor_weight": 0.25,
                    "eligible": eligible,
                    "train_wall_s": 1.0,
                }
            ),
            encoding="utf-8",
        )

    write("d1", 0.96, 1.04, False)
    write("d2", 0.97, 1.02, True)
    write("d3", 0.98, 1.02, True)
    write("d4", 0.99, 1.05, False)
    out = mod.select(tmp_path)
    assert out["selected"] == "d3"
    assert out["d1"]["eligible"] is False
    assert out["d3"]["dev_sft_loss_ratio"] == 1.02
