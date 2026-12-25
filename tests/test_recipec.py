"""Recipe C helpers: richer frozen-backbone reward heads and Recipe C selection."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import yaml

from tinyllm.reward import RewardModel, load_reward_model, save_reward_checkpoint
from tinyllm.train import build_optimizer, seed_everything

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("head_type", "pool"),
    [("linear", "last"), ("linear", "mean"), ("mlp", "mean"), ("mlp", "last_mean")],
)
def test_reward_head_pools_and_mlp_shapes(tiny_cfg, head_type, pool):
    seed_everything(0)
    rm = RewardModel(tiny_cfg, head_type=head_type, pool=pool, head_hidden=16)
    x = torch.randint(3, 100, (4, 16))
    labels = x.clone()
    labels[:, :6] = -1
    scores = rm.score(x, labels)
    assert scores.shape == (4,)
    assert torch.isfinite(scores).all()
    if head_type == "linear":
        assert not hasattr(rm, "mlp")
    else:
        assert hasattr(rm, "mlp")


def test_frozen_backbone_mlp_optimizer_only_trains_head(tiny_cfg):
    seed_everything(0)
    rm = RewardModel(tiny_cfg, head_type="mlp", pool="last_mean", head_hidden=16)
    for p in rm.llama.parameters():
        p.requires_grad_(False)
    opt = build_optimizer(rm, tiny_cfg)
    opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    head_ids = {id(p) for p in rm.mlp.parameters()}
    assert opt_ids == head_ids
    before = [p.detach().clone() for p in rm.llama.parameters()]
    x = torch.randint(3, 100, (4, 16))
    labels = x.clone()
    labels[:, :6] = -1
    scores = rm.score(x, labels)
    loss = scores.pow(2).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    assert all(not p.grad for p in rm.llama.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, rm.llama.parameters()))


@pytest.mark.parametrize(
    ("head_type", "pool"),
    [("linear", "last"), ("linear", "mean"), ("mlp", "last_mean")],
)
def test_reward_checkpoint_roundtrip_preserves_head(tiny_cfg, tmp_path, head_type, pool):
    seed_everything(1)
    rm = RewardModel(tiny_cfg, head_type=head_type, pool=pool, head_hidden=16)
    path = tmp_path / "rm.pt"
    save_reward_checkpoint(
        path,
        rm,
        step=3,
        cfg=tiny_cfg,
        manifest_sha256="m",
        tokenizer_sha256="t",
        extra={"reward_head": rm.head_meta()},
    )
    loaded = load_reward_model(tiny_cfg, path)
    assert loaded.head_type == head_type and loaded.pool == pool
    x = torch.randint(3, 100, (4, 16))
    labels = x.clone()
    labels[:, :6] = -1
    rm.eval()
    loaded.eval()
    with torch.no_grad():
        assert torch.allclose(rm.score(x, labels), loaded.score(x, labels))


def test_legacy_reward_checkpoint_loads_linear_last(tiny_cfg, tmp_path):
    seed_everything(2)
    rm = RewardModel(tiny_cfg)
    path = tmp_path / "old.pt"
    # Old checkpoints had no reward_head metadata and only a linear head.
    save_reward_checkpoint(
        path, rm, step=1, cfg=tiny_cfg, manifest_sha256="m", tokenizer_sha256="t"
    )
    payload = torch.load(path, map_location="cpu")
    assert "reward_head" not in payload
    loaded = load_reward_model(tiny_cfg, path)
    assert loaded.head_type == "linear" and loaded.pool == "last"
    assert "head.weight" in loaded.state_dict()


def test_recipe_c_grpo_configs_set_strict_dev_limit():
    for p in sorted((ROOT / "configs").glob("recipeC-grpo-cg*.yaml")):
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        assert raw["grpo"]["dev_ratio_limit"] == 1.03
        assert raw["grpo"]["anchor_batch"] == 8
        assert isinstance(raw["train"]["lr"], float)


def test_select_recipec_grid(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "select_recipec", ROOT / "scripts" / "select_recipec.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    def rm(tag, acc, fams, eligible, margin=1.0):
        d = tmp_path / f"2026-12-25-recipeC-rm-{tag}"
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(
            json.dumps(
                {
                    "dev": {
                        "accuracy": acc,
                        "margin_mean": margin,
                        "families": {f: {"accuracy": v} for f, v in fams.items()},
                    },
                    "reward_head": {"head_type": "mlp", "pool": "last_mean", "head_hidden": 256},
                    "eligible": eligible,
                    "train_wall_s": 1.0,
                }
            ),
            encoding="utf-8",
        )

    def grpo(tag, mean, ratio, eligible):
        d = tmp_path / f"2026-12-25-recipeC-grpo-{tag}"
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(
            json.dumps(
                {
                    "dev_greedy": {
                        "families": {
                            "subject": {"pass_rate": 0.9},
                            "two_subjects": {"pass_rate": 0.9},
                            "target_word": {"pass_rate": 0.5},
                        }
                    },
                    "mean_active_pass": mean,
                    "improved_families": ["subject", "two_subjects"],
                    "dev_sft_loss": 0.95,
                    "dev_sft_loss_ratio": ratio,
                    "dev_ratio_limit": 1.03,
                    "eligible": eligible,
                    "train_wall_s": 1.0,
                }
            ),
            encoding="utf-8",
        )

    fams = {"shuffle_sentences": 0.9, "swap_last_two": 0.7, "truncated": 0.9, "wrong_story": 0.65}
    rm("h1", 0.88, {**fams, "wrong_story": 0.59}, False)
    rm("h2", 0.90, fams, True, margin=2.0)
    rm("h3", 0.90, fams, True, margin=1.0)
    grpo("cg1", 0.95, 1.04, False)
    grpo("cg2", 0.90, 1.02, True)
    grpo("cg3", 0.92, 1.02, True)
    grpo("cg4", 0.99, 1.05, False)
    out = mod.select(tmp_path)
    assert out["rm"]["selected"] == "h2"
    assert out["grpo"]["selected"] == "cg3"
    assert out["rm"]["h1"]["eligible"] is False
    assert out["grpo"]["cg1"]["dev_ratio_limit"] == 1.03
