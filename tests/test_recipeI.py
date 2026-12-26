"""Recipe I reward structure configs, features and selection plumbing (PLAN §15.22)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch
import yaml

from tinyllm.reward import RewardModel, build_reward_optimizer
from tinyllm.train import seed_everything

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_recipe_i_configs():
    expect = {
        "recipeI-rm-i1.yaml": ("mlp", "last_mean_prompt", 1e-5, 5e-4),
        "recipeI-rm-i2.yaml": ("linear", "last_mean_prompt", 1e-5, 5e-4),
        "recipeI-rm-i3.yaml": ("multi", "last_mean", 1e-5, 5e-4),
        "recipeI-rm-i5.yaml": ("linear", "last", 1.5e-5, None),
    }
    for name, (head, pool, lr, head_lr) in expect.items():
        raw = yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))
        r = raw["reward"]
        assert r.get("head_type", "linear") == head and r.get("pool", "last") == pool
        assert isinstance(raw["train"]["lr"], float) and raw["train"]["lr"] == lr
        if head_lr is None:
            assert "head_lr" not in r
            assert r["family_weights"]["swap_last_two"] == 2.0
            assert r["family_weights"]["wrong_story"] == 2.0
        else:
            assert isinstance(r["head_lr"], float) and r["head_lr"] == head_lr
        assert r["dev_accuracy_min"] == 0.971 and r["dev_ratio_limit"] == 1.03
        assert r["unfreeze_last_n"] == 8 and r["epochs"] == 3


def test_prompt_and_multi_features(tiny_cfg):
    seed_everything(0)
    x = torch.randint(3, 100, (4, 16))
    labels = x.clone()
    labels[:, :6] = -1
    cases = [("mlp", "last_mean_prompt"), ("linear", "last_mean_prompt"), ("multi", "last_mean")]
    for head, pool in cases:
        rm = RewardModel(tiny_cfg, head_type=head, pool=pool, head_hidden=16)
        scores = rm.score(x, labels)
        assert scores.shape == (4,) and torch.isfinite(scores).all()
    rm_multi = RewardModel(tiny_cfg, head_type="multi", pool="last_mean", head_hidden=16)
    assert hasattr(rm_multi, "head") and hasattr(rm_multi, "mlp")


def test_head_lr_param_group_scale(tiny_cfg):
    rm = RewardModel(tiny_cfg, head_type="multi", pool="last_mean", head_hidden=16)
    opt = build_reward_optimizer(rm, tiny_cfg, head_lr=5e-4)
    head_ids = {id(p) for p in list(rm.head.parameters()) + list(rm.mlp.parameters())}
    seen_head, seen_backbone = [], []
    for group in opt.param_groups:
        for p in group["params"]:
            (seen_head if id(p) in head_ids else seen_backbone).append(group["lr_scale"])
    assert seen_head and all(abs(s - 5e-4 / tiny_cfg.train.lr) < 1e-9 for s in seen_head)
    assert seen_backbone and all(s == 1.0 for s in seen_backbone)


def test_select_recipe_i(tmp_path):
    mod = _load("select_recipeI", ROOT / "scripts" / "select_recipeI.py")

    def write(tag, acc, ratio, eligible=True):
        d = tmp_path / f"2026-12-25-recipeI-rm-{tag}"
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
                            "wrong_story": {"accuracy": 0.9},
                        },
                    },
                    "dev_sft_loss": 0.92,
                    "dev_sft_loss_ratio": ratio,
                    "unfreeze_last_n": 8,
                    "anchor_weight": 0.25,
                    "eligible": eligible,
                    "train_wall_s": 1.0,
                }
            ),
            encoding="utf-8",
        )

    write("i1", 0.972, 1.02)
    write("i2", 0.971, 1.02)
    write("i3", 0.972, 1.01)
    write("i5", 0.99, 1.05, eligible=False)
    out = mod.select(tmp_path)
    assert out["selected"] == "i3"
    assert out["i5"]["eligible"] is False
