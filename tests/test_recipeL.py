"""Recipe L PPO stabilization helpers (PLAN §15.25)."""

from __future__ import annotations

from pathlib import Path

import torch

from tinyllm.ppo import _normalize_advantages


def test_normalize_advantages_masks_and_scales():
    adv = torch.tensor([[1.0, 2.0, 100.0], [3.0, 4.0, -99.0]])
    mask = torch.tensor([[True, True, False], [True, False, False]])
    out = _normalize_advantages(adv, mask)
    active = out[mask]
    assert abs(float(active.mean())) < 1e-6
    assert abs(float(active.std(unbiased=False)) - 1.0) < 1e-5
    assert float(out[0, 2]) == 0.0 and float(out[1, 2]) == 0.0
    assert float(out[1, 1]) == 0.0


def test_normalize_advantages_empty_mask_is_identity():
    adv = torch.zeros((2, 3))
    out = _normalize_advantages(adv, torch.zeros((2, 3), dtype=torch.bool))
    assert torch.equal(out, adv)


def test_recipe_l_l1_configs():
    import yaml

    expected = {
        "l1a": ("rm", 0.1, 5.0),
        "l1b": ("verifier", 1.0, None),
    }
    for tag, (source, scale, clip) in expected.items():
        raw = yaml.safe_load(
            (Path(__file__).resolve().parents[1] / "configs" / f"recipeL-ppo-{tag}.yaml")
            .read_text(encoding="utf-8")
        )
        p = raw["ppo"]
        assert raw["name"] == f"recipeL-ppo-{tag}"
        assert raw["train"]["iters"] == 50
        assert raw["train"]["lr"] == 3.0e-6
        assert p["prompts_per_step"] == 32 and p["ppo_epochs"] == 2
        assert p["kl_coef"] == 0.15 and p["guard_interval"] == 10
        assert p["kl_mean_guard"] == 0.5
        assert p["normalize_advantages"] is True
        assert p["reward_source"] == source and p["reward_scale"] == scale
        assert p.get("reward_clip") == clip


def test_select_recipe_l_health_gate(tmp_path):
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location(
        "select_recipeL",
        Path(__file__).resolve().parents[1] / "scripts" / "select_recipeL.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def write(tag, true_pass, kl, tokens, guard=False):
        d = tmp_path / f"2026-12-26-recipeL-ppo-{tag}"
        d.mkdir(parents=True)
        rows = []
        for i in range(50):
            rows.append(
                {
                    "step": i,
                    "rm_score_mean": 1.0,
                    "true_verifier_pass": true_pass,
                    "mean_completion_tokens": tokens,
                    "kl_mean": kl,
                    "pg_loss": 0.0,
                    "value_loss": 0.0,
                }
            )
        (d / "log.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        (d / "metrics.json").write_text(
            json.dumps({"guard_triggered": guard, "guard_reason": None, "train_wall_s": 1.0}),
            encoding="utf-8",
        )

    write("l1a", 0.2, 0.1, 150.0, guard=True)
    write("l1b", 0.3, 0.1, 150.0)
    out = mod.select(tmp_path)
    assert out["l1a"]["healthy"] is False
    assert out["l1b"]["healthy"] is True
    assert out["selected"] == "l1b"


def test_recipe_l_l2_config():
    import yaml

    raw = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs" / "recipeL-ppo-l2.yaml")
        .read_text(encoding="utf-8")
    )
    p = raw["ppo"]
    assert raw["name"] == "recipeL-ppo-l2"
    assert raw["train"]["iters"] == 300
    assert p["reward_source"] == "rm"
    assert p["reward_scale"] == 0.1 and p["reward_clip"] == 5.0
    assert p["prompts_per_step"] == 32 and p["ppo_epochs"] == 2
    assert p["kl_coef"] == 0.15 and p["guard_interval"] == 10
    assert p["normalize_advantages"] is True
