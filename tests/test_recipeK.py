"""Recipe K configs and selection plumbing (PLAN §15.24)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_recipe_k_configs():
    expected = {
        "k1": (3124, 2, 0.25),
        "k2": (3124, 2, 0.40),
        "k3": (4686, 3, 0.40),
        "k4": (4686, 3, 0.55),
    }
    for tag, (iters, epochs, anchor) in expected.items():
        raw = yaml.safe_load(
            (ROOT / "configs" / f"recipeK-rm-{tag}.yaml").read_text(encoding="utf-8")
        )
        r = raw["reward"]
        assert raw["name"] == f"recipeK-rm-{tag}"
        assert raw["train"]["iters"] == iters and r["epochs"] == epochs
        assert r["anchor_weight"] == anchor
        assert r["anchor_file"] == "data/processed/sft_train_100k.jsonl"
        assert r["train_file"] == "data/processed/pref_train_50k.jsonl"
        assert r["dev_file"] == "data/processed/pref_dev_50k.jsonl"
        assert r["heldout_file"] == "data/processed/pref_heldout.jsonl"
        assert r["pool"] == "last_mean_prompt" and r["head_type"] == "linear"
        assert r["dev_accuracy_min"] == 0.975
        assert r["dev_ratio_limit"] == 1.03
        assert r["save_dev_ckpt"] is True
    sel = yaml.safe_load(
        (ROOT / "configs" / "recipeK-rm-selected.yaml").read_text(encoding="utf-8")
    )
    assert sel["name"] == "recipeK-rm-selected"
    assert "recipeK-rm-selected" in (
        ROOT / "configs" / "recipeK-ppo.yaml"
    ).read_text(encoding="utf-8")


def test_select_recipe_k_requires_checklist(tmp_path):
    mod = importlib.util.spec_from_file_location(
        "select_recipeK", ROOT / "scripts" / "select_recipeK.py"
    )
    assert mod is not None and mod.loader is not None
    sel_mod = importlib.util.module_from_spec(mod)
    mod.loader.exec_module(sel_mod)

    def write(tag, acc, ratio, ck_pass, ck_ratio):
        d = tmp_path / f"2026-12-25-recipeK-rm-{tag}"
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(
            json.dumps(
                {
                    "steps": 3124,
                    "train_wall_s": 1.0,
                    "anchor_weight": 0.25,
                    "unfreeze_last_n": 8,
                    "dev": {
                        "accuracy": acc,
                        "families": {
                            "shuffle_sentences": {"accuracy": 1.0},
                            "swap_last_two": {"accuracy": 0.96},
                            "truncated": {"accuracy": 1.0},
                            "wrong_story": {"accuracy": 0.96},
                        },
                    },
                    "dev_sft_loss": 0.92,
                    "dev_sft_loss_ratio": ratio,
                }
            ),
            encoding="utf-8",
        )
        (d / "checklist.json").write_text(
            json.dumps(
                {
                    "checklist_passed": ck_pass,
                    "checklist_total": 12,
                    "checklist_mean_tokens": 180.0,
                    "checklist_length_ratio": ck_ratio,
                    "eligible_checklist": ck_pass == 12 and ck_ratio <= 1.10,
                }
            ),
            encoding="utf-8",
        )

    write("k1", 0.985, 1.01, 11, 1.18)  # fails checklist
    write("k2", 0.980, 1.01, 12, 1.05)  # eligible and highest
    write("k3", 0.978, 1.02, 12, 1.20)  # fails checklist length
    write("k4", 0.976, 1.01, 12, 1.09)
    out = sel_mod.select(tmp_path)
    assert out["selected"] == "k2"
    assert out["k1"]["eligible"] is False
    assert out["k3"]["eligible"] is False
